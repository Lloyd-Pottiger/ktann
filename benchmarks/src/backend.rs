//! Benchmark-only Backend instrumentation for logical IO and write amplification.
//!
//! The wrapper preserves the production Backend's transaction and error
//! semantics. It counts calls at the same boundary KTANN sees: reads are
//! charged only after the Backend returns data, while mutations are charged
//! when attempted so retry work remains visible. The runner snapshots these
//! monotonic counters immediately before and after the timed region.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use ktann::api::{ErrorKind, Result};
use ktann::storage::backend::{
    AdmissionBudget, Backend, BulkRun, CommitStart, HardLimits, Mutation, ReadOps, ReadTxn,
    ScanLimits, ScanPage, WriteTxn,
};
use ktann::storage::keys::KeyRange;

use crate::report::BackendIo;

/// A production Backend decorated with benchmark-only logical IO counters.
#[derive(Debug)]
pub struct MeasuredBackend<B> {
    /// Production adapter receiving every operation unchanged.
    inner: Arc<B>,
    /// Monotonic logical-IO observations shared with all child transactions.
    counters: Arc<Counters>,
}

impl<B> MeasuredBackend<B> {
    /// Wraps a Backend and returns a shareable counter handle.
    #[must_use]
    pub fn new(inner: B) -> (Self, BackendCounters) {
        let counters = Arc::new(Counters::default());
        (
            Self {
                inner: Arc::new(inner),
                counters: Arc::clone(&counters),
            },
            BackendCounters { counters },
        )
    }
}

impl<B> Clone for MeasuredBackend<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            counters: Arc::clone(&self.counters),
        }
    }
}

/// Shareable snapshots of benchmark Backend counters.
#[derive(Clone, Debug)]
pub struct BackendCounters {
    /// Same counter set owned by the Backend wrapper and its transactions.
    counters: Arc<Counters>,
}

impl BackendCounters {
    /// Reads all counters without resetting them.
    #[must_use]
    pub fn snapshot(&self) -> BackendIo {
        self.counters.snapshot()
    }

    /// Returns work performed since `before`.
    #[must_use]
    pub fn since(&self, before: &BackendIo) -> BackendIo {
        subtract(&self.snapshot(), before)
    }
}

#[derive(Debug, Default)]
/// Monotonic process-local counters shared by every wrapped transaction.
///
/// Relaxed atomics are sufficient because counters carry no synchronization
/// invariant: the runner joins all measured operations before its final
/// snapshot, and each field is an independent saturating observation.
struct Counters {
    /// Successfully opened read transactions.
    read_transactions: AtomicU64,
    /// Successfully opened write transactions, including whole-operation retries.
    write_transactions: AtomicU64,
    /// Keys requested through point and batch point reads.
    point_read_keys: AtomicU64,
    /// Bounded range-scan calls issued to the Backend.
    scans: AtomicU64,
    /// Present logical key/value pairs returned by reads.
    items_read: AtomicU64,
    /// Logical key plus value bytes returned by reads.
    bytes_read: AtomicU64,
    /// Attempted point mutations, including attempts later retried.
    mutation_operations: AtomicU64,
    /// Attempted logical mutation key/value bytes.
    mutation_bytes: AtomicU64,
    /// Attempted transactional range clears.
    range_clears: AtomicU64,
    /// Definitely committed write transactions.
    commits: AtomicU64,
    /// Commit attempts classified as definitely retryable.
    retryable_commits: AtomicU64,
    /// Commit attempts whose outcome is unknown.
    unknown_commits: AtomicU64,
    /// Commit attempts with another terminal error.
    failed_commits: AtomicU64,
}

impl Counters {
    /// Copies the independent atomic observations into the report schema.
    fn snapshot(&self) -> BackendIo {
        BackendIo {
            read_transactions: load(&self.read_transactions),
            write_transactions: load(&self.write_transactions),
            point_read_keys: load(&self.point_read_keys),
            scans: load(&self.scans),
            items_read: load(&self.items_read),
            bytes_read: load(&self.bytes_read),
            mutation_operations: load(&self.mutation_operations),
            mutation_bytes: load(&self.mutation_bytes),
            range_clears: load(&self.range_clears),
            commits: load(&self.commits),
            retryable_commits: load(&self.retryable_commits),
            unknown_commits: load(&self.unknown_commits),
            failed_commits: load(&self.failed_commits),
        }
    }

    /// Charges one present point-read result by its logical key/value bytes.
    fn read_result(&self, key_bytes: usize, value: Option<&Bytes>) {
        add(&self.items_read, usize::from(value.is_some()));
        add(
            &self.bytes_read,
            value.map_or(0, |value| key_bytes.saturating_add(value.len())),
        );
    }

    /// Aggregates one batch result before touching shared atomic counters.
    fn batch_read_result(&self, key_bytes: &[usize], values: &[Option<Bytes>]) {
        let (items, bytes) = key_bytes.iter().zip(values).fold(
            (0_usize, 0_usize),
            |(items, bytes), (key_bytes, value)| match value {
                Some(value) => (
                    items.saturating_add(1),
                    bytes.saturating_add(key_bytes.saturating_add(value.len())),
                ),
                None => (items, bytes),
            },
        );
        add(&self.items_read, items);
        add(&self.bytes_read, bytes);
    }

    /// Charges all logical items returned by one bounded scan page.
    fn scan_result(&self, page: &ScanPage) {
        add(&self.items_read, page.items().len());
        let bytes = page.items().iter().fold(0_usize, |sum, item| {
            sum.saturating_add(item.key().len())
                .saturating_add(item.value().len())
        });
        add(&self.bytes_read, bytes);
    }

    /// Classifies the Backend's caller-visible commit outcome exactly once.
    fn commit_result(&self, result: &Result<()>) {
        let counter = match result {
            Ok(()) => &self.commits,
            Err(error) if error.kind() == ErrorKind::RetryableAbort => &self.retryable_commits,
            Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => &self.unknown_commits,
            Err(_) => &self.failed_commits,
        };
        add(counter, 1);
    }
}

/// Loads one independent observation without imposing synchronization on the hot path.
fn load(counter: &AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

/// Adds one bounded workload charge with a single relaxed atomic operation.
fn add(counter: &AtomicU64, value: usize) {
    let value = u64::try_from(value).unwrap_or(u64::MAX);
    // Scenario and Backend hard limits bound every counter many orders of
    // magnitude below u64::MAX, so overflow is not a reachable benchmark state.
    counter.fetch_add(value, Ordering::Relaxed);
}

/// Computes the timed-region delta from two monotonic snapshots.
pub(crate) fn subtract(after: &BackendIo, before: &BackendIo) -> BackendIo {
    after
        .checked_sub(before)
        .expect("monotonic Backend counters never decrease")
}

/// A production transaction forwarding calls while accounting logical data.
///
/// Reads charge returned data only after success; mutations are charged when
/// attempted so retried work remains visible.
#[derive(Debug)]
pub struct MeasuredTxn<T> {
    /// Production transaction receiving every forwarded call unchanged.
    inner: T,
    /// Shared observations updated at the documented charge points.
    counters: Arc<Counters>,
}

impl<T: ReadOps> ReadOps for MeasuredTxn<T> {
    fn get(&mut self, key: Bytes) -> impl Future<Output = Result<Option<Bytes>>> + Send {
        let key_bytes = key.len();
        add(&self.counters.point_read_keys, 1);
        async move {
            let result = self.inner.get(key).await?;
            self.counters.read_result(key_bytes, result.as_ref());
            Ok(result)
        }
    }

    fn batch_get(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send {
        let key_bytes: Vec<usize> = keys.iter().map(Bytes::len).collect();
        add(&self.counters.point_read_keys, keys.len());
        async move {
            let result = self.inner.batch_get(keys).await?;
            self.counters.batch_read_result(&key_bytes, &result);
            Ok(result)
        }
    }

    fn scan(
        &mut self,
        range: &KeyRange,
        limits: ScanLimits,
    ) -> impl Future<Output = Result<ScanPage>> + Send {
        add(&self.counters.scans, 1);
        async move {
            let result = self.inner.scan(range, limits).await?;
            self.counters.scan_result(&result);
            Ok(result)
        }
    }

    fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<ScanPage>>> + Send {
        // One batched call is one backend interaction regardless of range
        // count, so it charges one scan; returned items still charge fully.
        add(&self.counters.scans, 1);
        async move {
            let pages = self.inner.batch_scan(ranges, limits).await?;
            for page in &pages {
                self.counters.scan_result(page);
            }
            Ok(pages)
        }
    }

    fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<(Vec<Option<Bytes>>, Vec<ScanPage>)>> + Send {
        let key_bytes: Vec<usize> = keys.iter().map(Bytes::len).collect();
        if !keys.is_empty() {
            add(&self.counters.point_read_keys, keys.len());
        }
        if !ranges.is_empty() {
            add(&self.counters.scans, 1);
        }
        async move {
            let (values, pages) = self.inner.batch_get_and_scan(keys, ranges, limits).await?;
            self.counters.batch_read_result(&key_bytes, &values);
            for page in &pages {
                self.counters.scan_result(page);
            }
            Ok((values, pages))
        }
    }
}

impl<T: ReadTxn> ReadTxn for MeasuredTxn<T> {}

impl<T: WriteTxn> WriteTxn for MeasuredTxn<T> {
    type BulkRun = T::BulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.inner.protect(keys)
    }

    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        self.inner.protect_range(range)
    }

    fn get_for_update(&mut self, key: Bytes) -> impl Future<Output = Result<Option<Bytes>>> + Send {
        let key_bytes = key.len();
        add(&self.counters.point_read_keys, 1);
        async move {
            let result = self.inner.get_for_update(key).await?;
            self.counters.read_result(key_bytes, result.as_ref());
            Ok(result)
        }
    }

    fn batch_get_for_update(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send {
        let key_bytes: Vec<usize> = keys.iter().map(Bytes::len).collect();
        add(&self.counters.point_read_keys, keys.len());
        async move {
            let result = self.inner.batch_get_for_update(keys).await?;
            self.counters.batch_read_result(&key_bytes, &result);
            Ok(result)
        }
    }

    fn batch_mutate(
        &mut self,
        mutations: Vec<Mutation>,
    ) -> impl Future<Output = Result<()>> + Send {
        add(&self.counters.mutation_operations, mutations.len());
        // Mutation fields remain available at this boundary, so logical bytes
        // include exactly the encoded keys and values handed to the Backend.
        let bytes = mutations.iter().fold(0_usize, |sum, mutation| {
            let charge = match mutation {
                Mutation::Put { key, value }
                | Mutation::Add {
                    key,
                    operand: value,
                } => key.len().saturating_add(value.len()),
                Mutation::Delete { key } => key.len(),
            };
            sum.saturating_add(charge)
        });
        add(&self.counters.mutation_bytes, bytes);
        self.inner.batch_mutate(mutations)
    }

    fn put_sorted_run(
        &mut self,
        kvs: &[(Bytes, Bytes)],
    ) -> impl Future<Output = Result<()>> + Send {
        add(&self.counters.mutation_operations, kvs.len());
        let bytes = kvs.iter().fold(0_usize, |sum, (key, value)| {
            sum.saturating_add(key.len().saturating_add(value.len()))
        });
        add(&self.counters.mutation_bytes, bytes);
        self.inner.put_sorted_run(kvs)
    }

    fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> impl Future<Output = Result<()>> + Send {
        add(&self.counters.mutation_operations, run.len());
        add(&self.counters.mutation_bytes, run.logical_bytes());
        self.inner.ingest_bulk_run(run)
    }

    fn clear_range(&mut self, range: &KeyRange) -> impl Future<Output = Result<()>> + Send {
        add(&self.counters.range_clears, 1);
        self.inner.clear_range(range)
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        // Count only the result of the native commit attempt. A rollback and a
        // step error never appear as commits, while a retryable commit remains
        // visible even if Runtime later replays the whole transaction.
        let Self { inner, counters } = self;
        let result = inner.commit_with(start).await;
        counters.commit_result(&result);
        result
    }

    fn rollback(self) -> impl Future<Output = ()> + Send {
        self.inner.rollback()
    }
}

impl<B: Backend> Backend for MeasuredBackend<B> {
    type ReadTxn<'backend>
        = MeasuredTxn<B::ReadTxn<'backend>>
    where
        Self: 'backend;

    type WriteTxn<'backend>
        = MeasuredTxn<B::WriteTxn<'backend>>
    where
        Self: 'backend;

    type BulkRun = B::BulkRun;

    type BulkRunWriter<'backend>
        = B::BulkRunWriter<'backend>
    where
        Self: 'backend;

    fn hard_limits(&self) -> HardLimits {
        self.inner.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.inner.admission_budget()
    }

    fn shutdown(&self) -> impl Future<Output = ()> + Send + '_ {
        self.inner.shutdown()
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        self.inner.begin_bulk_run()
    }

    async fn begin_read(&self) -> Result<Self::ReadTxn<'_>> {
        self.begin_read_with(ktann::storage::backend::TxnPriority::Normal)
            .await
    }

    async fn begin_read_with(
        &self,
        priority: ktann::storage::backend::TxnPriority,
    ) -> Result<Self::ReadTxn<'_>> {
        let inner = self.inner.begin_read_with(priority).await?;
        add(&self.counters.read_transactions, 1);
        Ok(MeasuredTxn {
            inner,
            counters: Arc::clone(&self.counters),
        })
    }

    async fn begin_write(&self) -> Result<Self::WriteTxn<'_>> {
        self.begin_write_with(
            ktann::storage::backend::TxnPriority::Normal,
            ktann::storage::backend::WriteMode::Standard,
        )
        .await
    }

    async fn begin_write_with(
        &self,
        priority: ktann::storage::backend::TxnPriority,
        mode: ktann::storage::backend::WriteMode,
    ) -> Result<Self::WriteTxn<'_>> {
        let inner = self.inner.begin_write_with(priority, mode).await?;
        add(&self.counters.write_transactions, 1);
        Ok(MeasuredTxn {
            inner,
            counters: Arc::clone(&self.counters),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    struct RecordingTxn {
        batch_get_and_scan_calls: Arc<AtomicUsize>,
        fail_next: bool,
    }

    impl ReadOps for RecordingTxn {
        async fn get(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
            Ok(None)
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            Ok(vec![None; keys.len()])
        }

        async fn scan(&mut self, _range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
            Ok(ktann::storage::backend::ScanPageBuilder::new(limits)?.terminal())
        }

        async fn batch_scan(
            &mut self,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> Result<Vec<ScanPage>> {
            ranges
                .iter()
                .map(|_| Ok(ktann::storage::backend::ScanPageBuilder::new(limits)?.terminal()))
                .collect()
        }

        async fn batch_get_and_scan(
            &mut self,
            keys: Vec<Bytes>,
            ranges: &[KeyRange],
            limits: ScanLimits,
        ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
            self.batch_get_and_scan_calls
                .fetch_add(1, Ordering::Relaxed);
            if self.fail_next {
                self.fail_next = false;
                return Err(ktann::api::Error::new(ErrorKind::Backend));
            }
            let values = keys
                .into_iter()
                .map(|_| Some(Bytes::from_static(b"val")))
                .collect();
            let mut pages = Vec::with_capacity(ranges.len());
            for _ in ranges {
                let mut builder = ktann::storage::backend::ScanPageBuilder::new(limits)?;
                assert!(
                    builder
                        .try_push(Bytes::from_static(b"rk"), Bytes::from_static(b"rv"))
                        .expect("admit scan item")
                );
                pages.push(builder.terminal());
            }
            Ok((values, pages))
        }
    }

    #[tokio::test]
    async fn measured_txn_forwards_batch_get_and_scan_and_accounts_io() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counters = Arc::new(Counters::default());
        let mut txn = MeasuredTxn {
            inner: RecordingTxn {
                batch_get_and_scan_calls: Arc::clone(&calls),
                fail_next: false,
            },
            counters: Arc::clone(&counters),
        };
        let limits = ScanLimits {
            item_limit: 16,
            byte_limit: 1024,
        };

        // Combined keys + ranges forwards once and charges both halves.
        let (values, pages) = txn
            .batch_get_and_scan(
                vec![Bytes::from_static(b"k1"), Bytes::from_static(b"k2")],
                &[KeyRange::new(b"a".to_vec(), b"z".to_vec())],
                limits,
            )
            .await
            .expect("combined");
        assert_eq!(values.len(), 2);
        assert_eq!(pages.len(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Keys-only (empty ranges) forwards once and charges zero scans.
        let (values_only, empty_pages) = txn
            .batch_get_and_scan(vec![Bytes::from_static(b"k3")], &[], limits)
            .await
            .expect("keys only");
        assert_eq!(values_only.len(), 1);
        assert!(empty_pages.is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // Scans-only (empty keys) forwards once and charges zero point_read_keys.
        let (empty_vals, scan_pages) = txn
            .batch_get_and_scan(
                Vec::new(),
                &[KeyRange::new(b"a".to_vec(), b"z".to_vec())],
                limits,
            )
            .await
            .expect("scans only");
        assert!(empty_vals.is_empty());
        assert_eq!(scan_pages.len(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        // Empty-both forwards once and charges zero keys and zero scans.
        let (empty_vals2, empty_pages2) = txn
            .batch_get_and_scan(Vec::new(), &[], limits)
            .await
            .expect("empty both");
        assert!(empty_vals2.is_empty());
        assert!(empty_pages2.is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), 4);

        let before_err = counters.snapshot();
        assert_eq!(before_err.point_read_keys, 3);
        assert_eq!(before_err.scans, 2);
        assert_eq!(before_err.items_read, 5);
        // 3 point reads * (2 key + 3 val) + 2 scan items * (2 key + 2 val) = 23 bytes.
        assert_eq!(before_err.bytes_read, 23);

        // Inner error charges attempted calls (keys/scans) but leaves returned items/bytes uncharged.
        txn.inner.fail_next = true;
        let err = txn
            .batch_get_and_scan(
                vec![Bytes::from_static(b"k4")],
                &[KeyRange::new(b"a".to_vec(), b"z".to_vec())],
                limits,
            )
            .await
            .expect_err("inner error propagates");
        assert_eq!(err.kind(), ErrorKind::Backend);
        let after_err = counters.snapshot();
        assert_eq!(after_err.point_read_keys, 4);
        assert_eq!(after_err.scans, 3);
        assert_eq!(after_err.items_read, before_err.items_read);
        assert_eq!(after_err.bytes_read, before_err.bytes_read);
    }
}
