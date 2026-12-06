//! RocksDB mapping for KTANN's backend-neutral transactional KV seam.
//!
//! Each adapter instance isolates one [`BackendNamespace`] under the physical
//! prefix `00 "ktann-rocksdb" <len: u8> <namespace> <logical-key>`.
//! [`RocksDbReadTxn`] captures an immutable native snapshot without pinning a
//! pooled worker thread across `.await`, acquiring a [`BlockingPool`] permit
//! only across each short `block_in_place` read call. [`RocksDbWriteTxn`]
//! reserves one [`BlockingPool`] slot from admission through native cleanup on a
//! lazily spawned reusable `write_actor` thread running `OptimisticTransaction`
//! with `set_snapshot(true)`, WAL enabled, and `sync=true`. Transactional range
//! clear is unsupported; native errors classify into `RetryableAbort`,
//! `Corruption`, `LimitExceeded`, and `Backend`.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::{Bytes, BytesMut};
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::TransactionSize;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, CommitStart, HardLimits, InsertOutcome, Mutation,
    PreparedMutation, ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn,
};
use ktann::storage::keys::KeyRange;
use rocksdb::{
    ColumnFamily, DBAccess, DBRawIteratorWithThreadMode, DEFAULT_COLUMN_FAMILY_NAME,
    Error as RocksError, ErrorKind as RocksErrorKind, OptimisticTransactionDB,
    OptimisticTransactionOptions, ReadOptions, SnapshotWithThreadMode, Transaction, WriteOptions,
};
use tokio::sync::{mpsc, oneshot};

use crate::blocking::{BlockingPool, NativeWorker};
use crate::config::RocksDbConfig;
use crate::observe;

pub use ktann::storage::backend::BackendNamespace;

const ROCKSDB_MAX_PHYSICAL_KEY_BYTES: usize = u32::MAX as usize;
const ROCKSDB_MAX_VALUE_BYTES: usize = u32::MAX as usize;
const DEFAULT_MAX_MUTATIONS: usize = 10_000;
const DEFAULT_MAX_MUTATION_BYTES: usize = 9_000_000;
const MAX_SCAN_PAGE_BYTES: usize = 1 << 20;
const MAX_BATCH_POINT_READS: usize = 1_024;
const PHYSICAL_PREFIX_HEADER: &[u8] = b"\0ktann-rocksdb";

/// Maps logical keys into one physical namespace and accounts for the prefix in key-size limits.
#[derive(Clone, Debug)]
struct PhysicalPrefix {
    bytes: Bytes,
}

/// A half-open physical scan range after namespace encoding and cursor adjustment.
struct PhysicalRange {
    start: Bytes,
    end: Bytes,
}

impl PhysicalPrefix {
    fn new(namespace: &BackendNamespace) -> Self {
        let namespace = namespace.as_bytes();
        let mut bytes = Vec::with_capacity(PHYSICAL_PREFIX_HEADER.len() + 1 + namespace.len());
        bytes.extend_from_slice(PHYSICAL_PREFIX_HEADER);
        bytes.push(namespace.len() as u8);
        bytes.extend_from_slice(namespace);
        Self {
            bytes: Bytes::from(bytes),
        }
    }

    fn max_logical_key_bytes(&self) -> usize {
        ROCKSDB_MAX_PHYSICAL_KEY_BYTES - self.bytes.len()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: DEFAULT_MAX_MUTATIONS,
            max_mutation_bytes: DEFAULT_MAX_MUTATION_BYTES,
            mutation_key_overhead_bytes: self.bytes.len(),
        }
    }

    fn check_key_len(&self, logical_key: &[u8]) -> Result<()> {
        if logical_key.len() > self.max_logical_key_bytes() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    }

    fn encode_key(&self, logical_key: &[u8]) -> Result<Bytes> {
        self.check_key_len(logical_key)?;
        let mut physical_key = Vec::with_capacity(self.bytes.len() + logical_key.len());
        physical_key.extend_from_slice(&self.bytes);
        physical_key.extend_from_slice(logical_key);
        Ok(Bytes::from(physical_key))
    }

    fn decode_key<'a>(&self, physical_key: &'a [u8]) -> Result<&'a [u8]> {
        physical_key
            .strip_prefix(self.bytes.as_ref())
            .ok_or_else(|| Error::new(ErrorKind::Corruption))
    }

    fn encode_range(&self, range: &KeyRange) -> Result<PhysicalRange> {
        Ok(PhysicalRange {
            start: self.encode_key(range.start())?,
            end: self.encode_key(range.end())?,
        })
    }
}

/// The RocksDB adapter for KTANN's backend-neutral transaction seam.
///
/// The caller owns the database configuration and lifecycle. Multiple adapter
/// instances may share one database through [`Arc`] while binding different
/// Backend Namespaces. The adapter never performs internal transaction retries.
pub struct RocksDbBackend {
    database: Arc<OptimisticTransactionDB>,
    namespace: BackendNamespace,
    prefix: PhysicalPrefix,
    config: RocksDbConfig,
    blocking: BlockingPool,
}

impl RocksDbBackend {
    /// Constructs an adapter over `database` and one Backend Namespace.
    ///
    /// An owned [`OptimisticTransactionDB`] or a shared
    /// `Arc<OptimisticTransactionDB>` may be passed. Database options remain
    /// caller-owned; transaction commits always keep WAL enabled and request a
    /// synchronous WAL flush.
    ///
    /// # Database requirements
    ///
    /// The database must use a comparator whose ordering and equality exactly
    /// match lexicographic byte ordering. Custom comparators with different
    /// semantics are unsupported because physical namespace isolation and
    /// ordered logical range scans depend on raw byte order.
    #[must_use]
    pub fn new(
        database: impl Into<Arc<OptimisticTransactionDB>>,
        namespace: BackendNamespace,
    ) -> Self {
        Self::with_config(database, namespace, RocksDbConfig::default())
    }

    /// Constructs an adapter with explicit process-local resource limits.
    ///
    /// The configured blocking limit applies to this adapter instance. Write
    /// transactions wait asynchronously for one pool slot and retain it through
    /// native cleanup on one pooled native thread. Read transactions own their
    /// snapshot directly and acquire a blocking permit only across each short
    /// native read call.
    #[must_use]
    pub fn with_config(
        database: impl Into<Arc<OptimisticTransactionDB>>,
        namespace: BackendNamespace,
        config: RocksDbConfig,
    ) -> Self {
        let prefix = PhysicalPrefix::new(&namespace);
        let blocking = BlockingPool::new(config.blocking_resource_limit());
        Self {
            database: database.into(),
            namespace,
            prefix,
            config,
            blocking,
        }
    }

    /// Returns this adapter's Backend Namespace.
    #[must_use]
    pub fn namespace(&self) -> &BackendNamespace {
        &self.namespace
    }

    /// Returns this adapter's process-local resource limits.
    #[must_use]
    pub fn config(&self) -> &RocksDbConfig {
        &self.config
    }

    /// Waits asynchronously for this adapter's native actors to finish cleanup.
    ///
    /// Ordinary transaction drops remain nonblocking. Consume the adapter with
    /// this method before immediately reopening or destroying its underlying
    /// database when deterministic native cleanup completion is required.
    pub async fn shutdown(self) {
        self.blocking.wait_for_idle().await;
    }
}

impl fmt::Debug for RocksDbBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbBackend")
            .field("namespace", &self.namespace)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// A consistent RocksDB read transaction.
///
/// Owns one immutable native snapshot directly without pinning a pooled native
/// thread across `.await` points. Each short native read acquires a blocking
/// permit only for the duration of the RocksDB call.
pub struct RocksDbReadTxn<'backend> {
    database: &'backend OptimisticTransactionDB,
    snapshot: SnapshotWithThreadMode<'backend, OptimisticTransactionDB>,
    prefix: &'backend PhysicalPrefix,
    blocking: &'backend BlockingPool,
}

impl fmt::Debug for RocksDbReadTxn<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbReadTxn")
            .finish_non_exhaustive()
    }
}

/// An atomic RocksDB write transaction with snapshot reads and read-your-writes.
pub struct RocksDbWriteTxn<'backend> {
    worker: NativeWorker<WriteCommand>,
    prefix: &'backend PhysicalPrefix,
}

/// Requests serialized by the native worker that owns one write transaction.
enum WriteCommand {
    Get {
        key: Bytes,
        response: oneshot::Sender<Result<Option<Bytes>>>,
    },
    BatchGet {
        keys: Vec<Bytes>,
        response: oneshot::Sender<Result<Vec<Option<Bytes>>>>,
    },
    Scan {
        range: PhysicalRange,
        limits: ScanLimits,
        response: oneshot::Sender<Result<ScanPage>>,
    },
    BatchScan {
        ranges: Vec<PhysicalRange>,
        limits: ScanLimits,
        response: oneshot::Sender<Result<Vec<ScanPage>>>,
    },
    GetForUpdate {
        key: Bytes,
        response: oneshot::Sender<Result<Option<Bytes>>>,
    },
    BatchGetForUpdate {
        keys: Vec<Bytes>,
        response: oneshot::Sender<Result<Vec<Option<Bytes>>>>,
    },
    ApplyOne {
        mutation: PreparedMutation,
        response: oneshot::Sender<Result<()>>,
    },
    ApplyBatch {
        mutations: Vec<PreparedMutation>,
        charged_bytes: usize,
        response: oneshot::Sender<Result<()>>,
    },
    Insert {
        mutation: PreparedMutation,
        response: oneshot::Sender<Result<InsertOutcome>>,
    },
    Commit {
        start: CommitStart,
        ownership: CommitOwnership,
        response: oneshot::Sender<Result<()>>,
    },
    Rollback {
        response: oneshot::Sender<()>,
    },
}

/// Linearizes a dropped commit future against actor ownership of native commit.
#[derive(Clone)]
struct CommitOwnership(Arc<AtomicBool>);

impl CommitOwnership {
    fn waiting() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    fn try_start(&self) -> bool {
        self.0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn cancel(&self) {
        let _ = self
            .0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// Cancels commit admission if the caller drops its future before native commit begins.
struct CancelCommitOnDrop {
    ownership: CommitOwnership,
}

impl Drop for CancelCommitOnDrop {
    fn drop(&mut self) {
        self.ownership.cancel();
    }
}

impl fmt::Debug for RocksDbWriteTxn<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbWriteTxn")
            .finish_non_exhaustive()
    }
}

impl Backend for RocksDbBackend {
    type ReadTxn<'backend> = RocksDbReadTxn<'backend>;

    type WriteTxn<'backend> = RocksDbWriteTxn<'backend>;

    fn hard_limits(&self) -> HardLimits {
        HardLimits {
            max_key_bytes: self.prefix.max_logical_key_bytes(),
            max_value_bytes: ROCKSDB_MAX_VALUE_BYTES,
        }
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.prefix.admission_budget()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            transactional_clear_range: false,
        }
    }

    async fn shutdown(&self) {
        self.blocking.wait_for_idle().await;
    }

    async fn begin_read(&self) -> Result<RocksDbReadTxn<'_>> {
        // `OptimisticTransactionDB::snapshot()` only records the current
        // sequence number under an in-memory mutex (~100 ns, zero disk I/O),
        // so avoid `block_in_place` worker-core handoffs on read open.
        Ok(RocksDbReadTxn {
            database: &self.database,
            snapshot: self.database.snapshot(),
            prefix: &self.prefix,
            blocking: &self.blocking,
        })
    }

    async fn begin_write(&self) -> Result<RocksDbWriteTxn<'_>> {
        let database = Arc::clone(&self.database);
        let prefix = self.prefix.clone();
        let worker = self
            .blocking
            .start(move |commands, ready| write_actor(database, prefix, commands, ready))
            .await?;
        Ok(RocksDbWriteTxn {
            worker,
            prefix: &self.prefix,
        })
    }
}

impl ReadOps for RocksDbReadTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let key = self.prefix.encode_key(&key)?;
        let permit = self.blocking.acquire().await?;
        permit.run(|| get(&self.snapshot, &key))
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        let permit = self.blocking.acquire().await?;
        permit.run(|| {
            let batched_cf = self
                .database
                .cf_handle(DEFAULT_COLUMN_FAMILY_NAME)
                .map(|cf| (self.database, cf));
            batch_get(&self.snapshot, batched_cf, self.prefix, keys)
        })
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        limits.validate()?;
        let range = self.prefix.encode_range(range)?;
        if range.start.as_ref() >= range.end.as_ref() {
            return empty_scan_page(limits);
        }
        let permit = self.blocking.acquire().await?;
        permit.run(|| scan(&self.snapshot, self.prefix, &range, limits, &|| false))
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        let physical_ranges = match prepare_batch_scan_ranges(self.prefix, ranges, limits)? {
            PreparedBatchScan::Immediate(pages) => return Ok(pages),
            PreparedBatchScan::Execute(ranges) => ranges,
        };
        let permit = self.blocking.acquire().await?;
        permit.run(|| {
            batch_scan(
                &self.snapshot,
                self.prefix,
                &physical_ranges,
                limits,
                &|| false,
            )
        })
    }
}

impl ReadTxn for RocksDbReadTxn<'_> {}

impl ReadOps for RocksDbWriteTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let key = self.prefix.encode_key(&key)?;
        self.worker
            .request(|response| WriteCommand::Get { key, response })
            .await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        self.worker
            .request(|response| WriteCommand::BatchGet { keys, response })
            .await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        limits.validate()?;
        let range = self.prefix.encode_range(range)?;
        if range.start.as_ref() >= range.end.as_ref() {
            return empty_scan_page(limits);
        }
        self.worker
            .request(|response| WriteCommand::Scan {
                range,
                limits,
                response,
            })
            .await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        let physical_ranges = match prepare_batch_scan_ranges(self.prefix, ranges, limits)? {
            PreparedBatchScan::Immediate(pages) => return Ok(pages),
            PreparedBatchScan::Execute(ranges) => ranges,
        };
        self.worker
            .request(|response| WriteCommand::BatchScan {
                ranges: physical_ranges,
                limits,
                response,
            })
            .await
    }
}

impl RocksDbWriteTxn<'_> {
    fn prepare(&self, mutation: Mutation) -> Result<PreparedMutation> {
        PreparedMutation::new(mutation, ROCKSDB_MAX_VALUE_BYTES, |key| {
            self.prefix.encode_key(key)
        })
    }
}

impl WriteTxn for RocksDbWriteTxn<'_> {
    async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let key = self.prefix.encode_key(&key)?;
        self.worker
            .request(|response| WriteCommand::GetForUpdate { key, response })
            .await
    }

    async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        // Validate every key before acquiring any optimistic conflict locks in
        // the write actor so an oversized later key leaves the transaction clean.
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        self.worker
            .request(|response| WriteCommand::BatchGetForUpdate { keys, response })
            .await
    }

    async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
        let mutation = self.prepare(Mutation::Put { key, value })?;
        self.worker
            .request(|response| WriteCommand::ApplyOne { mutation, response })
            .await
    }

    async fn insert(&mut self, key: Bytes, value: Bytes) -> Result<InsertOutcome> {
        let mutation = self.prepare(Mutation::Put { key, value })?;
        self.worker
            .request(|response| WriteCommand::Insert { mutation, response })
            .await
    }

    async fn delete(&mut self, key: Bytes) -> Result<()> {
        let mutation = self.prepare(Mutation::Delete { key })?;
        self.worker
            .request(|response| WriteCommand::ApplyOne { mutation, response })
            .await
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        let (prepared, size) = PreparedMutation::batch(
            mutations,
            TransactionSize::default(),
            self.prefix.admission_budget(),
            |mutation| self.prepare(mutation),
        )?;
        self.worker
            .request(|response| WriteCommand::ApplyBatch {
                mutations: prepared,
                charged_bytes: size.bytes(),
                response,
            })
            .await
    }

    async fn clear_range(&mut self, _range: &KeyRange) -> Result<()> {
        Err(Error::new(ErrorKind::Unsupported))
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        let ownership = CommitOwnership::waiting();
        let cancellation = CancelCommitOnDrop {
            ownership: ownership.clone(),
        };
        let (response, result) = oneshot::channel();
        self.worker
            .send(WriteCommand::Commit {
                start,
                ownership,
                response,
            })
            .await?;
        let result = result
            .await
            .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
        drop(cancellation);
        observe::commit(&result);
        result
    }

    async fn rollback(self) {
        let (response, cleaned) = oneshot::channel();
        if self
            .worker
            .send(WriteCommand::Rollback { response })
            .await
            .is_ok()
        {
            let _ = cleaned.await;
        }
    }
}

/// Owns a native write transaction, serializing reads, buffered mutations, and commit.
/// Commit admission is claimed on this worker before invoking the native commit operation.
fn write_actor(
    database: Arc<OptimisticTransactionDB>,
    prefix: PhysicalPrefix,
    mut commands: mpsc::Receiver<WriteCommand>,
    ready: oneshot::Sender<()>,
) {
    let mut write_options = WriteOptions::default();
    write_options.disable_wal(false);
    write_options.set_sync(true);
    let mut transaction_options = OptimisticTransactionOptions::default();
    transaction_options.set_snapshot(true);
    let transaction = database.transaction_opt(&write_options, &transaction_options);
    let mut size = TransactionSize::default();
    let budget = prefix.admission_budget();
    if ready.send(()).is_err() {
        return;
    }

    while let Some(command) = commands.blocking_recv() {
        let keep_running = match command {
            WriteCommand::Get { key, response } => respond(response, || {
                let snapshot = transaction.snapshot();
                get(&snapshot, &key)
            }),
            WriteCommand::BatchGet { keys, response } => respond(response, || {
                let snapshot = transaction.snapshot();
                batch_get(&snapshot, None, &prefix, keys)
            }),
            WriteCommand::Scan {
                range,
                limits,
                response,
            } => respond_cancellable(response, |is_cancelled| {
                let snapshot = transaction.snapshot();
                scan(&snapshot, &prefix, &range, limits, is_cancelled)
            }),
            WriteCommand::BatchScan {
                ranges,
                limits,
                response,
            } => respond_cancellable(response, |is_cancelled| {
                let snapshot = transaction.snapshot();
                batch_scan(&snapshot, &prefix, &ranges, limits, is_cancelled)
            }),
            WriteCommand::GetForUpdate { key, response } => respond(response, || {
                let snapshot = transaction.snapshot();
                let mut read_options = ReadOptions::default();
                read_options.set_snapshot(&snapshot);
                get_for_update(&transaction, &key, &read_options)
            }),
            WriteCommand::BatchGetForUpdate { keys, response } => respond(response, || {
                let snapshot = transaction.snapshot();
                let mut read_options = ReadOptions::default();
                read_options.set_snapshot(&snapshot);
                let mut values = Vec::with_capacity(keys.len());
                for key in keys {
                    let key = prefix.encode_key(&key)?;
                    values.push(get_for_update(&transaction, &key, &read_options)?);
                }
                Ok(values)
            }),
            WriteCommand::ApplyOne { mutation, response } => respond(response, || {
                let charge = size.with_charge(1, mutation.charged_bytes()?, budget)?;
                apply(&transaction, mutation)?;
                size = charge;
                Ok(())
            }),
            WriteCommand::ApplyBatch {
                mutations,
                charged_bytes,
                response,
            } => respond(response, || {
                let charge = size.with_charge(mutations.len(), charged_bytes, budget)?;
                for mutation in mutations {
                    apply(&transaction, mutation)?;
                }
                size = charge;
                Ok(())
            }),
            WriteCommand::Insert { mutation, response } => respond(response, || {
                let snapshot = transaction.snapshot();
                let mut read_options = ReadOptions::default();
                read_options.set_snapshot(&snapshot);
                if get_for_update(&transaction, mutation.key(), &read_options)?.is_some() {
                    return Ok(InsertOutcome::AlreadyExists);
                }
                let charge = size.with_charge(1, mutation.charged_bytes()?, budget)?;
                apply(&transaction, mutation)?;
                size = charge;
                Ok(InsertOutcome::Inserted)
            }),
            WriteCommand::Commit {
                start,
                ownership,
                response,
            } => {
                if !ownership.try_start() {
                    return;
                }
                let result = match start.begin() {
                    Ok(()) => transaction.commit().map_err(map_commit_error),
                    Err(error) => {
                        drop(transaction);
                        let _ = response.send(Err(error));
                        return;
                    }
                };
                let _ = response.send(result);
                return;
            }
            WriteCommand::Rollback { response } => {
                drop(transaction);
                let _ = response.send(());
                return;
            }
        };
        if !keep_running {
            break;
        }
    }
}

/// Runs a command only while its caller still owns the response future.
fn respond<T>(response: oneshot::Sender<Result<T>>, operation: impl FnOnce() -> Result<T>) -> bool {
    if response.is_closed() {
        return false;
    }
    response.send(operation()).is_ok()
}

/// Runs a cancellable command only while its caller still owns the response future.
fn respond_cancellable<T>(
    response: oneshot::Sender<Result<T>>,
    operation: impl FnOnce(&dyn Fn() -> bool) -> Result<T>,
) -> bool {
    if response.is_closed() {
        return false;
    }
    let result = operation(&|| response.is_closed());
    response.send(result).is_ok()
}

/// Result of prevalidating a batched scan before acquiring a blocking slot or
/// dispatching to the write actor.
enum PreparedBatchScan {
    Immediate(Vec<ScanPage>),
    Execute(Vec<PhysicalRange>),
}

/// Validates limits and every logical range, short-circuiting empty or
/// all-empty batches without touching RocksDB.
fn prepare_batch_scan_ranges(
    prefix: &PhysicalPrefix,
    ranges: &[KeyRange],
    limits: ScanLimits,
) -> Result<PreparedBatchScan> {
    limits.validate()?;
    let mut physical_ranges = Vec::with_capacity(ranges.len());
    for range in ranges {
        physical_ranges.push(prefix.encode_range(range)?);
    }
    if physical_ranges.is_empty() {
        return Ok(PreparedBatchScan::Immediate(Vec::new()));
    }
    if physical_ranges
        .iter()
        .all(|range| range.start.as_ref() >= range.end.as_ref())
    {
        let pages = (0..physical_ranges.len())
            .map(|_| empty_scan_page(limits))
            .collect::<Result<Vec<_>>>()?;
        return Ok(PreparedBatchScan::Immediate(pages));
    }
    Ok(PreparedBatchScan::Execute(physical_ranges))
}

/// Applies a prevalidated point mutation inside the native write actor.
fn apply(
    transaction: &Transaction<'_, OptimisticTransactionDB>,
    mutation: PreparedMutation,
) -> Result<()> {
    match mutation.value() {
        Some(value) => transaction.put(mutation.key(), value),
        None => transaction.delete(mutation.key()),
    }
    .map_err(map_operation_error)
}

fn get<D: DBAccess>(snapshot: &SnapshotWithThreadMode<'_, D>, key: &[u8]) -> Result<Option<Bytes>> {
    snapshot
        .get_pinned(key)
        .map(|value| value.map(|slice| Bytes::copy_from_slice(&slice)))
        .map_err(map_operation_error)
}

/// Scatters deduplicated native multi-get results back to caller positions.
fn scatter_batch_values<V>(
    values: &mut [Option<Bytes>],
    order: &[usize],
    groups: &[(usize, usize)],
    results: impl IntoIterator<Item = std::result::Result<Option<V>, RocksError>>,
    mut into_bytes: impl FnMut(V) -> Bytes,
) -> Result<()> {
    for (&(group_start, group_end), result) in groups.iter().zip(results) {
        let value = result
            .map(|value| value.map(&mut into_bytes))
            .map_err(map_operation_error)?;
        if let Some((&last, duplicates)) = order[group_start..group_end].split_last() {
            for &index in duplicates {
                values[index] = value.clone();
            }
            values[last] = value;
        }
    }
    Ok(())
}

/// Reads `keys` from `snapshot` in sorted physical-key order for SST and
/// block-cache locality, packing each chunk's physical keys into one reusable
/// slab, deduplicating repeated keys, and mapping results back to the caller's
/// original order.
///
/// When `batched_cf` is available (read snapshots on databases opened with an
/// explicit default column family handle), dispatches to RocksDB's
/// `batched_multi_get_cf_opt(sorted_input = true)` with pinned value slices.
fn batch_get<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    batched_cf: Option<(&OptimisticTransactionDB, &ColumnFamily)>,
    prefix: &PhysicalPrefix,
    keys: Vec<Bytes>,
) -> Result<Vec<Option<Bytes>>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    if keys.len() == 1 {
        let physical_key = prefix.encode_key(&keys[0])?;
        return Ok(vec![get(snapshot, &physical_key)?]);
    }
    // PhysicalPrefix prepends a constant prefix, so logical byte order matches
    // physical key order in RocksDB.
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&left, &right| keys[left].cmp(&keys[right]));

    let mut values = vec![None; keys.len()];
    let chunk_capacity = keys.len().min(MAX_BATCH_POINT_READS);
    let mut key_slab: Vec<u8> = Vec::new();
    let mut key_spans: Vec<(usize, usize)> = Vec::with_capacity(chunk_capacity);
    let mut groups: Vec<(usize, usize)> = Vec::with_capacity(chunk_capacity);
    let batched_read_options = batched_cf.map(|_| {
        let mut options = ReadOptions::default();
        options.set_snapshot(snapshot);
        options
    });

    let mut start = 0;
    while start < order.len() {
        key_slab.clear();
        key_spans.clear();
        groups.clear();
        let mut chunk_bytes = 0_usize;
        let mut scan = start;
        while scan < order.len() && groups.len() < MAX_BATCH_POINT_READS {
            let key = &keys[order[scan]];
            prefix.check_key_len(key)?;
            chunk_bytes = chunk_bytes
                .checked_add(prefix.bytes.len() + key.len())
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let mut end = scan + 1;
            while end < order.len() && keys[order[end]] == *key {
                end += 1;
            }
            groups.push((scan, end));
            scan = end;
        }
        key_slab.reserve(chunk_bytes);
        for &(group_start, _) in &groups {
            let span_start = key_slab.len();
            key_slab.extend_from_slice(&prefix.bytes);
            key_slab.extend_from_slice(&keys[order[group_start]]);
            key_spans.push((span_start, key_slab.len()));
        }
        start = scan;

        let key_slices = key_spans.iter().map(|&(s, e)| &key_slab[s..e]);
        if let (Some((db, cf)), Some(read_options)) = (batched_cf, batched_read_options.as_ref()) {
            scatter_batch_values(
                &mut values,
                &order,
                &groups,
                db.batched_multi_get_cf_opt(cf, key_slices, true, read_options),
                |slice| Bytes::copy_from_slice(&slice),
            )?;
        } else {
            scatter_batch_values(
                &mut values,
                &order,
                &groups,
                snapshot.multi_get(key_slices),
                Bytes::from,
            )?;
        }
    }
    Ok(values)
}

fn empty_scan_page(limits: ScanLimits) -> Result<ScanPage> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    Ok(ScanPageBuilder::new(ScanLimits {
        byte_limit,
        ..limits
    })?
    .terminal())
}

fn get_for_update(
    transaction: &Transaction<'_, OptimisticTransactionDB>,
    key: &[u8],
    read_options: &ReadOptions,
) -> Result<Option<Bytes>> {
    transaction
        .get_for_update_opt(key, true, read_options)
        .map(|value| value.map(Bytes::from))
        .map_err(map_operation_error)
}

fn scan<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
    range: &PhysicalRange,
    limits: ScanLimits,
    is_cancelled: &(impl Fn() -> bool + ?Sized),
) -> Result<ScanPage> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    limits.validate()?;
    if range.start.as_ref() >= range.end.as_ref() {
        return empty_scan_page(limits);
    }
    let mut read_options = ReadOptions::default();
    read_options.set_iterate_lower_bound(range.start.to_vec());
    read_options.set_iterate_upper_bound(range.end.to_vec());
    read_options.set_total_order_seek(true);
    let mut iterator = snapshot.raw_iterator_opt(read_options);
    let mut spans = Vec::new();
    scan_range_with_iterator(
        &mut iterator,
        prefix,
        range,
        limits,
        byte_limit,
        &mut spans,
        is_cancelled,
    )
}

/// Scans one non-empty half-open physical range using an already-open RocksDB
/// iterator whose bounds cover `[range.start, range.end)`.
///
/// Packs admitted key/value pairs for the page into one contiguous `BytesMut`
/// slab, enforces `range.end` before decoding or charging limits, and checks
/// `iterator.status()` fail-closed after iteration stops.
fn scan_range_with_iterator<D: DBAccess>(
    iterator: &mut DBRawIteratorWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
    range: &PhysicalRange,
    limits: ScanLimits,
    byte_limit: usize,
    spans: &mut Vec<(usize, usize)>,
    is_cancelled: &(impl Fn() -> bool + ?Sized),
) -> Result<ScanPage> {
    const CANCEL_CHECK_INTERVAL: usize = 256;

    let mut page = ScanPageBuilder::new(ScanLimits {
        byte_limit,
        ..limits
    })?;
    spans.clear();
    iterator.seek(&range.start);

    // Pack all admitted key/value pairs for this page into one contiguous
    // BytesMut slab while uniquely owned, then freeze and split zero-copy
    // instead of allocating twice per scanned KV pair.
    let mut slab = BytesMut::new();
    let mut total_bytes = 0_usize;
    let mut continued = false;
    while let Some((physical_key, value)) = iterator.item() {
        if physical_key >= range.end.as_ref() {
            break;
        }
        if !spans.is_empty() && spans.len().is_multiple_of(CANCEL_CHECK_INTERVAL) && is_cancelled()
        {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        let logical_key = prefix.decode_key(physical_key)?;
        if spans.len() >= limits.item_limit {
            continued = true;
            break;
        }
        let next_bytes = total_bytes
            .checked_add(logical_key.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if !spans.is_empty() && next_bytes > byte_limit {
            continued = true;
            break;
        }
        slab.reserve(next_bytes - total_bytes);
        slab.extend_from_slice(logical_key);
        slab.extend_from_slice(value);
        spans.push((logical_key.len(), value.len()));
        total_bytes = next_bytes;
        iterator.next();
    }
    iterator.status().map_err(map_operation_error)?;
    let mut frozen = slab.freeze();
    page.reserve(spans.len());
    for &(key_len, value_len) in spans.iter() {
        let key = frozen.split_to(key_len);
        let value = frozen.split_to(value_len);
        if !page.try_push(key, value)? {
            return Err(Error::new(ErrorKind::Backend));
        }
    }
    if continued {
        page.continued(prefix.max_logical_key_bytes())
    } else {
        Ok(page.terminal())
    }
}

/// Serves every range of one batched scan in sorted physical-key order using
/// one snapshot-bound RocksDB raw iterator, deduplicating identical ranges and
/// keeping the per-range paging rules of `scan` and the caller's input order.
fn batch_scan<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
    ranges: &[PhysicalRange],
    limits: ScanLimits,
    is_cancelled: &(impl Fn() -> bool + ?Sized),
) -> Result<Vec<ScanPage>> {
    limits.validate()?;
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    if ranges.len() == 1 {
        if is_cancelled() {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        return Ok(vec![scan(
            snapshot,
            prefix,
            &ranges[0],
            limits,
            is_cancelled,
        )?]);
    }

    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    let mut pages: Vec<Option<ScanPage>> = vec![None; ranges.len()];
    let mut non_empty = Vec::with_capacity(ranges.len());
    for (index, range) in ranges.iter().enumerate() {
        if range.start.as_ref() >= range.end.as_ref() {
            pages[index] = Some(empty_scan_page(limits)?);
        } else {
            non_empty.push(index);
        }
    }

    if let Some(&first_index) = non_empty.first() {
        if non_empty.len() == 1 {
            if is_cancelled() {
                return Err(Error::new(ErrorKind::Cancelled));
            }
            pages[first_index] = Some(scan(
                snapshot,
                prefix,
                &ranges[first_index],
                limits,
                is_cancelled,
            )?);
        } else {
            non_empty.sort_unstable_by(|&left, &right| {
                ranges[left]
                    .start
                    .as_ref()
                    .cmp(ranges[right].start.as_ref())
                    .then_with(|| ranges[left].end.as_ref().cmp(ranges[right].end.as_ref()))
            });

            // Bound the shared iterator to the convex hull of all non-empty
            // ranges; each per-range scan enforces its own `range.end`.
            let min_start = ranges[non_empty[0]].start.as_ref();
            let mut max_end = ranges[non_empty[0]].end.as_ref();
            for &index in &non_empty[1..] {
                let end = ranges[index].end.as_ref();
                if end > max_end {
                    max_end = end;
                }
            }

            let mut read_options = ReadOptions::default();
            read_options.set_iterate_lower_bound(min_start.to_vec());
            read_options.set_iterate_upper_bound(max_end.to_vec());
            read_options.set_total_order_seek(true);
            let mut iterator = snapshot.raw_iterator_opt(read_options);
            let mut spans = Vec::new();

            let mut group_start = 0;
            while group_start < non_empty.len() {
                if is_cancelled() {
                    return Err(Error::new(ErrorKind::Cancelled));
                }
                let index = non_empty[group_start];
                let range = &ranges[index];
                let mut group_end = group_start + 1;
                while group_end < non_empty.len() {
                    let next = &ranges[non_empty[group_end]];
                    if next.start == range.start && next.end == range.end {
                        group_end += 1;
                    } else {
                        break;
                    }
                }

                let page = scan_range_with_iterator(
                    &mut iterator,
                    prefix,
                    range,
                    limits,
                    byte_limit,
                    &mut spans,
                    is_cancelled,
                )?;
                if let Some((&last, duplicates)) = non_empty[group_start..group_end].split_last() {
                    for &duplicate_index in duplicates {
                        pages[duplicate_index] = Some(page.clone());
                    }
                    pages[last] = Some(page);
                }
                group_start = group_end;
            }
        }
    }

    pages
        .into_iter()
        .map(|page| page.ok_or_else(|| Error::new(ErrorKind::Backend)))
        .collect()
}

fn map_operation_error(error: RocksError) -> Error {
    let kind = map_operation_error_kind(error.kind());
    Error::with_source(kind, error)
}

/// Maps a native RocksDB error kind to a stable backend category for a
/// non-commit operation.
fn map_operation_error_kind(kind: RocksErrorKind) -> ErrorKind {
    match kind {
        RocksErrorKind::Corruption => ErrorKind::Corruption,
        RocksErrorKind::NotSupported => ErrorKind::Unsupported,
        RocksErrorKind::TimedOut
        | RocksErrorKind::Aborted
        | RocksErrorKind::Busy
        | RocksErrorKind::Expired
        | RocksErrorKind::TryAgain => ErrorKind::RetryableAbort,
        _ => ErrorKind::Backend,
    }
}

fn map_commit_error(error: RocksError) -> Error {
    let kind = map_commit_error_kind(error.kind());
    Error::with_source(kind, error)
}

/// Maps a native RocksDB error kind to a stable backend category for a commit.
fn map_commit_error_kind(kind: RocksErrorKind) -> ErrorKind {
    match kind {
        RocksErrorKind::IOError
        | RocksErrorKind::Incomplete
        | RocksErrorKind::ShutdownInProgress
        | RocksErrorKind::Unknown => ErrorKind::CommitOutcomeUnknown,
        _ => map_operation_error_kind(kind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_prefix_is_backend_specific_length_delimited_and_order_preserving() {
        let a = PhysicalPrefix::new(&BackendNamespace::new("a").expect("namespace"));
        let aa = PhysicalPrefix::new(&BackendNamespace::new("aa").expect("namespace"));

        assert_ne!(a.bytes, aa.bytes);
        assert!(!aa.bytes.starts_with(&a.bytes));
        assert!(a.encode_key(b"a").expect("key") < a.encode_key(b"b").expect("key"));
        assert_eq!(a.bytes.as_ref(), b"\0ktann-rocksdb\x01a");
    }

    #[test]
    fn hard_key_limit_accounts_for_the_complete_physical_prefix() {
        let prefix = PhysicalPrefix::new(&BackendNamespace::new("scope").expect("namespace"));
        assert_eq!(
            prefix.max_logical_key_bytes() + prefix.bytes.len(),
            ROCKSDB_MAX_PHYSICAL_KEY_BYTES,
        );
    }

    #[test]
    fn rocksdb_errors_map_to_stable_backend_categories() {
        assert_eq!(
            map_operation_error_kind(RocksErrorKind::Corruption),
            ErrorKind::Corruption,
        );
        assert_eq!(
            map_operation_error_kind(RocksErrorKind::NotSupported),
            ErrorKind::Unsupported,
        );
        assert_eq!(
            map_operation_error_kind(RocksErrorKind::Busy),
            ErrorKind::RetryableAbort,
        );
        assert_eq!(
            map_operation_error_kind(RocksErrorKind::TryAgain),
            ErrorKind::RetryableAbort,
        );
        assert_eq!(
            map_operation_error_kind(RocksErrorKind::NotFound),
            ErrorKind::Backend,
        );
        assert_eq!(
            map_commit_error_kind(RocksErrorKind::Busy),
            ErrorKind::RetryableAbort,
        );
        assert_eq!(
            map_commit_error_kind(RocksErrorKind::IOError),
            ErrorKind::CommitOutcomeUnknown,
        );
        assert_eq!(
            map_commit_error_kind(RocksErrorKind::Incomplete),
            ErrorKind::CommitOutcomeUnknown,
        );
        assert_eq!(
            map_commit_error_kind(RocksErrorKind::ShutdownInProgress),
            ErrorKind::CommitOutcomeUnknown,
        );
        assert_eq!(
            map_commit_error_kind(RocksErrorKind::Unknown),
            ErrorKind::CommitOutcomeUnknown,
        );
    }

    #[test]
    fn commit_future_cancellation_is_linearized_against_actor_ownership() {
        let cancelled = CommitOwnership::waiting();
        drop(CancelCommitOnDrop {
            ownership: cancelled.clone(),
        });
        assert!(!cancelled.try_start());

        let started = CommitOwnership::waiting();
        let cancellation = CancelCommitOnDrop {
            ownership: started.clone(),
        };
        assert!(started.try_start());
        drop(cancellation);
        assert!(started.0.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn scan_packs_page_items_into_one_contiguous_slab() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = OptimisticTransactionDB::open_default(dir.path()).expect("open rocksdb");
        let namespace = BackendNamespace::new("slab-test").expect("namespace");
        let backend = RocksDbBackend::new(db, namespace);

        let mut writer = backend.begin_write().await.expect("begin write");
        for idx in 0_u8..4 {
            writer
                .put(
                    Bytes::from(format!("key-{idx:02}")),
                    Bytes::from(format!("val-{idx:02}-payload")),
                )
                .await
                .expect("put");
        }
        writer.commit().await.expect("commit");

        let mut reader = backend.begin_read().await.expect("begin read");
        let page = reader
            .scan(
                &KeyRange::new(b"key-".to_vec(), b"key.".to_vec()),
                ScanLimits {
                    item_limit: 16,
                    byte_limit: 4096,
                },
            )
            .await
            .expect("scan");
        assert!(page.is_terminal());
        assert_eq!(page.items().len(), 4);

        let mut expected_addr = page.items()[0].key().as_ptr() as usize;
        for (idx, item) in page.items().iter().enumerate() {
            assert_eq!(item.key().as_ref(), format!("key-{idx:02}").as_bytes());
            assert_eq!(
                item.value().as_ref(),
                format!("val-{idx:02}-payload").as_bytes()
            );
            assert_eq!(item.key().as_ptr() as usize, expected_addr);
            expected_addr += item.key().len();
            assert_eq!(item.value().as_ptr() as usize, expected_addr);
            expected_addr += item.value().len();
        }
    }

    #[tokio::test]
    async fn batch_scan_packs_each_page_into_one_slab_and_honors_cancellation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = OptimisticTransactionDB::open_default(dir.path()).expect("open rocksdb");
        let namespace = BackendNamespace::new("batch-slab-test").expect("namespace");
        let backend = RocksDbBackend::new(db, namespace);

        let mut writer = backend.begin_write().await.expect("begin write");
        for prefix in ["a", "b"] {
            for idx in 0_u8..3 {
                writer
                    .put(
                        Bytes::from(format!("{prefix}-{idx:02}")),
                        Bytes::from(format!("val-{prefix}-{idx:02}")),
                    )
                    .await
                    .expect("put");
            }
        }
        writer.commit().await.expect("commit");

        let mut reader = backend.begin_read().await.expect("begin read");
        let pages = reader
            .batch_scan(
                &[
                    KeyRange::new(b"b-".to_vec(), b"b.".to_vec()),
                    KeyRange::new(b"a-".to_vec(), b"a.".to_vec()),
                ],
                ScanLimits {
                    item_limit: 16,
                    byte_limit: 4096,
                },
            )
            .await
            .expect("batch scan");
        assert_eq!(pages.len(), 2);
        for page in &pages {
            assert!(page.is_terminal());
            assert_eq!(page.items().len(), 3);
            let mut expected_addr = page.items()[0].key().as_ptr() as usize;
            for item in page.items() {
                assert_eq!(item.key().as_ptr() as usize, expected_addr);
                expected_addr += item.key().len();
                assert_eq!(item.value().as_ptr() as usize, expected_addr);
                expected_addr += item.value().len();
            }
        }

        // Verify internal cancellation hook aborts mid-batch before scanning
        // subsequent ranges.
        let physical_ranges = vec![
            backend
                .prefix
                .encode_range(&KeyRange::new(b"a-".to_vec(), b"a.".to_vec()))
                .expect("encode a"),
            backend
                .prefix
                .encode_range(&KeyRange::new(b"b-".to_vec(), b"b.".to_vec()))
                .expect("encode b"),
        ];
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let error = batch_scan(
            &reader.snapshot,
            &backend.prefix,
            &physical_ranges,
            ScanLimits {
                item_limit: 16,
                byte_limit: 4096,
            },
            &|| checks.fetch_add(1, Ordering::Relaxed) >= 1,
        )
        .expect_err("cancelled mid-batch");
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(checks.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn batched_multi_get_cf_preserves_order_duplicates_missing_and_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut opts = rocksdb::Options::default();
        opts.create_if_missing(true);
        let db: OptimisticTransactionDB =
            OptimisticTransactionDB::open_cf(&opts, dir.path(), [DEFAULT_COLUMN_FAMILY_NAME])
                .expect("open rocksdb with default cf");
        assert!(db.cf_handle(DEFAULT_COLUMN_FAMILY_NAME).is_some());
        let backend = RocksDbBackend::new(db, BackendNamespace::new("cf-batch").expect("ns"));

        let mut writer = backend.begin_write().await.expect("begin write");
        writer
            .put(Bytes::from_static(b"k1"), Bytes::from_static(b"v1"))
            .await
            .expect("put k1");
        writer
            .put(Bytes::from_static(b"k2"), Bytes::from_static(b"v2"))
            .await
            .expect("put k2");
        writer.commit().await.expect("commit");

        let mut snapshot = backend.begin_read().await.expect("begin read");

        // Commit a concurrent overwrite after opening `snapshot`.
        let mut concurrent = backend.begin_write().await.expect("begin concurrent");
        concurrent
            .put(Bytes::from_static(b"k1"), Bytes::from_static(b"v1-new"))
            .await
            .expect("overwrite k1");
        concurrent.commit().await.expect("commit concurrent");

        let got = snapshot
            .batch_get(vec![
                Bytes::from_static(b"k2"),
                Bytes::from_static(b"missing"),
                Bytes::from_static(b"k1"),
                Bytes::from_static(b"k2"),
            ])
            .await
            .expect("batched_multi_get_cf");
        assert_eq!(
            got,
            vec![
                Some(Bytes::from_static(b"v2")),
                None,
                Some(Bytes::from_static(b"v1")),
                Some(Bytes::from_static(b"v2")),
            ]
        );
        drop(snapshot);
        backend.shutdown().await;
    }
}
