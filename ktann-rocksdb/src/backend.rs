//! RocksDB mapping for KTANN's backend-neutral transactional KV seam.
//!
//! Callers open a [`RocksDbDatabase`] through [`open_database`], which pairs an
//! explicit default column family handle with the normalized [`Options`] used
//! to open it, forces `paranoid_checks` on and `allow_mmap_writes` off, and
//! sweeps any crashed Bulk Build SST staging files once RocksDB holds the DB
//! lock. Each adapter instance isolates one [`BackendNamespace`] under the
//! physical prefix `00 "ktann-rocksdb" <len: u8> <namespace> <logical-key>` on
//! plain [`rocksdb::DB`]. Both [`RocksDbReadTxn`] and [`RocksDbWriteTxn`]
//! capture an immutable native snapshot directly without pinning a worker
//! thread or blocking permit across `.await` points. Point reads of at most
//! 1,024 keys (including the point half of a `batch_get_and_scan` that reads
//! points separately from scans) first run inline at RocksDB's memory-only
//! `ReadTier::BlockCache` up to the first miss — per-key `Get`s for `< 8`
//! keys, and a 1-key cold cutoff followed by sorted `DBRawIterator` chunks of
//! at most 256 keys (yielding between chunks) for `8..=1,024` keys (batched
//! `MultiGet` does not honor `ReadTier::BlockCache`); the remaining keys,
//! larger batches, scans, group commits, and SST ingestions acquire a
//! [`BlockingPermit`] across one short synchronous native call.
//!
//! [`RocksDbWriteTxn`] stages puts, deletes, adds, and range clears in an
//! in-memory read-your-writes overlay, or stages one pre-built
//! [`RocksDbBulkRun`] from [`Backend::begin_bulk_run`]. Commit validates
//! protected keys and protected key ranges against the adapter's
//! [`ConflictTracker`] (covering point writes, cleared ranges, and the covering
//! ranges of sorted put runs and ingested SST runs). Ordinary writes publish
//! through an async leader-follower group commit via one
//! `DB::write_opt(WriteBatch, write_options)`, using
//! `WriteBatch::delete_range_cf` for transactional range clears; the WAL is
//! always enabled and synced unless every commit in the group writes only
//! sorted put runs, which [`Backend::sync_commits`] makes durable later, and
//! the group leader folds commutative adds into plain puts so the database
//! holds no merge operands. Pre-built SST bulk runs publish solo through the
//! same leader serialization via `DB::ingest_external_file_cf_opts`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Bound::{Excluded, Included};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::{Bytes, BytesMut};
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::TransactionSize;
use ktann::storage::backend::{
    AdmissionBudget, Backend, BulkRun, CommitStart, HardLimits, Mutation, MutationOp,
    PreparedMutation, ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn, add_le,
    coalesce_range, fold_adds, sorted_ranges_contain,
};
use ktann::storage::keys::KeyRange;
use rocksdb::{
    ColumnFamily, ColumnFamilyDescriptor, DB, DBRawIteratorWithThreadMode,
    DEFAULT_COLUMN_FAMILY_NAME, Error as RocksError, ErrorKind as RocksErrorKind, Options,
    ReadOptions, ReadTier, SnapshotWithThreadMode, WriteBatch, WriteOptions,
};

use crate::blocking::BlockingPool;
use crate::bulk_ingest::{self, BulkIngestContext, RocksDbBulkRun, RocksDbBulkRunWriter};
use crate::config::RocksDbConfig;
use crate::conflicts::{
    CommitBatch, CommitGroupPolicy, ConflictTracker, StartGate, WriterSnapshot,
};
use crate::observe;

pub use ktann::storage::backend::BackendNamespace;

const ROCKSDB_MAX_PHYSICAL_KEY_BYTES: usize = u32::MAX as usize;
pub(crate) const ROCKSDB_MAX_VALUE_BYTES: usize = u32::MAX as usize;
const DEFAULT_MAX_MUTATIONS: usize = 10_000;
const DEFAULT_MAX_MUTATION_BYTES: usize = 9_000_000;
const MAX_SCAN_PAGE_BYTES: usize = 4 << 20;
const MAX_BATCH_POINT_READS: usize = 1_024;
const PHYSICAL_PREFIX_HEADER: &[u8] = b"\0ktann-rocksdb";

/// An opened RocksDB database paired with the normalized [`Options`] used to
/// open it.
///
/// Created exclusively by [`open_database`], which opens an explicit default
/// column family handle, forces `paranoid_checks = true` and
/// `allow_mmap_writes = false`, sweeps any leftover SST staging files once the
/// database lock is held, and retains the exact [`Options`] for Bulk Build SST
/// generation. Cloning is cheap (`Arc` handles), and [`Deref`] exposes the
/// underlying [`rocksdb::DB`] directly.
#[derive(Clone)]
pub struct RocksDbDatabase {
    database: Arc<DB>,
    options: Arc<Options>,
}

impl RocksDbDatabase {
    /// Returns a shared reference to the underlying [`rocksdb::DB`].
    #[must_use]
    pub fn db(&self) -> &DB {
        &self.database
    }

    /// Returns the normalized [`Options`] used to open this database.
    #[must_use]
    pub fn options(&self) -> &Options {
        &self.options
    }
}

impl Deref for RocksDbDatabase {
    type Target = DB;

    fn deref(&self) -> &Self::Target {
        &self.database
    }
}

impl AsRef<DB> for RocksDbDatabase {
    fn as_ref(&self) -> &DB {
        &self.database
    }
}

impl fmt::Debug for RocksDbDatabase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbDatabase")
            .finish_non_exhaustive()
    }
}

/// Opens the database at `path` in the layout [`RocksDbBackend::new`] requires.
///
/// `options` configure both the database and its explicitly opened default
/// column family, whose handle `batched_multi_get_cf_opt`, `delete_range_cf`,
/// and `ingest_external_file_cf_opts` need and which `DB::open` does not
/// expose; column-family settings such as the table factory, block cache,
/// bloom filters, compression, and prefix extractors therefore take effect for
/// both live writes and Bulk Build SST ingestion.
///
/// It also forces `paranoid_checks`: a failed WAL write or sync must stop
/// writes (as a background error) until RocksDB recovers by flushing past that
/// WAL or the database reopens. Otherwise the failed group, reported as an
/// unknown outcome, could stay in the WAL and replay after later groups that
/// folded adds without it. It also forces `allow_mmap_writes` off, because
/// [`Backend::sync_commits`] syncs the WAL with `DB::flush_wal(true)`, which
/// RocksDB rejects with `NotSupported` for memory-mapped WAL files. After
/// opening succeeds (so RocksDB holds the exclusive lock), any orphaned Bulk
/// Build SST staging directory from a previous process crash is removed.
///
/// See the [crate example](crate#example).
///
/// # Errors
///
/// Returns RocksDB's error when the database cannot be opened.
pub fn open_database(
    options: &Options,
    path: impl AsRef<Path>,
) -> std::result::Result<RocksDbDatabase, RocksError> {
    let mut options = options.clone();
    options.set_paranoid_checks(true);
    options.set_allow_mmap_writes(false);
    let default_cf = ColumnFamilyDescriptor::new(DEFAULT_COLUMN_FAMILY_NAME, options.clone());
    let database = DB::open_cf_descriptors(&options, path, [default_cf])?;
    bulk_ingest::sweep_staging_dir(database.path());
    Ok(RocksDbDatabase {
        database: Arc::new(database),
        options: Arc::new(options),
    })
}

/// Maps logical keys into one physical namespace and accounts for the prefix in key-size limits.
#[derive(Clone, Debug)]
pub(crate) struct PhysicalPrefix {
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

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn check_key_len(&self, logical_key: &[u8]) -> Result<()> {
        if logical_key.len() > self.max_logical_key_bytes() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    }

    pub(crate) fn encode_key_vec(&self, logical_key: &[u8]) -> Result<Vec<u8>> {
        self.check_key_len(logical_key)?;
        let mut physical_key = Vec::with_capacity(self.bytes.len() + logical_key.len());
        physical_key.extend_from_slice(&self.bytes);
        physical_key.extend_from_slice(logical_key);
        Ok(physical_key)
    }

    pub(crate) fn encode_key(&self, logical_key: &[u8]) -> Result<Bytes> {
        self.encode_key_vec(logical_key).map(Bytes::from)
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

    fn encode_key_range(&self, range: &KeyRange) -> Result<KeyRange> {
        Ok(KeyRange::new(
            self.encode_key_vec(range.start())?,
            self.encode_key_vec(range.end())?,
        ))
    }
}

/// One staged point mutation in a write transaction's read-your-writes overlay.
enum StagedWrite {
    Put(Bytes),
    Delete,
    /// Commutative adds on a key not shadowed by an earlier `Put`, `Delete`,
    /// or `ClearRange` in the same transaction.
    Add(Vec<Bytes>),
}

/// A write transaction's staged state that scans merge over the snapshot.
///
/// Read transactions scan with [`Overlay::empty`], whose merge degenerates to
/// the plain snapshot scan.
#[derive(Clone, Copy)]
struct Overlay<'a> {
    /// Staged point mutations keyed by physical key.
    writes: &'a BTreeMap<Bytes, StagedWrite>,
    /// Coalesced, sorted, disjoint physical cleared ranges.
    clears: &'a [KeyRange],
}

/// The staged writes of [`Overlay::empty`].
static NO_WRITES: BTreeMap<Bytes, StagedWrite> = BTreeMap::new();

impl Overlay<'_> {
    /// Returns the overlay of a transaction that staged nothing.
    fn empty() -> Self {
        Overlay {
            writes: &NO_WRITES,
            clears: &[],
        }
    }
}

/// One write transaction's ordered mutations handed to group-commit publication.
enum CommitPayload {
    /// Ordinary transactional `WriteBatch` mutations (puts, deletes, adds, clears).
    Batch {
        clears: Vec<KeyRange>,
        writes: BTreeMap<Bytes, StagedWrite>,
        /// Whether the commit must be durable before it is acknowledged. Only a
        /// commit whose writes are all sorted runs may skip its WAL sync.
        durable: bool,
        /// Whether `writes` may contain any `StagedWrite::Add` entry.
        has_adds: bool,
    },
    /// Solo external SST file ingestion produced by [`RocksDbBulkRunWriter`].
    IngestSst(RocksDbBulkRun),
}

impl CommitGroupPolicy for CommitPayload {
    fn is_solo(&self) -> bool {
        matches!(self, Self::IngestSst(_))
    }
}

/// Linearizes a dropped commit future against group-commit admission.
#[derive(Clone)]
pub(crate) struct CommitOwnership(Arc<AtomicBool>);

impl CommitOwnership {
    fn waiting() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn try_start(&self) -> bool {
        self.0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn cancel(&self) {
        let _ = self
            .0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// The RocksDB adapter for KTANN's backend-neutral transaction seam.
///
/// The caller configures [`rocksdb::Options`], opens the database with
/// [`open_database`], and passes the [`RocksDbDatabase`] handle to
/// [`RocksDbBackend::new`]. Multiple adapter instances may share one database
/// by cloning [`RocksDbDatabase`] while binding different Backend Namespaces.
/// The adapter never performs internal transaction retries.
pub struct RocksDbBackend {
    database: Arc<DB>,
    namespace: BackendNamespace,
    prefix: PhysicalPrefix,
    config: RocksDbConfig,
    blocking: BlockingPool,
    conflicts: ConflictTracker<CommitPayload>,
    bulk_ingest: BulkIngestContext,
}

impl RocksDbBackend {
    /// Constructs an adapter over `database` and one Backend Namespace.
    ///
    /// Multiple namespaces can share one opened database by cloning
    /// [`RocksDbDatabase`]. Transaction commits keep WAL enabled and sync on
    /// commit, except sorted-run-only commits (which [`Backend::sync_commits`]
    /// syncs) and staged Bulk Build SST runs (which are ingested atomically
    /// with `DB::ingest_external_file_cf_opts`).
    ///
    /// # Database requirements
    ///
    /// The database must use a comparator whose ordering and equality exactly
    /// match lexicographic byte ordering. Custom comparators with different
    /// semantics are unsupported because physical namespace isolation and
    /// ordered logical range scans depend on raw byte order.
    ///
    /// Do not enable RocksDB's row cache (`Options::set_row_cache`): RocksDB
    /// rejects `DeleteRange` with `NotSupported` whenever a row cache is
    /// configured.
    ///
    /// Every write to this adapter's Backend Namespace must go through this
    /// adapter instance, which validates commit conflicts in process.
    #[must_use]
    pub fn new(database: RocksDbDatabase, namespace: BackendNamespace) -> Self {
        Self::with_config(database, namespace, RocksDbConfig::default())
    }

    /// Constructs an adapter with explicit process-local resource limits.
    ///
    /// The configured blocking limit bounds concurrent in-flight native RocksDB
    /// calls (snapshot reads, active group-commit syncs, and SST ingestions).
    /// Neither read nor write transactions hold blocking permits across
    /// `.await` points.
    #[must_use]
    pub fn with_config(
        database: RocksDbDatabase,
        namespace: BackendNamespace,
        config: RocksDbConfig,
    ) -> Self {
        let RocksDbDatabase { database, options } = database;
        let bulk_ingest = BulkIngestContext::new(database.path(), options);
        let prefix = PhysicalPrefix::new(&namespace);
        let blocking = BlockingPool::new(config.blocking_resource_limit());
        Self {
            database,
            namespace,
            prefix,
            config,
            blocking,
            conflicts: ConflictTracker::default(),
            bulk_ingest,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_bulk_sst_target_bytes(&mut self, bytes: u64) {
        self.bulk_ingest.set_target_sst_bytes(bytes);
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

    /// Waits asynchronously for every in-flight native RocksDB call to finish.
    ///
    /// Consume the adapter with this method before immediately reopening or
    /// destroying its underlying database when deterministic teardown is
    /// required.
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
/// Owns one immutable native snapshot directly without pinning a blocking
/// permit across `.await` points. Point reads first run inline as memory-only
/// reads; only reads that need storage IO and scans acquire a blocking permit,
/// for the duration of one RocksDB call.
pub struct RocksDbReadTxn<'backend> {
    database: &'backend DB,
    default_cf: &'backend ColumnFamily,
    snapshot: SnapshotWithThreadMode<'backend, DB>,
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

/// Staged mutations owned by one [`RocksDbWriteTxn`].
///
/// A transaction either stages ordinary point/range/sorted-run mutations or
/// ingests one out-of-band [`RocksDbBulkRun`] SST — never both.
enum StagedMutations {
    Batch {
        /// Staged point mutations keyed by physical key.
        writes: BTreeMap<Bytes, StagedWrite>,
        /// Coalesced, sorted, disjoint physical cleared ranges.
        clears: Vec<KeyRange>,
        /// Coalesced, sorted, disjoint physical ranges covering every
        /// [`WriteTxn::put_sorted_run`], recorded as range conflict evidence in
        /// place of their individual keys.
        runs: Vec<KeyRange>,
        /// Whether any put, delete, or add was staged outside `put_sorted_run`.
        /// Such a commit must be durable before it is acknowledged even when its
        /// keys fall inside a run's range.
        point_writes: bool,
        /// Whether any `StagedWrite::Add` was staged in `writes`.
        has_adds: bool,
    },
    /// Out-of-band staged SST run to ingest atomically at commit time.
    /// Cannot be combined with staged point writes, clears, sorted runs, or
    /// subsequent reads.
    BulkRun(RocksDbBulkRun),
}

impl StagedMutations {
    fn empty_batch() -> Self {
        Self::Batch {
            writes: BTreeMap::new(),
            clears: Vec::new(),
            runs: Vec::new(),
            point_writes: false,
            has_adds: false,
        }
    }
}

/// An atomic RocksDB write transaction with snapshot reads and read-your-writes.
///
/// Holds an immutable native snapshot plus an in-memory overlay of staged
/// mutations and cleared ranges. Point reads first run inline as memory-only
/// reads; reads that need storage IO, scans, and the group commit acquire a
/// blocking permit only across one synchronous native call.
pub struct RocksDbWriteTxn<'backend> {
    /// Snapshot reads beneath the overlay.
    view: RocksDbReadTxn<'backend>,
    writer: WriterSnapshot<'backend, CommitPayload>,
    conflicts: &'backend ConflictTracker<CommitPayload>,
    /// Physical keys whose later concurrent writes or clears abort this commit.
    protected: BTreeSet<Bytes>,
    /// Coalesced, sorted, disjoint physical ranges whose overlapping concurrent
    /// writes or clears abort this commit.
    protected_ranges: Vec<KeyRange>,
    /// Staged batch mutations or one exclusive out-of-band bulk SST run.
    staged: StagedMutations,
    /// Owner identity of the backend that opened this write transaction.
    bulk_owner_id: u64,
    size: TransactionSize,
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

    type BulkRun = RocksDbBulkRun;

    type BulkRunWriter<'backend> = RocksDbBulkRunWriter<'backend>;

    fn hard_limits(&self) -> HardLimits {
        HardLimits {
            max_key_bytes: self.prefix.max_logical_key_bytes(),
            max_value_bytes: ROCKSDB_MAX_VALUE_BYTES,
        }
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.prefix.admission_budget()
    }

    async fn shutdown(&self) {
        self.blocking.wait_for_idle().await;
    }

    /// Syncs the WAL, which holds every acknowledged commit in commit order.
    async fn sync_commits(&self) -> Result<()> {
        let permit = self.blocking.acquire().await?;
        permit.run(|| self.database.flush_wal(true).map_err(map_operation_error))
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(Some(RocksDbBulkRunWriter::new(
            &self.bulk_ingest,
            &self.prefix,
        )))
    }

    async fn begin_read(&self) -> Result<RocksDbReadTxn<'_>> {
        // `DB::snapshot()` only records the current sequence number under an
        // in-memory mutex (~100 ns, zero disk I/O).
        Ok(RocksDbReadTxn {
            database: &self.database,
            default_cf: default_column_family(&self.database)?,
            snapshot: self.database.snapshot(),
            prefix: &self.prefix,
            blocking: &self.blocking,
        })
    }

    async fn begin_write(&self) -> Result<RocksDbWriteTxn<'_>> {
        let default_cf = default_column_family(&self.database)?;
        let (snapshot, writer) = self.conflicts.begin(|| self.database.snapshot())?;
        Ok(RocksDbWriteTxn {
            view: RocksDbReadTxn {
                database: &self.database,
                default_cf,
                snapshot,
                prefix: &self.prefix,
                blocking: &self.blocking,
            },
            writer,
            conflicts: &self.conflicts,
            protected: BTreeSet::new(),
            protected_ranges: Vec::new(),
            staged: StagedMutations::empty_batch(),
            bulk_owner_id: self.bulk_ingest.owner_id(),
            size: TransactionSize::default(),
        })
    }
}

impl ReadOps for RocksDbReadTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let key = self.prefix.encode_key(&key)?;
        self.get_physical(&key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        self.batch_get_checked(&keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.scan_overlay(Overlay::empty(), range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.batch_scan_overlay(Overlay::empty(), ranges, limits)
            .await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        match prepare_batch_scan_ranges(self.prefix, ranges, limits)? {
            PreparedBatchScan::Immediate(pages) => {
                if keys.is_empty() {
                    return Ok((Vec::new(), pages));
                }
                let values = self.batch_get_checked(&keys).await?;
                Ok((values, pages))
            }
            // Both run against the snapshot under a single blocking permit.
            PreparedBatchScan::Execute(physical_ranges) => {
                let permit = self.blocking.acquire().await?;
                let db_cf = (self.database, self.default_cf);
                permit.run(|| {
                    let values = if keys.is_empty() {
                        Vec::new()
                    } else {
                        batch_get(&self.snapshot, db_cf, self.prefix, &keys)?
                    };
                    let pages = batch_scan(
                        &self.snapshot,
                        self.prefix,
                        Overlay::empty(),
                        &physical_ranges,
                        limits,
                    )?;
                    Ok((values, pages))
                })
            }
        }
    }
}

impl ReadTxn for RocksDbReadTxn<'_> {}

impl RocksDbReadTxn<'_> {
    /// Reads one physical key, inline when it is resident in the memtable or
    /// block cache and otherwise under a blocking permit.
    ///
    /// The memory-only read never performs storage IO, so it runs on the async
    /// worker without a permit or a `block_in_place` worker hand-off. A key it
    /// cannot serve is re-read with `ReadTier::All` from the same snapshot, so
    /// the result equals a single blocking read.
    async fn get_physical(&self, key: &[u8]) -> Result<Option<Bytes>> {
        let read_options = resident_read_options(&self.snapshot);
        let db_cf = (self.database, self.default_cf);
        if let Some(value) = self
            .blocking
            .run_resident(|| get_resident(db_cf, &read_options, key))?
        {
            return Ok(value);
        }
        let permit = self.blocking.acquire().await?;
        permit.run(|| get(&self.snapshot, key))
    }

    /// Reads nonempty, length-checked logical `keys`: batches of at most
    /// `MAX_RESIDENT_PROBE_KEYS` keys are first probed inline with memory-only
    /// `ReadTier::BlockCache` reads (per-key `Get`s for `< RESIDENT_ITER_MIN_KEYS`
    /// keys, or a 1-key cold cutoff plus sorted `DBRawIterator` chunks of at
    /// most `RESIDENT_PROBE_CHUNK_KEYS` keys with cooperative yields between
    /// chunks) until the first key that needs storage IO; every unresolved key
    /// is read with `MultiGet` under one blocking permit. Results are in caller
    /// order.
    async fn batch_get_checked(&self, keys: &[Bytes]) -> Result<Vec<Option<Bytes>>> {
        let db_cf = (self.database, self.default_cf);
        if keys.len() > MAX_RESIDENT_PROBE_KEYS {
            let permit = self.blocking.acquire().await?;
            return permit.run(|| batch_get(&self.snapshot, db_cf, self.prefix, keys));
        }
        if keys.len() < RESIDENT_ITER_MIN_KEYS {
            let mut values = self
                .blocking
                .run_resident(|| batch_get_resident(&self.snapshot, db_cf, self.prefix, keys))?;
            if values.len() == keys.len() {
                return Ok(values);
            }
            let rest = &keys[values.len()..];
            let permit = self.blocking.acquire().await?;
            values.extend(permit.run(|| batch_get(&self.snapshot, db_cf, self.prefix, rest))?);
            return Ok(values);
        }

        // Fast 1-key cold cutoff before sorting or opening a DBRawIterator so
        // cold/uncached batches pay one memory-only probe before `MultiGet`.
        let first_resident = self.blocking.run_resident(|| {
            let read_options = resident_read_options(&self.snapshot);
            let mut physical = Vec::with_capacity(self.prefix.bytes.len() + keys[0].len());
            physical.extend_from_slice(&self.prefix.bytes);
            physical.extend_from_slice(&keys[0]);
            get_resident(db_cf, &read_options, &physical)
        })?;
        let Some(first_value) = first_resident else {
            let permit = self.blocking.acquire().await?;
            return permit.run(|| batch_get(&self.snapshot, db_cf, self.prefix, keys));
        };

        let mut values = vec![None; keys.len()];
        values[0] = first_value;
        let mut order: Vec<usize> = Vec::with_capacity(keys.len() - 1);
        for (idx, key) in keys.iter().enumerate().skip(1) {
            if *key == keys[0] {
                values[idx] = values[0].clone();
            } else {
                order.push(idx);
            }
        }
        if order.is_empty() {
            return Ok(values);
        }
        order.sort_unstable_by(|&left, &right| keys[left].cmp(&keys[right]));

        let mut chunk_start = 0;
        while chunk_start < order.len() {
            if chunk_start > 0 {
                tokio::task::yield_now().await;
            }
            let chunk_end = (chunk_start + RESIDENT_PROBE_CHUNK_KEYS).min(order.len());
            let chunk = &order[chunk_start..chunk_end];
            let resolved = self.blocking.run_resident(|| {
                batch_get_resident_sorted_chunk(
                    &self.snapshot,
                    db_cf,
                    self.prefix,
                    keys,
                    chunk,
                    &mut values,
                )
            })?;
            if resolved < chunk.len() {
                let remaining = &order[chunk_start + resolved..];
                let permit = self.blocking.acquire().await?;
                permit.run(|| {
                    batch_get_sorted_indices(
                        &self.snapshot,
                        db_cf,
                        self.prefix,
                        keys,
                        remaining,
                        &mut values,
                    )
                })?;
                return Ok(values);
            }
            chunk_start = chunk_end;
        }
        Ok(values)
    }

    /// Scans one logical `range` merged with `overlay` as a one-range batch.
    async fn scan_overlay(
        &self,
        overlay: Overlay<'_>,
        range: &KeyRange,
        limits: ScanLimits,
    ) -> Result<ScanPage> {
        let mut pages = self
            .batch_scan_overlay(overlay, std::slice::from_ref(range), limits)
            .await?;
        pages.pop().ok_or_else(|| Error::new(ErrorKind::Backend))
    }

    /// Scans logical `ranges` merged with `overlay` under one blocking permit;
    /// a batch of only empty ranges returns without touching RocksDB.
    async fn batch_scan_overlay(
        &self,
        overlay: Overlay<'_>,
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
                overlay,
                &physical_ranges,
                limits,
            )
        })
    }
}

impl RocksDbWriteTxn<'_> {
    fn batch_overlay(&self) -> Result<Overlay<'_>> {
        match &self.staged {
            StagedMutations::Batch { writes, clears, .. } => Ok(Overlay { writes, clears }),
            StagedMutations::BulkRun(_) => Err(Error::new(ErrorKind::InvalidArgument)),
        }
    }

    fn prepare(&self, mutation: Mutation) -> Result<PreparedMutation> {
        PreparedMutation::new(mutation, ROCKSDB_MAX_VALUE_BYTES, |key| {
            self.view.prefix.encode_key(key)
        })
    }

    /// Admits and stages point `mutations` in order.
    fn stage_batch(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        if !matches!(self.staged, StagedMutations::Batch { .. }) {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        let (prepared, size) = PreparedMutation::batch(
            mutations,
            self.size,
            self.view.prefix.admission_budget(),
            |mutation| self.prepare(mutation),
        )?;
        self.size = size;
        let StagedMutations::Batch {
            writes,
            clears,
            has_adds,
            ..
        } = &mut self.staged
        else {
            return Err(Error::new(ErrorKind::InvalidArgument));
        };
        for mutation in prepared {
            apply_prepared(writes, clears, has_adds, mutation);
        }
        Ok(())
    }
}

fn apply_prepared(
    writes: &mut BTreeMap<Bytes, StagedWrite>,
    clears: &[KeyRange],
    has_adds: &mut bool,
    mutation: PreparedMutation,
) {
    let (key, op) = mutation.into_parts();
    match op {
        MutationOp::Put(value) => {
            writes.insert(key, StagedWrite::Put(value));
        }
        MutationOp::Delete => {
            writes.insert(key, StagedWrite::Delete);
        }
        MutationOp::Add(operand) => {
            if let Some(existing) = writes.get_mut(&key) {
                match existing {
                    StagedWrite::Put(value) => {
                        *value = add_le(Some(value.as_ref()), &operand);
                    }
                    StagedWrite::Delete => {
                        *existing = StagedWrite::Put(add_le(None, &operand));
                    }
                    StagedWrite::Add(operands) => {
                        operands.push(operand);
                    }
                }
            } else if sorted_ranges_contain(clears, &key) {
                writes.insert(key, StagedWrite::Put(add_le(None, &operand)));
            } else {
                *has_adds = true;
                writes.insert(key, StagedWrite::Add(vec![operand]));
            }
        }
    }
}

impl ReadOps for RocksDbWriteTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let overlay = self.batch_overlay()?;
        let physical = self.view.prefix.encode_key(&key)?;
        match overlay.writes.get(&physical) {
            Some(StagedWrite::Put(value)) => Ok(Some(value.clone())),
            Some(StagedWrite::Delete) => Ok(None),
            Some(StagedWrite::Add(operands)) => {
                let base = self.view.get_physical(&physical).await?;
                Ok(Some(fold_adds(base.as_deref(), operands)))
            }
            None if sorted_ranges_contain(overlay.clears, &physical) => Ok(None),
            None => self.view.get_physical(&physical).await,
        }
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        let overlay = self.batch_overlay()?;
        if overlay.writes.is_empty() && overlay.clears.is_empty() {
            return self.view.batch_get(keys).await;
        }
        for key in &keys {
            self.view.prefix.check_key_len(key)?;
        }

        let mut values: Vec<Option<Bytes>> = vec![None; keys.len()];
        let mut snapshot_indices: Vec<(usize, Option<Bytes>)> = Vec::new();
        let mut snapshot_keys: Vec<Bytes> = Vec::new();
        let prefix = self.view.prefix.as_bytes();
        let mut physical = Vec::with_capacity(prefix.len() + 64);
        physical.extend_from_slice(prefix);

        for (index, logical_key) in keys.into_iter().enumerate() {
            physical.truncate(prefix.len());
            physical.extend_from_slice(&logical_key);
            match overlay.writes.get(physical.as_slice()) {
                Some(StagedWrite::Put(value)) => values[index] = Some(value.clone()),
                Some(StagedWrite::Delete) => {}
                Some(StagedWrite::Add(_)) => {
                    snapshot_indices.push((index, Some(Bytes::copy_from_slice(&physical))));
                    snapshot_keys.push(logical_key);
                }
                None => {
                    if !sorted_ranges_contain(overlay.clears, &physical) {
                        snapshot_indices.push((index, None));
                        snapshot_keys.push(logical_key);
                    }
                }
            }
        }

        if !snapshot_keys.is_empty() {
            let fetched = self.view.batch_get_checked(&snapshot_keys).await?;
            for ((index, add_physical), base) in snapshot_indices.into_iter().zip(fetched) {
                values[index] = match add_physical {
                    Some(physical) => {
                        let Some(StagedWrite::Add(operands)) = overlay.writes.get(&physical) else {
                            return Err(Error::new(ErrorKind::Backend));
                        };
                        Some(fold_adds(base.as_deref(), operands))
                    }
                    None => base,
                };
            }
        }
        Ok(values)
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        let overlay = self.batch_overlay()?;
        self.view.scan_overlay(overlay, range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        let overlay = self.batch_overlay()?;
        self.view.batch_scan_overlay(overlay, ranges, limits).await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        let overlay = self.batch_overlay()?;
        if overlay.writes.is_empty() && overlay.clears.is_empty() {
            return self.view.batch_get_and_scan(keys, ranges, limits).await;
        }
        limits.validate()?;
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

impl WriteTxn for RocksDbWriteTxn<'_> {
    type BulkRun = RocksDbBulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        let physical = keys
            .iter()
            .map(|key| self.view.prefix.encode_key(key))
            .collect::<Result<Vec<_>>>()?;
        self.protected.extend(physical);
        Ok(())
    }

    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.start() >= range.end() {
            return Ok(());
        }
        let phys_range = self.view.prefix.encode_key_range(range)?;
        self.protected_ranges = coalesce_range(&self.protected_ranges, &phys_range);
        Ok(())
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        if !matches!(self.staged, StagedMutations::Batch { .. }) {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        if !mutations.is_empty() {
            self.stage_batch(mutations)?;
            if let StagedMutations::Batch { point_writes, .. } = &mut self.staged {
                *point_writes = true;
            }
        }
        Ok(())
    }

    async fn put_sorted_run(&mut self, kvs: &[(Bytes, Bytes)]) -> Result<()> {
        let StagedMutations::Batch { writes, runs, .. } = &mut self.staged else {
            return Err(Error::new(ErrorKind::InvalidArgument));
        };
        let (Some((first, _)), Some((last, _))) = (kvs.first(), kvs.last()) else {
            return Ok(());
        };
        if !kvs.is_sorted_by(|left, right| left.0 < right.0) {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        let budget = self.view.prefix.admission_budget();
        let prefix = self.view.prefix.as_bytes();
        let max_logical_key = self.view.prefix.max_logical_key_bytes();
        let mut size = self.size.with_charge(kvs.len(), 0, budget)?;
        for (key, value) in kvs {
            if key.len() > max_logical_key || value.len() > ROCKSDB_MAX_VALUE_BYTES {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let charged = prefix
                .len()
                .checked_add(key.len())
                .and_then(|n| n.checked_add(value.len()))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            size = size.with_charge(0, charged, budget)?;
        }
        // The prefix encoding preserves order, so the physical run spans
        // `[encode(first), successor(encode(last)))`.
        let start = self.view.prefix.encode_key_vec(first)?;
        let mut end = self.view.prefix.encode_key_vec(last)?;
        end.push(0);
        for (key, value) in kvs {
            let mut physical = Vec::with_capacity(prefix.len() + key.len());
            physical.extend_from_slice(prefix);
            physical.extend_from_slice(key);
            writes.insert(Bytes::from(physical), StagedWrite::Put(value.clone()));
        }
        self.size = size;
        *runs = coalesce_range(runs, &KeyRange::new(start, end));
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &RocksDbBulkRun) -> Result<()> {
        let StagedMutations::Batch {
            writes,
            clears,
            runs,
            point_writes,
            ..
        } = &self.staged
        else {
            return Err(Error::new(ErrorKind::InvalidArgument));
        };
        if !writes.is_empty()
            || !clears.is_empty()
            || !runs.is_empty()
            || *point_writes
            || run.owner_id() != self.bulk_owner_id
            || run.is_claimed()
        {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        self.staged = StagedMutations::BulkRun(run.clone());
        Ok(())
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        let StagedMutations::Batch { writes, clears, .. } = &mut self.staged else {
            return Err(Error::new(ErrorKind::InvalidArgument));
        };
        if range.start() >= range.end() {
            return Ok(());
        }
        let phys_range = self.view.prefix.encode_key_range(range)?;
        let bytes = phys_range
            .start()
            .len()
            .checked_add(phys_range.end().len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.size = self
            .size
            .with_charge(1, bytes, self.view.prefix.admission_budget())?;
        writes
            .retain(|key, _| key.as_ref() < phys_range.start() || key.as_ref() >= phys_range.end());
        *clears = coalesce_range(clears, &phys_range);
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        let ownership = CommitOwnership::waiting();
        let (written, ranges, charged_bytes, payload) = match self.staged {
            StagedMutations::BulkRun(run) => {
                let range = run.physical_range().clone();
                let bytes = run.logical_bytes();
                (
                    Vec::new(),
                    vec![range],
                    bytes,
                    CommitPayload::IngestSst(run),
                )
            }
            StagedMutations::Batch {
                writes,
                clears,
                runs,
                point_writes,
                has_adds,
            } => {
                // Keys inside a sorted run are covered by the run's range evidence.
                // When no point writes were staged outside `put_sorted_run`, every
                // key in `writes` falls inside `runs`.
                let written: Vec<Bytes> = if !point_writes && !runs.is_empty() {
                    Vec::new()
                } else if runs.is_empty() {
                    writes.keys().cloned().collect()
                } else {
                    writes
                        .keys()
                        .filter(|key| !sorted_ranges_contain(&runs, key))
                        .cloned()
                        .collect()
                };
                // Durability follows what was staged, not the conflict evidence: a
                // point write inside a run's range is absent from `written` but still
                // needs a synced commit.
                let durable = point_writes || !clears.is_empty();
                let mut ranges = clears.clone();
                ranges.extend(runs);
                (
                    written,
                    ranges,
                    self.size.bytes(),
                    CommitPayload::Batch {
                        clears,
                        writes,
                        durable,
                        has_adds,
                    },
                )
            }
        };

        let RocksDbReadTxn {
            database,
            default_cf,
            snapshot,
            blocking,
            ..
        } = self.view;
        drop(snapshot);

        let result = self
            .conflicts
            .commit(
                self.writer,
                self.protected,
                self.protected_ranges,
                written,
                ranges,
                charged_bytes,
                payload,
                StartGate::Commit { start, ownership },
                || blocking.acquire(),
                |permit, group| permit.run(|| publish_group(database, default_cf, group)),
            )
            .await;
        observe::commit(&result);
        result
    }

    async fn rollback(self) {}
}

/// Publishes one validated commit group: either a solo external SST ingestion
/// (`DB::ingest_external_file_cf_opts`) or one merged `WriteBatch` written with
/// the WAL enabled (synced unless every commit in the group is sorted-run-only).
///
/// Adds become plain puts of their folded sums. Only this adapter's group
/// leader writes its Backend Namespace, so every earlier group is already
/// applied and an added key's current value is its database value overlaid by
/// this group's earlier mutations in exact validation order.
fn publish_group(
    database: &DB,
    default_cf: &ColumnFamily,
    group: CommitBatch<CommitPayload>,
) -> Result<()> {
    if group.payloads.len() == 1
        && let CommitPayload::IngestSst(run) = &group.payloads[0]
    {
        return bulk_ingest::ingest_sst(database, default_cf, run);
    }
    let mut write_options = WriteOptions::default();
    let mut sync = false;
    let mut added: BTreeSet<Bytes> = BTreeSet::new();
    for payload in &group.payloads {
        match payload {
            CommitPayload::Batch {
                writes,
                durable,
                has_adds,
                ..
            } => {
                sync |= *durable;
                if *has_adds {
                    for (key, op) in writes {
                        if matches!(op, StagedWrite::Add(_)) {
                            added.insert(key.clone());
                        }
                    }
                }
            }
            CommitPayload::IngestSst(_) => return Err(Error::new(ErrorKind::Backend)),
        }
    }
    write_options.set_sync(sync);
    // This group's latest value (`None` = deleted) of each added key it wrote,
    // and every range it cleared so far.
    let mut latest: BTreeMap<Bytes, Option<Bytes>> = BTreeMap::new();
    let mut cleared: Vec<KeyRange> = Vec::new();
    let mut batch = WriteBatch::with_capacity_bytes(group.total_bytes);
    for payload in group.payloads {
        let CommitPayload::Batch { clears, writes, .. } = payload else {
            return Err(Error::new(ErrorKind::Backend));
        };
        for range in clears {
            batch.delete_range_cf(default_cf, range.start(), range.end());
            if !added.is_empty() {
                latest.retain(|key, _| {
                    !(range.start() <= key.as_ref() && key.as_ref() < range.end())
                });
                cleared = coalesce_range(&cleared, &range);
            }
        }
        for (key, op) in writes {
            let value = match op {
                StagedWrite::Put(value) => Some(value),
                StagedWrite::Delete => None,
                StagedWrite::Add(operands) => {
                    let base = match latest.get(&key) {
                        Some(value) => value.clone(),
                        None if sorted_ranges_contain(&cleared, &key) => None,
                        None => database
                            .get_pinned_cf(default_cf, &key)
                            .map_err(map_operation_error)?
                            .map(|value| Bytes::copy_from_slice(&value)),
                    };
                    Some(fold_adds(base.as_deref(), &operands))
                }
            };
            match &value {
                Some(value) => batch.put_cf(default_cf, &key, value),
                None => batch.delete_cf(default_cf, &key),
            }
            if added.contains(&key) {
                latest.insert(key, value);
            }
        }
    }
    database
        .write_opt(batch, &write_options)
        .map_err(map_commit_error)
}

/// Result of prevalidating a batched scan before acquiring a blocking slot.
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

/// Returns the default column family handle that batch reads and range deletes use.
///
/// [`RocksDbBackend`] construction rejects databases without it, and nothing
/// can drop it afterward: dropping a column family needs exclusive access to
/// the database, which the adapter shares through its `Arc`.
fn default_column_family(database: &DB) -> Result<&ColumnFamily> {
    database
        .cf_handle(DEFAULT_COLUMN_FAMILY_NAME)
        .ok_or_else(|| Error::new(ErrorKind::InvalidArgument))
}

fn get(snapshot: &SnapshotWithThreadMode<'_, DB>, key: &[u8]) -> Result<Option<Bytes>> {
    snapshot
        .get_pinned(key)
        .map(|value| value.map(|slice| Bytes::copy_from_slice(&slice)))
        .map_err(map_operation_error)
}

/// Reads physical `key` at RocksDB's memory-only `ReadTier::BlockCache`
/// through `read_options` (which carry it and the snapshot); `Ok(None)` means
/// the read would need storage IO.
///
/// Only single-key `Get` and `DBRawIterator` honor this tier: in the pinned
/// RocksDB, batched `MultiGet` still reads uncached first data blocks from
/// storage.
fn get_resident(
    (database, cf): (&DB, &ColumnFamily),
    read_options: &ReadOptions,
    key: &[u8],
) -> Result<Option<Option<Bytes>>> {
    match database.get_pinned_cf_opt(cf, key, read_options) {
        Ok(value) => Ok(Some(value.map(|slice| Bytes::copy_from_slice(&slice)))),
        Err(error) if error.kind() == RocksErrorKind::Incomplete => Ok(None),
        Err(error) => Err(map_operation_error(error)),
    }
}

/// Memory-only read options over `snapshot`.
fn resident_read_options(snapshot: &SnapshotWithThreadMode<'_, DB>) -> ReadOptions {
    let mut read_options = ReadOptions::default();
    read_options.set_snapshot(snapshot);
    read_options.set_read_tier(ReadTier::BlockCache);
    read_options
}

/// Reserves initial `BytesMut` slab capacity lazily on the first resident value
/// so cold probes allocate nothing while warm waves avoid repeated reallocations.
fn reserve_value_slab(slab: &mut BytesMut, key_count: usize, value_len: usize) {
    if slab.capacity() == 0 && value_len > 0 {
        let initial = key_count
            .saturating_mul(value_len.max(24))
            .min(4 * 1024 * 1024);
        slab.reserve(initial.max(value_len));
    }
}

/// Probes `keys` in caller order with memory-only point reads and returns the
/// values of the longest prefix resident in the memtable or block cache. The
/// first key that would need storage IO ends the probe, so a mostly
/// non-resident batch costs one probe before the blocking fallback reads it.
///
/// Present values are packed into one contiguous `BytesMut` slab (allocated
/// lazily on the first resident value so cold probes allocate nothing) and
/// sliced zero-copy on return so warm metadata waves avoid per-key allocations.
fn batch_get_resident(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    (database, cf): (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    keys: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let read_options = resident_read_options(snapshot);
    let prefix_len = prefix.bytes.len();
    let mut physical = Vec::with_capacity(prefix_len + 64);
    physical.extend_from_slice(&prefix.bytes);
    let mut slab = BytesMut::new();
    let mut spans: Vec<Option<(usize, usize)>> = Vec::new();
    for key in keys {
        physical.truncate(prefix_len);
        physical.extend_from_slice(key);
        match database.get_pinned_cf_opt(cf, &physical, &read_options) {
            Ok(Some(slice)) => {
                if spans.is_empty() {
                    spans.reserve(keys.len());
                }
                reserve_value_slab(&mut slab, keys.len(), slice.len());
                let start = slab.len();
                slab.extend_from_slice(&slice);
                spans.push(Some((start, slab.len())));
            }
            Ok(None) => {
                if spans.is_empty() {
                    spans.reserve(keys.len());
                }
                spans.push(None);
            }
            Err(error) if error.kind() == RocksErrorKind::Incomplete => break,
            Err(error) => return Err(map_operation_error(error)),
        }
    }
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let frozen = slab.freeze();
    let mut values = Vec::with_capacity(spans.len());
    for span in spans {
        values.push(span.map(|(start, end)| frozen.slice(start..end)));
    }
    Ok(values)
}

/// Minimum batch size where sorted `DBRawIterator` resident probing amortizes
/// iterator setup over per-key `get_pinned_cf_opt` probes.
const RESIDENT_ITER_MIN_KEYS: usize = 8;

/// Maximum keys probed synchronously in one `run_resident` slice before
/// yielding cooperatively back to the Tokio executor.
const RESIDENT_PROBE_CHUNK_KEYS: usize = 256;

/// Largest batch probed inline across cooperative chunks (covers both default
/// leaf metadata waves and full `PARTITION_METADATA_BATCH` filtered waves).
const MAX_RESIDENT_PROBE_KEYS: usize = MAX_BATCH_POINT_READS;

/// Maximum forward `iter.next()` steps attempted before falling back to
/// `iter.seek()` during sorted resident probing.
const RESIDENT_ITER_MAX_NEXT_STEPS: usize = 6;

/// Initial and maximum key cooldown before re-attempting `iter.next()` after
/// falling back to `iter.seek()` on sparse key distributions.
const RESIDENT_ITER_INITIAL_COOLDOWN: u8 = 16;
const RESIDENT_ITER_MAX_COOLDOWN: u8 = 64;

/// Probes a sorted chunk of caller indices `order` against `snapshot` using one
/// memory-only `DBRawIterator` (`ReadTier::BlockCache`), storing resolved
/// values into `values[idx]` (packing present values into one `BytesMut` slab)
/// and returning how many entries of `order` were resolved before the first
/// `Incomplete` miss.
///
/// Adjacent keys in `order` are deduplicated, and dense runs adaptively step
/// forward with bounded `iter.next()` inside the already-pinned SST data block
/// while sparser batches back off exponentially to `iter.seek()`.
fn batch_get_resident_sorted_chunk(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    (database, cf): (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    keys: &[Bytes],
    order: &[usize],
    values: &mut [Option<Bytes>],
) -> Result<usize> {
    if order.is_empty() {
        return Ok(0);
    }
    let mut read_options = resident_read_options(snapshot);
    // Support caller-configured prefix extractors and hash-based memtables.
    read_options.set_total_order_seek(true);
    // Bound the iterator to the exclusive successor of the chunk's max physical
    // key so absent keys past this chunk never step into colder key families or
    // sibling `BackendNamespace`s sharing the same `DB`.
    let last_key = &keys[order[order.len() - 1]];
    let mut upper_bound = Vec::with_capacity(prefix.bytes.len() + last_key.len() + 1);
    upper_bound.extend_from_slice(&prefix.bytes);
    upper_bound.extend_from_slice(last_key);
    upper_bound.push(0);
    read_options.set_iterate_upper_bound(upper_bound);
    let mut iter = database.raw_iterator_cf_opt(cf, read_options);
    let prefix_len = prefix.bytes.len();
    let mut physical = Vec::with_capacity(prefix_len + 64);
    physical.extend_from_slice(&prefix.bytes);

    let mut slab = BytesMut::new();
    let mut present: Vec<(usize, usize, usize)> = Vec::new();
    let mut positioned = false;
    let mut next_cooldown = 0_u8;
    let mut next_backoff = RESIDENT_ITER_INITIAL_COOLDOWN;
    let mut pos = 0_usize;

    while pos < order.len() {
        let first_idx = order[pos];
        let key = &keys[first_idx];
        let mut group_end = pos + 1;
        while group_end < order.len() && keys[order[group_end]] == *key {
            group_end += 1;
        }

        physical.truncate(prefix_len);
        physical.extend_from_slice(key);

        if positioned && iter.key().is_some_and(|cur| cur >= physical.as_slice()) {
            // Iterator is already at or past `physical` from an earlier lookup.
        } else if positioned && next_cooldown == 0 {
            let mut steps = 0_usize;
            while steps < RESIDENT_ITER_MAX_NEXT_STEPS
                && iter.key().is_some_and(|cur| cur < physical.as_slice())
            {
                iter.next();
                steps += 1;
            }
            match iter.key() {
                Some(cur) if cur >= physical.as_slice() => {
                    next_backoff = RESIDENT_ITER_INITIAL_COOLDOWN;
                }
                Some(_) => {
                    next_cooldown = next_backoff;
                    next_backoff = next_backoff
                        .saturating_mul(2)
                        .min(RESIDENT_ITER_MAX_COOLDOWN);
                    iter.seek(&physical);
                }
                None => match iter.status() {
                    Ok(()) => {
                        // Clean EOF: every remaining sorted key is absent.
                        pos = order.len();
                        break;
                    }
                    Err(error) if error.kind() == RocksErrorKind::Incomplete => {
                        // Stepping forward crossed into an uncached intermediate
                        // block; seek directly to `physical` so an unrequested
                        // skipped block never aborts a resident target key.
                        next_cooldown = next_backoff;
                        next_backoff = next_backoff
                            .saturating_mul(2)
                            .min(RESIDENT_ITER_MAX_COOLDOWN);
                        iter.seek(&physical);
                    }
                    Err(error) => return Err(map_operation_error(error)),
                },
            }
        } else {
            next_cooldown = next_cooldown.saturating_sub(1);
            iter.seek(&physical);
            positioned = true;
        }

        match iter.item() {
            Some((found_key, found_val)) => {
                if found_key == physical.as_slice() {
                    if present.is_empty() {
                        present.reserve(order.len());
                    }
                    reserve_value_slab(&mut slab, order.len(), found_val.len());
                    let start = slab.len();
                    slab.extend_from_slice(found_val);
                    let end = slab.len();
                    for &idx in &order[pos..group_end] {
                        present.push((idx, start, end));
                    }
                }
                pos = group_end;
            }
            None => match iter.status() {
                Ok(()) => {
                    // Clean EOF: every remaining sorted key is absent.
                    pos = order.len();
                    break;
                }
                Err(error) if error.kind() == RocksErrorKind::Incomplete => break,
                Err(error) => return Err(map_operation_error(error)),
            },
        }
    }

    if !present.is_empty() {
        let frozen = slab.freeze();
        for (idx, start, end) in present {
            values[idx] = Some(frozen.slice(start..end));
        }
    }
    Ok(pos)
}

/// Scatters deduplicated native multi-get results back to caller positions,
/// packing all present values for the chunk into one contiguous `BytesMut` slab.
fn scatter_batch_values<V: AsRef<[u8]>>(
    values: &mut [Option<Bytes>],
    order: &[usize],
    groups: &[(usize, usize)],
    results: Vec<std::result::Result<Option<V>, RocksError>>,
) -> Result<()> {
    let mut resolved: Vec<Option<V>> = Vec::with_capacity(results.len());
    let mut total_bytes = 0_usize;
    for result in results {
        let value = result.map_err(map_operation_error)?;
        if let Some(slice) = value.as_ref() {
            total_bytes = total_bytes
                .checked_add(slice.as_ref().len())
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        resolved.push(value);
    }
    let mut slab = BytesMut::with_capacity(total_bytes);
    for (&(group_start, group_end), resolved) in groups.iter().zip(resolved) {
        let value = resolved.map(|slice| {
            slab.extend_from_slice(slice.as_ref());
            slab.split().freeze()
        });
        if let Some((&last, duplicates)) = order[group_start..group_end].split_last() {
            for &index in duplicates {
                values[index] = value.clone();
            }
            values[last] = value;
        }
    }
    Ok(())
}

/// Reads the keys indexed by already-sorted `order` from `snapshot` via RocksDB's
/// `batched_multi_get_cf_opt(sorted_input = true)` with pinned value slices,
/// deduplicating repeated keys and writing results directly into `values[idx]`.
///
/// Callers have already checked every logical key against the key-length limit
/// and sorted `order` by ascending `keys[idx]`.
fn batch_get_sorted_indices(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    (database, cf): (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    keys: &[Bytes],
    order: &[usize],
    values: &mut [Option<Bytes>],
) -> Result<()> {
    if order.is_empty() {
        return Ok(());
    }
    if order.len() == 1 {
        let idx = order[0];
        let physical_key = prefix.encode_key(&keys[idx])?;
        values[idx] = get(snapshot, &physical_key)?;
        return Ok(());
    }

    let chunk_capacity = order.len().min(MAX_BATCH_POINT_READS);
    let mut key_slab: Vec<u8> = Vec::new();
    let mut key_spans: Vec<(usize, usize)> = Vec::with_capacity(chunk_capacity);
    let mut groups: Vec<(usize, usize)> = Vec::with_capacity(chunk_capacity);
    let mut read_options = ReadOptions::default();
    read_options.set_snapshot(snapshot);

    let mut start = 0;
    while start < order.len() {
        key_slab.clear();
        key_spans.clear();
        groups.clear();
        let mut chunk_bytes = 0_usize;
        let mut scan = start;
        while scan < order.len() && groups.len() < MAX_BATCH_POINT_READS {
            let key = &keys[order[scan]];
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
        scatter_batch_values(
            values,
            order,
            &groups,
            database.batched_multi_get_cf_opt(cf, key_slices, true, &read_options),
        )?;
    }
    Ok(())
}

/// Reads `keys` from `snapshot` in sorted physical-key order via RocksDB's
/// `batched_multi_get_cf_opt(sorted_input = true)` with pinned value slices,
/// deduplicating repeated keys and mapping results back to caller order.
///
/// Callers have already checked every logical key against the key-length limit.
fn batch_get(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    db_cf: (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    keys: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    if keys.len() == 1 {
        let physical_key = prefix.encode_key(&keys[0])?;
        return Ok(vec![get(snapshot, &physical_key)?]);
    }
    // PhysicalPrefix prepends a constant prefix, so logical byte order matches
    // physical key order in RocksDB.
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&left, &right| keys[left].cmp(&keys[right]));

    let mut values = vec![None; keys.len()];
    batch_get_sorted_indices(snapshot, db_cf, prefix, keys, &order, &mut values)?;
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

/// Returns the end of the range in sorted, disjoint `clears` that contains
/// `key`, if any.
fn cleared_until<'c>(clears: &'c [KeyRange], key: &[u8]) -> Option<&'c [u8]> {
    let index = clears.partition_point(|range| range.end() <= key);
    clears
        .get(index)
        .filter(|range| range.start() <= key)
        .map(KeyRange::end)
}

/// Returns the value `write` leaves at its key over the committed `base`
/// value, or `None` when it deletes the key.
fn staged_value(write: &StagedWrite, base: Option<&[u8]>) -> Option<Bytes> {
    match write {
        StagedWrite::Put(value) => Some(value.clone()),
        StagedWrite::Delete => None,
        StagedWrite::Add(operands) => Some(fold_adds(base, operands)),
    }
}

/// Scans one non-empty physical range from `iterator`, whose bounds cover
/// `[range.start, range.end)`, merging the committed rows with `overlay`:
/// committed rows inside cleared ranges are skipped, and a staged write
/// replaces the committed row at its key, folding staged adds onto it.
///
/// Staged keys split the committed rows into runs that end at `stop`, the next
/// staged key or the range end, and each committed row is read with one
/// `item()` call. With the empty overlay this is the plain iterator scan plus
/// one predicted `clears` emptiness branch per row.
fn scan_range(
    iterator: &mut DBRawIteratorWithThreadMode<'_, DB>,
    prefix: &PhysicalPrefix,
    overlay: Overlay<'_>,
    range: &PhysicalRange,
    limits: ScanLimits,
    byte_limit: usize,
    spans: &mut Vec<(usize, usize)>,
) -> Result<ScanPage> {
    let page = ScanPageBuilder::new(ScanLimits {
        byte_limit,
        ..limits
    })?;
    spans.clear();
    iterator.seek(&range.start);
    let end = range.end.as_ref();
    let mut staged_writes = overlay
        .writes
        .range::<[u8], _>((Included(range.start.as_ref()), Excluded(end)));
    let mut staged = staged_writes.next();
    // Whether no live committed row remains in the range.
    let mut committed_done = false;

    // Pack all admitted key/value pairs for this page into one contiguous
    // BytesMut slab while uniquely owned, then freeze and split zero-copy.
    let mut slab = BytesMut::new();
    let mut total_bytes = 0_usize;
    let mut continued = false;
    'merge: loop {
        let stop = staged.map_or(end, |(key, _)| key.as_ref());
        // The staged write's value when it shadows the committed row at its
        // key; the iterator then still points at that row.
        let mut shadowing = None;
        if !committed_done {
            loop {
                let Some((key, value)) = iterator.item() else {
                    committed_done = true;
                    break;
                };
                if !overlay.clears.is_empty()
                    && let Some(clear_end) = cleared_until(overlay.clears, key)
                {
                    if clear_end >= end {
                        committed_done = true;
                        break;
                    }
                    iterator.seek(clear_end);
                    continue;
                }
                if key >= stop {
                    match staged {
                        Some((staged_key, write)) if key == staged_key.as_ref() => {
                            shadowing = Some(staged_value(write, Some(value)));
                        }
                        _ => committed_done = key >= end,
                    }
                    break;
                }
                if !admit_scan_item(
                    prefix,
                    key,
                    value,
                    limits,
                    byte_limit,
                    &mut slab,
                    spans,
                    &mut total_bytes,
                )? {
                    continued = true;
                    break 'merge;
                }
                iterator.next();
            }
        }
        let Some((staged_key, write)) = staged else {
            break;
        };
        staged = staged_writes.next();
        let value = match shadowing {
            Some(value) => {
                iterator.next();
                value
            }
            None => staged_value(write, None),
        };
        if let Some(value) = value
            && !admit_scan_item(
                prefix,
                staged_key,
                &value,
                limits,
                byte_limit,
                &mut slab,
                spans,
                &mut total_bytes,
            )?
        {
            continued = true;
            break;
        }
    }
    iterator.status().map_err(map_operation_error)?;
    finish_scan_page(page, slab, spans, continued, prefix.max_logical_key_bytes())
}

/// Appends one live row to the page slab, returning `false` when the item or
/// byte limit leaves it for the next page.
#[expect(
    clippy::too_many_arguments,
    reason = "internal slab packing helper shared by committed and staged rows of one scan"
)]
fn admit_scan_item(
    prefix: &PhysicalPrefix,
    physical_key: &[u8],
    value: &[u8],
    limits: ScanLimits,
    byte_limit: usize,
    slab: &mut BytesMut,
    spans: &mut Vec<(usize, usize)>,
    total_bytes: &mut usize,
) -> Result<bool> {
    let logical_key = prefix.decode_key(physical_key)?;
    if spans.len() >= limits.item_limit {
        return Ok(false);
    }
    let next_bytes = total_bytes
        .checked_add(logical_key.len())
        .and_then(|n| n.checked_add(value.len()))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    if !spans.is_empty() && next_bytes > byte_limit {
        return Ok(false);
    }
    slab.reserve(next_bytes - *total_bytes);
    slab.extend_from_slice(logical_key);
    slab.extend_from_slice(value);
    spans.push((logical_key.len(), value.len()));
    *total_bytes = next_bytes;
    Ok(true)
}

fn finish_scan_page(
    mut page: ScanPageBuilder,
    slab: BytesMut,
    spans: &[(usize, usize)],
    continued: bool,
    max_logical_key_bytes: usize,
) -> Result<ScanPage> {
    let mut frozen = slab.freeze();
    page.reserve(spans.len());
    for &(key_len, value_len) in spans {
        let key = frozen.split_to(key_len);
        let value = frozen.split_to(value_len);
        if !page.try_push(key, value)? {
            return Err(Error::new(ErrorKind::Backend));
        }
    }
    if continued {
        page.continued(max_logical_key_bytes)
    } else {
        Ok(page.terminal())
    }
}

/// Serves every range of one batched scan, merged with `overlay`, in sorted
/// physical-key order using one snapshot-bound RocksDB raw iterator,
/// deduplicating identical ranges.
fn batch_scan(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    prefix: &PhysicalPrefix,
    overlay: Overlay<'_>,
    ranges: &[PhysicalRange],
    limits: ScanLimits,
) -> Result<Vec<ScanPage>> {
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

    if !non_empty.is_empty() {
        non_empty.sort_unstable_by(|&left, &right| {
            ranges[left]
                .start
                .as_ref()
                .cmp(ranges[right].start.as_ref())
                .then_with(|| ranges[left].end.as_ref().cmp(ranges[right].end.as_ref()))
        });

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

            let page = scan_range(
                &mut iterator,
                prefix,
                overlay,
                range,
                limits,
                byte_limit,
                &mut spans,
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

    pages
        .into_iter()
        .map(|page| page.ok_or_else(|| Error::new(ErrorKind::Backend)))
        .collect()
}

pub(crate) fn map_operation_error(error: RocksError) -> Error {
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

pub(crate) fn map_commit_error(error: RocksError) -> Error {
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
    fn commit_ownership_linearizes_cancel_against_start() {
        let cancelled = CommitOwnership::waiting();
        cancelled.cancel();
        assert!(!cancelled.try_start());

        let started = CommitOwnership::waiting();
        assert!(started.try_start());
        started.cancel();
        assert!(started.is_cancelled());
    }

    #[test]
    fn group_publication_folds_adds_in_validation_order_into_plain_puts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut options = Options::default();
        options.create_if_missing(true);
        let db = open_database(&options, dir.path()).expect("open rocksdb");
        let cf = default_column_family(&db).expect("default column family");
        let u64_le = |value: u64| Bytes::copy_from_slice(&value.to_le_bytes());
        for (key, value) in [
            (&b"put"[..], u64_le(10)),
            (b"cleared", u64_le(7)),
            (b"deleted", u64_le(3)),
            (b"width", Bytes::from_static(&[0xff, 0x01])),
        ] {
            db.put_cf(cf, key, value).expect("seed");
        }
        db.flush().expect("flush seed");

        let payload = |clears: Vec<KeyRange>, writes: Vec<(&'static [u8], StagedWrite)>| {
            let has_adds = writes
                .iter()
                .any(|(_, op)| matches!(op, StagedWrite::Add(_)));
            CommitPayload::Batch {
                clears,
                writes: writes
                    .into_iter()
                    .map(|(key, op)| (Bytes::from_static(key), op))
                    .collect(),
                durable: true,
                has_adds,
            }
        };
        let add = |operand: Bytes| StagedWrite::Add(vec![operand]);
        // T1 adds, T2 puts / clears / deletes, T3 adds again, in one group.
        let group = CommitBatch {
            payloads: vec![
                payload(
                    Vec::new(),
                    vec![
                        (b"put", add(u64_le(1))),
                        (b"cleared", add(u64_le(1))),
                        (b"absent", add(u64_le(2))),
                        (b"width", add(Bytes::from_static(&[0x01]))),
                    ],
                ),
                payload(
                    vec![KeyRange::new(b"cleared".to_vec(), b"cleared\0".to_vec())],
                    vec![
                        (b"put", StagedWrite::Put(u64_le(100))),
                        (b"deleted", StagedWrite::Delete),
                    ],
                ),
                payload(
                    Vec::new(),
                    vec![
                        (b"put", add(u64_le(5))),
                        (b"cleared", add(u64_le(2))),
                        (b"deleted", add(u64_le(4))),
                        (b"absent", add(u64_le(3))),
                        (b"width", add(Bytes::from_static(&[0x01, 0x00, 0x00]))),
                    ],
                ),
            ],
            total_bytes: 1_024,
        };
        publish_group(&db, cf, group).expect("publish group");

        let expected: [(&[u8], Bytes); 5] = [
            (b"put", u64_le(105)),
            (b"cleared", u64_le(2)),
            (b"deleted", u64_le(4)),
            (b"absent", u64_le(5)),
            (b"width", Bytes::from_static(&[0x01, 0x00, 0x00])),
        ];
        // The database has no merge operator, so any merge operand would fail the reads.
        for phase in ["memtable", "compacted"] {
            if phase == "compacted" {
                db.flush().expect("flush");
                db.compact_range_cf(cf, None::<&[u8]>, None::<&[u8]>);
            }
            for (key, value) in &expected {
                assert_eq!(
                    db.get_cf(cf, key).expect("read").as_deref(),
                    Some(value.as_ref()),
                    "phase {phase}"
                );
            }
        }
    }

    /// The inline probe is truly memory-only: on a cold reopened database,
    /// with the block cache disabled or a small LRU, it serves a memtable key,
    /// stops at the first flushed key, and reads zero storage blocks, while
    /// the permit fallback's `MultiGet` does read them.
    #[test]
    fn memory_only_point_probe_reads_no_storage_blocks() {
        use rocksdb::perf::{PerfContext, PerfMetric, PerfStatsLevel, set_perf_stats};

        for small_cache in [false, true] {
            let dir = tempfile::tempdir().expect("tempdir");
            let mut options = Options::default();
            options.create_if_missing(true);
            let mut table = rocksdb::BlockBasedOptions::default();
            if small_cache {
                table.set_block_cache(&rocksdb::Cache::new_lru_cache(8 << 20));
            } else {
                table.disable_cache();
            }
            options.set_block_based_table_factory(&table);
            let prefix = PhysicalPrefix::new(&BackendNamespace::new("probe").expect("namespace"));
            let physical = |key: &[u8]| [prefix.bytes.as_ref(), key].concat();
            let flushed: Vec<Bytes> = (0..4_u8).map(|i| Bytes::from(vec![b'f', i])).collect();
            {
                let db = open_database(&options, dir.path()).expect("open rocksdb");
                for key in &flushed {
                    db.put(physical(key), b"v").expect("put");
                }
                db.flush().expect("flush");
            }
            // Reopen so no data block is cached.
            let db = open_database(&options, dir.path()).expect("reopen rocksdb");
            db.put(physical(b"resident"), b"r").expect("put resident");
            let cf = default_column_family(&db).expect("default column family");
            let snapshot = db.snapshot();
            let mut keys = flushed.clone();
            keys.insert(0, Bytes::from_static(b"resident"));

            set_perf_stats(PerfStatsLevel::EnableCount);
            let mut perf = PerfContext::default();
            perf.reset();
            let values = batch_get_resident(&snapshot, (&db, cf), &prefix, &keys).expect("probe");
            assert_eq!(perf.metric(PerfMetric::BlockReadCount), 0);
            // The probe serves the resident key and stops at the first flushed key.
            assert_eq!(values, vec![Some(Bytes::from_static(b"r"))]);
            // A non-resident batch costs a single probe, then falls back whole.
            perf.reset();
            let values =
                batch_get_resident(&snapshot, (&db, cf), &prefix, &flushed).expect("probe");
            assert!(values.is_empty());
            assert_eq!(perf.metric(PerfMetric::GetFromMemtableCount), 1);
            assert_eq!(perf.metric(PerfMetric::BlockReadCount), 0);

            perf.reset();
            let fetched = batch_get(&snapshot, (&db, cf), &prefix, &flushed).expect("fallback");
            assert!(perf.metric(PerfMetric::BlockReadCount) > 0);
            assert!(
                fetched
                    .iter()
                    .all(|value| value.as_deref() == Some(b"v".as_slice()))
            );
            set_perf_stats(PerfStatsLevel::Disable);
        }
    }

    /// Point reads first try a memory-only read and re-read what it cannot
    /// serve from storage. Without a block cache every flushed key needs
    /// storage IO, so mixed batches exercise both paths in one snapshot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn point_reads_fall_back_to_storage_for_non_resident_keys() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut options = Options::default();
        options.create_if_missing(true);
        let mut table = rocksdb::BlockBasedOptions::default();
        table.disable_cache();
        options.set_block_based_table_factory(&table);
        let db = open_database(&options, dir.path()).expect("open rocksdb");
        let backend = RocksDbBackend::new(
            db.clone(),
            BackendNamespace::new("tiered").expect("namespace"),
        );

        let mut seed = backend.begin_write().await.expect("begin flushed");
        seed.put(Bytes::from_static(b"flushed"), Bytes::from_static(b"f"))
            .await
            .expect("put flushed");
        seed.batch_mutate(vec![Mutation::Add {
            key: Bytes::from_static(b"counter"),
            operand: Bytes::copy_from_slice(&7_u64.to_le_bytes()),
        }])
        .await
        .expect("add counter");
        seed.commit().await.expect("commit flushed");
        db.flush().expect("flush");
        // A later add folds onto the flushed counter at group commit; its
        // folded value is memtable-resident and read inline.
        let mut seed = backend.begin_write().await.expect("begin resident");
        seed.put(Bytes::from_static(b"resident"), Bytes::from_static(b"r"))
            .await
            .expect("put resident");
        seed.batch_mutate(vec![Mutation::Add {
            key: Bytes::from_static(b"counter"),
            operand: Bytes::copy_from_slice(&5_u64.to_le_bytes()),
        }])
        .await
        .expect("add counter again");
        seed.commit().await.expect("commit resident");

        // Two memtable-resident keys form the inline prefix; the first flushed
        // key ends the probe, so the absent key and a duplicate of the flushed
        // key are read by the fallback.
        let keys = || {
            ["resident", "counter", "flushed", "absent", "flushed"]
                .map(|key| Bytes::from_static(key.as_bytes()))
                .to_vec()
        };
        let expected = vec![
            Some(Bytes::from_static(b"r")),
            Some(Bytes::copy_from_slice(&12_u64.to_le_bytes())),
            Some(Bytes::from_static(b"f")),
            None,
            Some(Bytes::from_static(b"f")),
        ];
        let prefix = PhysicalPrefix::new(&BackendNamespace::new("tiered").expect("namespace"));
        let cf = default_column_family(&db).expect("default column family");
        let resident = batch_get_resident(&db.snapshot(), (&*db, cf), &prefix, &keys())
            .expect("probe")
            .len();
        assert_eq!(resident, 2, "the probe serves the resident prefix only");
        let mut reader = backend.begin_read().await.expect("begin read");
        assert_eq!(reader.batch_get(keys()).await.expect("batch"), expected);
        for (key, value) in keys().into_iter().zip(&expected) {
            assert_eq!(&reader.get(key).await.expect("get"), value);
        }
        let mut writer = backend.begin_write().await.expect("begin write");
        assert_eq!(
            writer.batch_get(keys()).await.expect("write batch"),
            expected
        );
        writer
            .put(Bytes::from_static(b"absent"), Bytes::from_static(b"a"))
            .await
            .expect("stage");
        let mut overlaid = expected.clone();
        overlaid[3] = Some(Bytes::from_static(b"a"));
        assert_eq!(
            writer.batch_get(keys()).await.expect("overlay batch"),
            overlaid
        );
        assert_eq!(
            writer
                .get(Bytes::from_static(b"flushed"))
                .await
                .expect("overlay get"),
            expected[2]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn delete_range_and_adds_compose_across_flush_and_compaction() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut options = Options::default();
        options.create_if_missing(true);
        let db = open_database(&options, dir.path()).expect("open rocksdb");
        let backend = RocksDbBackend::new(
            db.clone(),
            BackendNamespace::new("range-add").expect("namespace"),
        );

        // Seed a key via Put + Add, flush into an SST.
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(
            Bytes::from_static(b"p/counter"),
            Bytes::copy_from_slice(&10_u64.to_le_bytes()),
        )
        .await
        .expect("put");
        seed.batch_mutate(vec![Mutation::Add {
            key: Bytes::from_static(b"p/counter"),
            operand: Bytes::copy_from_slice(&5_u64.to_le_bytes()),
        }])
        .await
        .expect("add");
        seed.commit().await.expect("commit seed");
        db.flush().expect("flush seed");

        // Clear range and add again in one transaction: RYW must see 3, not 18.
        let mut txn = backend.begin_write().await.expect("begin clear+add");
        txn.clear_range(&KeyRange::new(b"p/".to_vec(), b"p0".to_vec()))
            .await
            .expect("clear");
        assert_eq!(
            txn.get(Bytes::from_static(b"p/counter"))
                .await
                .expect("ryw cleared"),
            None
        );
        txn.batch_mutate(vec![Mutation::Add {
            key: Bytes::from_static(b"p/counter"),
            operand: Bytes::copy_from_slice(&3_u64.to_le_bytes()),
        }])
        .await
        .expect("add after clear");
        assert_eq!(
            txn.get(Bytes::from_static(b"p/counter"))
                .await
                .expect("ryw add after clear")
                .as_deref(),
            Some(3_u64.to_le_bytes().as_slice())
        );
        txn.commit().await.expect("commit clear+add");

        // Verify before and after flush + compaction.
        for phase in ["memtable", "flushed", "compacted"] {
            if phase == "flushed" {
                db.flush().expect("flush");
            } else if phase == "compacted" {
                db.compact_range(None::<&[u8]>, None::<&[u8]>);
            }
            let mut reader = backend.begin_read().await.expect("read");
            assert_eq!(
                reader
                    .get(Bytes::from_static(b"p/counter"))
                    .await
                    .expect("get")
                    .as_deref(),
                Some(3_u64.to_le_bytes().as_slice()),
                "mismatch in phase {phase}",
            );
            let page = reader
                .scan(
                    &KeyRange::new(b"p/".to_vec(), b"p0".to_vec()),
                    ScanLimits {
                        item_limit: 10,
                        byte_limit: 1024,
                    },
                )
                .await
                .expect("scan");
            assert_eq!(page.items().len(), 1, "scan len in phase {phase}");
            assert_eq!(
                page.items()[0].value().as_ref(),
                3_u64.to_le_bytes().as_slice(),
                "scan value in phase {phase}",
            );
        }

        // Clear range completely and confirm absent across compaction.
        let mut clear = backend.begin_write().await.expect("begin clear");
        clear
            .clear_range(&KeyRange::new(b"p/".to_vec(), b"p0".to_vec()))
            .await
            .expect("clear");
        clear.commit().await.expect("commit clear");
        db.flush().expect("flush clear");
        db.compact_range(None::<&[u8]>, None::<&[u8]>);
        let mut reader = backend.begin_read().await.expect("read cleared");
        assert_eq!(
            reader
                .get(Bytes::from_static(b"p/counter"))
                .await
                .expect("get cleared"),
            None
        );
        drop(reader);
        backend.shutdown().await;
    }

    /// Sorted `DBRawIterator` resident probing serves batches of 8..=1,024
    /// resident keys (including >256-key multi-chunk batches, unsorted order,
    /// duplicates, and absent keys) with zero storage block reads, and falls
    /// back cleanly to `MultiGet` without losing snapshot consistency when
    /// blocks are uncached.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sorted_resident_probe_handles_large_batches_duplicates_and_cold_fallback() {
        use rocksdb::perf::{PerfContext, PerfMetric, PerfStatsLevel, set_perf_stats};

        let dir = tempfile::tempdir().expect("tempdir");
        let make_options = || {
            let mut options = Options::default();
            options.create_if_missing(true);
            options.set_compression_type(rocksdb::DBCompressionType::None);
            let mut table = rocksdb::BlockBasedOptions::default();
            // Fresh block cache per open so reopen tests start genuinely cold.
            table.set_block_cache(&rocksdb::Cache::new_lru_cache(16 << 20));
            table.set_block_size(1024);
            options.set_block_based_table_factory(&table);
            options
        };
        let value_for = |i: u32| Bytes::from(format!("val-{i:05}-{}", "x".repeat(120)));

        let db = open_database(&make_options(), dir.path()).expect("open rocksdb");
        let backend = RocksDbBackend::new(
            db.clone(),
            BackendNamespace::new("sorted-probe").expect("namespace"),
        );

        // Write 700 keys (spanning >90 1 KiB SST data blocks) plus an empty value, then flush + compact.
        let mut writer = backend.begin_write().await.expect("begin seed");
        let total = 700_u32;
        for i in 0..total {
            writer
                .put(Bytes::from(format!("lc/{i:05}")), value_for(i))
                .await
                .expect("put");
        }
        writer
            .put(Bytes::from_static(b"lc/00255e"), Bytes::new())
            .await
            .expect("put empty val");
        writer.commit().await.expect("commit");
        db.flush().expect("flush");
        db.compact_range(None::<&[u8]>, None::<&[u8]>);
        drop(backend);
        drop(db);

        // Reopen with a brand-new cold block cache.
        let db = open_database(&make_options(), dir.path()).expect("reopen");
        let backend = RocksDbBackend::new(
            db.clone(),
            BackendNamespace::new("sorted-probe").expect("namespace"),
        );

        // Build an unsorted 606-key batch (> 256 chunk size) with duplicates
        // (including duplicates of keys[0] and duplicates straddling the
        // 256-key chunk boundary), an empty value, absent keys (including past
        // EOF), and verify exact results across cold/warm/partial paths.
        let mut keys = Vec::new();
        let mut expected = Vec::new();
        for step in (0..600_u32).rev() {
            keys.push(Bytes::from(format!("lc/{step:05}")));
            expected.push(Some(value_for(step)));
        }
        // Duplicate of keys[0], duplicate straddling the 256-key chunk boundary
        // (index 255 & 256 in sorted order), empty value, absent in-range, absent past EOF.
        keys.push(keys[0].clone());
        expected.push(expected[0].clone());
        keys.push(Bytes::from_static(b"lc/00255"));
        expected.push(Some(value_for(255)));
        keys.push(Bytes::from_static(b"lc/00255"));
        expected.push(Some(value_for(255)));
        keys.push(Bytes::from_static(b"lc/00255e"));
        expected.push(Some(Bytes::new()));
        keys.push(Bytes::from_static(b"lc/00042a"));
        expected.push(None);
        keys.push(Bytes::from_static(b"zz/past-eof"));
        expected.push(None);
        assert!(keys.len() > RESIDENT_PROBE_CHUNK_KEYS);
        assert!(keys.len() <= MAX_RESIDENT_PROBE_KEYS);

        // 1. Cold read falls back cleanly to MultiGet and populates the block cache.
        let mut cold = backend.begin_read().await.expect("begin cold");
        assert_eq!(
            cold.batch_get(keys.clone()).await.expect("cold batch"),
            expected
        );
        drop(cold);

        // 2. Direct sorted-chunk resident probe on the warm cache performs zero block reads.
        let prefix = PhysicalPrefix::new(&BackendNamespace::new("sorted-probe").expect("ns"));
        let cf = default_column_family(&db).expect("cf");
        let snap = db.snapshot();
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
        let mut probed = vec![None; keys.len()];
        set_perf_stats(PerfStatsLevel::EnableCount);
        let mut perf = PerfContext::default();
        perf.reset();
        let resolved =
            batch_get_resident_sorted_chunk(&snap, (&db, cf), &prefix, &keys, &order, &mut probed)
                .expect("warm sorted probe");
        let block_reads = perf.metric(PerfMetric::BlockReadCount);
        set_perf_stats(PerfStatsLevel::Disable);
        assert_eq!(resolved, order.len());
        assert_eq!(
            block_reads, 0,
            "warm sorted probe must perform zero block reads"
        );
        assert_eq!(probed, expected);

        // 3. Warm `batch_get` across multiple cooperative chunks, all-equal-to-key[0]
        //    (`order.is_empty()`), and > MAX_RESIDENT_PROBE_KEYS (1,025 keys).
        let mut warm = backend.begin_read().await.expect("begin warm");
        assert_eq!(
            warm.batch_get(keys.clone()).await.expect("warm batch"),
            expected
        );
        let all_same = vec![Bytes::from_static(b"lc/00010"); 12];
        assert_eq!(
            warm.batch_get(all_same).await.expect("all same"),
            vec![Some(value_for(10)); 12]
        );
        let over_cap: Vec<Bytes> = (0..1_025_u32)
            .map(|i| Bytes::from(format!("lc/{:05}", i % total)))
            .collect();
        let over_expected: Vec<Option<Bytes>> =
            (0..1_025_u32).map(|i| Some(value_for(i % total))).collect();
        assert_eq!(
            warm.batch_get(over_cap).await.expect("over cap"),
            over_expected
        );
        drop(warm);
        drop(snap);
        drop(backend);
        drop(db);

        // 4. Partial-chunk and mid-multi-chunk fallback: reopen with a fresh cold
        //    block cache, warm ONLY early SST data blocks (`lc/00000..00299`),
        //    leaving later SST blocks (`lc/00660..00699`) strictly uncached.
        let db = open_database(&make_options(), dir.path()).expect("reopen partial");
        let backend = RocksDbBackend::new(
            db.clone(),
            BackendNamespace::new("sorted-probe").expect("namespace"),
        );
        let mut warm_head = backend.begin_read().await.expect("warm head");
        for i in 0..300_u32 {
            assert_eq!(
                warm_head
                    .get(Bytes::from(format!("lc/{i:05}")))
                    .await
                    .expect("warm key"),
                Some(value_for(i))
            );
        }
        drop(warm_head);
        let cf_p = default_column_family(&db).expect("cf_p");
        let snap_p = db.snapshot();
        let partial_keys: Vec<Bytes> = [0_u32, 1, 2, 3, 4, 5, 695, 696, 697, 698, 699]
            .into_iter()
            .map(|i| Bytes::from(format!("lc/{i:05}")))
            .collect();
        let partial_ord: Vec<usize> = (0..partial_keys.len()).collect();
        let mut partial_out = vec![None; partial_keys.len()];
        set_perf_stats(PerfStatsLevel::EnableCount);
        let mut perf_p = PerfContext::default();
        perf_p.reset();
        let partial_resolved = batch_get_resident_sorted_chunk(
            &snap_p,
            (&db, cf_p),
            &prefix,
            &partial_keys,
            &partial_ord,
            &mut partial_out,
        )
        .expect("partial chunk probe");
        let partial_reads = perf_p.metric(PerfMetric::BlockReadCount);
        set_perf_stats(PerfStatsLevel::Disable);
        assert_eq!(
            partial_reads, 0,
            "partial probe must perform zero block reads"
        );
        assert!(
            partial_resolved > 0 && partial_resolved < partial_ord.len(),
            "expected partial resolution (got {partial_resolved}/{})",
            partial_ord.len()
        );
        // Multi-chunk batch (320 keys: chunk 0 = 256 warm keys, chunk 1 hits cold keys 660..699).
        let mut multi_keys: Vec<Bytes> = (0..280_u32)
            .map(|i| Bytes::from(format!("lc/{i:05}")))
            .collect();
        let mut multi_expected: Vec<Option<Bytes>> =
            (0..280_u32).map(|i| Some(value_for(i))).collect();
        for i in 660..700_u32 {
            multi_keys.push(Bytes::from(format!("lc/{i:05}")));
            multi_expected.push(Some(value_for(i)));
        }
        let mut r_partial = backend.begin_read().await.expect("r_partial");
        assert_eq!(
            r_partial
                .batch_get(multi_keys)
                .await
                .expect("mid-multi-chunk fallback"),
            multi_expected
        );
        drop(r_partial);
        drop(snap_p);

        // 5. With cache disabled, sorted resident probe stops with zero block reads
        //    and `batch_get` still returns exact values via fallback.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let mut no_cache_opts = Options::default();
        no_cache_opts.create_if_missing(true);
        let mut no_cache_table = rocksdb::BlockBasedOptions::default();
        no_cache_table.disable_cache();
        no_cache_opts.set_block_based_table_factory(&no_cache_table);
        {
            let db2 = open_database(&no_cache_opts, dir2.path()).expect("open2");
            let be2 = RocksDbBackend::new(db2, BackendNamespace::new("sorted-probe").expect("ns"));
            let mut w = be2.begin_write().await.expect("w");
            for i in 0..20_u32 {
                w.put(
                    Bytes::from(format!("k{i:02}")),
                    Bytes::from(format!("v{i:02}")),
                )
                .await
                .expect("put");
            }
            w.commit().await.expect("commit");
            be2.shutdown().await;
        }
        let db2 = open_database(&no_cache_opts, dir2.path()).expect("reopen2");
        db2.flush().expect("flush2");
        let be2 = RocksDbBackend::new(
            db2.clone(),
            BackendNamespace::new("sorted-probe").expect("ns"),
        );
        // Put one memtable key so keys[0] passes the 1-key pre-probe, forcing the
        // sorted iterator to encounter uncached flushed SST blocks.
        let mut w = be2.begin_write().await.expect("w mem");
        w.put(Bytes::from_static(b"a_mem"), Bytes::from_static(b"m"))
            .await
            .expect("put mem");
        w.commit().await.expect("commit mem");

        let mut mixed_keys = vec![Bytes::from_static(b"a_mem")];
        let mut mixed_expected = vec![Some(Bytes::from_static(b"m"))];
        for i in 0..12_u32 {
            mixed_keys.push(Bytes::from(format!("k{i:02}")));
            mixed_expected.push(Some(Bytes::from(format!("v{i:02}"))));
        }
        let cf2 = default_column_family(&db2).expect("cf2");
        let snap2 = db2.snapshot();
        let ord2: Vec<usize> = (0..mixed_keys.len()).collect();
        let mut out2 = vec![None; mixed_keys.len()];
        set_perf_stats(PerfStatsLevel::EnableCount);
        let mut perf2 = PerfContext::default();
        perf2.reset();
        let res2 = batch_get_resident_sorted_chunk(
            &snap2,
            (&db2, cf2),
            &prefix,
            &mixed_keys,
            &ord2,
            &mut out2,
        )
        .expect("no-cache probe");
        let reads2 = perf2.metric(PerfMetric::BlockReadCount);
        set_perf_stats(PerfStatsLevel::Disable);
        assert_eq!(reads2, 0, "cold sorted probe must perform zero block reads");
        assert!(
            res2 < ord2.len(),
            "cold flushed keys must stop the resident probe"
        );

        let mut r2 = be2.begin_read().await.expect("r2");
        assert_eq!(
            r2.batch_get(mixed_keys).await.expect("mixed fallback"),
            mixed_expected
        );
        drop(r2);
        drop(snap2);
        be2.shutdown().await;
        backend.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bulk_run_writer_rolls_multiple_ssts_enforces_order_and_cleans_up_on_drop() {
        use ktann::storage::backend::BulkRunWriter;

        let dir = tempfile::tempdir().expect("tempdir");
        let mut options = Options::default();
        options.create_if_missing(true);
        let db = open_database(&options, dir.path()).expect("open rocksdb");
        let mut backend =
            RocksDbBackend::new(db, BackendNamespace::new("bulk-roll").expect("namespace"));
        // Small roll target forces multiple SST files across a few KB of values.
        backend.set_bulk_sst_target_bytes(8 * 1024);

        let mut writer = backend
            .begin_bulk_run()
            .expect("begin")
            .expect("RocksDB supports bulk runs");
        let mut runs = Vec::new();
        let val = vec![0xAB_u8; 2_048];
        for i in 0..16_u32 {
            let k = format!("k/{i:04}");
            if let Some(run) = writer.push(k.as_bytes(), &val).expect("push") {
                runs.push(run);
            }
        }
        // Duplicate or out-of-order keys fail closed across roll boundaries.
        assert_eq!(
            writer.push(b"k/0015", &val).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            writer.push(b"k/0000", &val).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        if let Some(tail) = writer.finish().expect("finish") {
            runs.push(tail);
        }
        assert!(
            runs.len() >= 2,
            "expected multiple rolled SSTs, got {}",
            runs.len()
        );
        assert_eq!(runs.iter().map(BulkRun::len).sum::<usize>(), 16);

        // Ingest all but the last run; dropping the last run must unlink its staging file.
        let dropped_run = runs.pop().expect("at least one run");
        let dropped_path = dropped_run.path().to_path_buf();
        assert!(dropped_path.exists());
        drop(dropped_run);
        assert!(
            !dropped_path.exists(),
            "dropping an uningested run must remove its staging SST file"
        );

        let mut ingested_count = 0_usize;
        for run in &runs {
            let mut txn = backend.begin_write().await.expect("begin write");
            txn.ingest_bulk_run(run).await.expect("stage ingest");
            txn.commit().await.expect("commit ingest");
            assert!(
                !run.path().exists(),
                "move_files=true must unlink the staging path after ingest"
            );
            ingested_count += run.len();
        }
        let mut read = backend.begin_read().await.expect("begin read");
        for i in 0..ingested_count {
            let k = Bytes::from(format!("k/{i:04}"));
            assert_eq!(
                read.get(k).await.expect("get").as_deref(),
                Some(val.as_slice())
            );
        }
        // Empty writer finishes with `None` and creates no staging file.
        let empty = backend
            .begin_bulk_run()
            .expect("begin empty")
            .expect("bulk writer");
        assert!(empty.finish().expect("finish empty").is_none());

        drop(read);
        backend.shutdown().await;
    }
}
