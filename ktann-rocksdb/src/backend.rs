//! RocksDB mapping for KTANN's backend-neutral transactional KV seam.
//!
//! Each adapter instance isolates one [`BackendNamespace`] under the physical
//! prefix `00 "ktann-rocksdb" <len: u8> <namespace> <logical-key>` on plain
//! [`rocksdb::DB`]. Both [`RocksDbReadTxn`] and [`RocksDbWriteTxn`] capture an
//! immutable native snapshot directly without pinning a worker thread or
//! blocking permit across `.await` points. Point reads of at most 256 keys
//! (including the point half of a `batch_get_and_scan` that reads points
//! separately from scans) first run inline as per-key memory-only
//! `ReadTier::BlockCache` reads up to the first miss (batched `MultiGet` does
//! not honor that tier); the remaining keys, larger batches, scans, and group
//! commits acquire a [`BlockingPermit`] across one short synchronous native
//! call.
//!
//! [`RocksDbWriteTxn`] stages puts, deletes, adds, and range clears in an
//! in-memory read-your-writes overlay. Commit validates protected keys against
//! the adapter's [`ConflictTracker`] (covering point writes, cleared ranges,
//! and the covering ranges of sorted put runs) and publishes validated batches
//! through an async leader-follower group commit via one
//! `DB::write_opt(WriteBatch, write_options)`, using
//! `WriteBatch::delete_range_cf` for transactional range clears. The WAL is
//! always enabled and synced unless every commit in the group writes only
//! sorted put runs, which [`Backend::sync_commits`] makes durable later. The
//! group leader folds commutative adds into plain puts, so the database holds
//! no merge operands.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Bound::{Excluded, Included};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::{Bytes, BytesMut};
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::TransactionSize;
use ktann::storage::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation, MutationOp, PreparedMutation,
    ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn, add_le, add_le_assign,
    coalesce_range, sorted_ranges_contain,
};
use ktann::storage::keys::KeyRange;
use rocksdb::{
    ColumnFamily, ColumnFamilyDescriptor, DB, DBAccess, DBRawIteratorWithThreadMode,
    DEFAULT_COLUMN_FAMILY_NAME, Error as RocksError, ErrorKind as RocksErrorKind, Options,
    ReadOptions, ReadTier, SnapshotWithThreadMode, WriteBatch, WriteOptions,
};

use crate::blocking::BlockingPool;
use crate::config::RocksDbConfig;
use crate::conflicts::{CommitBatch, ConflictTracker, StartGate, WriterSnapshot};
use crate::observe;

pub use ktann::storage::backend::BackendNamespace;

const ROCKSDB_MAX_PHYSICAL_KEY_BYTES: usize = u32::MAX as usize;
const ROCKSDB_MAX_VALUE_BYTES: usize = u32::MAX as usize;
const DEFAULT_MAX_MUTATIONS: usize = 10_000;
const DEFAULT_MAX_MUTATION_BYTES: usize = 9_000_000;
const MAX_SCAN_PAGE_BYTES: usize = 4 << 20;
const MAX_BATCH_POINT_READS: usize = 1_024;
const PHYSICAL_PREFIX_HEADER: &[u8] = b"\0ktann-rocksdb";

/// Opens the database at `path` in the layout [`RocksDbBackend::new`] requires.
///
/// `options` configure both the database and its explicitly opened default
/// column family, whose handle `batched_multi_get_cf_opt` and
/// `delete_range_cf` need and which `DB::open` does not expose; column-family
/// settings such as the table factory and block cache therefore take effect.
///
/// It also forces `paranoid_checks`: a failed WAL write or sync must stop
/// writes (as a background error) until RocksDB recovers by flushing past that
/// WAL or the database reopens. Otherwise the failed group, reported as an
/// unknown outcome, could stay in the WAL and replay after later groups that
/// folded adds without it. It also forces `allow_mmap_writes` off, because
/// [`Backend::sync_commits`] syncs the WAL with `DB::flush_wal(true)`, which
/// RocksDB rejects with `NotSupported` for memory-mapped WAL files.
///
/// See the [crate example](crate#example).
///
/// # Errors
///
/// Returns RocksDB's error when the database cannot be opened.
pub fn open_database(
    options: &Options,
    path: impl AsRef<Path>,
) -> std::result::Result<DB, RocksError> {
    let mut options = options.clone();
    options.set_paranoid_checks(true);
    options.set_allow_mmap_writes(false);
    let default_cf = ColumnFamilyDescriptor::new(DEFAULT_COLUMN_FAMILY_NAME, options.clone());
    DB::open_cf_descriptors(&options, path, [default_cf])
}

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

/// One staged point mutation in a write transaction's read-your-writes overlay.
enum StagedWrite {
    Put(Bytes),
    Delete,
    /// Commutative adds on a key not shadowed by an earlier `Put`, `Delete`,
    /// or `ClearRange` in the same transaction.
    Add(Vec<Bytes>),
}

/// One write transaction's ordered mutations handed to group-commit publication.
pub(crate) struct CommitPayload {
    clears: Vec<KeyRange>,
    writes: BTreeMap<Bytes, StagedWrite>,
    /// Whether the commit must be durable before it is acknowledged. Only a
    /// commit whose writes are all sorted runs may skip its WAL sync.
    durable: bool,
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
/// The caller owns the database configuration and lifecycle. Multiple adapter
/// instances may share one database through [`Arc`] while binding different
/// Backend Namespaces. The adapter never performs internal transaction retries.
pub struct RocksDbBackend {
    database: Arc<DB>,
    namespace: BackendNamespace,
    prefix: PhysicalPrefix,
    config: RocksDbConfig,
    blocking: BlockingPool,
    conflicts: ConflictTracker<CommitPayload>,
}

impl RocksDbBackend {
    /// Constructs an adapter over `database` and one Backend Namespace.
    ///
    /// An owned [`DB`] or a shared `Arc<DB>` may be passed. Database options
    /// remain caller-owned; transaction commits always keep WAL enabled and
    /// request a synchronous WAL flush, except sorted-run-only commits, which
    /// [`Backend::sync_commits`] syncs.
    ///
    /// # Database requirements
    ///
    /// The database must use a comparator whose ordering and equality exactly
    /// match lexicographic byte ordering. Custom comparators with different
    /// semantics are unsupported because physical namespace isolation and
    /// ordered logical range scans depend on raw byte order.
    ///
    /// Open the database with [`open_database`]. It opens an explicit default
    /// column family handle — which `batched_multi_get_cf_opt` and
    /// `delete_range_cf` use and which `DB::open` and `open_default` do not
    /// expose. Do not enable RocksDB's
    /// row cache (`Options::set_row_cache`): RocksDB rejects `DeleteRange`
    /// with `NotSupported` whenever a row cache is configured.
    ///
    /// Every write to this adapter's Backend Namespace must go through this
    /// adapter instance, which validates commit conflicts in process.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` when the database has no default column
    /// family handle.
    pub fn new(database: impl Into<Arc<DB>>, namespace: BackendNamespace) -> Result<Self> {
        Self::with_config(database, namespace, RocksDbConfig::default())
    }

    /// Constructs an adapter with explicit process-local resource limits.
    ///
    /// The configured blocking limit bounds concurrent in-flight native RocksDB
    /// calls (snapshot reads and active group-commit syncs). Neither read nor
    /// write transactions hold blocking permits across `.await` points.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` when the database has no default column
    /// family handle; see [`RocksDbBackend::new`].
    pub fn with_config(
        database: impl Into<Arc<DB>>,
        namespace: BackendNamespace,
        config: RocksDbConfig,
    ) -> Result<Self> {
        let database = database.into();
        default_column_family(&database)?;
        let prefix = PhysicalPrefix::new(&namespace);
        let blocking = BlockingPool::new(config.blocking_resource_limit());
        Ok(Self {
            database,
            namespace,
            prefix,
            config,
            blocking,
            conflicts: ConflictTracker::default(),
        })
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

/// An atomic RocksDB write transaction with snapshot reads and read-your-writes.
///
/// Holds an immutable native snapshot plus an in-memory overlay of staged
/// mutations and cleared ranges. Point reads first run inline as memory-only
/// reads; reads that need storage IO, scans, and the group commit acquire a
/// blocking permit only across one synchronous native call.
pub struct RocksDbWriteTxn<'backend> {
    database: &'backend DB,
    default_cf: &'backend ColumnFamily,
    snapshot: SnapshotWithThreadMode<'backend, DB>,
    writer: WriterSnapshot<'backend, CommitPayload>,
    prefix: &'backend PhysicalPrefix,
    blocking: &'backend BlockingPool,
    conflicts: &'backend ConflictTracker<CommitPayload>,
    /// Physical keys whose later concurrent writes or clears abort this commit.
    protected: BTreeSet<Bytes>,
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
            database: &self.database,
            default_cf,
            snapshot,
            writer,
            prefix: &self.prefix,
            blocking: &self.blocking,
            conflicts: &self.conflicts,
            protected: BTreeSet::new(),
            writes: BTreeMap::new(),
            clears: Vec::new(),
            runs: Vec::new(),
            point_writes: false,
            size: TransactionSize::default(),
        })
    }
}

impl ReadOps for RocksDbReadTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let key = self.prefix.encode_key(&key)?;
        snapshot_get(
            &self.snapshot,
            (self.database, self.default_cf),
            self.blocking,
            &key,
        )
        .await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        snapshot_batch_get(
            &self.snapshot,
            (self.database, self.default_cf),
            self.prefix,
            self.blocking,
            &keys,
        )
        .await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        limits.validate()?;
        let range = self.prefix.encode_range(range)?;
        if range.start.as_ref() >= range.end.as_ref() {
            return empty_scan_page(limits);
        }
        let permit = self.blocking.acquire().await?;
        permit.run(|| scan(&self.snapshot, self.prefix, &range, limits))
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
        permit.run(|| batch_scan(&self.snapshot, self.prefix, &physical_ranges, limits))
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        snapshot_batch_get_and_scan(
            &self.snapshot,
            (self.database, self.default_cf),
            self.prefix,
            self.blocking,
            &keys,
            ranges,
            limits,
        )
        .await
    }
}

impl ReadTxn for RocksDbReadTxn<'_> {}

impl RocksDbWriteTxn<'_> {
    fn has_overlay(&self) -> bool {
        !self.writes.is_empty() || !self.clears.is_empty()
    }

    fn prepare(&self, mutation: Mutation) -> Result<PreparedMutation> {
        PreparedMutation::new(mutation, ROCKSDB_MAX_VALUE_BYTES, |key| {
            self.prefix.encode_key(key)
        })
    }

    /// Admits and stages `mutations` in order without classifying them as
    /// point writes; callers record whether they were.
    fn stage_batch(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        let (prepared, size) = PreparedMutation::batch(
            mutations,
            self.size,
            self.prefix.admission_budget(),
            |mutation| self.prepare(mutation),
        )?;
        self.size = size;
        for mutation in prepared {
            self.apply_prepared(mutation);
        }
        Ok(())
    }

    fn apply_prepared(&mut self, mutation: PreparedMutation) {
        let key = mutation.key().clone();
        match mutation.op() {
            MutationOp::Put(value) => {
                self.writes.insert(key, StagedWrite::Put(value.clone()));
            }
            MutationOp::Delete => {
                self.writes.insert(key, StagedWrite::Delete);
            }
            MutationOp::Add(operand) => {
                if let Some(existing) = self.writes.get_mut(&key) {
                    match existing {
                        StagedWrite::Put(value) => {
                            *value = add_le(Some(value.as_ref()), operand);
                        }
                        StagedWrite::Delete => {
                            *existing = StagedWrite::Put(add_le(None, operand));
                        }
                        StagedWrite::Add(operands) => {
                            operands.push(operand.clone());
                        }
                    }
                } else if sorted_ranges_contain(&self.clears, &key) {
                    self.writes
                        .insert(key, StagedWrite::Put(add_le(None, operand)));
                } else {
                    self.writes
                        .insert(key, StagedWrite::Add(vec![operand.clone()]));
                }
            }
        }
    }
}

impl ReadOps for RocksDbWriteTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        let physical = self.prefix.encode_key(&key)?;
        if !self.has_overlay() {
            return snapshot_get(
                &self.snapshot,
                (self.database, self.default_cf),
                self.blocking,
                &physical,
            )
            .await;
        }
        match self.writes.get(&physical) {
            Some(StagedWrite::Put(value)) => Ok(Some(value.clone())),
            Some(StagedWrite::Delete) => Ok(None),
            Some(StagedWrite::Add(operands)) => {
                let base = snapshot_get(
                    &self.snapshot,
                    (self.database, self.default_cf),
                    self.blocking,
                    &physical,
                )
                .await?;
                Ok(Some(fold_adds(base.as_deref(), operands)))
            }
            None => {
                if sorted_ranges_contain(&self.clears, &physical) {
                    return Ok(None);
                }
                snapshot_get(
                    &self.snapshot,
                    (self.database, self.default_cf),
                    self.blocking,
                    &physical,
                )
                .await
            }
        }
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for key in &keys {
            self.prefix.check_key_len(key)?;
        }
        if !self.has_overlay() {
            return snapshot_batch_get(
                &self.snapshot,
                (self.database, self.default_cf),
                self.prefix,
                self.blocking,
                &keys,
            )
            .await;
        }

        let mut values: Vec<Option<Bytes>> = vec![None; keys.len()];
        let mut snapshot_indices: Vec<(usize, Option<Bytes>)> = Vec::new();
        let mut snapshot_keys: Vec<Bytes> = Vec::new();

        for (index, logical_key) in keys.into_iter().enumerate() {
            let physical = self.prefix.encode_key(&logical_key)?;
            match self.writes.get(&physical) {
                Some(StagedWrite::Put(value)) => values[index] = Some(value.clone()),
                Some(StagedWrite::Delete) => {}
                Some(StagedWrite::Add(_)) => {
                    snapshot_indices.push((index, Some(physical)));
                    snapshot_keys.push(logical_key);
                }
                None => {
                    if !sorted_ranges_contain(&self.clears, &physical) {
                        snapshot_indices.push((index, None));
                        snapshot_keys.push(logical_key);
                    }
                }
            }
        }

        if !snapshot_keys.is_empty() {
            let fetched = snapshot_batch_get(
                &self.snapshot,
                (self.database, self.default_cf),
                self.prefix,
                self.blocking,
                &snapshot_keys,
            )
            .await?;
            for ((index, add_physical), base) in snapshot_indices.into_iter().zip(fetched) {
                values[index] = match add_physical {
                    Some(physical) => {
                        let Some(StagedWrite::Add(operands)) = self.writes.get(&physical) else {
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
        limits.validate()?;
        let range = self.prefix.encode_range(range)?;
        if range.start.as_ref() >= range.end.as_ref() {
            return empty_scan_page(limits);
        }
        let permit = self.blocking.acquire().await?;
        if !self.has_overlay() {
            return permit.run(|| scan(&self.snapshot, self.prefix, &range, limits));
        }
        permit.run(|| {
            scan_with_overlay(
                &self.snapshot,
                self.prefix,
                &self.writes,
                &self.clears,
                &range,
                limits,
            )
        })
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
        if !self.has_overlay() {
            return permit
                .run(|| batch_scan(&self.snapshot, self.prefix, &physical_ranges, limits));
        }
        permit.run(|| {
            batch_scan_with_overlay(
                &self.snapshot,
                self.prefix,
                &self.writes,
                &self.clears,
                &physical_ranges,
                limits,
            )
        })
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        if self.has_overlay() {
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
            return Ok((values, pages));
        }
        snapshot_batch_get_and_scan(
            &self.snapshot,
            (self.database, self.default_cf),
            self.prefix,
            self.blocking,
            &keys,
            ranges,
            limits,
        )
        .await
    }
}

/// Runs `batch_get` and `batch_scan` against one plain RocksDB snapshot under
/// a single [`BlockingPool`] permit.
async fn snapshot_batch_get_and_scan(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    db_cf: (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    blocking: &BlockingPool,
    keys: &[Bytes],
    ranges: &[KeyRange],
    limits: ScanLimits,
) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
    for key in keys {
        prefix.check_key_len(key)?;
    }
    match prepare_batch_scan_ranges(prefix, ranges, limits)? {
        PreparedBatchScan::Immediate(pages) => {
            if keys.is_empty() {
                return Ok((Vec::new(), pages));
            }
            let values = snapshot_batch_get(snapshot, db_cf, prefix, blocking, keys).await?;
            Ok((values, pages))
        }
        PreparedBatchScan::Execute(physical_ranges) => {
            let permit = blocking.acquire().await?;
            permit.run(|| {
                let values = if keys.is_empty() {
                    Vec::new()
                } else {
                    batch_get(snapshot, db_cf, prefix, keys)?
                };
                let pages = batch_scan(snapshot, prefix, &physical_ranges, limits)?;
                Ok((values, pages))
            })
        }
    }
}

impl WriteTxn for RocksDbWriteTxn<'_> {
    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        let physical = keys
            .iter()
            .map(|key| self.prefix.encode_key(key))
            .collect::<Result<Vec<_>>>()?;
        self.protected.extend(physical);
        Ok(())
    }

    async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
        let mutation = self.prepare(Mutation::Put { key, value })?;
        let charge =
            self.size
                .with_charge(1, mutation.charged_bytes()?, self.prefix.admission_budget())?;
        self.size = charge;
        self.apply_prepared(mutation);
        self.point_writes = true;
        Ok(())
    }

    async fn delete(&mut self, key: Bytes) -> Result<()> {
        let mutation = self.prepare(Mutation::Delete { key })?;
        let charge =
            self.size
                .with_charge(1, mutation.charged_bytes()?, self.prefix.admission_budget())?;
        self.size = charge;
        self.apply_prepared(mutation);
        self.point_writes = true;
        Ok(())
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        if !mutations.is_empty() {
            self.stage_batch(mutations)?;
            self.point_writes = true;
        }
        Ok(())
    }

    async fn put_sorted_run(&mut self, kvs: Vec<(Bytes, Bytes)>) -> Result<()> {
        let (Some((first, _)), Some((last, _))) = (kvs.first(), kvs.last()) else {
            return Ok(());
        };
        if !kvs.is_sorted_by(|left, right| left.0 < right.0) {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        // The prefix encoding preserves order, so the physical run spans
        // `[encode(first), successor(encode(last)))`.
        let start = self.prefix.encode_key(first)?.to_vec();
        let mut end = self.prefix.encode_key(last)?.to_vec();
        end.push(0);
        self.stage_batch(
            kvs.into_iter()
                .map(|(key, value)| Mutation::Put { key, value })
                .collect(),
        )?;
        self.runs = coalesce_range(&self.runs, &KeyRange::new(start, end));
        Ok(())
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.start() >= range.end() {
            return Ok(());
        }
        let physical = self.prefix.encode_range(range)?;
        let bytes = physical
            .start
            .len()
            .checked_add(physical.end.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.size = self
            .size
            .with_charge(1, bytes, self.prefix.admission_budget())?;
        self.writes.retain(|key, _| {
            key.as_ref() < physical.start.as_ref() || key.as_ref() >= physical.end.as_ref()
        });
        let phys_range = KeyRange::new(physical.start.to_vec(), physical.end.to_vec());
        self.clears = coalesce_range(&self.clears, &phys_range);
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        let ownership = CommitOwnership::waiting();
        // Keys inside a sorted run are covered by the run's range evidence.
        let written: BTreeSet<Bytes> = self
            .writes
            .keys()
            .filter(|key| !sorted_ranges_contain(&self.runs, key))
            .cloned()
            .collect();
        // Durability follows what was staged, not the conflict evidence: a
        // point write inside a run's range is absent from `written` but still
        // needs a synced commit.
        let durable = self.point_writes || !self.clears.is_empty();
        let mut ranges = self.clears.clone();
        ranges.extend(self.runs);
        let payload = CommitPayload {
            clears: self.clears,
            writes: self.writes,
            durable,
        };

        let database = self.database;
        let default_cf = self.default_cf;
        let blocking = self.blocking;
        drop(self.snapshot);

        let result = self
            .conflicts
            .commit(
                self.writer,
                self.protected,
                written,
                ranges,
                self.size.bytes(),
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

/// Builds one native `WriteBatch` from an ordered commit group and publishes it
/// with the WAL enabled, syncing it unless every commit is a sorted-run-only
/// commit, whose durability [`Backend::sync_commits`] provides later.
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
    let mut write_options = WriteOptions::default();
    write_options.set_sync(group.payloads.iter().any(|payload| payload.durable));
    // Only keys some commit in this group adds to need their latest value.
    let added: BTreeSet<Bytes> = group
        .payloads
        .iter()
        .flat_map(|payload| &payload.writes)
        .filter(|(_, op)| matches!(op, StagedWrite::Add(_)))
        .map(|(key, _)| key.clone())
        .collect();
    // This group's latest value (`None` = deleted) of each added key it wrote,
    // and every range it cleared so far.
    let mut latest: BTreeMap<Bytes, Option<Bytes>> = BTreeMap::new();
    let mut cleared: Vec<KeyRange> = Vec::new();
    let mut batch = WriteBatch::with_capacity_bytes(group.total_bytes);
    for payload in group.payloads {
        for range in payload.clears {
            batch.delete_range_cf(default_cf, range.start(), range.end());
            if !added.is_empty() {
                latest.retain(|key, _| {
                    !(range.start() <= key.as_ref() && key.as_ref() < range.end())
                });
                cleared = coalesce_range(&cleared, &range);
            }
        }
        for (key, op) in payload.writes {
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

/// Folds `Add` operands in order on top of `base` (absent reads as zero) using `add_le_assign`.
fn fold_adds(base: Option<&[u8]>, operands: &[Bytes]) -> Bytes {
    let mut iter = operands.iter();
    let Some(first) = iter.next() else {
        return base.map(Bytes::copy_from_slice).unwrap_or_default();
    };
    let mut sum = Vec::with_capacity(first.len());
    if let Some(existing) = base {
        sum.extend_from_slice(&existing[..existing.len().min(first.len())]);
    }
    add_le_assign(&mut sum, first);
    for operand in iter {
        add_le_assign(&mut sum, operand);
    }
    Bytes::from(sum)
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

fn get<D: DBAccess>(snapshot: &SnapshotWithThreadMode<'_, D>, key: &[u8]) -> Result<Option<Bytes>> {
    snapshot
        .get_pinned(key)
        .map(|value| value.map(|slice| Bytes::copy_from_slice(&slice)))
        .map_err(map_operation_error)
}

/// Reads physical `key` at RocksDB's memory-only `ReadTier::BlockCache`
/// through `read_options` (which carry it and the snapshot); `Ok(None)` means
/// the read would need storage IO.
///
/// Only single-key reads honor this tier: in the pinned RocksDB, batched
/// `MultiGet` still reads uncached first data blocks from storage.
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

/// Probes `keys` in caller order with memory-only point reads and returns the
/// values of the longest prefix resident in the memtable or block cache. The
/// first key that would need storage IO ends the probe, so a mostly
/// non-resident batch costs one probe before the blocking fallback reads it.
fn batch_get_resident(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    db_cf: (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    keys: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    let read_options = resident_read_options(snapshot);
    let mut physical = Vec::with_capacity(prefix.bytes.len() + 64);
    let mut values = Vec::with_capacity(keys.len());
    for key in keys {
        physical.clear();
        physical.extend_from_slice(&prefix.bytes);
        physical.extend_from_slice(key);
        match get_resident(db_cf, &read_options, &physical)? {
            Some(value) => values.push(value),
            None => break,
        }
    }
    Ok(values)
}

/// Reads one physical key from `snapshot`, inline when it is resident in the
/// memtable or block cache and otherwise under a blocking permit.
///
/// The memory-only read never performs storage IO, so it runs on the async
/// worker without a permit or a `block_in_place` worker hand-off. A key it
/// cannot serve is re-read with `ReadTier::All` from the same snapshot, so
/// the result equals a single blocking read.
async fn snapshot_get(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    db_cf: (&DB, &ColumnFamily),
    blocking: &BlockingPool,
    key: &[u8],
) -> Result<Option<Bytes>> {
    let read_options = resident_read_options(snapshot);
    if let Some(value) = blocking.run_resident(|| get_resident(db_cf, &read_options, key))? {
        return Ok(value);
    }
    let permit = blocking.acquire().await?;
    permit.run(|| get(snapshot, key))
}

/// Largest batch probed inline. Per-key memory-only reads cost about 1.5x the
/// CPU of one `MultiGet` and run without yielding on an async worker, so
/// larger batches go straight to the blocking `MultiGet`. The cap still covers
/// a default-beam metadata wave (about 200 `LeafCounter` keys), the batch the
/// inline probe exists for.
const MAX_RESIDENT_PROBE_KEYS: usize = 256;

/// Reads `keys` from `snapshot`: a batch of at most `MAX_RESIDENT_PROBE_KEYS`
/// keys is first probed inline with per-key memory-only reads (see
/// [`snapshot_get`]) until the first key that needs storage IO; every key not
/// served by the probe is read with `MultiGet` under one blocking permit.
/// Results are in caller order.
async fn snapshot_batch_get(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    db_cf: (&DB, &ColumnFamily),
    prefix: &PhysicalPrefix,
    blocking: &BlockingPool,
    keys: &[Bytes],
) -> Result<Vec<Option<Bytes>>> {
    let mut values = if keys.len() <= MAX_RESIDENT_PROBE_KEYS {
        blocking.run_resident(|| batch_get_resident(snapshot, db_cf, prefix, keys))?
    } else {
        Vec::new()
    };
    if values.len() == keys.len() {
        return Ok(values);
    }
    let rest = &keys[values.len()..];
    let permit = blocking.acquire().await?;
    values.extend(permit.run(|| batch_get(snapshot, db_cf, prefix, rest))?);
    Ok(values)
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

/// Reads `keys` from `snapshot` in sorted physical-key order via RocksDB's
/// `batched_multi_get_cf_opt(sorted_input = true)` with pinned value slices,
/// deduplicating repeated keys and mapping results back to caller order.
///
/// Callers have already checked every logical key against the key-length limit.
fn batch_get(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    (database, cf): (&DB, &ColumnFamily),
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
    let chunk_capacity = keys.len().min(MAX_BATCH_POINT_READS);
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
            &mut values,
            &order,
            &groups,
            database.batched_multi_get_cf_opt(cf, key_slices, true, &read_options),
            |slice| Bytes::copy_from_slice(&slice),
        )?;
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

/// Scans one non-empty physical range; callers have validated `limits`.
fn scan<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
    range: &PhysicalRange,
    limits: ScanLimits,
) -> Result<ScanPage> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    let mut read_options = ReadOptions::default();
    read_options.set_iterate_lower_bound(range.start.to_vec());
    read_options.set_iterate_upper_bound(range.end.to_vec());
    read_options.set_total_order_seek(true);
    let mut iterator = snapshot.raw_iterator_opt(read_options);
    let mut spans = Vec::new();
    scan_range_with_iterator(&mut iterator, prefix, range, limits, byte_limit, &mut spans)
}

/// Scans one non-empty half-open physical range using an already-open RocksDB
/// iterator whose bounds cover `[range.start, range.end)`.
fn scan_range_with_iterator<D: DBAccess>(
    iterator: &mut DBRawIteratorWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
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

    // Pack all admitted key/value pairs for this page into one contiguous
    // BytesMut slab while uniquely owned, then freeze and split zero-copy.
    let mut slab = BytesMut::new();
    let mut total_bytes = 0_usize;
    let mut continued = false;
    while let Some((physical_key, value)) = iterator.item() {
        if physical_key >= range.end.as_ref() {
            break;
        }
        if !admit_scan_item(
            prefix,
            physical_key,
            value,
            limits,
            byte_limit,
            &mut slab,
            spans,
            &mut total_bytes,
        )? {
            continued = true;
            break;
        }
        iterator.next();
    }
    iterator.status().map_err(map_operation_error)?;
    finish_scan_page(page, slab, spans, continued, prefix.max_logical_key_bytes())
}

/// Advances `iterator` past any sorted disjoint cleared range inside `[_, range_end)`.
/// Returns `true` when the iterator has no remaining live snapshot keys before `range_end`.
fn skip_cleared<D: DBAccess>(
    iterator: &mut DBRawIteratorWithThreadMode<'_, D>,
    clears: &[KeyRange],
    range_end: &[u8],
) -> bool {
    if clears.is_empty() {
        return iterator.item().is_none_or(|(key, _)| key >= range_end);
    }
    loop {
        let Some((key, _)) = iterator.item() else {
            return true;
        };
        if key >= range_end {
            return true;
        }
        let index = clears.partition_point(|range| range.end() <= key);
        if index < clears.len() && clears[index].start() <= key {
            let clear_end = clears[index].end();
            if clear_end >= range_end {
                return true;
            }
            iterator.seek(clear_end);
        } else {
            return false;
        }
    }
}

/// Scans one non-empty physical range merging the RocksDB snapshot iterator with
/// a write transaction's in-memory overlay (`writes` and `clears`).
fn scan_with_overlay(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    prefix: &PhysicalPrefix,
    writes: &BTreeMap<Bytes, StagedWrite>,
    clears: &[KeyRange],
    range: &PhysicalRange,
    limits: ScanLimits,
) -> Result<ScanPage> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    let mut read_options = ReadOptions::default();
    read_options.set_iterate_lower_bound(range.start.to_vec());
    read_options.set_iterate_upper_bound(range.end.to_vec());
    read_options.set_total_order_seek(true);
    let mut iterator = snapshot.raw_iterator_opt(read_options);
    let mut spans = Vec::new();
    scan_range_with_overlay(
        &mut iterator,
        prefix,
        writes,
        clears,
        range,
        limits,
        byte_limit,
        &mut spans,
    )
}

/// Merge-joins one range from `iterator` (skipping `clears`) and `writes`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sharing one iterator and scratch buffer across batch_scan legs"
)]
fn scan_range_with_overlay(
    iterator: &mut DBRawIteratorWithThreadMode<'_, DB>,
    prefix: &PhysicalPrefix,
    writes: &BTreeMap<Bytes, StagedWrite>,
    clears: &[KeyRange],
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
    let mut iter_done = skip_cleared(iterator, clears, range.end.as_ref());
    let mut overlay = writes
        .range::<[u8], _>((Included(range.start.as_ref()), Excluded(range.end.as_ref())))
        .peekable();

    let mut slab = BytesMut::new();
    let mut total_bytes = 0_usize;
    let mut continued = false;

    loop {
        let db_key = if iter_done {
            None
        } else {
            iterator.item().map(|(k, _)| k)
        };
        let ov_key = overlay.peek().map(|(k, _)| k.as_ref());

        // Resolve the next live (physical_key, value) pair in ascending order.
        let (physical_key, owned_value, borrowed_value): (&[u8], Option<Bytes>, Option<&[u8]>) =
            match (db_key, ov_key) {
                (None, None) => break,
                (Some(_), None) => {
                    let (dk, dv) = iterator.item().expect("checked above");
                    if !admit_scan_item(
                        prefix,
                        dk,
                        dv,
                        limits,
                        byte_limit,
                        &mut slab,
                        spans,
                        &mut total_bytes,
                    )? {
                        continued = true;
                        break;
                    }
                    iterator.next();
                    iter_done = skip_cleared(iterator, clears, range.end.as_ref());
                    continue;
                }
                (Some(dk), Some(ok)) if dk < ok => {
                    let (dk, dv) = iterator.item().expect("checked above");
                    if !admit_scan_item(
                        prefix,
                        dk,
                        dv,
                        limits,
                        byte_limit,
                        &mut slab,
                        spans,
                        &mut total_bytes,
                    )? {
                        continued = true;
                        break;
                    }
                    iterator.next();
                    iter_done = skip_cleared(iterator, clears, range.end.as_ref());
                    continue;
                }
                (Some(dk), Some(ok)) if dk == ok => {
                    let (_, dv) = iterator.item().expect("checked above");
                    let (ov_k, op) = overlay.next().expect("peeked above");
                    let resolved = match op {
                        StagedWrite::Put(v) => Some((ov_k.as_ref(), None, Some(v.as_ref()))),
                        StagedWrite::Delete => None,
                        StagedWrite::Add(ops) => {
                            let summed = fold_adds(Some(dv), ops);
                            Some((ov_k.as_ref(), Some(summed), None))
                        }
                    };
                    iterator.next();
                    iter_done = skip_cleared(iterator, clears, range.end.as_ref());
                    match resolved {
                        Some(item) => item,
                        None => continue,
                    }
                }
                (_, Some(_)) => {
                    let (ov_k, op) = overlay.next().expect("peeked above");
                    match op {
                        StagedWrite::Put(v) => (ov_k.as_ref(), None, Some(v.as_ref())),
                        StagedWrite::Delete => continue,
                        StagedWrite::Add(ops) => {
                            let summed = fold_adds(None, ops);
                            (ov_k.as_ref(), Some(summed), None)
                        }
                    }
                }
            };

        let value_slice = owned_value
            .as_deref()
            .or(borrowed_value)
            .expect("resolved live item has value");
        if !admit_scan_item(
            prefix,
            physical_key,
            value_slice,
            limits,
            byte_limit,
            &mut slab,
            spans,
            &mut total_bytes,
        )? {
            continued = true;
            break;
        }
    }

    iterator.status().map_err(map_operation_error)?;
    finish_scan_page(page, slab, spans, continued, prefix.max_logical_key_bytes())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal slab packing helper shared by overlay scan branches"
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

/// Serves every range of one batched scan in sorted physical-key order using
/// one snapshot-bound RocksDB raw iterator, deduplicating identical ranges.
fn batch_scan<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    prefix: &PhysicalPrefix,
    ranges: &[PhysicalRange],
    limits: ScanLimits,
) -> Result<Vec<ScanPage>> {
    batch_scan_with(
        snapshot,
        ranges,
        limits,
        |iterator, range, byte_limit, spans| {
            scan_range_with_iterator(iterator, prefix, range, limits, byte_limit, spans)
        },
    )
}

/// Serves one batched scan with read-your-writes overlay merging over one shared iterator.
fn batch_scan_with_overlay(
    snapshot: &SnapshotWithThreadMode<'_, DB>,
    prefix: &PhysicalPrefix,
    writes: &BTreeMap<Bytes, StagedWrite>,
    clears: &[KeyRange],
    ranges: &[PhysicalRange],
    limits: ScanLimits,
) -> Result<Vec<ScanPage>> {
    batch_scan_with(
        snapshot,
        ranges,
        limits,
        |iterator, range, byte_limit, spans| {
            scan_range_with_overlay(
                iterator, prefix, writes, clears, range, limits, byte_limit, spans,
            )
        },
    )
}

fn batch_scan_with<D: DBAccess>(
    snapshot: &SnapshotWithThreadMode<'_, D>,
    ranges: &[PhysicalRange],
    limits: ScanLimits,
    mut scan_one: impl FnMut(
        &mut DBRawIteratorWithThreadMode<'_, D>,
        &PhysicalRange,
        usize,
        &mut Vec<(usize, usize)>,
    ) -> Result<ScanPage>,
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

            let page = scan_one(&mut iterator, range, byte_limit, &mut spans)?;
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

        let payload =
            |clears: Vec<KeyRange>, writes: Vec<(&'static [u8], StagedWrite)>| CommitPayload {
                clears,
                writes: writes
                    .into_iter()
                    .map(|(key, op)| (Bytes::from_static(key), op))
                    .collect(),
                durable: true,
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
        let db = Arc::new(open_database(&options, dir.path()).expect("open rocksdb"));
        let backend = RocksDbBackend::new(
            Arc::clone(&db),
            BackendNamespace::new("tiered").expect("namespace"),
        )
        .expect("backend");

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
        let db = Arc::new(open_database(&options, dir.path()).expect("open rocksdb"));
        let backend = RocksDbBackend::new(
            Arc::clone(&db),
            BackendNamespace::new("range-add").expect("namespace"),
        )
        .expect("backend");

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
}
