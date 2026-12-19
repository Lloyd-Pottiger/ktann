//! Out-of-band RocksDB SST staging and atomic file ingestion for Bulk Build.
//!
//! [`RocksDbBulkRunWriter`] streams strictly ascending logical `(key, value)`
//! pairs directly into `rocksdb::SstFileWriter` files inside a staging
//! subdirectory of the database path (`<db_path>/.ktann-sst-staging/`), rolling
//! a finished [`RocksDbBulkRun`] at [`DEFAULT_SST_TARGET_BYTES`] (`64 MiB`).
//! Keeping staging files on the same filesystem as the database allows
//! `DB::ingest_external_file_cf_opts` with `move_files = true` to hard-link and
//! unlink without copying bytes.
//!
//! Finished runs are ingested atomically through [`crate::conflicts::ConflictTracker`]
//! after fence validation (`IndexManifest`, `BuildState`, `UnitAttempt`),
//! preserving snapshot consistency (`snapshot_consistency = true`), retry-clear
//! shadowing (`allow_blocking_flush = true`, `allow_global_seqno = true`),
//! range conflict evidence, and crash durability (`SstFileWriter::finish` syncs
//! the SST, `Prepare` syncs the directory, and `LogAndApply` syncs `MANIFEST`).
//! Dropping an uningested run unlinks its staging file, and [`sweep_staging_dir`]
//! removes any process-crash leftovers when [`crate::open_database`] acquires
//! the RocksDB lock.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::backend::{BulkRun, BulkRunWriter};
use ktann::storage::keys::KeyRange;
use rocksdb::{ColumnFamily, DB, IngestExternalFileOptions, Options, SstFileWriter};

use crate::backend::{
    PhysicalPrefix, ROCKSDB_MAX_VALUE_BYTES, map_commit_error, map_operation_error,
};

/// Database-local staging directory holding in-flight external SST files.
///
/// Placed inside `DB::path()` so `move_files = true` hard-links on the same
/// filesystem. RocksDB ignores unknown subdirectories during obsolete-file
/// sweeps, and [`sweep_staging_dir`] removes any crash leftovers on open once
/// RocksDB holds the exclusive DB lock.
pub(crate) const STAGING_DIR_NAME: &str = ".ktann-sst-staging";

/// Default on-disk SST size at which [`RocksDbBulkRunWriter`] rolls a
/// finished file for ingestion (`64 MiB`, matching RocksDB `target_file_size_base`).
pub(crate) const DEFAULT_SST_TARGET_BYTES: u64 = 64 << 20;

/// Entry interval between `SstFileWriter::file_size()` FFI polls during Bulk Build.
const FILE_SIZE_CHECK_INTERVAL_ENTRIES: usize = 1_024;

/// Monotonic adapter-instance identity so multiple [`crate::RocksDbBackend`]
/// instances sharing one database never collide on staging filenames or ingest
/// another backend's staged run.
static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

/// Removes leftover staging files after a previous process crashed mid-build.
///
/// Must run only after RocksDB opened the database and acquired its exclusive
/// `LOCK`, guaranteeing no live process is writing into this staging directory.
pub(crate) fn sweep_staging_dir(db_path: &Path) {
    let staging = db_path.join(STAGING_DIR_NAME);
    if staging.is_dir() {
        let _ = fs::remove_dir_all(&staging);
    }
}

/// Shared staging configuration owned by one [`crate::RocksDbBackend`] instance.
pub(crate) struct BulkIngestContext {
    staging_dir: PathBuf,
    options: Arc<Options>,
    owner_id: u64,
    next_file_seq: AtomicU64,
    target_sst_bytes: u64,
}

impl BulkIngestContext {
    pub(crate) fn new(db_path: &Path, options: Arc<Options>) -> Self {
        Self {
            staging_dir: db_path.join(STAGING_DIR_NAME),
            options,
            owner_id: NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed),
            next_file_seq: AtomicU64::new(1),
            target_sst_bytes: DEFAULT_SST_TARGET_BYTES,
        }
    }

    pub(crate) const fn owner_id(&self) -> u64 {
        self.owner_id
    }

    #[cfg(test)]
    pub(crate) fn set_target_sst_bytes(&mut self, bytes: u64) {
        self.target_sst_bytes = bytes.max(1);
    }

    fn allocate_path(&self) -> Result<PathBuf> {
        fs::create_dir_all(&self.staging_dir)
            .map_err(|error| Error::with_source(ErrorKind::Backend, error))?;
        let seq = self.next_file_seq.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .staging_dir
            .join(format!("sst-{}-{seq}.sst", self.owner_id)))
    }
}

/// Ownership guard for one staged SST file on disk.
///
/// Unlinks `path` on drop so aborted, cancelled, or superseded runs leave zero
/// orphan files behind. After `DB::ingest_external_file_cf_opts` succeeds with
/// `move_files = true`, RocksDB has already unlinked `path` and `remove_file`
/// observes `NotFound`.
struct StagedSstFile {
    path: PathBuf,
    owner_id: u64,
    started_ingest: AtomicBool,
}

impl StagedSstFile {
    fn new(path: PathBuf, owner_id: u64) -> Self {
        Self {
            path,
            owner_id,
            started_ingest: AtomicBool::new(false),
        }
    }
}

impl Drop for StagedSstFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A finished RocksDB SST file staged by [`RocksDbBulkRunWriter`] and ready for
/// atomic, conflict-validated ingestion through [`crate::RocksDbWriteTxn`].
///
/// Cheaply cloneable internally while enforcing single-ingestion ownership;
/// dropping the last handle without committing removes the temporary SST file.
/// `Debug` redacts keys.
#[derive(Clone)]
pub struct RocksDbBulkRun {
    file: Arc<StagedSstFile>,
    first_logical_key: Bytes,
    last_logical_key: Bytes,
    logical_range: KeyRange,
    entries: usize,
    logical_bytes: usize,
}

impl RocksDbBulkRun {
    pub(crate) fn owner_id(&self) -> u64 {
        self.file.owner_id
    }

    pub(crate) fn logical_range(&self) -> &KeyRange {
        &self.logical_range
    }

    pub(crate) fn is_claimed(&self) -> bool {
        self.file.started_ingest.load(Ordering::Acquire)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.file.path
    }

    fn try_claim_ingest(&self) -> bool {
        !self.file.started_ingest.swap(true, Ordering::AcqRel)
    }

    fn release_ingest_claim(&self) {
        self.file.started_ingest.store(false, Ordering::Release);
    }
}

impl fmt::Debug for RocksDbBulkRun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbBulkRun")
            .field("entries", &self.entries)
            .field("logical_bytes", &self.logical_bytes)
            .finish_non_exhaustive()
    }
}

impl BulkRun for RocksDbBulkRun {
    fn len(&self) -> usize {
        self.entries
    }

    fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    fn key_bounds(&self) -> Option<(&[u8], &[u8])> {
        Some((&self.first_logical_key, &self.last_logical_key))
    }
}

/// One open `SstFileWriter` and its accumulated bounds/metrics.
///
/// Field declaration order matters: `writer` must precede `file` so dropping an
/// abandoned `ActiveSst` destroys (and closes) the `SstFileWriter` before
/// `StagedSstFile::drop` unlinks `file.path`.
struct ActiveSst<'backend> {
    writer: SstFileWriter<'backend>,
    file: StagedSstFile,
    first_logical_key: Bytes,
    entries: usize,
    logical_bytes: usize,
    next_size_check_bytes: usize,
}

/// Synchronous RocksDB SST builder created by [`crate::RocksDbBackend`].
///
/// Streams strictly ascending logical `(key, value)` pairs into one or more
/// `rocksdb::SstFileWriter` files inheriting the database's [`Options`] without
/// holding a write transaction or snapshot open. Reuses one physical-key scratch
/// buffer (`prefix || last_logical_key`) across all keys for both ordering
/// validation and SST bounds, rolling a finished [`RocksDbBulkRun`] whenever
/// the active SST reaches `target_sst_bytes`.
pub struct RocksDbBulkRunWriter<'backend> {
    ctx: &'backend BulkIngestContext,
    prefix: &'backend PhysicalPrefix,
    active: Option<ActiveSst<'backend>>,
    has_prev_key: bool,
    io_failed: bool,
    physical_key_buf: Vec<u8>,
}

impl fmt::Debug for RocksDbBulkRunWriter<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RocksDbBulkRunWriter")
            .field("active", &self.active.is_some())
            .finish_non_exhaustive()
    }
}

impl<'backend> RocksDbBulkRunWriter<'backend> {
    pub(crate) fn new(ctx: &'backend BulkIngestContext, prefix: &'backend PhysicalPrefix) -> Self {
        let mut physical_key_buf = Vec::with_capacity(prefix.as_bytes().len() + 64);
        physical_key_buf.extend_from_slice(prefix.as_bytes());
        Self {
            ctx,
            prefix,
            active: None,
            has_prev_key: false,
            io_failed: false,
            physical_key_buf,
        }
    }

    fn finish_active(&mut self) -> Result<Option<RocksDbBulkRun>> {
        let Some(mut active) = self.active.take() else {
            return Ok(None);
        };
        if let Err(error) = active.writer.finish() {
            self.io_failed = true;
            return Err(map_operation_error(error));
        }
        let prefix_len = self.prefix.as_bytes().len();
        let last_logical_key = Bytes::copy_from_slice(&self.physical_key_buf[prefix_len..]);
        let start = active.first_logical_key.to_vec();
        let mut end = Vec::with_capacity(last_logical_key.len() + 1);
        end.extend_from_slice(&last_logical_key);
        end.push(0);
        Ok(Some(RocksDbBulkRun {
            file: Arc::new(active.file),
            first_logical_key: active.first_logical_key,
            last_logical_key,
            logical_range: KeyRange::new(start, end),
            entries: active.entries,
            logical_bytes: active.logical_bytes,
        }))
    }
}

impl BulkRunWriter for RocksDbBulkRunWriter<'_> {
    type Run = RocksDbBulkRun;

    fn push(&mut self, key: &[u8], value: &[u8]) -> Result<Option<RocksDbBulkRun>> {
        if self.io_failed {
            return Err(Error::new(ErrorKind::Backend));
        }
        self.prefix.check_key_len(key)?;
        if value.len() > ROCKSDB_MAX_VALUE_BYTES {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let prefix_len = self.prefix.as_bytes().len();
        if self.has_prev_key && &self.physical_key_buf[prefix_len..] >= key {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        let kv_bytes = key
            .len()
            .checked_add(value.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let (cur_entries, cur_bytes) = self
            .active
            .as_ref()
            .map_or((0, 0), |active| (active.entries, active.logical_bytes));
        let next_entries = cur_entries
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let next_bytes = cur_bytes
            .checked_add(kv_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        let active = match &mut self.active {
            Some(active) => active,
            None => {
                let path = self.ctx.allocate_path()?;
                let file = StagedSstFile::new(path, self.ctx.owner_id());
                let writer = SstFileWriter::create(&self.ctx.options);
                writer.open(&file.path).map_err(map_operation_error)?;
                let target_bytes = usize::try_from(self.ctx.target_sst_bytes).unwrap_or(usize::MAX);
                self.active.insert(ActiveSst {
                    writer,
                    file,
                    first_logical_key: Bytes::copy_from_slice(key),
                    entries: 0,
                    logical_bytes: 0,
                    next_size_check_bytes: target_bytes,
                })
            }
        };

        self.physical_key_buf.truncate(prefix_len);
        self.physical_key_buf.extend_from_slice(key);
        if let Err(error) = active.writer.put(&self.physical_key_buf, value) {
            self.active = None;
            self.io_failed = true;
            return Err(map_operation_error(error));
        }
        active.entries = next_entries;
        active.logical_bytes = next_bytes;
        self.has_prev_key = true;

        if active
            .entries
            .is_multiple_of(FILE_SIZE_CHECK_INTERVAL_ENTRIES)
            || active.logical_bytes >= active.next_size_check_bytes
        {
            let file_size = active.writer.file_size();
            if file_size >= self.ctx.target_sst_bytes {
                return self.finish_active();
            }
            let remaining = usize::try_from(self.ctx.target_sst_bytes - file_size)
                .unwrap_or(usize::MAX)
                .max(4_096);
            active.next_size_check_bytes = active.logical_bytes.saturating_add(remaining);
        }
        Ok(None)
    }

    fn finish(mut self) -> Result<Option<RocksDbBulkRun>> {
        if self.io_failed {
            return Err(Error::new(ErrorKind::Backend));
        }
        self.finish_active()
    }
}

/// Atomically ingests `run`'s staged SST file into `default_cf`.
///
/// Must run as the exclusive [`crate::conflicts::ConflictTracker`] publication
/// leader. `move_files = true` hard-links on the same filesystem without
/// copying, `snapshot_consistency = true` keeps concurrent snapshots isolated,
/// and `allow_blocking_flush = true` + `allow_global_seqno = true` ensure retry
/// SSTs shadow prior `DeleteRange` tombstones cleanly.
pub(crate) fn ingest_sst(
    database: &DB,
    default_cf: &ColumnFamily,
    run: &RocksDbBulkRun,
) -> Result<()> {
    if !run.try_claim_ingest() {
        return Err(Error::new(ErrorKind::InvalidArgument));
    }
    let mut ingest_opts = IngestExternalFileOptions::default();
    ingest_opts.set_move_files(true);
    ingest_opts.set_snapshot_consistency(true);
    ingest_opts.set_allow_global_seqno(true);
    ingest_opts.set_allow_blocking_flush(true);
    // Hold a short-lived native snapshot across ingestion so RocksDB's
    // `db_snapshots_` is non-empty when `ExternalSstFileIngestionJob::Run`
    // assigns sequence numbers. With `snapshot_consistency = true` and
    // `write_global_seqno = false` (default), RocksDB assigns `last_seqno + 1`
    // in `MANIFEST` without rewriting the SST file and publishes it only when
    // installing the new SuperVersion, closing the torn-visibility window for
    // concurrent snapshots opened while `LogAndApply` writes `MANIFEST` unlocked.
    let _snapshot_guard = database.snapshot();
    match database.ingest_external_file_cf_opts(default_cf, &ingest_opts, vec![run.path()]) {
        Ok(()) => Ok(()),
        Err(error) => {
            let mapped = map_commit_error(error);
            // A definite RetryableAbort (e.g. `Status::TryAgain` from RocksDB)
            // left the external file untouched on disk so the caller may retry.
            if mapped.kind() == ErrorKind::RetryableAbort {
                run.release_ingest_claim();
            }
            Err(mapped)
        }
    }
}
