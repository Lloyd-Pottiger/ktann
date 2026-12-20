//! Unified local Bulk Build shuffle storage (`InMemory` vs. 2-level `Spilled`),
//! `ScratchQuota`, and RAII `ScratchDir` cleanup.
//!
//! Process-private spill files live inside `{workspace}/ktann-bulk-{id}-{random}` and are
//! deleted when the attempt ends, so they skip temporary renames, `fsync`, and redundant
//! per-frame/per-file `xxh3_64` checksumming (end-to-end correctness is verified by
//! `publish` receipts). [`SpilledShuffle`] supports up to [`MAX_LOCAL_PARTITIONS`] (`65,536`)
//! local partitions in at most 2 levels (`<= 256` direct, `257..=65,536` one split pass) while
//! strictly bounding simultaneous open file descriptors to `<= 256`. Datasets requiring
//! `> 65,536` shards or ID buckets use external engines via the stage primitives.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, RwLock};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Record, Result};
use crate::runtime::{lock_mutex, read_rwlock, write_rwlock};
use crate::search::numeric::TrainedCentroid;
use crate::storage::values::wire::Encoder;
use crate::storage::values::{IndexManifest, source};

use super::sharded::{
    BucketLocations, ShardRows, decode_shard_locations, decode_shard_slice, decode_shard_upper,
    write_shard_locations, write_shard_rows_chunked, write_shard_upper,
};
use super::stage::ShardMap;

/// Maximum simultaneous open spill file descriptors across any single phase.
const MAX_OPEN_FDS: usize = 256;

/// Maximum fan-out per spill level (`256 * 256 = 65,536` local partitions in 2 levels).
const SPILL_FANOUT: usize = 256;

/// Maximum partitions supported by the local 2-level spill shuffle (`256 * 256`).
pub(crate) const MAX_LOCAL_PARTITIONS: u32 = (SPILL_FANOUT * SPILL_FANOUT) as u32;

/// Maximum open writers during a split or cross-group remap pass (`1 reader + 255 writers = 256`).
const SPLIT_WRITER_CAP: usize = MAX_OPEN_FDS - 1;

/// Maximum open `loc` writers during Wave 0 alongside up to `8` concurrent `vec` shard readers
/// (`248 + 8 = 256` open FDs).
const LOC_WRITER_CAP: usize = MAX_OPEN_FDS - 8;

/// Unchecksummed spill frame header: `partition(u32 BE) + len(u64 BE)`.
const FRAME_HEADER_BYTES: usize = 12;

/// Buffered writer size per open spill slot (`256 * 32 KiB = 8 MiB` worst case).
const SPILL_WRITE_BUF_BYTES: usize = 32 * 1024;

/// Maximum per-bucket staging buffer for direct Wave 1b `rec` appends (`<= 256 KiB`).
const DIRECT_REC_MAX_BUCKET_BUF_BYTES: usize = 256 * 1024;

/// Minimum per-bucket staging buffer below which `rec` falls back to 2-level L0->L1 spilling.
const DIRECT_REC_MIN_BUCKET_BUF_BYTES: usize = 16 * 1024;

/// Upper bound on total staging RAM across all direct Wave 1b `rec` bucket buffers.
const DIRECT_REC_MAX_STAGING_BYTES: usize = 256 * 1024 * 1024;

/// Buffered reader size for sequential spill split and read passes.
const SPILL_READ_BUF_BYTES: usize = 64 * 1024;

/// Target frame size for `vec` spill writes and mid-scatter promotion flushes, bounding
/// both the promotion `Encoder` and Wave 0 `stream_frames` buffers.
const SPILL_VEC_FRAME_BYTES: usize = 1024 * 1024;

fn io_error(error: std::io::Error) -> Error {
    Error::with_source(ErrorKind::Other, error)
}

/// Reads `buf.len()` bytes starting at `offset` from `file` without mutating the cursor on Unix.
fn read_at_exact(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let (mut buf, mut offset) = (buf, offset);
        while !buf.is_empty() {
            match file.read_at(buf, offset) {
                Ok(0) => return Err(Error::corruption()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset = offset.checked_add(n as u64).ok_or_else(Error::corruption)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(io_error(e)),
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut reader = file;
        reader.seek(SeekFrom::Start(offset)).map_err(io_error)?;
        reader.read_exact(buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                Error::corruption()
            } else {
                io_error(e)
            }
        })
    }
}

/// Test-only file-open and peak-simultaneous-FD tracker (zero-sized in production builds).
#[derive(Clone, Default)]
pub(crate) struct FdTracker {
    #[cfg(test)]
    state: Arc<FdTrackerState>,
}

#[cfg(test)]
#[derive(Default)]
struct FdTrackerState {
    opens: std::sync::atomic::AtomicU64,
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

impl FdTracker {
    fn open(&self) {
        #[cfg(test)]
        {
            use std::sync::atomic::Ordering;
            self.state.opens.fetch_add(1, Ordering::Relaxed);
            let live = self.state.live.fetch_add(1, Ordering::AcqRel) + 1;
            self.state.peak.fetch_max(live, Ordering::AcqRel);
        }
    }

    fn close(&self) {
        #[cfg(test)]
        {
            self.state
                .live
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }

    #[cfg(test)]
    fn opens(&self) -> u64 {
        self.state.opens.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    fn peak_live(&self) -> usize {
        self.state.peak.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// RAII guard for a tracked open reader FD so `FdTracker::close` runs on every exit path.
struct TrackedReader {
    file: File,
    fds: FdTracker,
}

impl TrackedReader {
    fn open(path: &Path, fds: &FdTracker) -> Result<Self> {
        let file = File::open(path).map_err(io_error)?;
        fds.open();
        Ok(Self {
            file,
            fds: fds.clone(),
        })
    }
}

impl Drop for TrackedReader {
    fn drop(&mut self) {
        self.fds.close();
    }
}

// ============================================================================
// Process-Private Spill Directory Guard & Quota
// ============================================================================

/// Process-private spill directory `{workspace}/ktann-bulk-{id}-{random}` for one attempt.
///
/// Nothing outside the attempt reads it, so no ledger or lock guards it: the attempt removes
/// it when it ends, and a dropped (cancelled) attempt removes it on the blocking pool. Only
/// a process crash leaves a `ktann-bulk-*` directory behind for the caller to delete.
pub(crate) struct ScratchDir(Option<PathBuf>);

fn create_private_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
    }
}

impl ScratchDir {
    pub(crate) fn create(root: &Path, id: LogicalIndexId) -> Result<Self> {
        if !fs::metadata(root).map_err(io_error)?.is_dir() {
            return Err(Error::invalid_argument());
        }
        for _ in 0..16 {
            let suffix = crate::runtime::lifecycle::next_jitter_word();
            let path = root.join(format!("ktann-bulk-{}-{suffix:016x}", id.get()));
            match create_private_dir(&path) {
                Ok(()) => return Ok(Self(Some(path))),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(io_error(err)),
            }
        }
        Err(Error::new(ErrorKind::Other))
    }

    pub(crate) fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    pub(crate) fn remove_now(mut self) -> Result<()> {
        match self.0.take() {
            Some(path) => remove_dir_if_exists(&path),
            None => Ok(()),
        }
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let Some(path) = self.0.take() else {
            return;
        };
        let remove = move || {
            let _ = remove_dir_if_exists(&path);
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => drop(handle.spawn_blocking(remove)),
            Err(_) => remove(),
        }
    }
}

fn remove_dir_if_exists(path: &Path) -> Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error(e)),
    }
}

/// Tracks simultaneous and cumulative spill-scratch bytes against `scratch_bytes` using
/// lock-free atomic counters, reserving bytes before writing and releasing actual file
/// sizes on unlink.
pub(crate) struct ScratchQuota {
    limit: u64,
    live: AtomicU64,
    peak: AtomicU64,
    written: AtomicU64,
}

impl ScratchQuota {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            live: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            written: AtomicU64::new(0),
        }
    }

    fn reserve_append(&self, additional_bytes: u64) -> Result<()> {
        let mut cur = self.live.load(AtomicOrdering::Relaxed);
        loop {
            let next = cur
                .checked_add(additional_bytes)
                .filter(|&n| n <= self.limit)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            match self.live.compare_exchange_weak(
                cur,
                next,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(next, AtomicOrdering::Relaxed);
                    return Ok(());
                }
                Err(observed) => cur = observed,
            }
        }
    }

    fn finish_append(&self, additional_bytes: u64, ok: bool) {
        if ok {
            self.written
                .fetch_add(additional_bytes, AtomicOrdering::Relaxed);
        } else {
            self.release_bytes(additional_bytes);
        }
    }

    fn write_bytes(&self, path: &Path, body: &[u8], check: &dyn Fn() -> Result<()>) -> Result<()> {
        check()?;
        let len = body.len() as u64;
        self.reserve_append(len)?;
        let res = fs::write(path, body).map_err(io_error);
        if res.is_err() {
            let _ = fs::remove_file(path);
        }
        self.finish_append(len, res.is_ok());
        res
    }

    fn release_bytes(&self, bytes: u64) {
        let _ = self
            .live
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }

    fn peak(&self) -> u64 {
        self.peak.load(AtomicOrdering::Relaxed)
    }

    fn written(&self) -> u64 {
        self.written.load(AtomicOrdering::Relaxed)
    }

    #[cfg(test)]
    fn live(&self) -> u64 {
        self.live.load(AtomicOrdering::Relaxed)
    }
}

/// Removes `path` if it exists and releases its on-disk byte length from `quota`.
fn remove_scratch_file(path: &Path, quota: &ScratchQuota) -> Result<()> {
    let size = match fs::metadata(path) {
        Ok(meta) => meta.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io_error(e)),
    };
    match fs::remove_file(path) {
        Ok(()) => {
            quota.release_bytes(size);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error(e)),
    }
}

// ============================================================================
// 2-Level Bounded-FD Spilled Partition Shuffle (<= 65,536 Partitions, <= 256 FDs)
// ============================================================================

fn write_frame_bytes(w: &mut impl Write, partition: u32, body: &[u8]) -> Result<()> {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    header[0..4].copy_from_slice(&partition.to_be_bytes());
    header[4..12].copy_from_slice(&(body.len() as u64).to_be_bytes());
    w.write_all(&header).map_err(io_error)?;
    w.write_all(body).map_err(io_error)
}

fn write_frame(w: &mut BufWriter<File>, partition: u32, body: &[u8]) -> Result<()> {
    write_frame_bytes(w, partition, body)
}

fn read_frame_header(r: &mut impl Read) -> Result<Option<(u32, usize)>> {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    let mut read = 0;
    while read < FRAME_HEADER_BYTES {
        match r.read(&mut header[read..]) {
            Ok(0) => {
                return if read == 0 {
                    Ok(None)
                } else {
                    Err(Error::corruption())
                };
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    let partition = u32::from_be_bytes(header[0..4].try_into().expect("4 bytes"));
    let len_u64 = u64::from_be_bytes(header[4..12].try_into().expect("8 bytes"));
    if len_u64 == 0 {
        return Err(Error::corruption());
    }
    let len = usize::try_from(len_u64).map_err(|_| Error::corruption())?;
    Ok(Some((partition, len)))
}

fn stream_frames(
    path: &Path,
    fds: &FdTracker,
    check: &dyn Fn() -> Result<()>,
    mut visit: impl FnMut(u32, &[u8]) -> Result<()>,
) -> Result<()> {
    let tracked = TrackedReader::open(path, fds)?;
    let file_len = tracked.file.metadata().map_err(io_error)?.len();
    let mut reader = BufReader::with_capacity(SPILL_READ_BUF_BYTES, &tracked.file);
    let mut body = Vec::new();
    let mut frames = 0_u64;
    let mut consumed = 0_u64;
    while let Some((partition, len)) = read_frame_header(&mut reader)? {
        if frames.is_multiple_of(64) {
            check()?;
        }
        frames += 1;
        let frame_bytes = (FRAME_HEADER_BYTES as u64)
            .checked_add(len as u64)
            .ok_or_else(Error::corruption)?;
        consumed = consumed
            .checked_add(frame_bytes)
            .ok_or_else(Error::corruption)?;
        if consumed > file_len {
            return Err(Error::corruption());
        }
        body.resize(len, 0);
        reader.read_exact(&mut body).map_err(io_error)?;
        visit(partition, &body)?;
    }
    Ok(())
}

/// Lazily opened, quota-accounted append writer for one spill file.
struct SpillFileWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    created: bool,
    fds: FdTracker,
}

impl SpillFileWriter {
    fn new(path: PathBuf, fds: FdTracker) -> Self {
        Self {
            path,
            writer: None,
            created: false,
            fds,
        }
    }

    fn is_open(&self) -> bool {
        self.writer.is_some()
    }

    fn append_frame(&mut self, partition: u32, body: &[u8], quota: &ScratchQuota) -> Result<()> {
        let frame_bytes = (FRAME_HEADER_BYTES as u64)
            .checked_add(body.len() as u64)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        quota.reserve_append(frame_bytes)?;
        let write_res = (|| -> Result<()> {
            if self.writer.is_none() {
                let file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)
                    .map_err(io_error)?;
                self.fds.open();
                self.writer = Some(BufWriter::with_capacity(SPILL_WRITE_BUF_BYTES, file));
                self.created = true;
            }
            let writer = self.writer.as_mut().ok_or_else(Error::corruption)?;
            write_frame(writer, partition, body)
        })();
        quota.finish_append(frame_bytes, write_res.is_ok());
        write_res
    }

    fn flush_and_close(&mut self) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            let res = writer.flush().map_err(io_error);
            drop(writer);
            self.fds.close();
            res?;
        }
        Ok(())
    }

    fn into_created_path(mut self) -> Result<Option<PathBuf>> {
        self.flush_and_close()?;
        Ok(self.created.then_some(self.path.clone()))
    }
}

impl Drop for SpillFileWriter {
    fn drop(&mut self) {
        if self.writer.take().is_some() {
            self.fds.close();
        }
    }
}

/// Bounded-FD pool of spill writers evicting the oldest open handle before opening beyond `max_open`.
struct WriterPool {
    writers: Vec<SpillFileWriter>,
    open: VecDeque<usize>,
    max_open: usize,
}

impl WriterPool {
    fn new(paths: Vec<PathBuf>, max_open: usize, fds: &FdTracker) -> Self {
        let writers = paths
            .into_iter()
            .map(|p| SpillFileWriter::new(p, fds.clone()))
            .collect();
        Self {
            writers,
            open: VecDeque::with_capacity(max_open.min(SPILL_FANOUT)),
            max_open: max_open.max(1),
        }
    }

    fn append(
        &mut self,
        slot: usize,
        partition: u32,
        body: &[u8],
        quota: &ScratchQuota,
    ) -> Result<()> {
        let writer = self.writers.get_mut(slot).ok_or_else(Error::corruption)?;
        if !writer.is_open() {
            while self.open.len() >= self.max_open {
                let Some(evict) = self.open.pop_front() else {
                    break;
                };
                self.writers[evict].flush_and_close()?;
            }
            let res = self.writers[slot].append_frame(partition, body, quota);
            if self.writers[slot].is_open() {
                self.open.push_back(slot);
            }
            return res;
        }
        writer.append_frame(partition, body, quota)
    }

    fn flush_and_close(&mut self) -> Result<()> {
        while let Some(slot) = self.open.pop_front() {
            self.writers[slot].flush_and_close()?;
        }
        Ok(())
    }

    fn into_created_paths(mut self) -> Result<Vec<Option<PathBuf>>> {
        self.flush_and_close()?;
        self.writers
            .into_iter()
            .map(SpillFileWriter::into_created_path)
            .collect()
    }
}

/// Bounded-memory direct per-bucket writer for Wave 1b `rec` that eliminates the full L0->L1
/// rewrite when `num_partitions > MAX_OPEN_FDS` by staging frames in per-bucket RAM buffers
/// and flushing each full buffer with a single serialized `O_APPEND` open+write+close.
///
/// Simultaneous open FDs never exceed the number of active concurrent append workers
/// (`<= scatter_conc`, typically `<= 8`), and all staging buffers are freed on `finish`.
struct DirectRecWriter {
    dir: PathBuf,
    num_partitions: u32,
    flush_bytes: usize,
    quota: Arc<ScratchQuota>,
    slots: Vec<Mutex<DirectBucketBuf>>,
    fds: FdTracker,
}

#[derive(Default)]
struct DirectBucketBuf {
    buf: Vec<u8>,
    created: bool,
}

impl DirectRecWriter {
    fn new(
        dir: PathBuf,
        num_partitions: u32,
        staging_budget_bytes: usize,
        quota: Arc<ScratchQuota>,
    ) -> Option<Self> {
        if num_partitions == 0 || num_partitions > MAX_LOCAL_PARTITIONS {
            return None;
        }
        let budget = staging_budget_bytes.min(DIRECT_REC_MAX_STAGING_BYTES);
        let flush_bytes = (budget / num_partitions as usize).min(DIRECT_REC_MAX_BUCKET_BUF_BYTES);
        if flush_bytes < DIRECT_REC_MIN_BUCKET_BUF_BYTES {
            return None;
        }
        let slots = (0..num_partitions)
            .map(|_| Mutex::new(DirectBucketBuf::default()))
            .collect();
        Some(Self {
            dir,
            num_partitions,
            flush_bytes,
            quota,
            slots,
            fds: FdTracker::default(),
        })
    }

    fn flush_slot(&self, bucket: u32, slot: &mut DirectBucketBuf) -> Result<()> {
        if slot.buf.is_empty() {
            return Ok(());
        }
        let path = partition_path(&self.dir, "rec", bucket);
        let len = slot.buf.len() as u64;
        self.quota.reserve_append(len)?;
        let res = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(io_error)?;
            self.fds.open();
            let write_res = file.write_all(&slot.buf).map_err(io_error);
            drop(file);
            self.fds.close();
            write_res
        })();
        if res.is_err() && !slot.created {
            let _ = fs::remove_file(&path);
        }
        self.quota.finish_append(len, res.is_ok());
        res?;
        slot.created = true;
        slot.buf.clear();
        Ok(())
    }

    fn write_oversized(&self, bucket: u32, slot: &mut DirectBucketBuf, body: &[u8]) -> Result<()> {
        let path = partition_path(&self.dir, "rec", bucket);
        let frame_bytes = (FRAME_HEADER_BYTES as u64)
            .checked_add(body.len() as u64)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.quota.reserve_append(frame_bytes)?;
        let res = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(io_error)?;
            self.fds.open();
            let write_res = write_frame_bytes(&mut file, bucket, body);
            drop(file);
            self.fds.close();
            write_res
        })();
        if res.is_err() && !slot.created {
            let _ = fs::remove_file(&path);
        }
        self.quota.finish_append(frame_bytes, res.is_ok());
        res?;
        slot.created = true;
        Ok(())
    }

    fn append(&self, bucket: u32, body: &[u8], check: &dyn Fn() -> Result<()>) -> Result<()> {
        if body.is_empty() {
            return Ok(());
        }
        if bucket >= self.num_partitions {
            return Err(Error::corruption());
        }
        check()?;
        let frame_bytes = FRAME_HEADER_BYTES
            .checked_add(body.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut slot = lock_mutex(
            self.slots
                .get(bucket as usize)
                .ok_or_else(Error::corruption)?,
        );
        if frame_bytes >= self.flush_bytes {
            self.flush_slot(bucket, &mut slot)?;
            return self.write_oversized(bucket, &mut slot, body);
        }
        if slot.buf.len().saturating_add(frame_bytes) > self.flush_bytes {
            self.flush_slot(bucket, &mut slot)?;
        }
        if slot.buf.is_empty() {
            slot.buf.reserve(self.flush_bytes);
        }
        slot.buf.extend_from_slice(&bucket.to_be_bytes());
        slot.buf
            .extend_from_slice(&(body.len() as u64).to_be_bytes());
        slot.buf.extend_from_slice(body);
        Ok(())
    }

    fn finish(
        mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Option<PathBuf>>, FdTracker)> {
        let slots = std::mem::take(&mut self.slots);
        let mut paths = Vec::with_capacity(slots.len());
        for (bucket, mutex) in slots.into_iter().enumerate() {
            check()?;
            let mut slot = mutex.into_inner().unwrap_or_else(|e| e.into_inner());
            self.flush_slot(bucket as u32, &mut slot)?;
            // Free each bucket's staging buffer immediately as it flushes.
            drop(slot.buf);
            paths.push(
                slot.created
                    .then(|| partition_path(&self.dir, "rec", bucket as u32)),
            );
        }
        Ok((paths, self.fds))
    }
}

enum RecWriter {
    Direct(DirectRecWriter),
    Shuffle(SpilledShuffle),
}

enum RecSpill {
    Direct(Vec<Option<PathBuf>>, FdTracker),
    Shuffle(SpilledShuffle),
}

/// Either per-slot mutexes (when `groups <= max_open`, zero cross-slot lock contention) or a
/// FD-capped [`WriterPool`] when fewer FDs than groups are permitted.
enum SpillWriters {
    Direct(Vec<Mutex<SpillFileWriter>>),
    Pooled(Mutex<WriterPool>),
}

impl SpillWriters {
    fn new(paths: Vec<PathBuf>, max_open: usize, fds: &FdTracker) -> Self {
        if paths.len() <= max_open {
            Self::Direct(
                paths
                    .into_iter()
                    .map(|p| Mutex::new(SpillFileWriter::new(p, fds.clone())))
                    .collect(),
            )
        } else {
            Self::Pooled(Mutex::new(WriterPool::new(paths, max_open, fds)))
        }
    }

    fn append(
        &self,
        group: usize,
        partition: u32,
        body: &[u8],
        quota: &ScratchQuota,
    ) -> Result<()> {
        match self {
            Self::Direct(slots) => lock_mutex(slots.get(group).ok_or_else(Error::corruption)?)
                .append_frame(partition, body, quota),
            Self::Pooled(pool) => lock_mutex(pool).append(group, partition, body, quota),
        }
    }

    fn flush_and_close(&self) -> Result<()> {
        match self {
            Self::Direct(slots) => {
                for slot in slots {
                    lock_mutex(slot).flush_and_close()?;
                }
                Ok(())
            }
            Self::Pooled(pool) => lock_mutex(pool).flush_and_close(),
        }
    }

    fn into_created_paths(self) -> Result<Vec<Option<PathBuf>>> {
        match self {
            Self::Direct(slots) => slots
                .into_iter()
                .map(|slot| {
                    slot.into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .into_created_path()
                })
                .collect(),
            Self::Pooled(pool) => pool
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .into_created_paths(),
        }
    }
}

fn partition_path(dir: &Path, prefix: &str, partition: u32) -> PathBuf {
    dir.join(format!("{prefix}-p-{partition:05}.bin"))
}

fn choose_l0_span(num_partitions: u32) -> u32 {
    if num_partitions == 0 {
        0
    } else if num_partitions <= SPILL_FANOUT as u32 {
        1
    } else {
        let min_span = num_partitions.div_ceil(SPILL_FANOUT as u32);
        // Balance L0 group count against L1 batch width so mid-sized shuffles (e.g. 611
        // buckets -> 25 groups of 25 instead of 204 groups of 3) keep Wave 0/1 batch
        // concurrency saturated while staying within `SPILL_FANOUT` at both levels.
        let balanced = f64::from(num_partitions).sqrt().ceil() as u32;
        balanced.max(min_span).min(num_partitions)
    }
}

fn group_range(group: usize, span: u32, total: u32) -> Range<u32> {
    let start = (group as u32).saturating_mul(span);
    let end = start.saturating_add(span).min(total);
    start..end
}

/// 2-level bounded-FD append-only partition writer (`<= 65,536` partitions, `<= 256` open FDs).
struct SpilledShuffle {
    dir: PathBuf,
    prefix: String,
    num_partitions: u32,
    l0_span: u32,
    quota: Arc<ScratchQuota>,
    writers: SpillWriters,
    fds: FdTracker,
}

impl SpilledShuffle {
    fn new(
        dir: PathBuf,
        prefix: impl Into<String>,
        num_partitions: u32,
        max_open_writers: usize,
        quota: Arc<ScratchQuota>,
    ) -> Result<Self> {
        if num_partitions > MAX_LOCAL_PARTITIONS {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let prefix = prefix.into();
        let fds = FdTracker::default();
        let l0_span = choose_l0_span(num_partitions);
        let l0_groups = if num_partitions == 0 {
            0
        } else {
            num_partitions.div_ceil(l0_span) as usize
        };
        let paths: Vec<PathBuf> = (0..l0_groups)
            .map(|group| {
                if l0_span == 1 {
                    partition_path(&dir, &prefix, group as u32)
                } else {
                    dir.join(format!("{prefix}-l0-{group:03}.bin"))
                }
            })
            .collect();
        let writers = SpillWriters::new(paths, max_open_writers.clamp(1, MAX_OPEN_FDS), &fds);
        Ok(Self {
            dir,
            prefix,
            num_partitions,
            l0_span,
            quota,
            writers,
            fds,
        })
    }

    fn append(&self, partition: u32, body: &[u8], check: &dyn Fn() -> Result<()>) -> Result<()> {
        if body.is_empty() {
            return Ok(());
        }
        if partition >= self.num_partitions {
            return Err(Error::corruption());
        }
        check()?;
        let group = (partition / self.l0_span) as usize;
        self.writers.append(group, partition, body, &self.quota)
    }

    fn flush_and_close(&self) -> Result<()> {
        self.writers.flush_and_close()
    }

    /// Transitions top-level spill files into a flat 2-level [`SpillBatchIter`], rewriting
    /// only L0 groups with cross-group `remap` entries.
    fn into_batches(
        self,
        remap: Option<&[u32]>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<SpillBatchIter> {
        if let Some(map) = remap
            && (map.len() != self.num_partitions as usize
                || map.iter().any(|&dst| dst >= self.num_partitions))
        {
            return Err(Error::corruption());
        }
        let l0_paths = self.writers.into_created_paths()?;
        if self.num_partitions == 0 {
            return Ok(SpillBatchIter::Direct(None));
        }
        if self.l0_span == 1 {
            let mut per_dst: Vec<Vec<PathBuf>> = vec![Vec::new(); self.num_partitions as usize];
            for (orig, path) in l0_paths.into_iter().enumerate() {
                if let Some(path) = path {
                    let dst = remap.map_or(orig, |m| m[orig] as usize);
                    per_dst[dst].push(path);
                }
            }
            return Ok(SpillBatchIter::Direct(Some(SpillBatch {
                range: 0..self.num_partitions,
                files: per_dst,
                fds: self.fds,
            })));
        }

        let group_count = l0_paths.len();
        let mut l0_inputs: Vec<Vec<PathBuf>> = vec![Vec::new(); group_count];
        if let Some(map) = remap {
            let rm_paths: Vec<PathBuf> = (0..group_count)
                .map(|g| self.dir.join(format!("{}-rm-{g:03}.bin", self.prefix)))
                .collect();
            let mut rm_pool = WriterPool::new(rm_paths, SPLIT_WRITER_CAP, &self.fds);
            for (g, (path, inputs)) in l0_paths.into_iter().zip(&mut l0_inputs).enumerate() {
                check()?;
                let Some(path) = path else {
                    continue;
                };
                let has_cross_group = group_range(g, self.l0_span, self.num_partitions)
                    .any(|orig| (map[orig as usize] / self.l0_span) as usize != g);
                if !has_cross_group {
                    inputs.push(path);
                    continue;
                }
                stream_frames(&path, &self.fds, check, |orig, body| {
                    let dst = *map.get(orig as usize).ok_or_else(Error::corruption)?;
                    let dst_g = (dst / self.l0_span) as usize;
                    rm_pool.append(dst_g, orig, body, &self.quota)
                })?;
                remove_scratch_file(&path, &self.quota)?;
            }
            for (dst_g, rm_path) in rm_pool.into_created_paths()?.into_iter().enumerate() {
                if let Some(rm_path) = rm_path {
                    l0_inputs[dst_g].push(rm_path);
                }
            }
        } else {
            for (path, slot) in l0_paths.into_iter().zip(&mut l0_inputs) {
                if let Some(path) = path {
                    slot.push(path);
                }
            }
        }

        let groups = l0_inputs
            .into_iter()
            .enumerate()
            .map(|(g, inputs)| (group_range(g, self.l0_span, self.num_partitions), inputs))
            .collect();
        Ok(SpillBatchIter::TwoLevel {
            dir: self.dir,
            prefix: self.prefix,
            quota: self.quota,
            groups,
            remap: remap.map(|m| m.to_vec()),
            fds: self.fds,
        })
    }
}

/// One materialized batch of `<= 256` consecutive partitions with ready-to-read spill files.
pub(crate) struct SpillBatch {
    range: Range<u32>,
    files: Vec<Vec<PathBuf>>,
    fds: FdTracker,
}

impl SpillBatch {
    fn files_for(&self, partition: u32) -> Result<&[PathBuf]> {
        let idx = partition
            .checked_sub(self.range.start)
            .ok_or_else(Error::corruption)? as usize;
        self.files
            .get(idx)
            .map(Vec::as_slice)
            .ok_or_else(Error::corruption)
    }

    /// Streams every frame of `partition` sequentially and immediately unlinks its spill files.
    fn consume_frames(
        &self,
        partition: u32,
        quota: &ScratchQuota,
        check: &dyn Fn() -> Result<()>,
        mut visit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        for path in self.files_for(partition)? {
            stream_frames(path, &self.fds, check, |_, body| visit(body))?;
            remove_scratch_file(path, quota)?;
        }
        Ok(())
    }

    /// Indexes spilled record frames for `partition` by Record ID and yields raw frames in
    /// ascending Record-ID order while unlinking files on drop.
    ///
    /// When the bucket's total file bytes fit `slab_budget`, loads each file sequentially in
    /// one read and yields zero-copy `Bytes::slice` views (zero random `pread`s); otherwise
    /// scans offsets through a `BufReader` and serves sorted frames via `read_at_exact` so
    /// oversized buckets (high-dimensional vectors or large payloads) never OOM.
    fn open_sorted_records(
        &self,
        partition: u32,
        quota: Arc<ScratchQuota>,
        slab_budget: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<SortedSpillRecords> {
        let paths = self.files_for(partition)?.to_vec();
        let mut total_bytes = 0_u64;
        for path in &paths {
            total_bytes = total_bytes.saturating_add(fs::metadata(path).map_err(io_error)?.len());
        }
        let use_slab = total_bytes <= slab_budget as u64;
        let mut entries = Vec::new();
        let backing = if use_slab {
            let mut slabs = Vec::with_capacity(paths.len());
            for (file_idx, path) in paths.iter().enumerate() {
                check()?;
                let mut tracked = TrackedReader::open(path, &self.fds)?;
                let file_len = usize::try_from(tracked.file.metadata().map_err(io_error)?.len())
                    .map_err(|_| Error::corruption())?;
                let mut raw = vec![0_u8; file_len];
                tracked.file.read_exact(&mut raw).map_err(io_error)?;
                drop(tracked);
                let slab = Bytes::from(raw);
                let mut offset = 0_usize;
                let mut seen = 0_u64;
                while offset < slab.len() {
                    if seen.is_multiple_of(64) {
                        check()?;
                    }
                    seen += 1;
                    let mut hdr = &slab[offset..];
                    let Some((_part, body_len)) = read_frame_header(&mut hdr)? else {
                        break;
                    };
                    let body_offset = offset
                        .checked_add(FRAME_HEADER_BYTES)
                        .ok_or_else(Error::corruption)?;
                    let next_offset = body_offset
                        .checked_add(body_len)
                        .ok_or_else(Error::corruption)?;
                    if next_offset > slab.len() {
                        return Err(Error::corruption());
                    }
                    let mut body_cursor = &slab[body_offset..next_offset];
                    let id = source::peek_record_id(&mut body_cursor)?;
                    entries.push((id, file_idx, body_offset as u64, body_len));
                    offset = next_offset;
                }
                slabs.push(slab);
            }
            SpillRecordBacking::Slabs(slabs)
        } else {
            let mut files = Vec::with_capacity(paths.len());
            for (file_idx, path) in paths.iter().enumerate() {
                check()?;
                let tracked = TrackedReader::open(path, &self.fds)?;
                let file_len = tracked.file.metadata().map_err(io_error)?.len();
                let mut reader = BufReader::with_capacity(SPILL_READ_BUF_BYTES, &tracked.file);
                let mut offset = 0_u64;
                let mut seen = 0_u64;
                while let Some((_part, body_len)) = read_frame_header(&mut reader)? {
                    if seen.is_multiple_of(64) {
                        check()?;
                    }
                    seen += 1;
                    let body_offset = offset
                        .checked_add(FRAME_HEADER_BYTES as u64)
                        .ok_or_else(Error::corruption)?;
                    let next_offset = body_offset
                        .checked_add(body_len as u64)
                        .ok_or_else(Error::corruption)?;
                    if next_offset > file_len {
                        return Err(Error::corruption());
                    }
                    let id = source::peek_record_id(&mut reader)?;
                    let peeked = 2_usize
                        .checked_add(id.len())
                        .ok_or_else(Error::corruption)?;
                    let skip = body_len.checked_sub(peeked).ok_or_else(Error::corruption)?;
                    let skip_i64 = i64::try_from(skip).map_err(|_| Error::corruption())?;
                    reader.seek_relative(skip_i64).map_err(io_error)?;
                    entries.push((id, file_idx, body_offset, body_len));
                    offset = next_offset;
                }
                files.push(tracked);
            }
            SpillRecordBacking::Files(files)
        };
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Ok(SortedSpillRecords {
            paths,
            backing,
            entries,
            pos: 0,
            quota,
        })
    }
}

enum SpillRecordBacking {
    /// Adaptive sequential slab fast path: zero-copy slices in sorted ID order.
    Slabs(Vec<Bytes>),
    /// Oversized bucket fallback: keeps FDs open and reads sorted frames via `read_at_exact`.
    Files(Vec<TrackedReader>),
}

/// Streams spilled record frames ([`source::encode_spill_frame`]) for one Record-ID bucket
/// in ascending ID order with bounded memory and unlinks the bucket's spill files on drop.
pub(crate) struct SortedSpillRecords {
    paths: Vec<PathBuf>,
    backing: SpillRecordBacking,
    entries: Vec<(Bytes, usize, u64, usize)>,
    pos: usize,
    quota: Arc<ScratchQuota>,
}

impl SortedSpillRecords {
    /// Reads the next raw record frame in ascending Record-ID order; the caller decodes
    /// and checks the Record ID it carries.
    pub(crate) fn next_frame(&mut self) -> Result<Option<Bytes>> {
        let Some(&(_, file_idx, offset, len)) = self.entries.get(self.pos) else {
            return Ok(None);
        };
        self.pos += 1;
        match &self.backing {
            SpillRecordBacking::Slabs(slabs) => {
                let start = offset as usize;
                Ok(Some(slabs[file_idx].slice(start..start + len)))
            }
            SpillRecordBacking::Files(files) => {
                let mut buf = vec![0_u8; len];
                read_at_exact(&files[file_idx].file, &mut buf, offset)?;
                Ok(Some(Bytes::from(buf)))
            }
        }
    }

    #[cfg(test)]
    fn is_slab_backed(&self) -> bool {
        matches!(self.backing, SpillRecordBacking::Slabs(_))
    }
}

impl Drop for SortedSpillRecords {
    fn drop(&mut self) {
        self.backing = SpillRecordBacking::Slabs(Vec::new());
        for path in &self.paths {
            let _ = remove_scratch_file(path, &self.quota);
        }
    }
}

/// Flat 2-level spill batch iterator (zero recursion; at most 1 split pass per L0 group).
pub(crate) enum SpillBatchIter {
    Direct(Option<SpillBatch>),
    TwoLevel {
        dir: PathBuf,
        prefix: String,
        quota: Arc<ScratchQuota>,
        groups: VecDeque<(Range<u32>, Vec<PathBuf>)>,
        remap: Option<Vec<u32>>,
        fds: FdTracker,
    },
}

impl SpillBatchIter {
    fn next_batch(&mut self, check: &dyn Fn() -> Result<()>) -> Result<Option<SpillBatch>> {
        match self {
            Self::Direct(slot) => Ok(slot.take()),
            Self::TwoLevel {
                dir,
                prefix,
                quota,
                groups,
                remap,
                fds,
            } => {
                let Some((range, inputs)) = groups.pop_front() else {
                    return Ok(None);
                };
                check()?;
                let count = (range.end - range.start) as usize;
                let paths: Vec<PathBuf> = (0..count)
                    .map(|idx| partition_path(dir, prefix, range.start + idx as u32))
                    .collect();
                let mut pool = WriterPool::new(paths, SPLIT_WRITER_CAP, fds);
                for input in &inputs {
                    stream_frames(input, fds, check, |raw_part, body| {
                        let dst = match remap.as_deref() {
                            Some(map) => {
                                *map.get(raw_part as usize).ok_or_else(Error::corruption)?
                            }
                            None => raw_part,
                        };
                        if dst < range.start || dst >= range.end {
                            return Err(Error::corruption());
                        }
                        pool.append((dst - range.start) as usize, dst, body, quota)
                    })?;
                }
                let files = pool
                    .into_created_paths()?
                    .into_iter()
                    .map(|p| p.into_iter().collect())
                    .collect();
                for p in &inputs {
                    remove_scratch_file(p, quota)?;
                }
                Ok(Some(SpillBatch {
                    range,
                    files,
                    fds: fds.clone(),
                }))
            }
        }
    }

    #[cfg(test)]
    fn fds(&self) -> Option<&FdTracker> {
        match self {
            Self::Direct(Some(b)) => Some(&b.fds),
            Self::Direct(None) => None,
            Self::TwoLevel { fds, .. } => Some(fds),
        }
    }
}

// ============================================================================
// Unified `ShuffleStore` (`InMemory` vs. 2-Level `Spilled`)
// ============================================================================

type ShardUpperEntries = Vec<(PartitionKey, TrainedCentroid)>;

/// Policy enabling an `InMemory` [`ShuffleStore`] to promote to 2-level `Spilled` mode
/// mid-scatter when a caller-supplied sample underestimated the dataset.
pub(crate) struct SpillFallback {
    pub(crate) workspace: Option<PathBuf>,
    pub(crate) index_id: LogicalIndexId,
    pub(crate) scratch_bytes: u64,
    pub(crate) max_resident_rows: u64,
    pub(crate) max_resident_vec_bytes: u64,
    pub(crate) max_resident_rec_bytes: u64,
    /// Fixed per-record Wave 1 overhead (`record_fixed_bytes + LOCATION_ROW_BYTES`) added
    /// to each chunk's variable record bytes when enforcing `max_resident_rec_bytes`.
    pub(crate) record_overhead_per_row: u64,
}

enum ShuffleBackend {
    InMemory {
        dim: usize,
        vec_shards: Vec<Mutex<ShardRows>>,
        loc_buckets: Vec<Mutex<BucketLocations>>,
        rec_buckets: Mutex<Vec<Vec<Record>>>,
        shard_upper: Mutex<HashMap<(u32, u32), ShardUpperEntries>>,
        resident_rows: AtomicU64,
        resident_vec_bytes: AtomicU64,
        resident_rec_bytes: AtomicU64,
        spill_fallback: Option<SpillFallback>,
        /// Latched non-cancellation error from a failed promotion so queued sibling
        /// scatter workers fail immediately instead of repeating full disk flushes.
        promotion_failed: Option<ErrorKind>,
    },
    Spilled {
        dir: PathBuf,
        quota: Arc<ScratchQuota>,
        vec_shuffle: RwLock<Option<Box<SpilledShuffle>>>,
        loc_shuffle: RwLock<Option<Box<SpilledShuffle>>>,
        rec_writer: RwLock<Option<Arc<RecWriter>>>,
        rec_spill: Mutex<Option<RecSpill>>,
    },
}

impl ShuffleBackend {
    fn new_spilled(
        dir: PathBuf,
        scratch_bytes: u64,
        total_shards: u32,
        id_buckets: u32,
    ) -> Result<Self> {
        if total_shards > MAX_LOCAL_PARTITIONS || id_buckets > MAX_LOCAL_PARTITIONS {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let quota = Arc::new(ScratchQuota::new(scratch_bytes));
        let vec_shuffle = SpilledShuffle::new(
            dir.clone(),
            "vec",
            total_shards,
            MAX_OPEN_FDS,
            Arc::clone(&quota),
        )?;
        let loc_shuffle = SpilledShuffle::new(
            dir.clone(),
            "loc",
            id_buckets,
            LOC_WRITER_CAP,
            Arc::clone(&quota),
        )?;
        Ok(Self::Spilled {
            dir,
            quota,
            vec_shuffle: RwLock::new(Some(Box::new(vec_shuffle))),
            loc_shuffle: RwLock::new(Some(Box::new(loc_shuffle))),
            rec_writer: RwLock::new(None),
            rec_spill: Mutex::new(None),
        })
    }
}

/// Unified local stage-shuffle store abstracting zero-disk `InMemory` storage and
/// 2-level bounded-FD `Spilled` scratch behind one lifecycle interface.
pub(crate) struct ShuffleStore {
    backend: RwLock<ShuffleBackend>,
    /// Attempt-owned process-private spill directory (created upfront for `Spilled` or on
    /// demand during mid-scatter promotion), taken by `run_pipeline` for synchronous removal.
    scratch_dir: Mutex<Option<ScratchDir>>,
}

impl ShuffleStore {
    pub(crate) fn in_memory(
        total_shards: u32,
        id_buckets: u32,
        dim: usize,
        spill_fallback: Option<SpillFallback>,
    ) -> Self {
        Self {
            backend: RwLock::new(ShuffleBackend::InMemory {
                dim,
                vec_shards: (0..total_shards as usize)
                    .map(|_| Mutex::new(ShardRows::new(dim)))
                    .collect(),
                loc_buckets: (0..id_buckets as usize)
                    .map(|_| Mutex::new(BucketLocations::default()))
                    .collect(),
                rec_buckets: Mutex::new(Vec::new()),
                shard_upper: Mutex::new(HashMap::new()),
                resident_rows: AtomicU64::new(0),
                resident_vec_bytes: AtomicU64::new(0),
                resident_rec_bytes: AtomicU64::new(0),
                spill_fallback,
                promotion_failed: None,
            }),
            scratch_dir: Mutex::new(None),
        }
    }

    pub(crate) fn spilled(
        dir: PathBuf,
        scratch_dir: Option<ScratchDir>,
        scratch_bytes: u64,
        total_shards: u32,
        id_buckets: u32,
    ) -> Result<Self> {
        Ok(Self {
            backend: RwLock::new(ShuffleBackend::new_spilled(
                dir,
                scratch_bytes,
                total_shards,
                id_buckets,
            )?),
            scratch_dir: Mutex::new(scratch_dir),
        })
    }

    /// Transfers ownership of any attempt-private spill directory to the caller for
    /// synchronous removal after the pipeline finishes.
    pub(crate) fn take_scratch_dir(&self) -> Option<ScratchDir> {
        lock_mutex(&self.scratch_dir).take()
    }

    pub(crate) fn is_in_memory(&self) -> bool {
        matches!(*read_rwlock(&self.backend), ShuffleBackend::InMemory { .. })
    }

    pub(crate) fn scratch_stats(&self) -> (u64, u64) {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { .. } => (0, 0),
            ShuffleBackend::Spilled { quota, .. } => (quota.written(), quota.peak()),
        }
    }

    /// Promotes an `InMemory` store to 2-level `Spilled` mode mid-scatter, flushing all
    /// already-buffered `vec` rows to disk in bounded frames under the exclusive backend
    /// write lock.
    fn promote_to_spilled(
        &self,
        manifest: &IndexManifest,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        check()?;
        let mut guard = write_rwlock(&self.backend);
        let ShuffleBackend::InMemory {
            vec_shards,
            loc_buckets,
            spill_fallback,
            promotion_failed,
            ..
        } = &mut *guard
        else {
            return Ok(());
        };
        check()?;
        if let Some(kind) = *promotion_failed {
            return Err(Error::new(kind));
        }
        let attempt = || -> Result<(ScratchDir, ShuffleBackend)> {
            let fb = spill_fallback.as_ref().ok_or_else(Error::corruption)?;
            let total_shards = u32::try_from(vec_shards.len()).map_err(|_| Error::corruption())?;
            let id_buckets = u32::try_from(loc_buckets.len()).map_err(|_| Error::corruption())?;
            if total_shards > MAX_LOCAL_PARTITIONS || id_buckets > MAX_LOCAL_PARTITIONS {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let root = fb
                .workspace
                .as_deref()
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let scratch = ScratchDir::create(root, fb.index_id)?;
            let dir = scratch.path().ok_or_else(Error::corruption)?.to_path_buf();
            let build_spilled = || -> Result<ShuffleBackend> {
                let spilled =
                    ShuffleBackend::new_spilled(dir, fb.scratch_bytes, total_shards, id_buckets)?;
                let ShuffleBackend::Spilled { vec_shuffle, .. } = &spilled else {
                    return Err(Error::corruption());
                };
                let mut buf = Encoder::raw();
                {
                    let shuffle_guard = read_rwlock(vec_shuffle);
                    let shuffle = shuffle_guard.as_ref().ok_or_else(Error::corruption)?;
                    for (s, slot) in vec_shards.iter().enumerate() {
                        append_vec_shard(
                            &mut buf,
                            manifest,
                            shuffle,
                            s as u32,
                            &lock_mutex(slot),
                            check,
                        )?;
                    }
                }
                Ok(spilled)
            };
            match build_spilled() {
                Ok(spilled) => Ok((scratch, spilled)),
                Err(err) => {
                    let _ = scratch.remove_now();
                    Err(err)
                }
            }
        };
        match attempt() {
            Ok((scratch, spilled)) => {
                *lock_mutex(&self.scratch_dir) = Some(scratch);
                *guard = spilled;
                Ok(())
            }
            Err(err) => {
                if check().is_ok() {
                    *promotion_failed = Some(err.kind());
                }
                Err(err)
            }
        }
    }

    /// Appends one scatter chunk's routed `ShardRows` into the `vec` shuffle.
    pub(crate) fn put_scatter_shards(
        &self,
        manifest: &IndexManifest,
        rows_by_shard: Vec<ShardRows>,
        chunk_rec_var_bytes: u64,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let mut chunk_totals: Option<(u64, u64)> = None;
        loop {
            let guard = read_rwlock(&self.backend);
            match &*guard {
                ShuffleBackend::InMemory {
                    vec_shards,
                    resident_rows,
                    resident_vec_bytes,
                    resident_rec_bytes,
                    spill_fallback,
                    ..
                } => {
                    if let Some(fb) = spill_fallback {
                        let (chunk_rows, chunk_vec_bytes) =
                            *chunk_totals.get_or_insert_with(|| {
                                let mut rows_total = 0_u64;
                                let mut vec_bytes = 0_u64;
                                for rows in &rows_by_shard {
                                    if !rows.rows.is_empty() {
                                        rows_total =
                                            rows_total.saturating_add(rows.rows.len() as u64);
                                        vec_bytes = vec_bytes.saturating_add(rows.resident_bytes());
                                    }
                                }
                                (rows_total, vec_bytes)
                            });
                        if chunk_rows == 0 {
                            return Ok(());
                        }
                        let new_rows = resident_rows
                            .fetch_add(chunk_rows, AtomicOrdering::Relaxed)
                            .saturating_add(chunk_rows);
                        let new_vec_bytes = resident_vec_bytes
                            .fetch_add(chunk_vec_bytes, AtomicOrdering::Relaxed)
                            .saturating_add(chunk_vec_bytes);
                        let chunk_rec_bytes = chunk_rec_var_bytes
                            .saturating_add(chunk_rows.saturating_mul(fb.record_overhead_per_row));
                        let new_rec_bytes = resident_rec_bytes
                            .fetch_add(chunk_rec_bytes, AtomicOrdering::Relaxed)
                            .saturating_add(chunk_rec_bytes);
                        if new_rows > fb.max_resident_rows
                            || new_vec_bytes > fb.max_resident_vec_bytes
                            || new_rec_bytes > fb.max_resident_rec_bytes
                        {
                            drop(guard);
                            self.promote_to_spilled(manifest, check)?;
                            continue;
                        }
                    }
                    for (s, rows) in rows_by_shard.into_iter().enumerate() {
                        if !rows.rows.is_empty() {
                            lock_mutex(vec_shards.get(s).ok_or_else(Error::corruption)?)
                                .append(rows);
                        }
                    }
                    return Ok(());
                }
                ShuffleBackend::Spilled { vec_shuffle, .. } => {
                    let mut buf = Encoder::raw();
                    let guard = read_rwlock(vec_shuffle);
                    let shuffle = guard.as_ref().ok_or_else(Error::corruption)?;
                    for (s, rows) in rows_by_shard.into_iter().enumerate() {
                        append_vec_shard(&mut buf, manifest, shuffle, s as u32, &rows, check)?;
                    }
                    return Ok(());
                }
            }
        }
    }

    /// Flushes scatter writers so later stages do not share FDs with them.
    pub(crate) fn finish_scatter(&self) -> Result<()> {
        if let ShuffleBackend::Spilled { vec_shuffle, .. } = &*read_rwlock(&self.backend) {
            flush_shuffle(vec_shuffle)?;
        }
        Ok(())
    }

    /// Opens a uniform batch cursor over scattered `vec` rows remapped by `map.remap()`.
    pub(crate) fn open_vec_batches(
        &self,
        map: &ShardMap,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<VecShuffleCursor> {
        let remap = map.remap();
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { .. } => {
                let mut src_by_dst: Vec<Vec<u32>> = vec![Vec::new(); remap.len()];
                for (orig, &dst) in remap.iter().enumerate() {
                    src_by_dst[dst as usize].push(orig as u32);
                }
                Ok(VecShuffleCursor::InMemory(Some(src_by_dst)))
            }
            ShuffleBackend::Spilled { vec_shuffle, .. } => {
                let shuffle = write_rwlock(vec_shuffle)
                    .take()
                    .ok_or_else(Error::corruption)?;
                Ok(VecShuffleCursor::Spilled(
                    shuffle.into_batches(Some(remap), check)?,
                ))
            }
        }
    }

    /// Closes open `loc` writers before splitting the next `vec` L0 group so total FDs stay `<= 256`.
    fn flush_locations(&self) -> Result<()> {
        if let ShuffleBackend::Spilled { loc_shuffle, .. } = &*read_rwlock(&self.backend) {
            flush_shuffle(loc_shuffle)?;
        }
        Ok(())
    }

    /// Appends per-Record-ID-bucket final locations produced by one `EmitShard` unit.
    pub(crate) fn put_shard_locations(
        &self,
        by_bucket: Vec<BucketLocations>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { loc_buckets, .. } => {
                for (b, mut list) in by_bucket.into_iter().enumerate() {
                    if !list.is_empty() {
                        lock_mutex(loc_buckets.get(b).ok_or_else(Error::corruption)?)
                            .append(&mut list);
                    }
                }
                Ok(())
            }
            ShuffleBackend::Spilled { loc_shuffle, .. } => {
                let mut buf = Encoder::raw();
                let guard = read_rwlock(loc_shuffle);
                let shuffle = guard.as_ref().ok_or_else(Error::corruption)?;
                for (b, list) in by_bucket.into_iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    buf.clear();
                    write_shard_locations(&mut buf, &list)?;
                    shuffle.append(b as u32, buf.as_bytes(), check)?;
                }
                Ok(())
            }
        }
    }

    pub(crate) fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        dim: usize,
        entries: ShardUpperEntries,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { shard_upper, .. } => {
                lock_mutex(shard_upper).insert((tree, shard), entries);
                Ok(())
            }
            ShuffleBackend::Spilled { dir, quota, .. } => {
                let path = dir.join(format!("upper-{tree:06}-{shard:06}.bin"));
                let mut w = Encoder::raw();
                write_shard_upper(&mut w, dim, &entries)?;
                quota.write_bytes(&path, w.as_bytes(), check)
            }
        }
    }

    pub(crate) fn take_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        dim: usize,
    ) -> Result<ShardUpperEntries> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { shard_upper, .. } => lock_mutex(shard_upper)
                .remove(&(tree, shard))
                .ok_or_else(Error::corruption),
            ShuffleBackend::Spilled { dir, quota, .. } => {
                let path = dir.join(format!("upper-{tree:06}-{shard:06}.bin"));
                let raw = fs::read(&path).map_err(io_error)?;
                let entries = decode_shard_upper(&raw, dim)?;
                remove_scratch_file(&path, quota)?;
                Ok(entries)
            }
        }
    }

    /// Reclaims `vec` memory or closes `loc` spill writers after Wave 0 (`EmitShard`).
    pub(crate) fn finish_emit_shards(&self) -> Result<()> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory {
                dim, vec_shards, ..
            } => {
                for slot in vec_shards {
                    *lock_mutex(slot) = ShardRows::new(*dim);
                }
                Ok(())
            }
            ShuffleBackend::Spilled { loc_shuffle, .. } => flush_shuffle(loc_shuffle),
        }
    }

    /// Initializes the Wave 1b `rec` writer (`DirectRecWriter` when `id_buckets > MAX_OPEN_FDS`
    /// and `staging_budget_bytes` fits per-bucket buffers, avoiding a full L0->L1 rewrite).
    pub(crate) fn begin_record_scatter(
        &self,
        id_buckets: u32,
        bucket_ids: &[u64],
        staging_budget_bytes: usize,
    ) -> Result<()> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { rec_buckets, .. } => {
                let buckets = (0..id_buckets as usize)
                    .map(|b| {
                        Vec::with_capacity(usize::try_from(bucket_ids[b]).unwrap_or(0).min(16_384))
                    })
                    .collect();
                *lock_mutex(rec_buckets) = buckets;
                Ok(())
            }
            ShuffleBackend::Spilled {
                dir,
                quota,
                rec_writer,
                ..
            } => {
                let writer = if id_buckets > MAX_OPEN_FDS as u32 {
                    match DirectRecWriter::new(
                        dir.clone(),
                        id_buckets,
                        staging_budget_bytes,
                        Arc::clone(quota),
                    ) {
                        Some(direct) => RecWriter::Direct(direct),
                        None => RecWriter::Shuffle(SpilledShuffle::new(
                            dir.clone(),
                            "rec",
                            id_buckets,
                            MAX_OPEN_FDS,
                            Arc::clone(quota),
                        )?),
                    }
                } else {
                    RecWriter::Shuffle(SpilledShuffle::new(
                        dir.clone(),
                        "rec",
                        id_buckets,
                        MAX_OPEN_FDS,
                        Arc::clone(quota),
                    )?)
                };
                *write_rwlock(rec_writer) = Some(Arc::new(writer));
                Ok(())
            }
        }
    }

    /// Encodes and appends one chunk of source records for Wave 1b `EmitRecords`.
    /// Safe to invoke concurrently from multiple workers in `Spilled` mode.
    pub(crate) fn append_record_chunk(
        &self,
        manifest: &IndexManifest,
        map: &ShardMap,
        records: Vec<Record>,
        frame_buf: &mut Encoder,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<u64> {
        let mut count = 0_u64;
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { rec_buckets, .. } => {
                let mut guard = lock_mutex(rec_buckets);
                for record in records {
                    if count.is_multiple_of(256) {
                        check()?;
                    }
                    // `emit_records_body` validates each record as it encodes it.
                    let b = map.id_bucket(record.id()) as usize;
                    guard.get_mut(b).ok_or_else(Error::corruption)?.push(record);
                    count = count
                        .checked_add(1)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                }
                Ok(count)
            }
            ShuffleBackend::Spilled { rec_writer, .. } => {
                let writer = read_rwlock(rec_writer)
                    .as_ref()
                    .map(Arc::clone)
                    .ok_or_else(Error::corruption)?;
                for mut record in records {
                    if count.is_multiple_of(256) {
                        check()?;
                    }
                    source::encode_spill_frame_into(manifest, &mut record, frame_buf)?;
                    let b = map.id_bucket(record.id());
                    match writer.as_ref() {
                        RecWriter::Direct(direct) => {
                            direct.append(b, frame_buf.as_bytes(), check)?;
                        }
                        RecWriter::Shuffle(shuffle) => {
                            shuffle.append(b, frame_buf.as_bytes(), check)?;
                        }
                    }
                    count = count
                        .checked_add(1)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                }
                Ok(count)
            }
        }
    }

    /// Flushes and releases Wave 1b `rec` writer buffers/handles before opening read batches.
    pub(crate) fn finish_record_scatter(&self, check: &dyn Fn() -> Result<()>) -> Result<()> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { .. } => Ok(()),
            ShuffleBackend::Spilled {
                rec_writer,
                rec_spill,
                ..
            } => {
                let writer = write_rwlock(rec_writer)
                    .take()
                    .ok_or_else(Error::corruption)?;
                let writer = Arc::try_unwrap(writer).map_err(|_| Error::corruption())?;
                let spill = match writer {
                    RecWriter::Direct(direct) => {
                        let (paths, fds) = direct.finish(check)?;
                        RecSpill::Direct(paths, fds)
                    }
                    RecWriter::Shuffle(shuffle) => {
                        shuffle.flush_and_close()?;
                        RecSpill::Shuffle(shuffle)
                    }
                };
                *lock_mutex(rec_spill) = Some(spill);
                Ok(())
            }
        }
    }

    /// Opens a lockstep batch cursor over `(rec, loc)` for Wave 1b `EmitRecords`.
    pub(crate) fn open_record_batches(
        &self,
        id_buckets: u32,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RecordShuffleCursor> {
        match &*read_rwlock(&self.backend) {
            ShuffleBackend::InMemory { .. } => {
                Ok(RecordShuffleCursor::InMemory(Some(0..id_buckets)))
            }
            ShuffleBackend::Spilled {
                loc_shuffle,
                rec_spill,
                ..
            } => {
                let rec = lock_mutex(rec_spill).take().ok_or_else(Error::corruption)?;
                let loc = write_rwlock(loc_shuffle)
                    .take()
                    .ok_or_else(Error::corruption)?;
                let loc_iter = loc.into_batches(None, check)?;
                match rec {
                    RecSpill::Direct(paths, fds) => Ok(RecordShuffleCursor::SpilledDirect {
                        rec_paths: paths,
                        loc: Box::new(loc_iter),
                        fds,
                    }),
                    RecSpill::Shuffle(shuffle) => Ok(RecordShuffleCursor::Spilled(Box::new((
                        shuffle.into_batches(None, check)?,
                        loc_iter,
                    )))),
                }
            }
        }
    }

    /// Clears remaining resident state after all Build Units complete.
    pub(crate) fn finish_units(&self) {
        if let ShuffleBackend::InMemory {
            loc_buckets,
            rec_buckets,
            shard_upper,
            ..
        } = &*read_rwlock(&self.backend)
        {
            for slot in loc_buckets {
                lock_mutex(slot).clear();
            }
            lock_mutex(rec_buckets).clear();
            lock_mutex(shard_upper).clear();
        }
    }
}

fn append_vec_shard(
    buf: &mut Encoder,
    manifest: &IndexManifest,
    shuffle: &SpilledShuffle,
    shard: u32,
    rows: &ShardRows,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if rows.rows.is_empty() {
        return Ok(());
    }
    write_shard_rows_chunked(buf, manifest, rows, SPILL_VEC_FRAME_BYTES, check, |slice| {
        shuffle.append(shard, slice, check)
    })
}

fn flush_shuffle(slot: &RwLock<Option<Box<SpilledShuffle>>>) -> Result<()> {
    if let Some(s) = write_rwlock(slot).as_ref() {
        s.flush_and_close()?;
    }
    Ok(())
}

// ============================================================================
// Uniform Batch Cursors (`VecShuffleCursor` & `RecordShuffleCursor`)
// ============================================================================

pub(crate) enum VecShuffleBatch {
    InMemory(Vec<Vec<u32>>),
    Spilled(SpillBatch),
}

impl VecShuffleBatch {
    pub(crate) fn range(&self) -> Range<u32> {
        match self {
            Self::InMemory(src_by_dst) => 0..src_by_dst.len() as u32,
            Self::Spilled(b) => b.range.clone(),
        }
    }

    pub(crate) fn take_rows(
        &self,
        store: &ShuffleStore,
        shard: u32,
        manifest: &IndexManifest,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<ShardRows> {
        let dim = manifest.config().dimension();
        let mut rows = ShardRows::new(dim);
        let backend = read_rwlock(&store.backend);
        match (self, &*backend) {
            (Self::InMemory(src_by_dst), ShuffleBackend::InMemory { vec_shards, .. }) => {
                for &src in src_by_dst
                    .get(shard as usize)
                    .ok_or_else(Error::corruption)?
                {
                    let taken = {
                        let mut guard =
                            lock_mutex(vec_shards.get(src as usize).ok_or_else(Error::corruption)?);
                        std::mem::replace(&mut *guard, ShardRows::new(dim))
                    };
                    rows.append(taken);
                }
                Ok(rows)
            }
            (Self::Spilled(batch), ShuffleBackend::Spilled { quota, .. }) => {
                batch.consume_frames(shard, quota, check, |raw| {
                    decode_shard_slice(raw, manifest, &mut rows, None, check)
                })?;
                Ok(rows)
            }
            _ => Err(Error::corruption()),
        }
    }
}

pub(crate) enum VecShuffleCursor {
    InMemory(Option<Vec<Vec<u32>>>),
    Spilled(SpillBatchIter),
}

impl VecShuffleCursor {
    pub(crate) fn next_batch(
        &mut self,
        store: &ShuffleStore,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<VecShuffleBatch>> {
        match self {
            Self::InMemory(slot) => Ok(slot.take().map(VecShuffleBatch::InMemory)),
            Self::Spilled(iter) => {
                store.flush_locations()?;
                Ok(iter.next_batch(check)?.map(VecShuffleBatch::Spilled))
            }
        }
    }
}

/// Bucket record source handed to Wave 1b `EmitRecords`: either in-memory `Vec<Record>` or
/// bounded-memory sorted spill frames.
pub(crate) enum BucketRecords {
    InMemory(Vec<Record>),
    Spilled(SortedSpillRecords),
}

pub(crate) enum RecordShuffleBatch {
    InMemory(Range<u32>),
    Spilled(SpillBatch, SpillBatch),
}

impl RecordShuffleBatch {
    pub(crate) fn range(&self) -> Range<u32> {
        match self {
            Self::InMemory(r) => r.clone(),
            Self::Spilled(rec, _) => rec.range.clone(),
        }
    }

    pub(crate) fn take_locations(
        &self,
        store: &ShuffleStore,
        bucket: u32,
        manifest: &IndexManifest,
        out: &mut BucketLocations,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let backend = read_rwlock(&store.backend);
        match (self, &*backend) {
            (Self::InMemory(_), ShuffleBackend::InMemory { loc_buckets, .. }) => {
                out.append(&mut lock_mutex(
                    loc_buckets
                        .get(bucket as usize)
                        .ok_or_else(Error::corruption)?,
                ));
                Ok(())
            }
            (Self::Spilled(_, loc), ShuffleBackend::Spilled { quota, .. }) => {
                loc.consume_frames(bucket, quota, check, |raw| {
                    decode_shard_locations(raw, manifest, out, None, check)
                })
            }
            _ => Err(Error::corruption()),
        }
    }

    pub(crate) fn take_records(
        &self,
        store: &ShuffleStore,
        bucket: u32,
        slab_budget: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<BucketRecords> {
        let backend = read_rwlock(&store.backend);
        match (self, &*backend) {
            (Self::InMemory(_), ShuffleBackend::InMemory { rec_buckets, .. }) => {
                let mut guard = lock_mutex(rec_buckets);
                let mut recs = std::mem::take(
                    guard
                        .get_mut(bucket as usize)
                        .ok_or_else(Error::corruption)?,
                );
                recs.sort_unstable_by(|a, b| a.id().cmp(b.id()));
                Ok(BucketRecords::InMemory(recs))
            }
            (Self::Spilled(rec, _), ShuffleBackend::Spilled { quota, .. }) => {
                Ok(BucketRecords::Spilled(rec.open_sorted_records(
                    bucket,
                    Arc::clone(quota),
                    slab_budget,
                    check,
                )?))
            }
            _ => Err(Error::corruption()),
        }
    }
}

pub(crate) enum RecordShuffleCursor {
    InMemory(Option<Range<u32>>),
    Spilled(Box<(SpillBatchIter, SpillBatchIter)>),
    SpilledDirect {
        rec_paths: Vec<Option<PathBuf>>,
        loc: Box<SpillBatchIter>,
        fds: FdTracker,
    },
}

impl RecordShuffleCursor {
    pub(crate) fn next_batch(
        &mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<RecordShuffleBatch>> {
        match self {
            Self::InMemory(slot) => Ok(slot.take().map(RecordShuffleBatch::InMemory)),
            Self::Spilled(pair) => {
                let rec = pair.0.next_batch(check)?;
                let loc = pair.1.next_batch(check)?;
                match (rec, loc) {
                    (Some(r), Some(l)) if r.range == l.range => {
                        Ok(Some(RecordShuffleBatch::Spilled(r, l)))
                    }
                    (None, None) => Ok(None),
                    _ => Err(Error::corruption()),
                }
            }
            Self::SpilledDirect {
                rec_paths,
                loc,
                fds,
            } => {
                let Some(l) = loc.next_batch(check)? else {
                    return Ok(None);
                };
                let start = l.range.start as usize;
                let end = l.range.end as usize;
                let slice = rec_paths
                    .get_mut(start..end)
                    .ok_or_else(Error::corruption)?;
                let files = slice
                    .iter_mut()
                    .map(|p| p.take().into_iter().collect())
                    .collect();
                let r = SpillBatch {
                    range: l.range.clone(),
                    files,
                    fds: fds.clone(),
                };
                Ok(Some(RecordShuffleBatch::Spilled(r, l)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{IndexConfig, Metric};
    use crate::storage::test_support::test_manifest;

    #[test]
    fn spilled_shuffle_covers_empty_direct_two_level_remap_and_fd_bounds() {
        let ok = || Ok(());

        // Zero partitions yields no batches and leaks no quota.
        let empty_dir = tempfile::tempdir().unwrap();
        let empty_quota = Arc::new(ScratchQuota::new(4096));
        let empty = SpilledShuffle::new(
            empty_dir.path().to_path_buf(),
            "empty",
            0,
            MAX_OPEN_FDS,
            Arc::clone(&empty_quota),
        )
        .unwrap();
        assert!(
            empty
                .into_batches(None, &ok)
                .unwrap()
                .next_batch(&ok)
                .unwrap()
                .is_none()
        );
        assert_eq!(empty_quota.live(), 0);

        // Over MAX_LOCAL_PARTITIONS (65,536) fails closed with LimitExceeded.
        assert_eq!(
            SpilledShuffle::new(
                empty_dir.path().to_path_buf(),
                "too-many",
                MAX_LOCAL_PARTITIONS + 1,
                MAX_OPEN_FDS,
                Arc::clone(&empty_quota),
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::LimitExceeded
        );

        // `choose_l0_span` keeps both L0 group count and L1 batch width within `SPILL_FANOUT`
        // across the full `0..=65,536` range while avoiding narrow batches on mid-sized inputs.
        assert_eq!(choose_l0_span(0), 0);
        assert_eq!(choose_l0_span(76), 1);
        assert_eq!(choose_l0_span(SPILL_FANOUT as u32), 1);
        assert_eq!(choose_l0_span(611), 25);
        assert_eq!(choose_l0_span(4_096), 64);
        assert_eq!(choose_l0_span(MAX_LOCAL_PARTITIONS), SPILL_FANOUT as u32);
        for p in [257_u32, 611, 4_096, 65_280, MAX_LOCAL_PARTITIONS] {
            let span = choose_l0_span(p);
            assert!(span <= SPILL_FANOUT as u32);
            assert!(p.div_ceil(span) <= SPILL_FANOUT as u32);
        }

        // Direct (16, 200 <= 256) and 2-level (611, 4,096) with cross-group remap.
        for (partitions, with_remap) in [
            (16_u32, false),
            (16, true),
            (200, true),
            (611, true),
            (4_096, true),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let quota = Arc::new(ScratchQuota::new(128 * 1024 * 1024));
            let shuffle = SpilledShuffle::new(
                dir.path().to_path_buf(),
                "vec",
                partitions,
                LOC_WRITER_CAP,
                Arc::clone(&quota),
            )
            .unwrap();
            let mut remap: Vec<u32> = (0..partitions).collect();
            if with_remap {
                remap[0] = partitions - 1;
                remap[1] = partitions / 2;
                remap[partitions as usize - 2] = 2;
            }
            let mut expected: Vec<Vec<Vec<u8>>> = vec![Vec::new(); partitions as usize];
            let step = (partitions / 128).max(1);
            for p in (0..partitions).step_by(step as usize) {
                for run in 0..2_u32 {
                    let body = format!("r{run}-p{p}").into_bytes();
                    shuffle.append(p, &body, &ok).unwrap();
                    expected[remap[p as usize] as usize].push(body);
                }
            }
            for list in &mut expected {
                list.sort();
            }

            let mut iter = shuffle
                .into_batches(with_remap.then_some(remap.as_slice()), &ok)
                .unwrap();
            let fds = iter.fds().cloned();
            let mut got: Vec<Vec<Vec<u8>>> = vec![Vec::new(); partitions as usize];
            let mut seen = 0_u32;
            while let Some(batch) = iter.next_batch(&ok).unwrap() {
                assert!(batch.range.len() <= SPILL_FANOUT);
                for p in batch.range.clone() {
                    batch
                        .consume_frames(p, &quota, &ok, |body| {
                            got[p as usize].push(body.to_vec());
                            Ok(())
                        })
                        .unwrap();
                    seen += 1;
                }
            }
            assert_eq!(seen, partitions);
            for p in 0..partitions as usize {
                got[p].sort();
                assert_eq!(
                    got[p], expected[p],
                    "mismatch at partition {p} (P={partitions})"
                );
            }
            if let Some(fds) = fds {
                assert!(
                    fds.peak_live() <= MAX_OPEN_FDS,
                    "peak open FDs {} exceeded {MAX_OPEN_FDS}",
                    fds.peak_live()
                );
                if partitions == 611 {
                    assert!(fds.opens() < 1_000, "unexpected open count {}", fds.opens());
                }
            }
            assert_eq!(quota.live(), 0, "all spill scratch must be released");
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn sorted_spill_records_yield_ascending_ids_and_release_quota() {
        let ok = || Ok(());
        let manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]);
        // Exercise both the adaptive sequential slab fast path and the oversized `read_at_exact`
        // fallback, confirming identical ascending IDs and full quota release.
        for (slab_budget, expect_slab) in [(1024 * 1024_usize, true), (1_usize, false)] {
            let dir = tempfile::tempdir().unwrap();
            let quota = Arc::new(ScratchQuota::new(4 * 1024 * 1024));
            let shuffle = SpilledShuffle::new(
                dir.path().to_path_buf(),
                "rec",
                4,
                MAX_OPEN_FDS,
                Arc::clone(&quota),
            )
            .unwrap();

            for id in [b"z".as_slice(), b"a", b"m"] {
                let mut rec = Record::new(Bytes::copy_from_slice(id), vec![1.0, 2.0], vec![])
                    .unwrap()
                    .with_payload(Bytes::from_static(b"payload"))
                    .unwrap();
                let parts = source::encode_serving_parts(&manifest, &mut rec).unwrap();
                let frame = source::encode_spill_frame(&manifest, rec.id(), &parts).unwrap();
                shuffle.append(1, &frame, &ok).unwrap();
            }

            let mut iter = shuffle.into_batches(None, &ok).unwrap();
            let batch = iter.next_batch(&ok).unwrap().unwrap();
            {
                let mut sorted = batch
                    .open_sorted_records(1, Arc::clone(&quota), slab_budget, &ok)
                    .unwrap();
                assert_eq!(sorted.is_slab_backed(), expect_slab);
                let mut ids = Vec::new();
                while let Some(frame) = sorted.next_frame().unwrap() {
                    ids.push(source::decode_spill_frame(&manifest, frame).unwrap().0);
                }
                assert_eq!(
                    ids,
                    vec![
                        Bytes::from_static(b"a"),
                        Bytes::from_static(b"m"),
                        Bytes::from_static(b"z")
                    ]
                );
            }
            assert_eq!(quota.live(), 0);
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn scratch_quota_rejects_oversized_writes_and_reclaims_upper_files() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let entries = vec![(
            PartitionKey::new(20).unwrap(),
            TrainedCentroid::new(vec![1.0, 2.0], 0.5).unwrap(),
        )];

        let mem = ShuffleStore::in_memory(2, 2, 2, None);
        mem.put_shard_upper(0, 1, 2, entries.clone(), &ok).unwrap();
        assert_eq!(mem.take_shard_upper(0, 1, 2).unwrap(), entries);
        assert_eq!(
            mem.take_shard_upper(0, 1, 2).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        let disk = ShuffleStore::spilled(dir.path().to_path_buf(), None, 64 * 1024, 2, 2).unwrap();
        disk.put_shard_upper(0, 1, 2, entries.clone(), &ok).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(disk.take_shard_upper(0, 1, 2).unwrap(), entries);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        let (written, peak) = disk.scratch_stats();
        assert!(written > 0 && peak > 0);

        let tiny = ShuffleStore::spilled(dir.path().to_path_buf(), None, 4, 2, 2).unwrap();
        assert_eq!(
            tiny.put_shard_upper(0, 1, 2, entries, &ok)
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn in_memory_shuffle_promotes_to_spilled_or_rejects_on_resident_overflow() {
        use crate::bulk::sharded::CompactMeta;
        use crate::storage::keys::TreeKey;

        let ok = || Ok(());
        let manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [0; 32]);
        let make_chunk = |ids: &[u64]| -> Vec<ShardRows> {
            let mut s0 = ShardRows::new(2);
            let mut s1 = ShardRows::new(2);
            for &id in ids {
                let target = if id % 2 == 0 { &mut s0 } else { &mut s1 };
                target.vectors.extend_from_slice(&[id as f32, 1.0]);
                target.rows.push(CompactMeta {
                    tree_key: TreeKey::encode(&[], &[]).unwrap(),
                    id: Bytes::copy_from_slice(&id.to_be_bytes()),
                    fields: Bytes::new(),
                    record_fp: id,
                });
            }
            vec![s0, s1]
        };
        let drain_spilled_fps = |store: &ShuffleStore, m: &IndexManifest| -> (Vec<u64>, usize) {
            let mut recovered = Vec::new();
            let mut frames = 0_usize;
            let backend = read_rwlock(&store.backend);
            let ShuffleBackend::Spilled {
                vec_shuffle, quota, ..
            } = &*backend
            else {
                panic!("expected promoted Spilled backend");
            };
            let shuffle = write_rwlock(vec_shuffle).take().unwrap();
            let mut iter = shuffle.into_batches(None, &ok).unwrap();
            let dim = m.config().dimension();
            while let Some(batch) = iter.next_batch(&ok).unwrap() {
                for p in batch.range.clone() {
                    let mut rows = ShardRows::new(dim);
                    batch
                        .consume_frames(p, quota, &ok, |raw| {
                            frames += 1;
                            decode_shard_slice(raw, m, &mut rows, None, &ok)
                        })
                        .unwrap();
                    recovered.extend(rows.rows.into_iter().map(|r| r.record_fp));
                }
            }
            recovered.sort_unstable();
            (recovered, frames)
        };

        // 1. Without a workspace, overflowing `max_resident_rows` fails with `LimitExceeded`.
        let no_ws = ShuffleStore::in_memory(
            2,
            2,
            2,
            Some(SpillFallback {
                workspace: None,
                index_id: manifest.logical_index_id(),
                scratch_bytes: 1024 * 1024,
                max_resident_rows: 2,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        no_ws
            .put_scatter_shards(&manifest, make_chunk(&[0, 1]), 0, &ok)
            .unwrap();
        assert!(no_ws.is_in_memory());
        assert_eq!(
            no_ws
                .put_scatter_shards(&manifest, make_chunk(&[2, 3]), 0, &ok)
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        assert!(no_ws.take_scratch_dir().is_none());

        // 2. Tiny `scratch_bytes` fails promotion and synchronously cleans up its scratch dir.
        let tiny_root = tempfile::tempdir().unwrap();
        let tiny_quota = ShuffleStore::in_memory(
            2,
            2,
            2,
            Some(SpillFallback {
                workspace: Some(tiny_root.path().to_path_buf()),
                index_id: manifest.logical_index_id(),
                scratch_bytes: 4,
                max_resident_rows: 2,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        tiny_quota
            .put_scatter_shards(&manifest, make_chunk(&[0, 1]), 0, &ok)
            .unwrap();
        assert_eq!(
            tiny_quota
                .put_scatter_shards(&manifest, make_chunk(&[2, 3]), 0, &ok)
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        assert!(tiny_quota.take_scratch_dir().is_none());
        assert_eq!(fs::read_dir(tiny_root.path()).unwrap().count(), 0);
        // Once promotion fails with a non-cancellation error, subsequent or concurrent workers
        // immediately observe the latched `LimitExceeded` without touching the workspace again.
        drop(tiny_root);
        std::thread::scope(|s| {
            for worker in 0..4_u64 {
                let store_ref = &tiny_quota;
                let manifest_ref = &manifest;
                s.spawn(move || {
                    let ids = [10 + worker * 2, 11 + worker * 2];
                    assert_eq!(
                        store_ref
                            .put_scatter_shards(manifest_ref, make_chunk(&ids), 0, &ok)
                            .unwrap_err()
                            .kind(),
                        ErrorKind::LimitExceeded
                    );
                });
            }
        });
        assert!(tiny_quota.take_scratch_dir().is_none());

        // 3. Cancellation check fails promotion before touching the workspace directory.
        let cancel_root = tempfile::tempdir().unwrap();
        let cancel_store = ShuffleStore::in_memory(
            2,
            2,
            2,
            Some(SpillFallback {
                workspace: Some(cancel_root.path().to_path_buf()),
                index_id: manifest.logical_index_id(),
                scratch_bytes: 16 * 1024 * 1024,
                max_resident_rows: 2,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        cancel_store
            .put_scatter_shards(&manifest, make_chunk(&[0, 1]), 0, &ok)
            .unwrap();
        let cancelled = || Err(Error::new(ErrorKind::Cancelled));
        assert_eq!(
            cancel_store
                .put_scatter_shards(&manifest, make_chunk(&[2, 3]), 0, &cancelled)
                .unwrap_err()
                .kind(),
            ErrorKind::Cancelled
        );
        assert!(cancel_store.is_in_memory());
        assert!(cancel_store.take_scratch_dir().is_none());
        assert_eq!(fs::read_dir(cancel_root.path()).unwrap().count(), 0);

        // 4. With a workspace, overflowing `max_resident_rows` flushes buffered `vec` rows to
        //    disk, accepts subsequent chunks in `Spilled` mode, and preserves all rows.
        let ws = tempfile::tempdir().unwrap();
        let store = ShuffleStore::in_memory(
            2,
            2,
            2,
            Some(SpillFallback {
                workspace: Some(ws.path().to_path_buf()),
                index_id: manifest.logical_index_id(),
                scratch_bytes: 16 * 1024 * 1024,
                max_resident_rows: 2,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        store
            .put_scatter_shards(&manifest, make_chunk(&[0, 1]), 0, &ok)
            .unwrap();
        assert!(store.is_in_memory());
        assert_eq!(fs::read_dir(ws.path()).unwrap().count(), 0);

        store
            .put_scatter_shards(&manifest, make_chunk(&[2, 3]), 0, &ok)
            .unwrap();
        assert!(!store.is_in_memory());
        let (written, peak) = store.scratch_stats();
        assert!(written > 0 && peak > 0);
        store
            .put_scatter_shards(&manifest, make_chunk(&[4, 5]), 0, &ok)
            .unwrap();
        store.finish_scatter().unwrap();

        let (recovered, _) = drain_spilled_fps(&store, &manifest);
        assert_eq!(recovered, vec![0, 1, 2, 3, 4, 5]);
        store.take_scratch_dir().unwrap().remove_now().unwrap();
        assert_eq!(fs::read_dir(ws.path()).unwrap().count(), 0);

        // 5. `max_resident_vec_bytes` and `max_resident_rec_bytes` each trigger promotion even
        //    when row count fits.
        for (vec_limit, rec_limit, chunk_rec_bytes) in
            [(1_u64, u64::MAX, 0_u64), (u64::MAX, 64, 128)]
        {
            let byte_ws = tempfile::tempdir().unwrap();
            let byte_store = ShuffleStore::in_memory(
                2,
                2,
                2,
                Some(SpillFallback {
                    workspace: Some(byte_ws.path().to_path_buf()),
                    index_id: manifest.logical_index_id(),
                    scratch_bytes: 16 * 1024 * 1024,
                    max_resident_rows: 100,
                    max_resident_vec_bytes: vec_limit,
                    max_resident_rec_bytes: rec_limit,
                    record_overhead_per_row: 0,
                }),
            );
            byte_store
                .put_scatter_shards(&manifest, make_chunk(&[0, 1]), chunk_rec_bytes, &ok)
                .unwrap();
            assert!(!byte_store.is_in_memory());
            byte_store.take_scratch_dir().unwrap().remove_now().unwrap();
            assert_eq!(fs::read_dir(byte_ws.path()).unwrap().count(), 0);
        }

        // 6. Promotion flushes large resident shards in bounded frames (<= ~SPILL_VEC_FRAME_BYTES).
        let wide_manifest = test_manifest(1, IndexConfig::new(256, Metric::L2).unwrap(), [0; 32]);
        let frame_ws = tempfile::tempdir().unwrap();
        let frame_store = ShuffleStore::in_memory(
            1,
            1,
            256,
            Some(SpillFallback {
                workspace: Some(frame_ws.path().to_path_buf()),
                index_id: wide_manifest.logical_index_id(),
                scratch_bytes: 32 * 1024 * 1024,
                max_resident_rows: 1_500,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        let mut big_shard = ShardRows::new(256);
        let empty_tk = TreeKey::encode(&[], &[]).unwrap();
        for id in 0..1_500_u64 {
            big_shard.vectors.extend(std::iter::repeat_n(1.0_f32, 256));
            big_shard.rows.push(CompactMeta {
                tree_key: empty_tk.clone(),
                id: Bytes::copy_from_slice(&id.to_be_bytes()),
                fields: Bytes::new(),
                record_fp: id,
            });
        }
        frame_store
            .put_scatter_shards(&wide_manifest, vec![big_shard], 0, &ok)
            .unwrap();
        assert!(frame_store.is_in_memory());
        let mut trigger = ShardRows::new(256);
        trigger.vectors.extend(std::iter::repeat_n(1.0_f32, 256));
        trigger.rows.push(CompactMeta {
            tree_key: empty_tk,
            id: Bytes::copy_from_slice(&1_500_u64.to_be_bytes()),
            fields: Bytes::new(),
            record_fp: 1_500,
        });
        frame_store
            .put_scatter_shards(&wide_manifest, vec![trigger], 0, &ok)
            .unwrap();
        assert!(!frame_store.is_in_memory());
        frame_store.finish_scatter().unwrap();
        let (recovered, frames) = drain_spilled_fps(&frame_store, &wide_manifest);
        assert_eq!(recovered, (0..=1_500_u64).collect::<Vec<_>>());
        assert!(
            frames >= 3,
            "1.5 MiB resident shard + trigger must emit multiple bounded frames, got {frames}"
        );
        frame_store
            .take_scratch_dir()
            .unwrap()
            .remove_now()
            .unwrap();
        assert_eq!(fs::read_dir(frame_ws.path()).unwrap().count(), 0);

        // 7. Concurrent workers crossing `max_resident_rows` lose and duplicate zero rows.
        let conc_ws = tempfile::tempdir().unwrap();
        let conc_store = ShuffleStore::in_memory(
            2,
            2,
            2,
            Some(SpillFallback {
                workspace: Some(conc_ws.path().to_path_buf()),
                index_id: manifest.logical_index_id(),
                scratch_bytes: 16 * 1024 * 1024,
                max_resident_rows: 12,
                max_resident_vec_bytes: u64::MAX,
                max_resident_rec_bytes: u64::MAX,
                record_overhead_per_row: 0,
            }),
        );
        std::thread::scope(|s| {
            for worker in 0..4_u64 {
                let store_ref = &conc_store;
                let manifest_ref = &manifest;
                s.spawn(move || {
                    for step in 0..8_u64 {
                        let base = worker * 32 + step * 4;
                        let ids = [base, base + 1, base + 2, base + 3];
                        store_ref
                            .put_scatter_shards(manifest_ref, make_chunk(&ids), 0, &ok)
                            .unwrap();
                    }
                });
            }
        });
        assert!(!conc_store.is_in_memory());
        conc_store.finish_scatter().unwrap();
        let (recovered, _) = drain_spilled_fps(&conc_store, &manifest);
        assert_eq!(recovered, (0..128_u64).collect::<Vec<_>>());
        conc_store.take_scratch_dir().unwrap().remove_now().unwrap();
        assert_eq!(fs::read_dir(conc_ws.path()).unwrap().count(), 0);
    }

    #[test]
    fn direct_rec_writer_handles_concurrent_appends_oversized_frames_and_releases_quota() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let quota = Arc::new(ScratchQuota::new(64 * 1024 * 1024));
        let buckets = 300_u32;
        let writer = Arc::new(
            DirectRecWriter::new(
                dir.path().to_path_buf(),
                buckets,
                300 * 32 * 1024,
                Arc::clone(&quota),
            )
            .expect("32 KiB per bucket must select DirectRecWriter"),
        );
        // Tiny budget forces fallback to 2-level SpilledShuffle.
        assert!(
            DirectRecWriter::new(
                dir.path().to_path_buf(),
                buckets,
                300 * 1024,
                Arc::clone(&quota),
            )
            .is_none()
        );

        let oversized = vec![0xab_u8; 40 * 1024];
        let oversized_ref = &oversized;
        std::thread::scope(|s| {
            for t in 0..4_u32 {
                let w = Arc::clone(&writer);
                s.spawn(move || {
                    for i in 0..200_u32 {
                        let b = (t * 73 + i * 19) % buckets;
                        if i == 0 && t == 0 {
                            w.append(b, oversized_ref, &ok).unwrap();
                        } else {
                            let body = format!("t{t}-i{i}").into_bytes();
                            w.append(b, &body, &ok).unwrap();
                        }
                    }
                });
            }
        });
        let writer = Arc::try_unwrap(writer).ok().expect("unique writer");
        let (paths, fds) = writer.finish(&ok).unwrap();
        assert!(
            fds.peak_live() <= 4,
            "direct writer peak FDs {} exceeded 4 workers",
            fds.peak_live()
        );
        let mut seen = 0_usize;
        let mut saw_oversized = false;
        for path in paths.into_iter().flatten() {
            stream_frames(&path, &fds, &ok, |_, body| {
                if body.len() == oversized.len() {
                    assert_eq!(body, oversized.as_slice());
                    saw_oversized = true;
                }
                seen += 1;
                Ok(())
            })
            .unwrap();
            remove_scratch_file(&path, &quota).unwrap();
        }
        assert_eq!(seen, 800);
        assert!(saw_oversized);
        assert_eq!(quota.live(), 0);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn scratch_dir_create_sets_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let scratch = ScratchDir::create(root.path(), LogicalIndexId::new(1).unwrap()).unwrap();
        let path = scratch.path().unwrap();
        let mode = fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o700,
            "bulk scratch dir must use owner-only 0o700 permissions, got 0o{mode:03o}"
        );
        scratch.remove_now().unwrap();
    }
}
