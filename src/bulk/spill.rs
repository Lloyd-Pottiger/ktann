//! Process-private spill scratch: quota tracking, checksummed streams, and bounded-fan-out
//! multi-level partition shuffles for the local Bulk Build driver.
//!
//! All files live in one process-private spill directory removed when the attempt ends, so
//! writes skip temporary renames and `fsync` while protecting every frame (header and body)
//! and every file with an `xxh3_64` checksum. [`SpillBuckets`] bounds simultaneous open
//! spill descriptors to at most 64, peak split scratch overhead to `~1 / SPILL_FANOUT`, and
//! total file opens to `O(partitions)`.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{Error, ErrorKind, Result};

use super::files::{corrupt, io_error, read_at_exact};
use super::lock_mutex;
use super::sharded::ScratchCursor;

/// Maximum writers open during one split pass (`63 writers + 1 reader = 64` open FDs).
pub(crate) const SPILL_FANOUT: usize = 63;

/// Per-shuffle fan-out during Scatter where `vec` and `ids` stay open simultaneously
/// (`32 + 32 = 64` open FDs).
pub(crate) const SCATTER_SPILL_FANOUT: usize = 32;

/// Per-frame header size: `partition(4) + tag_a(4) + tag_b(4) + len(8) + checksum(8)`.
const FRAME_HEADER_BYTES: usize = 28;

/// Buffered writer size per open spill group (`64 * 32 KiB = 2 MiB` worst case).
const SPILL_WRITE_BUF_BYTES: usize = 32 * 1024;

/// Buffered reader size for sequential spill split and read passes.
const SPILL_READ_BUF_BYTES: usize = 64 * 1024;

/// Upper cap for whole-file scratch write buffers.
const SCRATCH_WRITE_BUF_MAX: usize = 256 * 1024;

/// Test-only file-open counter (zero-sized in production builds).
#[derive(Clone, Default)]
struct OpenCounter {
    #[cfg(test)]
    count: Arc<std::sync::atomic::AtomicU64>,
}

impl OpenCounter {
    fn record(&self) {
        #[cfg(test)]
        self.count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    fn get(&self) -> u64 {
        self.count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[derive(Default)]
struct QuotaState {
    committed: u64,
    reserved: u64,
    peak: u64,
    written: u64,
    files: HashMap<PathBuf, u64>,
}

impl QuotaState {
    fn live_bytes(&self) -> Result<u64> {
        self.committed
            .checked_add(self.reserved)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }
}

/// Tracks simultaneous and cumulative spill-scratch bytes against `scratch_bytes`,
/// reserving bytes before writing and updating live totals in `O(1)` on writes, appends,
/// and removals.
pub(crate) struct ScratchQuota {
    limit: u64,
    state: Mutex<QuotaState>,
}

impl ScratchQuota {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            limit,
            state: Mutex::new(QuotaState::default()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, QuotaState> {
        lock_mutex(&self.state)
    }

    /// Reserves `additional_bytes` for an append without committing until the write succeeds.
    fn reserve_append(&self, additional_bytes: u64) -> Result<()> {
        let mut st = self.lock_state();
        let projected = st
            .live_bytes()?
            .checked_add(additional_bytes)
            .filter(|&n| n <= self.limit)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        st.reserved = st
            .reserved
            .checked_add(additional_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        st.peak = st.peak.max(projected);
        Ok(())
    }

    /// Commits a previously reserved append on success, or releases the reservation on error.
    fn finish_append(&self, path: &Path, additional_bytes: u64, ok: bool) {
        let mut st = self.lock_state();
        st.reserved = st.reserved.saturating_sub(additional_bytes);
        if !ok {
            return;
        }
        if let Some(entry) = st.files.get_mut(path) {
            *entry = entry.saturating_add(additional_bytes);
        } else {
            st.files.insert(path.to_path_buf(), additional_bytes);
        }
        st.committed = st.committed.saturating_add(additional_bytes);
        if let Ok(live) = st.live_bytes() {
            st.peak = st.peak.max(live);
        }
        st.written = st.written.saturating_add(additional_bytes);
    }

    fn write_exact(
        &self,
        path: &Path,
        expected_bytes: u64,
        check: &dyn Fn() -> Result<()>,
        write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<u64> {
        check()?;
        {
            let mut st = self.lock_state();
            let credit = st.files.get(path).copied().unwrap_or(0);
            let projected = st
                .live_bytes()?
                .saturating_sub(credit)
                .checked_add(expected_bytes)
                .filter(|&n| n <= self.limit)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            st.reserved = st
                .reserved
                .checked_add(expected_bytes)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            st.peak = st.peak.max(projected);
        }
        let buf_cap = usize::try_from(expected_bytes)
            .unwrap_or(SCRATCH_WRITE_BUF_MAX)
            .clamp(64, SCRATCH_WRITE_BUF_MAX);
        let written = write_scratch_file(path, buf_cap, write_fn);
        let mut st = self.lock_state();
        st.reserved = st.reserved.saturating_sub(expected_bytes);
        let prev = st.files.remove(path).unwrap_or(0);
        st.committed = st.committed.saturating_sub(prev);
        let actual = written?;
        if actual != expected_bytes {
            let _ = fs::remove_file(path);
            return Err(corrupt());
        }
        st.files.insert(path.to_path_buf(), actual);
        st.committed = st.committed.saturating_add(actual);
        if let Ok(live) = st.live_bytes() {
            st.peak = st.peak.max(live);
        }
        st.written = st.written.saturating_add(actual);
        Ok(actual)
    }

    pub(crate) fn release_path(&self, path: &Path) {
        let mut st = self.lock_state();
        if let Some(prev) = st.files.remove(path) {
            st.committed = st.committed.saturating_sub(prev);
        }
    }

    pub(crate) fn peak(&self) -> u64 {
        self.lock_state().peak
    }

    pub(crate) fn written(&self) -> u64 {
        self.lock_state().written
    }

    #[cfg(test)]
    pub(crate) fn live(&self) -> u64 {
        self.lock_state().committed
    }
}

fn write_scratch_file(
    path: &Path,
    buf_cap: usize,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<u64> {
    let result = (|| -> Result<u64> {
        let file = File::create(path).map_err(io_error)?;
        let mut writer = BufWriter::with_capacity(buf_cap, file);
        write_fn(&mut writer)?;
        writer.flush().map_err(io_error)?;
        let file = writer.into_inner().map_err(|e| io_error(e.into_error()))?;
        Ok(file.metadata().map_err(io_error)?.len())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

/// Streaming writer that updates a running `xxh3_64` digest while forwarding bytes.
struct HashingWriter<W> {
    inner: W,
    hasher: Xxh3,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Xxh3::new(),
        }
    }

    fn finish(self) -> (W, u64) {
        (self.inner, self.hasher.digest())
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Streaming reader bounded to `remaining` body bytes while updating a running `xxh3_64`
/// digest, so callers decode large scratch files without holding the raw file in memory.
struct HashingReader<R> {
    inner: R,
    remaining: u64,
    hasher: Xxh3,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R, body_len: u64) -> Self {
        Self {
            inner,
            remaining: body_len,
            hasher: Xxh3::new(),
        }
    }

    fn finish(self) -> Result<(R, u64)> {
        if self.remaining != 0 {
            return Err(corrupt());
        }
        Ok((self.inner, self.hasher.digest()))
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 || buf.is_empty() {
            return Ok(0);
        }
        let max = usize::try_from(self.remaining).unwrap_or(usize::MAX);
        let limit = buf.len().min(max);
        let n = self.inner.read(&mut buf[..limit])?;
        self.hasher.update(&buf[..n]);
        self.remaining -= n as u64;
        Ok(n)
    }
}

/// Writes `body` followed by an 8-byte big-endian `xxh3_64` trailer.
pub(crate) fn write_checksummed_bytes(
    path: &Path,
    body: &[u8],
    quota: &ScratchQuota,
    check: &dyn Fn() -> Result<()>,
) -> Result<u64> {
    write_checksummed_stream(path, body.len() as u64, quota, check, |w| {
        w.write_all(body).map_err(io_error)
    })
}

/// Streams a checksummed scratch file directly to disk without buffering the full body in
/// memory, appending the trailing 8-byte big-endian `xxh3_64` digest.
pub(crate) fn write_checksummed_stream(
    path: &Path,
    expected_body_bytes: u64,
    quota: &ScratchQuota,
    check: &dyn Fn() -> Result<()>,
    write_body: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<u64> {
    let total_len = expected_body_bytes
        .checked_add(8)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    quota.write_exact(path, total_len, check, |w| {
        let mut hw = HashingWriter::new(w);
        write_body(&mut hw)?;
        let (w, checksum) = hw.finish();
        w.write_all(&checksum.to_be_bytes()).map_err(io_error)
    })
}

/// Reads an entire scratch file and verifies its trailing 8-byte `xxh3_64` trailer.
pub(crate) fn read_checksummed_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut raw = fs::read(path).map_err(io_error)?;
    if raw.len() < 8 {
        return Err(corrupt());
    }
    let body_len = raw.len() - 8;
    let expected = ScratchCursor::new(&raw[body_len..]).u64()?;
    if xxh3_64(&raw[..body_len]) != expected {
        return Err(corrupt());
    }
    raw.truncate(body_len);
    Ok(raw)
}

/// Streams a checksummed scratch file through `decode`, verifying exact body consumption and
/// the trailing 8-byte `xxh3_64` trailer without buffering the raw file in memory.
///
/// A missing file (`NotFound`) maps to `Corruption` because callers only open files whose
/// existence is guaranteed by committed stage metadata.
pub(crate) fn read_checksummed_stream<T>(
    path: &Path,
    decode: impl FnOnce(&mut dyn Read, u64) -> Result<T>,
) -> Result<T> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(corrupt()),
        Err(e) => return Err(io_error(e)),
    };
    let len = file.metadata().map_err(io_error)?.len();
    if len < 8 {
        return Err(corrupt());
    }
    let body_len = len - 8;
    let reader = BufReader::with_capacity(SPILL_READ_BUF_BYTES, file);
    let mut hr = HashingReader::new(reader, body_len);
    let value = decode(&mut hr, body_len)?;
    let (mut reader, actual_hash) = hr.finish()?;
    let mut trailer = [0_u8; 8];
    reader.read_exact(&mut trailer).map_err(io_error)?;
    if u64::from_be_bytes(trailer) != actual_hash {
        return Err(corrupt());
    }
    Ok(value)
}

/// Removes `path` if it exists and releases its quota bytes.
pub(crate) fn remove_scratch_file(path: &Path, quota: &ScratchQuota) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_error(e)),
    }
    quota.release_path(path);
    Ok(())
}

/// Partition span for subdividing `len` partitions under `fanout`:
/// - `<= fanout`: span `1` (direct per-partition files, zero split passes);
/// - `<= fanout^2`: span `fanout` (one split pass, full leaf groups of `fanout`);
/// - `> fanout^2`: span `ceil(len / fanout)` (balanced `fanout` groups so each split touches
///   at most `1 / fanout` of the data).
fn partition_span(len: u32, fanout: usize) -> u32 {
    let f = fanout as u32;
    if len <= f {
        1
    } else if u64::from(len) <= u64::from(f) * u64::from(f) {
        f
    } else {
        len.div_ceil(f)
    }
}

/// Computes the whole-frame checksum over `(partition, tag_a, tag_b, len, body_hash)`.
///
/// Protecting both the 20-byte header and the body digest detects corrupted partition IDs or
/// ordering tags while allowing splits to re-tag `partition` without re-hashing `body`.
fn frame_checksum(partition: u32, tag_a: u32, tag_b: u32, len: u64, body_hash: u64) -> u64 {
    let mut material = [0_u8; 28];
    material[0..4].copy_from_slice(&partition.to_be_bytes());
    material[4..8].copy_from_slice(&tag_a.to_be_bytes());
    material[8..12].copy_from_slice(&tag_b.to_be_bytes());
    material[12..20].copy_from_slice(&len.to_be_bytes());
    material[20..28].copy_from_slice(&body_hash.to_be_bytes());
    xxh3_64(&material)
}

fn write_frame(
    w: &mut BufWriter<File>,
    partition: u32,
    tag_a: u32,
    tag_b: u32,
    body: &[u8],
    body_hash: u64,
) -> Result<()> {
    let len = body.len() as u64;
    let checksum = frame_checksum(partition, tag_a, tag_b, len, body_hash);
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    header[0..4].copy_from_slice(&partition.to_be_bytes());
    header[4..8].copy_from_slice(&tag_a.to_be_bytes());
    header[8..12].copy_from_slice(&tag_b.to_be_bytes());
    header[12..20].copy_from_slice(&len.to_be_bytes());
    header[20..28].copy_from_slice(&checksum.to_be_bytes());
    w.write_all(&header).map_err(io_error)?;
    w.write_all(body).map_err(io_error)
}

struct FrameHeader {
    partition: u32,
    tag_a: u32,
    tag_b: u32,
    len: usize,
    checksum: u64,
}

impl FrameHeader {
    fn verify_body(&self, body: &[u8]) -> Result<u64> {
        let body_hash = xxh3_64(body);
        let expected = frame_checksum(
            self.partition,
            self.tag_a,
            self.tag_b,
            self.len as u64,
            body_hash,
        );
        if expected != self.checksum {
            return Err(corrupt());
        }
        Ok(body_hash)
    }
}

fn read_frame_header(r: &mut impl Read) -> Result<Option<FrameHeader>> {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    let mut read = 0;
    while read < FRAME_HEADER_BYTES {
        match r.read(&mut header[read..]) {
            Ok(0) => {
                return if read == 0 { Ok(None) } else { Err(corrupt()) };
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    let partition = u32::from_be_bytes(header[0..4].try_into().expect("4 bytes"));
    let tag_a = u32::from_be_bytes(header[4..8].try_into().expect("4 bytes"));
    let tag_b = u32::from_be_bytes(header[8..12].try_into().expect("4 bytes"));
    let len_u64 = u64::from_be_bytes(header[12..20].try_into().expect("8 bytes"));
    let checksum = u64::from_be_bytes(header[20..28].try_into().expect("8 bytes"));
    if len_u64 == 0 {
        return Err(corrupt());
    }
    let len = usize::try_from(len_u64).map_err(|_| corrupt())?;
    Ok(Some(FrameHeader {
        partition,
        tag_a,
        tag_b,
        len,
        checksum,
    }))
}

fn stream_frames(
    path: &Path,
    opens: &OpenCounter,
    check: &dyn Fn() -> Result<()>,
    mut visit: impl FnMut(&FrameHeader, &[u8], u64) -> Result<()>,
) -> Result<()> {
    let file = File::open(path).map_err(io_error)?;
    opens.record();
    let file_len = file.metadata().map_err(io_error)?.len();
    let mut reader = BufReader::with_capacity(SPILL_READ_BUF_BYTES, file);
    let mut body = Vec::new();
    let mut frames = 0_u64;
    let mut consumed = 0_u64;
    while let Some(hdr) = read_frame_header(&mut reader)? {
        if frames.is_multiple_of(64) {
            check()?;
        }
        frames += 1;
        let frame_bytes = (FRAME_HEADER_BYTES as u64)
            .checked_add(hdr.len as u64)
            .ok_or_else(corrupt)?;
        consumed = consumed.checked_add(frame_bytes).ok_or_else(corrupt)?;
        if consumed > file_len {
            return Err(corrupt());
        }
        body.resize(hdr.len, 0);
        reader.read_exact(&mut body).map_err(io_error)?;
        let body_hash = hdr.verify_body(&body)?;
        visit(&hdr, &body, body_hash)?;
    }
    Ok(())
}

/// Lazily opened, quota-accounted append writer for one spill slot.
///
/// Caches its `PathBuf` once and records `created` so downstream consumers never rely on
/// `Path::exists()` prechecks and never leak quota on open/write failure.
struct SpillFileWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    created: bool,
}

/// Tag and content digest carried alongside a spill frame body.
#[derive(Clone, Copy)]
struct FrameMeta {
    partition: u32,
    tag_a: u32,
    tag_b: u32,
    body_hash: u64,
}

fn group_range(group: usize, span: u32, total: u32) -> Range<u32> {
    let start = (group as u32).saturating_mul(span);
    let end = start.saturating_add(span).min(total);
    start..end
}

impl SpillFileWriter {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            writer: None,
            created: false,
        }
    }

    fn append_frame(
        &mut self,
        meta: FrameMeta,
        body: &[u8],
        quota: &ScratchQuota,
        opens: &OpenCounter,
    ) -> Result<()> {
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
                opens.record();
                self.writer = Some(BufWriter::with_capacity(SPILL_WRITE_BUF_BYTES, file));
                self.created = true;
            }
            let writer = self.writer.as_mut().ok_or_else(corrupt)?;
            write_frame(
                writer,
                meta.partition,
                meta.tag_a,
                meta.tag_b,
                body,
                meta.body_hash,
            )
        })();
        quota.finish_append(&self.path, frame_bytes, write_res.is_ok());
        write_res
    }

    fn flush_and_close(&mut self) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            writer.flush().map_err(io_error)?;
        }
        Ok(())
    }

    fn into_created_path(mut self) -> Result<Option<PathBuf>> {
        self.flush_and_close()?;
        Ok(self.created.then_some(self.path))
    }
}

/// Bounded-fan-out append-only partition writer for one spill shuffle (`vec`, `ids`, `loc`).
///
/// Producers append non-empty tagged slices concurrently into at most `fanout` top-level
/// group files (`l0`). Calling [`into_cursor`](Self::into_cursor) consumes the writer and
/// yields leaf batches of per-partition files while unlinking consumed parent files
/// immediately.
pub(crate) struct SpillBuckets {
    dir: PathBuf,
    prefix: String,
    num_partitions: u32,
    split_fanout: usize,
    l0_span: u32,
    quota: Arc<ScratchQuota>,
    writers: Vec<Mutex<SpillFileWriter>>,
    opens: OpenCounter,
}

impl SpillBuckets {
    pub(crate) fn new(
        dir: PathBuf,
        prefix: impl Into<String>,
        num_partitions: u32,
        write_fanout: usize,
        quota: Arc<ScratchQuota>,
    ) -> Self {
        Self::with_fanouts(
            dir,
            prefix,
            num_partitions,
            write_fanout,
            SPILL_FANOUT,
            quota,
        )
    }

    fn with_fanouts(
        dir: PathBuf,
        prefix: impl Into<String>,
        num_partitions: u32,
        write_fanout: usize,
        split_fanout: usize,
        quota: Arc<ScratchQuota>,
    ) -> Self {
        let prefix = prefix.into();
        let write_fanout = write_fanout.max(2);
        let split_fanout = split_fanout.max(2);
        let l0_span = partition_span(num_partitions, write_fanout);
        let l0_groups = if num_partitions == 0 {
            0
        } else {
            num_partitions.div_ceil(l0_span) as usize
        };
        let writers = (0..l0_groups)
            .map(|group| {
                let path = if l0_span == 1 {
                    partition_path(&dir, &prefix, group as u32)
                } else {
                    dir.join(format!("{prefix}-l0-{group:03}.bin"))
                };
                Mutex::new(SpillFileWriter::new(path))
            })
            .collect();
        Self {
            dir,
            prefix,
            num_partitions,
            split_fanout,
            l0_span,
            quota,
            writers,
            opens: OpenCounter::default(),
        }
    }

    /// Appends one non-empty tagged slice for `partition` to its top-level spill group.
    pub(crate) fn append(
        &self,
        partition: u32,
        tag_a: u32,
        tag_b: u32,
        body: &[u8],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        if body.is_empty() {
            return Ok(());
        }
        if partition >= self.num_partitions {
            return Err(corrupt());
        }
        check()?;
        let group = (partition / self.l0_span) as usize;
        let meta = FrameMeta {
            partition,
            tag_a,
            tag_b,
            body_hash: xxh3_64(body),
        };
        let mut slot = lock_mutex(self.writers.get(group).ok_or_else(corrupt)?);
        slot.append_frame(meta, body, &self.quota, &self.opens)
    }

    /// Flushes and closes every open top-level writer handle, releasing FDs before later
    /// stages open new spill files.
    pub(crate) fn flush_and_close(&self) -> Result<()> {
        for slot in &self.writers {
            lock_mutex(slot).flush_and_close()?;
        }
        Ok(())
    }

    /// Consumes this writer and transitions its top-level files into a [`SpillGroupCursor`],
    /// optionally routing cross-group `remap` entries so every group holds only its
    /// destination range.
    pub(crate) fn into_cursor(
        self,
        remap: Option<&[u32]>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<SpillGroupCursor> {
        if let Some(map) = remap
            && (map.len() != self.num_partitions as usize
                || map.iter().any(|&dst| dst >= self.num_partitions))
        {
            return Err(corrupt());
        }
        let l0_paths: Vec<Option<PathBuf>> = self
            .writers
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .into_created_path()
            })
            .collect::<Result<_>>()?;
        if self.num_partitions == 0 {
            return Ok(SpillGroupCursor {
                dir: self.dir,
                prefix: self.prefix,
                fanout: self.split_fanout,
                quota: self.quota,
                stack: Vec::new(),
                remap: None,
                opens: self.opens,
            });
        }
        if self.l0_span == 1 {
            // Direct per-partition files already exist: emit one ready leaf batch with zero
            // split passes.
            let mut per_dst: Vec<Vec<PathBuf>> = vec![Vec::new(); self.num_partitions as usize];
            for (orig, path) in l0_paths.into_iter().enumerate() {
                if let Some(path) = path {
                    let dst = remap.map_or(orig, |m| m[orig] as usize);
                    per_dst[dst].push(path);
                }
            }
            return Ok(SpillGroupCursor {
                dir: self.dir,
                prefix: self.prefix,
                fanout: self.split_fanout,
                quota: self.quota,
                stack: vec![CursorEntry::Ready(SpillLeafBatch {
                    range: 0..self.num_partitions,
                    files: per_dst,
                    opens: self.opens.clone(),
                })],
                remap: None,
                opens: self.opens,
            });
        }

        let group_count = l0_paths.len();
        let mut l0_inputs: Vec<Vec<PathBuf>> = vec![Vec::new(); group_count];
        if let Some(map) = remap {
            // Only rewrite top-level groups that have a cross-group outgoing remap; frames
            // staying in `g` route to `rm_writers[g]` alongside incoming remaps so no
            // separate `keep-*` writer or FD is needed.
            let mut rm_writers: Vec<SpillFileWriter> = (0..group_count)
                .map(|dst_g| {
                    SpillFileWriter::new(
                        self.dir.join(format!("{}-rm-{dst_g:03}.bin", self.prefix)),
                    )
                })
                .collect();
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
                stream_frames(&path, &self.opens, check, |hdr, body, body_hash| {
                    let orig = hdr.partition;
                    let dst = *map.get(orig as usize).ok_or_else(corrupt)?;
                    let dst_g = (dst / self.l0_span) as usize;
                    rm_writers[dst_g].append_frame(
                        FrameMeta {
                            partition: orig,
                            tag_a: hdr.tag_a,
                            tag_b: hdr.tag_b,
                            body_hash,
                        },
                        body,
                        &self.quota,
                        &self.opens,
                    )
                })?;
                remove_scratch_file(&path, &self.quota)?;
            }
            for (dst_g, writer) in rm_writers.into_iter().enumerate() {
                if let Some(rm_path) = writer.into_created_path()? {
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

        // Push in reverse so `pop()` visits groups `0..group_count` in ascending order.
        let mut stack = Vec::with_capacity(group_count);
        for g in (0..group_count).rev() {
            stack.push(CursorEntry::Group {
                level: 0,
                range: group_range(g, self.l0_span, self.num_partitions),
                inputs: std::mem::take(&mut l0_inputs[g]),
            });
        }
        Ok(SpillGroupCursor {
            dir: self.dir,
            prefix: self.prefix,
            fanout: self.split_fanout,
            quota: self.quota,
            stack,
            remap: remap.map(|m| m.to_vec()),
            opens: self.opens,
        })
    }
}

fn partition_path(dir: &Path, prefix: &str, partition: u32) -> PathBuf {
    dir.join(format!("{prefix}-p-{partition:06}.bin"))
}

enum CursorEntry {
    Ready(SpillLeafBatch),
    Group {
        level: u32,
        range: Range<u32>,
        inputs: Vec<PathBuf>,
    },
}

/// One materialized leaf batch of consecutive partitions (`range`), with each partition's
/// ready-to-read spill file(s) indexed by `partition - range.start`.
pub(crate) struct SpillLeafBatch {
    pub range: Range<u32>,
    files: Vec<Vec<PathBuf>>,
    opens: OpenCounter,
}

impl SpillLeafBatch {
    /// Returns the spill file(s) belonging to `partition` within this batch.
    pub(crate) fn files_for(&self, partition: u32) -> Result<&[PathBuf]> {
        let idx = partition
            .checked_sub(self.range.start)
            .ok_or_else(corrupt)? as usize;
        self.files.get(idx).map(Vec::as_slice).ok_or_else(corrupt)
    }

    /// Streams all frames for `partition` in file order (verifying whole-frame checksums),
    /// then unlinks the partition's spill files and releases their quota.
    pub(crate) fn consume_stream(
        &self,
        partition: u32,
        quota: &ScratchQuota,
        check: &dyn Fn() -> Result<()>,
        mut visit: impl FnMut(u32, u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        for path in self.files_for(partition)? {
            stream_frames(path, &self.opens, check, |hdr, body, _| {
                visit(hdr.tag_a, hdr.tag_b, body)
            })?;
            remove_scratch_file(path, quota)?;
        }
        Ok(())
    }

    /// Reads all frames for `partition` in strictly ascending `(tag_a, tag_b)` order without
    /// buffering raw bodies in memory, verifies whole-frame checksums, and unlinks the files.
    pub(crate) fn consume_ordered(
        &self,
        partition: u32,
        quota: &ScratchQuota,
        check: &dyn Fn() -> Result<()>,
        visit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        consume_partition_ordered(self.files_for(partition)?, quota, &self.opens, check, visit)
    }
}

/// Iterative multi-level splitter yielding consecutive leaf batches of at most `fanout`
/// per-partition files while unlinking every parent group file immediately after splitting.
pub(crate) struct SpillGroupCursor {
    dir: PathBuf,
    prefix: String,
    fanout: usize,
    quota: Arc<ScratchQuota>,
    stack: Vec<CursorEntry>,
    remap: Option<Vec<u32>>,
    opens: OpenCounter,
}

impl SpillGroupCursor {
    /// Materializes the next leaf batch of `<= fanout` partitions, returning `Ok(None)` once
    /// all partitions have been yielded.
    pub(crate) fn next_leaf_batch(
        &mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<SpillLeafBatch>> {
        while let Some(entry) = self.stack.pop() {
            check()?;
            match entry {
                CursorEntry::Ready(batch) => return Ok(Some(batch)),
                CursorEntry::Group {
                    level,
                    range,
                    inputs,
                } => {
                    let len = range.end.saturating_sub(range.start);
                    if len as usize <= self.fanout {
                        let count = len as usize;
                        let files = self
                            .split_inputs(
                                level,
                                &range,
                                count,
                                &inputs,
                                check,
                                |dst| (dst - range.start) as usize,
                                |idx| {
                                    partition_path(
                                        &self.dir,
                                        &self.prefix,
                                        range.start + idx as u32,
                                    )
                                },
                            )?
                            .into_iter()
                            .map(|p| p.into_iter().collect())
                            .collect();
                        for p in &inputs {
                            remove_scratch_file(p, &self.quota)?;
                        }
                        return Ok(Some(SpillLeafBatch {
                            range,
                            files,
                            opens: self.opens.clone(),
                        }));
                    }
                    let child_span = partition_span(len, self.fanout);
                    let child_count = len.div_ceil(child_span) as usize;
                    let next_level = level + 1;
                    let child_paths = self.split_inputs(
                        level,
                        &range,
                        child_count,
                        &inputs,
                        check,
                        |dst| ((dst - range.start) / child_span) as usize,
                        |c| {
                            self.dir.join(format!(
                                "{}-l{next_level}-{:06}-{c:03}.bin",
                                self.prefix, range.start
                            ))
                        },
                    )?;
                    for p in &inputs {
                        remove_scratch_file(p, &self.quota)?;
                    }
                    for c in (0..child_count).rev() {
                        let c_start = range.start + (c as u32) * child_span;
                        let c_end = c_start.saturating_add(child_span).min(range.end);
                        let files = child_paths[c].clone().into_iter().collect();
                        self.stack.push(CursorEntry::Group {
                            level: next_level,
                            range: c_start..c_end,
                            inputs: files,
                        });
                    }
                }
            }
        }
        Ok(None)
    }

    fn resolve_partition(&self, level: u32, raw_partition: u32) -> Result<u32> {
        if level == 0
            && let Some(map) = self.remap.as_deref()
        {
            return map.get(raw_partition as usize).copied().ok_or_else(corrupt);
        }
        Ok(raw_partition)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared bounded-fan-out splitter for both leaf partition files and intermediate child groups"
    )]
    fn split_inputs(
        &self,
        level: u32,
        range: &Range<u32>,
        slot_count: usize,
        inputs: &[PathBuf],
        check: &dyn Fn() -> Result<()>,
        slot_of: impl Fn(u32) -> usize,
        path_of: impl Fn(usize) -> PathBuf,
    ) -> Result<Vec<Option<PathBuf>>> {
        let mut writers: Vec<SpillFileWriter> = (0..slot_count)
            .map(|idx| SpillFileWriter::new(path_of(idx)))
            .collect();
        for input in inputs {
            stream_frames(input, &self.opens, check, |hdr, body, body_hash| {
                let dst = self.resolve_partition(level, hdr.partition)?;
                if dst < range.start || dst >= range.end {
                    return Err(corrupt());
                }
                let idx = slot_of(dst);
                writers.get_mut(idx).ok_or_else(corrupt)?.append_frame(
                    FrameMeta {
                        partition: dst,
                        tag_a: hdr.tag_a,
                        tag_b: hdr.tag_b,
                        body_hash,
                    },
                    body,
                    &self.quota,
                    &self.opens,
                )
            })?;
        }
        writers
            .into_iter()
            .map(SpillFileWriter::into_created_path)
            .collect()
    }

    #[cfg(test)]
    fn file_opens(&self) -> u64 {
        self.opens.get()
    }
}

struct IndexedFrame {
    partition: u32,
    tag_a: u32,
    tag_b: u32,
    path_idx: usize,
    body_offset: u64,
    len: usize,
    checksum: u64,
}

fn consume_partition_ordered(
    paths: &[PathBuf],
    quota: &ScratchQuota,
    opens: &OpenCounter,
    check: &dyn Fn() -> Result<()>,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if paths.is_empty() {
        return Ok(());
    }
    let mut files = Vec::with_capacity(paths.len());
    let mut index: Vec<IndexedFrame> = Vec::new();
    let mut already_sorted = true;
    let mut prev_key: Option<(u32, u32)> = None;

    for (path_idx, path) in paths.iter().enumerate() {
        check()?;
        let mut file = File::open(path).map_err(io_error)?;
        opens.record();
        let file_len = file.metadata().map_err(io_error)?.len();
        let mut offset = 0_u64;
        let mut seen = 0_u64;
        while let Some(hdr) = read_frame_header(&mut file)? {
            if seen.is_multiple_of(64) {
                check()?;
            }
            seen += 1;
            let body_offset = offset
                .checked_add(FRAME_HEADER_BYTES as u64)
                .ok_or_else(corrupt)?;
            let next_offset = body_offset
                .checked_add(hdr.len as u64)
                .ok_or_else(corrupt)?;
            if next_offset > file_len {
                return Err(corrupt());
            }
            let key = (hdr.tag_a, hdr.tag_b);
            if prev_key.is_some_and(|p| key < p) {
                already_sorted = false;
            }
            prev_key = Some(key);
            index.push(IndexedFrame {
                partition: hdr.partition,
                tag_a: hdr.tag_a,
                tag_b: hdr.tag_b,
                path_idx,
                body_offset,
                len: hdr.len,
                checksum: hdr.checksum,
            });
            file.seek(SeekFrom::Start(next_offset)).map_err(io_error)?;
            offset = next_offset;
        }
        files.push(file);
    }

    if already_sorted {
        // Sequential buffered read without per-frame seeks.
        drop(files);
        for path in paths {
            stream_frames(path, opens, check, |_, body, _| visit(body))?;
            remove_scratch_file(path, quota)?;
        }
        return Ok(());
    }

    index.sort_by_key(|f| (f.tag_a, f.tag_b));
    let mut buf = Vec::new();
    for (i, entry) in index.iter().enumerate() {
        if i.is_multiple_of(32) {
            check()?;
        }
        let file = files.get(entry.path_idx).ok_or_else(corrupt)?;
        buf.resize(entry.len, 0);
        read_at_exact(file, &mut buf, entry.body_offset)?;
        let hdr = FrameHeader {
            partition: entry.partition,
            tag_a: entry.tag_a,
            tag_b: entry.tag_b,
            len: entry.len,
            checksum: entry.checksum,
        };
        hdr.verify_body(&buf)?;
        visit(&buf)?;
    }
    drop(files);
    for path in paths {
        remove_scratch_file(path, quota)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_buckets_cover_empty_direct_two_level_three_level_remap_and_ordering() {
        let ok = || Ok(());

        // Zero-partition edge case yields no batches and leaks no quota.
        let empty_dir = tempfile::tempdir().unwrap();
        let empty_quota = Arc::new(ScratchQuota::new(4096));
        let empty = SpillBuckets::with_fanouts(
            empty_dir.path().to_path_buf(),
            "empty",
            0,
            4,
            4,
            Arc::clone(&empty_quota),
        );
        let mut empty_cursor = empty.into_cursor(None, &ok).unwrap();
        assert!(empty_cursor.next_leaf_batch(&ok).unwrap().is_none());
        assert_eq!(empty_quota.live(), 0);

        // Direct (3 <= 4), 2-level (10 <= 16), 3-level (25 > 16) with fanout=4.
        for (partitions, with_remap) in [(3_u32, false), (3, true), (10, false), (25, true)] {
            let dir = tempfile::tempdir().unwrap();
            let quota = Arc::new(ScratchQuota::new(64 * 1024 * 1024));
            let buckets = SpillBuckets::with_fanouts(
                dir.path().to_path_buf(),
                "vec",
                partitions,
                4,
                4,
                Arc::clone(&quota),
            );
            let mut remap: Vec<u32> = (0..partitions).collect();
            if with_remap && partitions >= 3 {
                remap[0] = partitions - 1;
                remap[1] = 2;
            }
            let mut expected: Vec<Vec<(u32, u32, Vec<u8>)>> = vec![Vec::new(); partitions as usize];
            for run in [2_u32, 0, 1] {
                for p in (0..partitions).rev() {
                    if (run + p) % 2 == 0 {
                        let body = format!("r{run}-p{p}").into_bytes();
                        buckets.append(p, run, p, &body, &ok).unwrap();
                        let dst = remap[p as usize] as usize;
                        expected[dst].push((run, p, body));
                    }
                }
            }
            for list in &mut expected {
                list.sort_by_key(|(r, p, _)| (*r, *p));
            }
            let mut cursor = buckets
                .into_cursor(with_remap.then_some(remap.as_slice()), &ok)
                .unwrap();
            let mut got: Vec<Vec<Vec<u8>>> = vec![Vec::new(); partitions as usize];
            let mut seen = 0_u32;
            while let Some(batch) = cursor.next_leaf_batch(&ok).unwrap() {
                assert!(batch.range.len() <= 4 || partitions <= 4);
                for p in batch.range.clone() {
                    batch
                        .consume_ordered(p, &quota, &ok, |body| {
                            got[p as usize].push(body.to_vec());
                            Ok(())
                        })
                        .unwrap();
                    seen += 1;
                }
            }
            assert_eq!(seen, partitions);
            for p in 0..partitions as usize {
                let exp: Vec<Vec<u8>> = expected[p].iter().map(|(_, _, b)| b.clone()).collect();
                assert_eq!(got[p], exp, "mismatch at partition {p} (P={partitions})");
            }
            assert_eq!(quota.live(), 0, "all spill scratch must be released");
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn spill_buckets_bound_file_opens_and_support_over_65536_partitions() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let quota = Arc::new(ScratchQuota::new(64 * 1024 * 1024));
        let buckets = SpillBuckets::new(
            dir.path().to_path_buf(),
            "ids",
            300,
            SCATTER_SPILL_FANOUT,
            Arc::clone(&quota),
        );
        for run in 0..200_u32 {
            for p in 0..300_u32 {
                buckets.append(p, run, 0, b"xy", &ok).unwrap();
            }
        }
        let mut cursor = buckets.into_cursor(None, &ok).unwrap();
        let mut total = 0_usize;
        while let Some(batch) = cursor.next_leaf_batch(&ok).unwrap() {
            for p in batch.range.clone() {
                batch
                    .consume_stream(p, &quota, &ok, |_, _, b| {
                        assert_eq!(b, b"xy");
                        total += 1;
                        Ok(())
                    })
                    .unwrap();
            }
        }
        assert_eq!(total, 200 * 300);
        // Total opens across write, split, and consumption stay O(partitions), not O(runs * P).
        assert!(
            cursor.file_opens() < 1_000,
            "expected O(partitions) opens, got {}",
            cursor.file_opens()
        );
        assert_eq!(quota.live(), 0);

        // Over 65,536 partitions (e.g., tight-memory ID buckets) splits cleanly.
        let dir2 = tempfile::tempdir().unwrap();
        let quota2 = Arc::new(ScratchQuota::new(64 * 1024 * 1024));
        let many = 70_000_u32;
        let b2 = SpillBuckets::new(
            dir2.path().to_path_buf(),
            "big",
            many,
            SPILL_FANOUT,
            Arc::clone(&quota2),
        );
        for p in [0, 123, 65_535, 65_536, 69_999] {
            b2.append(p, 7, 0, &p.to_be_bytes(), &ok).unwrap();
        }
        let mut c2 = b2.into_cursor(None, &ok).unwrap();
        let mut found = Vec::new();
        while let Some(batch) = c2.next_leaf_batch(&ok).unwrap() {
            for p in batch.range.clone() {
                batch
                    .consume_stream(p, &quota2, &ok, |t, _, b| {
                        assert_eq!(t, 7);
                        found.push((p, u32::from_be_bytes(b.try_into().unwrap())));
                        Ok(())
                    })
                    .unwrap();
            }
        }
        assert_eq!(
            found,
            vec![
                (0, 0),
                (123, 123),
                (65_535, 65_535),
                (65_536, 65_536),
                (69_999, 69_999),
            ]
        );
        assert_eq!(quota2.live(), 0);
    }

    #[test]
    fn spill_buckets_detect_header_and_body_tamper_truncation_and_enforce_quota() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let quota = Arc::new(ScratchQuota::new(40));
        let buckets = SpillBuckets::new(
            dir.path().to_path_buf(),
            "q",
            4,
            SPILL_FANOUT,
            Arc::clone(&quota),
        );
        // 28-byte header + 12-byte body = 40 bytes fits; next append exceeds 40-byte quota.
        buckets.append(0, 5, 9, &[1_u8; 12], &ok).unwrap();
        assert_eq!(
            buckets.append(1, 0, 0, &[2_u8; 1], &ok).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        // Failed append must not leak quota.
        assert_eq!(quota.live(), 40);
        let mut cursor = buckets.into_cursor(None, &ok).unwrap();
        let batch = cursor.next_leaf_batch(&ok).unwrap().unwrap();
        let p0 = batch.files_for(0).unwrap()[0].clone();
        let orig = fs::read(&p0).unwrap();

        // Tamper a header tag byte (`tag_a` at offset 4) and verify fail-closed `Corruption`.
        let mut bad_hdr = orig.clone();
        bad_hdr[7] ^= 0x01;
        fs::write(&p0, &bad_hdr).unwrap();
        assert_eq!(
            batch
                .consume_stream(0, &quota, &ok, |_, _, _| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Tamper one payload byte and verify fail-closed `Corruption`.
        let mut bad_body = orig.clone();
        *bad_body.last_mut().unwrap() ^= 0xff;
        fs::write(&p0, &bad_body).unwrap();
        assert_eq!(
            batch
                .consume_stream(0, &quota, &ok, |_, _, _| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Truncate inside the header and verify fail-closed `Corruption`.
        let mut trunc = orig;
        trunc.truncate(10);
        fs::write(&p0, &trunc).unwrap();
        assert_eq!(
            batch
                .consume_ordered(0, &quota, &ok, |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Quota exceeded during a multi-level split fails with `LimitExceeded`:
        // 2 * 36 = 72 bytes fit initially, then splitting needs 72 + 36 > 80 before parent unlink.
        let split_dir = tempfile::tempdir().unwrap();
        let split_quota = Arc::new(ScratchQuota::new(80));
        let split_b = SpillBuckets::with_fanouts(
            split_dir.path().to_path_buf(),
            "sp",
            8,
            4,
            4,
            Arc::clone(&split_quota),
        );
        split_b.append(0, 0, 0, &[7_u8; 8], &ok).unwrap();
        split_b.append(1, 0, 0, &[8_u8; 8], &ok).unwrap();
        let mut split_c = split_b.into_cursor(None, &ok).unwrap();
        assert_eq!(
            split_c.next_leaf_batch(&ok).err().unwrap().kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn checksummed_stream_write_and_read_round_trip_and_reject_tamper() {
        let ok = || Ok(());
        let dir = tempfile::tempdir().unwrap();
        let quota = ScratchQuota::new(4096);
        let p_buf = dir.path().join("buf.bin");
        let p_stream = dir.path().join("stream.bin");
        let payload = b"streaming checksummed shard body payload";
        write_checksummed_bytes(&p_buf, payload, &quota, &ok).unwrap();
        write_checksummed_stream(&p_stream, payload.len() as u64, &quota, &ok, |w| {
            w.write_all(&payload[..10]).map_err(io_error)?;
            w.write_all(&payload[10..]).map_err(io_error)
        })
        .unwrap();
        assert_eq!(fs::read(&p_buf).unwrap(), fs::read(&p_stream).unwrap());
        let streamed: Vec<u8> = read_checksummed_stream(&p_stream, |r, len| {
            let mut out = vec![0_u8; len as usize];
            r.read_exact(&mut out).map_err(io_error)?;
            Ok(out)
        })
        .unwrap();
        assert_eq!(streamed, payload);

        // Tampering fails closed on streaming read; missing file is `Corruption`.
        let mut bad = fs::read(&p_stream).unwrap();
        bad[0] ^= 0xff;
        fs::write(&p_stream, &bad).unwrap();
        assert_eq!(
            read_checksummed_stream(&p_stream, |r, len| {
                let mut out = vec![0_u8; len as usize];
                r.read_exact(&mut out).map_err(io_error)?;
                Ok(out)
            })
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            read_checksummed_stream(&dir.path().join("missing.bin"), |_, _| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
