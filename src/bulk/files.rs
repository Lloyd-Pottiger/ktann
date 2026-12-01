//! Segmented immutable input files and atomic workspace file helpers.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, Result};
use crate::storage::FORMAT_VERSION;
use crate::storage::values::MAX_VALUE_BYTES;

const MAGIC: &[u8; 7] = b"KTANNBF";
const HEADER_BYTES: u64 = 42;
const SEGMENTS_HEADER_BYTES: u64 = 46;
const SEGMENT_ENTRY_BYTES: u64 = 48;
const FRAME_CHECKSUM_BYTES: usize = 8;
const FRAME_OVERHEAD: u64 = 4 + FRAME_CHECKSUM_BYTES as u64;
const IO_BUFFER_BYTES: usize = 256 * 1024;
const MAX_OPEN_SEGMENTS: usize = 32;

const KIND_INPUT: u8 = 0;
const KIND_SEGMENTS_INDEX: u8 = 1;
const KIND_SEGMENT_DATA: u8 = 2;

/// Target maximum records per immutable input segment, enabling parallel ingestion.
const SEGMENT_MAX_ITEMS: u64 = 16_384;
/// Target maximum framed bytes per immutable input segment.
const SEGMENT_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Size of the canonical input snapshot manifest.
pub const INPUT_MANIFEST_BYTES: usize = 90;

/// Identity of a sealed segmented [`super::InputSnapshot`].
///
/// Paths are excluded so snapshots remain relocatable across directories and
/// hosts. Persist this value in the owning build descriptor rather than
/// trusting an unverified file in a worker directory after restart.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputManifest {
    binding: [u8; 32],
    items: u64,
    bytes: u64,
    digest: [u8; 32],
}

impl InputManifest {
    fn header(kind: u8, binding: &[u8; 32]) -> [u8; HEADER_BYTES as usize] {
        let mut bytes = [0; HEADER_BYTES as usize];
        bytes[..7].copy_from_slice(MAGIC);
        bytes[7..9].copy_from_slice(&FORMAT_VERSION.to_be_bytes());
        bytes[9] = kind;
        bytes[10..].copy_from_slice(binding);
        bytes
    }

    /// Number of records across all segments in the snapshot.
    #[must_use]
    pub const fn items(&self) -> u64 {
        self.items
    }

    /// Exact total length of `segments.bin` plus all segment data files.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// SHA-256 of `segments.bin`, which binds every segment's count, length, and SHA-256.
    #[must_use]
    pub const fn sha256(&self) -> &[u8; 32] {
        &self.digest
    }

    /// Canonical 90-byte representation persisted in a [`crate::storage::values::BuildDescriptor`].
    #[must_use]
    pub fn encode(&self) -> [u8; INPUT_MANIFEST_BYTES] {
        let mut bytes = [0; INPUT_MANIFEST_BYTES];
        bytes[..HEADER_BYTES as usize].copy_from_slice(&Self::header(KIND_INPUT, &self.binding));
        bytes[42..50].copy_from_slice(&self.items.to_be_bytes());
        bytes[50..58].copy_from_slice(&self.bytes.to_be_bytes());
        bytes[58..].copy_from_slice(&self.digest);
        bytes
    }

    /// Decodes a bounded manifest; it does not verify referenced snapshot files.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::UnsupportedFormat`] on version mismatch and
    /// [`ErrorKind::Corruption`] on malformed or inconsistent bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != INPUT_MANIFEST_BYTES {
            return Err(corrupt());
        }
        let binding = parse_header(&bytes[..42], KIND_INPUT)?;
        let manifest = Self {
            binding,
            items: u64::from_be_bytes(bytes[42..50].try_into().expect("fixed count")),
            bytes: u64::from_be_bytes(bytes[50..58].try_into().expect("fixed length")),
            digest: bytes[58..].try_into().expect("fixed digest"),
        };
        if manifest.bytes < SEGMENTS_HEADER_BYTES
            || (manifest.items == 0 && manifest.bytes != SEGMENTS_HEADER_BYTES)
            || (manifest.items > 0
                && manifest.items > (manifest.bytes - SEGMENTS_HEADER_BYTES) / (FRAME_OVERHEAD + 1))
        {
            return Err(corrupt());
        }
        Ok(manifest)
    }

    pub(super) fn matches(&self, binding: [u8; 32]) -> bool {
        self.binding == binding
    }
}

fn parse_header(bytes: &[u8], expected_kind: u8) -> Result<[u8; 32]> {
    if bytes.len() < HEADER_BYTES as usize || &bytes[..7] != MAGIC {
        return Err(corrupt());
    }
    if u16::from_be_bytes(bytes[7..9].try_into().expect("fixed version")) != FORMAT_VERSION {
        return Err(Error::new(ErrorKind::UnsupportedFormat));
    }
    if bytes[9] != expected_kind {
        return Err(corrupt());
    }
    Ok(bytes[10..42].try_into().expect("fixed binding"))
}

/// Verified metadata for one immutable segment file `seg-{index:08x}.bin`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SegmentMeta {
    pub items: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

pub(crate) fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

pub(crate) fn io_error(error: std::io::Error) -> Error {
    Error::new(if error.kind() == std::io::ErrorKind::UnexpectedEof {
        ErrorKind::Corruption
    } else {
        ErrorKind::Backend
    })
}

pub(crate) fn segment_file_name(index: usize) -> String {
    format!("seg-{index:08x}.bin")
}

const SEGMENT_PARTIAL_NAME: &str = "data.partial";

fn sync_dir(path: &Path) -> Result<()> {
    File::open(path)
        .and_then(|d| d.sync_all())
        .map_err(io_error)
}

fn write_sealed_file(dir: &Path, partial: &str, final_name: &str, bytes: &[u8]) -> Result<()> {
    let partial_path = dir.join(partial);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial_path)
        .map_err(io_error)?;
    file.write_all(bytes).map_err(io_error)?;
    file.sync_all().map_err(io_error)?;
    drop(file);
    fs::rename(&partial_path, dir.join(final_name)).map_err(io_error)?;
    sync_dir(dir)
}

struct ActiveSegment {
    index: usize,
    file: BufWriter<File>,
    hash: Sha256,
    items: u64,
    bytes: u64,
}

/// Streams records into bounded segment files inside a newly created directory.
pub(super) struct SegmentedWriter {
    directory: PathBuf,
    binding: [u8; 32],
    segments: Vec<SegmentMeta>,
    active: Option<ActiveSegment>,
    total_items: u64,
    data_bytes: u64,
    quota: u64,
}

impl SegmentedWriter {
    pub(super) fn new(directory: &Path, binding: [u8; 32], quota: u64) -> Result<Self> {
        let min_bytes = SEGMENTS_HEADER_BYTES + INPUT_MANIFEST_BYTES as u64;
        if quota < min_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        fs::create_dir(directory).map_err(io_error)?;
        Ok(Self {
            directory: directory.to_path_buf(),
            binding,
            segments: Vec::new(),
            active: None,
            total_items: 0,
            data_bytes: 0,
            quota,
        })
    }

    pub(super) fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let length = u32::try_from(bytes.len()).map_err(|_| Error::invalid_argument())?;
        if bytes.is_empty() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let rotate = self.active.as_ref().is_some_and(|seg| {
            seg.items >= SEGMENT_MAX_ITEMS
                || seg.bytes.saturating_add(FRAME_OVERHEAD + u64::from(length)) > SEGMENT_MAX_BYTES
        });
        if rotate {
            self.finish_active()?;
        }
        let new_seg_overhead = if self.active.is_none() {
            HEADER_BYTES + SEGMENT_ENTRY_BYTES
        } else {
            0
        };
        let committed_index_bytes =
            SEGMENTS_HEADER_BYTES + (self.segments.len() as u64) * SEGMENT_ENTRY_BYTES;
        let active_index_bytes = u64::from(self.active.is_some()) * SEGMENT_ENTRY_BYTES;
        let projected = committed_index_bytes
            .checked_add(active_index_bytes)
            .and_then(|n| n.checked_add(self.data_bytes))
            .and_then(|n| n.checked_add(new_seg_overhead))
            .and_then(|n| n.checked_add(FRAME_OVERHEAD + u64::from(length)))
            .and_then(|n| n.checked_add(INPUT_MANIFEST_BYTES as u64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if projected > self.quota {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        if self.active.is_none() {
            let index = self.segments.len();
            if u32::try_from(index).is_err() {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(self.directory.join(SEGMENT_PARTIAL_NAME))
                .map_err(io_error)?;
            let mut file = BufWriter::with_capacity(IO_BUFFER_BYTES, file);
            let header = InputManifest::header(KIND_SEGMENT_DATA, &self.binding);
            file.write_all(&header).map_err(io_error)?;
            let mut hash = Sha256::new();
            hash.update(header);
            self.data_bytes += HEADER_BYTES;
            self.active = Some(ActiveSegment {
                index,
                file,
                hash,
                items: 0,
                bytes: HEADER_BYTES,
            });
        }
        let seg = self.active.as_mut().expect("active segment");
        let len_bytes = length.to_be_bytes();
        let frame_checksum = xxh3_64(bytes).to_be_bytes();
        seg.file.write_all(&len_bytes).map_err(io_error)?;
        seg.file.write_all(bytes).map_err(io_error)?;
        seg.file.write_all(&frame_checksum).map_err(io_error)?;
        seg.hash.update(len_bytes);
        seg.hash.update(bytes);
        seg.hash.update(frame_checksum);
        let added = FRAME_OVERHEAD + u64::from(length);
        seg.bytes += added;
        seg.items += 1;
        self.data_bytes += added;
        self.total_items += 1;
        Ok(())
    }

    fn finish_active(&mut self) -> Result<()> {
        let Some(mut seg) = self.active.take() else {
            return Ok(());
        };
        seg.file.flush().map_err(io_error)?;
        let inner = seg
            .file
            .into_inner()
            .map_err(|e| io_error(e.into_error()))?;
        inner.sync_all().map_err(io_error)?;
        drop(inner);
        let sha256: [u8; 32] = seg.hash.finalize().into();
        fs::rename(
            self.directory.join(SEGMENT_PARTIAL_NAME),
            self.directory.join(segment_file_name(seg.index)),
        )
        .map_err(io_error)?;
        self.segments.push(SegmentMeta {
            items: seg.items,
            bytes: seg.bytes,
            sha256,
        });
        Ok(())
    }

    pub(super) fn seal(mut self) -> Result<(PathBuf, InputManifest, Vec<SegmentMeta>)> {
        self.finish_active()?;
        let count =
            u32::try_from(self.segments.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut index_bytes =
            Vec::with_capacity(SEGMENTS_HEADER_BYTES as usize + self.segments.len() * 48);
        index_bytes.extend_from_slice(&InputManifest::header(KIND_SEGMENTS_INDEX, &self.binding));
        index_bytes.extend_from_slice(&count.to_be_bytes());
        for seg in &self.segments {
            index_bytes.extend_from_slice(&seg.items.to_be_bytes());
            index_bytes.extend_from_slice(&seg.bytes.to_be_bytes());
            index_bytes.extend_from_slice(&seg.sha256);
        }
        let digest: [u8; 32] = Sha256::digest(&index_bytes).into();
        let total_bytes = (index_bytes.len() as u64)
            .checked_add(self.data_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        write_sealed_file(
            &self.directory,
            "segments.partial",
            "segments.bin",
            &index_bytes,
        )?;
        let manifest = InputManifest {
            binding: self.binding,
            items: self.total_items,
            bytes: total_bytes,
            digest,
        };
        write_sealed_file(
            &self.directory,
            "manifest.partial",
            "manifest.bin",
            &manifest.encode(),
        )?;
        sync_dir(
            self.directory
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?;
        Ok((self.directory, manifest, self.segments))
    }
}

/// Validates `manifest.bin`, `segments.bin`, and segment file sizes on snapshot reopen.
pub(super) fn open_segments(
    directory: &Path,
    expected: &InputManifest,
) -> Result<Vec<SegmentMeta>> {
    let mut manifest_file = File::open(directory.join("manifest.bin")).map_err(io_error)?;
    if manifest_file.metadata().map_err(io_error)?.len() != INPUT_MANIFEST_BYTES as u64 {
        return Err(corrupt());
    }
    let mut manifest_bytes = [0; INPUT_MANIFEST_BYTES];
    manifest_file
        .read_exact(&mut manifest_bytes)
        .map_err(io_error)?;
    if InputManifest::decode(&manifest_bytes)? != *expected {
        return Err(corrupt());
    }

    let mut seg_file = File::open(directory.join("segments.bin")).map_err(io_error)?;
    let seg_file_len = seg_file.metadata().map_err(io_error)?.len();
    if seg_file_len < SEGMENTS_HEADER_BYTES
        || !(seg_file_len - SEGMENTS_HEADER_BYTES).is_multiple_of(SEGMENT_ENTRY_BYTES)
    {
        return Err(corrupt());
    }
    let count_from_len = (seg_file_len - SEGMENTS_HEADER_BYTES) / SEGMENT_ENTRY_BYTES;
    if count_from_len > u64::from(u32::MAX) || seg_file_len > 256 * 1024 * 1024 {
        return Err(corrupt());
    }
    let mut index_bytes = vec![0; seg_file_len as usize];
    seg_file.read_exact(&mut index_bytes).map_err(io_error)?;
    let binding = parse_header(&index_bytes[..42], KIND_SEGMENTS_INDEX)?;
    if <[u8; 32]>::from(Sha256::digest(&index_bytes)) != expected.digest
        || binding != expected.binding
    {
        return Err(corrupt());
    }
    let count = u32::from_be_bytes(index_bytes[42..46].try_into().expect("count")) as usize;
    if count as u64 != count_from_len {
        return Err(corrupt());
    }
    let mut segments = Vec::with_capacity(count);
    let mut sum_items = 0_u64;
    let mut sum_bytes = seg_file_len;
    for i in 0..count {
        let base = 46 + i * 48;
        let items = u64::from_be_bytes(index_bytes[base..base + 8].try_into().expect("items"));
        let bytes = u64::from_be_bytes(index_bytes[base + 8..base + 16].try_into().expect("bytes"));
        let sha256: [u8; 32] = index_bytes[base + 16..base + 48]
            .try_into()
            .expect("sha256");
        if items == 0
            || bytes < HEADER_BYTES
            || items > (bytes - HEADER_BYTES) / (FRAME_OVERHEAD + 1)
        {
            return Err(corrupt());
        }
        let actual_len = fs::metadata(directory.join(segment_file_name(i)))
            .map_err(io_error)?
            .len();
        if actual_len != bytes {
            return Err(corrupt());
        }
        sum_items = sum_items.checked_add(items).ok_or_else(corrupt)?;
        sum_bytes = sum_bytes.checked_add(bytes).ok_or_else(corrupt)?;
        segments.push(SegmentMeta {
            items,
            bytes,
            sha256,
        });
    }
    if sum_items != expected.items || sum_bytes != expected.bytes {
        return Err(corrupt());
    }
    Ok(segments)
}

/// Streams and checksum-verifies one immutable input segment.
pub(crate) struct SegmentReader {
    file: BufReader<File>,
    hash: Sha256,
    meta: SegmentMeta,
    remaining: u64,
    consumed: u64,
    maximum_frame: usize,
    done: bool,
    verified_tracker: Option<(Arc<[Mutex<bool>]>, usize)>,
}

impl SegmentReader {
    pub(crate) fn open(
        directory: &Path,
        index: usize,
        binding: [u8; 32],
        meta: SegmentMeta,
        maximum_frame: usize,
        verified_tracker: Option<(Arc<[Mutex<bool>]>, usize)>,
    ) -> Result<Self> {
        Self::open_with_capacity(
            directory,
            index,
            binding,
            meta,
            maximum_frame,
            IO_BUFFER_BYTES,
            verified_tracker,
        )
    }

    pub(crate) fn open_strided(
        directory: &Path,
        index: usize,
        binding: [u8; 32],
        meta: SegmentMeta,
        maximum_frame: usize,
    ) -> Result<Self> {
        Self::open_with_capacity(
            directory,
            index,
            binding,
            meta,
            maximum_frame,
            IO_BUFFER_BYTES,
            None,
        )
    }

    fn open_with_capacity(
        directory: &Path,
        index: usize,
        binding: [u8; 32],
        meta: SegmentMeta,
        maximum_frame: usize,
        buffer_capacity: usize,
        verified_tracker: Option<(Arc<[Mutex<bool>]>, usize)>,
    ) -> Result<Self> {
        let file = File::open(directory.join(segment_file_name(index))).map_err(io_error)?;
        if file.metadata().map_err(io_error)?.len() != meta.bytes {
            return Err(corrupt());
        }
        let mut reader = Self {
            file: BufReader::with_capacity(buffer_capacity, file),
            hash: Sha256::new(),
            meta,
            remaining: meta.items,
            consumed: 0,
            maximum_frame,
            done: false,
            verified_tracker,
        };
        let mut header = [0; HEADER_BYTES as usize];
        reader.read(&mut header)?;
        if parse_header(&header, KIND_SEGMENT_DATA)? != binding {
            return Err(corrupt());
        }
        Ok(reader)
    }

    fn read(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.file.read_exact(bytes).map_err(io_error)?;
        self.hash.update(&*bytes);
        self.consumed += bytes.len() as u64;
        Ok(())
    }

    fn frame(&mut self) -> Result<Option<(u64, u32, Bytes)>> {
        if self.remaining == 0 {
            let mut tail = [0];
            if self.consumed != self.meta.bytes
                || self.file.read(&mut tail).map_err(io_error)? != 0
                || <[u8; 32]>::from(self.hash.clone().finalize()) != self.meta.sha256
            {
                return Err(corrupt());
            }
            if let Some((flags, idx)) = &self.verified_tracker
                && let Some(flag) = flags.get(*idx)
            {
                *flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
            }
            return Ok(None);
        }
        let frame_offset = self.consumed;
        let mut length = [0; 4];
        self.read(&mut length)?;
        let body_len = u32::from_be_bytes(length);
        let length = body_len as usize;
        if length == 0
            || length > self.maximum_frame
            || length as u64 + FRAME_CHECKSUM_BYTES as u64
                > self.meta.bytes.saturating_sub(self.consumed)
        {
            return Err(corrupt());
        }
        let mut bytes = vec![0; length];
        self.read(&mut bytes)?;
        let mut checksum = [0_u8; FRAME_CHECKSUM_BYTES];
        self.read(&mut checksum)?;
        if xxh3_64(&bytes).to_be_bytes() != checksum {
            return Err(corrupt());
        }
        self.remaining -= 1;
        Ok(Some((frame_offset, body_len, Bytes::from(bytes))))
    }

    pub(crate) fn next_frame_with_span(&mut self) -> Option<Result<(u64, u32, Bytes)>> {
        if self.done {
            return None;
        }
        match self.frame() {
            Ok(Some(item)) => Some(Ok(item)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }

    pub(crate) fn next_frame(&mut self) -> Option<Result<Bytes>> {
        self.next_frame_with_span()
            .map(|res| res.map(|(_, _, bytes)| bytes))
    }

    /// Reads every `stride`-th record across the full segment while skipping intermediate
    /// frame bodies within the read buffer (falling back to `seek_relative` only for large
    /// payloads exceeding half the buffer capacity).
    pub(crate) fn visit_strided_frames(
        mut self,
        stride: u64,
        mut on_frame: impl FnMut(Bytes) -> Result<()>,
    ) -> Result<()> {
        let stride = stride.max(1);
        let mut idx = 0_u64;
        while self.remaining > 0 {
            let mut len_b = [0_u8; 4];
            self.file.read_exact(&mut len_b).map_err(io_error)?;
            self.consumed += 4;
            let body_len = u32::from_be_bytes(len_b) as usize;
            let skip_bytes = (body_len as u64)
                .checked_add(FRAME_CHECKSUM_BYTES as u64)
                .ok_or_else(corrupt)?;
            if body_len == 0
                || body_len > self.maximum_frame
                || skip_bytes > self.meta.bytes.saturating_sub(self.consumed)
            {
                return Err(corrupt());
            }
            if idx.is_multiple_of(stride) {
                let mut bytes = vec![0_u8; body_len];
                self.file.read_exact(&mut bytes).map_err(io_error)?;
                let mut checksum = [0_u8; FRAME_CHECKSUM_BYTES];
                self.file.read_exact(&mut checksum).map_err(io_error)?;
                self.consumed += skip_bytes;
                if xxh3_64(&bytes).to_be_bytes() != checksum {
                    return Err(corrupt());
                }
                on_frame(Bytes::from(bytes))?;
            } else {
                skip_buffered(&mut self.file, skip_bytes)?;
                self.consumed += skip_bytes;
            }
            self.remaining -= 1;
            idx += 1;
        }
        if self.consumed != self.meta.bytes {
            return Err(corrupt());
        }
        Ok(())
    }
}

/// Advances `reader` by `skip_bytes` without discarding buffered bytes on small record
/// skips, while still using `seek_relative` to jump over large opaque payloads.
fn skip_buffered(reader: &mut BufReader<File>, mut skip_bytes: u64) -> Result<()> {
    let seek_threshold = (reader.capacity() / 2).max(4096) as u64;
    let avail = reader.buffer().len() as u64;
    if skip_bytes <= avail {
        reader.consume(skip_bytes as usize);
        return Ok(());
    }
    reader.consume(avail as usize);
    skip_bytes -= avail;
    if skip_bytes > seek_threshold {
        let delta = i64::try_from(skip_bytes).map_err(|_| corrupt())?;
        reader.seek_relative(delta).map_err(io_error)?;
        return Ok(());
    }
    while skip_bytes > 0 {
        let buf = reader.fill_buf().map_err(io_error)?;
        if buf.is_empty() {
            return Err(corrupt());
        }
        let take = (buf.len() as u64).min(skip_bytes) as usize;
        reader.consume(take);
        skip_bytes -= take as u64;
    }
    Ok(())
}

struct OpenSegment {
    file: File,
    bytes: u64,
    last_used: u64,
}

/// Bounded segment-handle cache with exact-frame `pread`, true LRU FD eviction, and optional
/// single-flight whole-segment authentication.
///
/// Retains at most `MAX_OPEN_SEGMENTS` (`32`) open OS file descriptors regardless of segment
/// count (`O(1)` FDs even at 610,000+ segments), coordinates first-access whole-segment SHA-256
/// verification per segment across threads (when `verify_segments` is enabled), and reads each
/// requested record frame at its exact byte span into a reusable scratch buffer while always
/// verifying per-frame `xxh3_64` checksums.
pub(crate) struct SegmentFileReader<'a> {
    directory: &'a Path,
    binding: [u8; 32],
    segments: &'a [SegmentMeta],
    verified: &'a [Mutex<bool>],
    open_files: HashMap<u32, OpenSegment>,
    access_tick: u64,
    verify_segments: bool,
    scratch: Vec<u8>,
}

impl<'a> SegmentFileReader<'a> {
    #[must_use]
    pub(crate) fn new(
        directory: &'a Path,
        binding: [u8; 32],
        segments: &'a [SegmentMeta],
        verified: &'a [Mutex<bool>],
    ) -> Self {
        Self {
            directory,
            binding,
            segments,
            verified,
            open_files: HashMap::with_capacity(MAX_OPEN_SEGMENTS),
            access_tick: 0,
            verify_segments: true,
            scratch: Vec::with_capacity(4096),
        }
    }

    /// Controls whether newly opened segments run full-file SHA-256 verification before `pread`.
    ///
    /// Defaults to `true`. Setting `false` skips whole-segment SHA-256 re-hashing (for stages
    /// running after `STAGE_SCATTER` has already verified every segment) while still checking
    /// segment size, header magic/version/kind/binding on open, and per-frame `xxh3_64` on read.
    #[cfg_attr(not(test), expect(dead_code, reason = "Wave 2 pipeline-opt seam"))]
    #[must_use]
    pub(crate) fn with_verify_segments(mut self, verify: bool) -> Self {
        self.verify_segments = verify;
        self
    }

    fn next_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.wrapping_add(1);
        self.access_tick
    }

    pub(crate) fn read_frame(&mut self, seg_idx: u32, offset: u64, body_len: u32) -> Result<Bytes> {
        let tick = self.next_tick();
        if !self.open_files.contains_key(&seg_idx) {
            let meta = self.segments.get(seg_idx as usize).ok_or_else(corrupt)?;
            let mut file = File::open(self.directory.join(segment_file_name(seg_idx as usize)))
                .map_err(io_error)?;
            if file.metadata().map_err(io_error)?.len() != meta.bytes || meta.bytes < HEADER_BYTES {
                return Err(corrupt());
            }
            if !self.verify_segments {
                let mut header = [0_u8; HEADER_BYTES as usize];
                file.read_exact(&mut header).map_err(io_error)?;
                if parse_header(&header, KIND_SEGMENT_DATA)? != self.binding {
                    return Err(corrupt());
                }
            } else if let Some(lock) = self.verified.get(seg_idx as usize) {
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                if *done {
                    let mut header = [0_u8; HEADER_BYTES as usize];
                    file.read_exact(&mut header).map_err(io_error)?;
                    if parse_header(&header, KIND_SEGMENT_DATA)? != self.binding {
                        return Err(corrupt());
                    }
                } else {
                    verify_whole_segment(&mut file, self.binding, *meta)?;
                    *done = true;
                }
            } else {
                verify_whole_segment(&mut file, self.binding, *meta)?;
            }
            if self.open_files.len() >= MAX_OPEN_SEGMENTS
                && let Some((&lru_key, _)) = self
                    .open_files
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used)
            {
                self.open_files.remove(&lru_key);
            }
            self.open_files.insert(
                seg_idx,
                OpenSegment {
                    file,
                    bytes: meta.bytes,
                    last_used: tick,
                },
            );
        } else if let Some(entry) = self.open_files.get_mut(&seg_idx) {
            entry.last_used = tick;
        }
        let entry = self.open_files.get(&seg_idx).expect("opened segment");
        let file = &entry.file;
        let seg_bytes = entry.bytes;
        let body_usize = body_len as usize;
        if offset < HEADER_BYTES || body_usize == 0 || body_usize > MAX_VALUE_BYTES {
            return Err(corrupt());
        }
        let total = 4_usize
            .checked_add(body_usize)
            .and_then(|n| n.checked_add(FRAME_CHECKSUM_BYTES))
            .ok_or_else(corrupt)?;
        let end_offset = offset.checked_add(total as u64).ok_or_else(corrupt)?;
        if end_offset > seg_bytes {
            return Err(corrupt());
        }
        self.scratch.resize(total, 0);
        read_at_exact(file, &mut self.scratch[..total], offset)?;
        validate_frame_bytes(&self.scratch[..total], body_len)?;
        Ok(Bytes::copy_from_slice(&self.scratch[4..4 + body_usize]))
    }
}

fn verify_whole_segment(
    file: &mut File,
    expected_binding: [u8; 32],
    meta: SegmentMeta,
) -> Result<()> {
    use std::io::{Seek as _, SeekFrom};
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut header = [0_u8; HEADER_BYTES as usize];
    file.read_exact(&mut header).map_err(io_error)?;
    if parse_header(&header, KIND_SEGMENT_DATA)? != expected_binding {
        return Err(corrupt());
    }
    let mut hasher = Sha256::new();
    hasher.update(header);
    let mut buf = vec![0_u8; IO_BUFFER_BYTES];
    let mut remaining = meta.bytes - HEADER_BYTES;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        file.read_exact(&mut buf[..to_read]).map_err(io_error)?;
        hasher.update(&buf[..to_read]);
        remaining -= to_read as u64;
    }
    if <[u8; 32]>::from(hasher.finalize()) != meta.sha256 {
        return Err(corrupt());
    }
    Ok(())
}

pub(crate) fn read_at_exact(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset).map_err(io_error)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek as _, SeekFrom};
        let mut cloned = file.try_clone().map_err(io_error)?;
        cloned.seek(SeekFrom::Start(offset)).map_err(io_error)?;
        cloned.read_exact(buf).map_err(io_error)
    }
}

fn validate_frame_bytes(buf: &[u8], body_len: u32) -> Result<()> {
    let body_usize = body_len as usize;
    if u32::from_be_bytes(buf[..4].try_into().expect("frame len")) != body_len {
        return Err(corrupt());
    }
    let body = &buf[4..4 + body_usize];
    if xxh3_64(body).to_be_bytes() != buf[4 + body_usize..] {
        return Err(corrupt());
    }
    Ok(())
}

pub(crate) fn make_temp_path(path: &Path) -> Result<PathBuf> {
    let mut nonce = [0_u8; 16];
    getrandom::fill(&mut nonce).map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    let nonce_hex: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(Error::invalid_argument)?;
    Ok(path.with_file_name(format!(".{file_name}.tmp-{nonce_hex}")))
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "retained for durable temp-file callers")
)]
pub(crate) fn write_temp_file(
    temp_path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<u64> {
    write_temp_file_with_sync(temp_path, true, write_fn)
}

pub(crate) fn write_temp_file_with_sync(
    temp_path: &Path,
    fsync: bool,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<u64> {
    let result = (|| -> Result<u64> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp_path)
            .map_err(io_error)?;
        let mut writer = BufWriter::with_capacity(IO_BUFFER_BYTES, file);
        write_fn(&mut writer)?;
        writer.flush().map_err(io_error)?;
        let file = writer.into_inner().map_err(|e| io_error(e.into_error()))?;
        let bytes = file.metadata().map_err(io_error)?.len();
        if fsync {
            file.sync_all().map_err(io_error)?;
        }
        Ok(bytes)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp_path);
    }
    result
}

pub(crate) fn sync_parent_dir(path: &Path) -> Result<()> {
    sync_dir(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_segments(
        dir: &Path,
        binding: [u8; 32],
        seg_payloads: &[Vec<Vec<u8>>],
    ) -> Vec<SegmentMeta> {
        let mut metas = Vec::with_capacity(seg_payloads.len());
        for (idx, frames) in seg_payloads.iter().enumerate() {
            let mut raw = Vec::new();
            raw.extend_from_slice(&InputManifest::header(KIND_SEGMENT_DATA, &binding));
            for body in frames {
                raw.extend_from_slice(&(body.len() as u32).to_be_bytes());
                raw.extend_from_slice(body);
                raw.extend_from_slice(&xxh3_64(body).to_be_bytes());
            }
            let sha256: [u8; 32] = Sha256::digest(&raw).into();
            fs::write(dir.join(segment_file_name(idx)), &raw).unwrap();
            metas.push(SegmentMeta {
                items: frames.len() as u64,
                bytes: raw.len() as u64,
                sha256,
            });
        }
        metas
    }

    #[test]
    fn segment_file_reader_evicts_true_lru_and_respects_verify_toggle() {
        let dir = tempfile::tempdir().unwrap();
        let binding = [0xab_u8; 32];
        let seg_count = MAX_OPEN_SEGMENTS + 3;
        let payloads: Vec<Vec<Vec<u8>>> = (0..seg_count)
            .map(|i| {
                vec![
                    format!("seg-{i}-frame-0").into_bytes(),
                    format!("seg-{i}-frame-1").into_bytes(),
                ]
            })
            .collect();
        let metas = write_test_segments(dir.path(), binding, &payloads);
        let verified: Vec<Mutex<bool>> = (0..seg_count).map(|_| Mutex::new(false)).collect();

        let mut reader = SegmentFileReader::new(dir.path(), binding, &metas, &verified);
        // Open segment 0 first, then segments 1..MAX_OPEN_SEGMENTS, touching segment 0 again so
        // segment 1 (not segment 0!) becomes the LRU victim when segment MAX_OPEN_SEGMENTS opens.
        let frame0_len = payloads[0][0].len() as u32;
        assert_eq!(
            reader
                .read_frame(0, HEADER_BYTES, frame0_len)
                .unwrap()
                .as_ref(),
            payloads[0][0].as_slice()
        );
        for (s, seg_frames) in payloads.iter().enumerate().take(MAX_OPEN_SEGMENTS).skip(1) {
            let len = seg_frames[0].len() as u32;
            assert_eq!(
                reader
                    .read_frame(s as u32, HEADER_BYTES, len)
                    .unwrap()
                    .as_ref(),
                seg_frames[0].as_slice()
            );
        }
        assert_eq!(reader.open_files.len(), MAX_OPEN_SEGMENTS);
        // Refresh segment 0 so segment 1 is now the least recently used entry.
        assert_eq!(
            reader
                .read_frame(0, HEADER_BYTES, frame0_len)
                .unwrap()
                .as_ref(),
            payloads[0][0].as_slice()
        );
        let next_s = MAX_OPEN_SEGMENTS;
        let next_len = payloads[next_s][0].len() as u32;
        assert_eq!(
            reader
                .read_frame(next_s as u32, HEADER_BYTES, next_len)
                .unwrap()
                .as_ref(),
            payloads[next_s][0].as_slice()
        );
        assert_eq!(reader.open_files.len(), MAX_OPEN_SEGMENTS);
        assert!(reader.open_files.contains_key(&0));
        assert!(!reader.open_files.contains_key(&1));
        assert!(reader.open_files.contains_key(&(next_s as u32)));

        // Corrupt frame 1 of segment 2 in place: with `verify_segments = false`, frame 0 still
        // validates by its own per-frame `xxh3_64` without re-hashing the whole segment, while
        // reading the tampered frame 1 fails closed immediately with `Corruption`.
        let seg2_path = dir.path().join(segment_file_name(2));
        let mut seg2_bytes = fs::read(&seg2_path).unwrap();
        let f0_len = payloads[2][0].len();
        let f1_offset = HEADER_BYTES + FRAME_OVERHEAD + f0_len as u64;
        seg2_bytes[f1_offset as usize + 5] ^= 0xff;
        fs::write(&seg2_path, &seg2_bytes).unwrap();

        let fresh_verified: Vec<Mutex<bool>> = (0..seg_count).map(|_| Mutex::new(false)).collect();
        let mut fast_reader = SegmentFileReader::new(dir.path(), binding, &metas, &fresh_verified)
            .with_verify_segments(false);
        assert_eq!(
            fast_reader
                .read_frame(2, HEADER_BYTES, f0_len as u32)
                .unwrap()
                .as_ref(),
            payloads[2][0].as_slice()
        );
        assert!(!*fresh_verified[2].lock().unwrap());
        assert_eq!(
            fast_reader
                .read_frame(2, f1_offset, payloads[2][1].len() as u32)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Default `verify_segments = true` rejects segment 2 immediately on whole-segment SHA-256.
        let mut strict_reader =
            SegmentFileReader::new(dir.path(), binding, &metas, &fresh_verified);
        assert_eq!(
            strict_reader
                .read_frame(2, HEADER_BYTES, f0_len as u32)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn strided_reader_handles_buffered_and_large_payload_skips_and_detects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let binding = [0x55_u8; 32];
        // Mix small records (stay in buffer across boundary) and one large record (> IO_BUFFER_BYTES / 2)
        // that exercises the `seek_relative` fallback path.
        let mut frames = Vec::new();
        for i in 0..40_usize {
            if i == 17 {
                frames.push(vec![0x7a_u8; IO_BUFFER_BYTES]);
            } else {
                frames.push(vec![(i as u8).wrapping_add(1); 10_000]);
            }
        }
        let metas = write_test_segments(dir.path(), binding, &[frames.clone()]);

        let reader =
            SegmentReader::open_strided(dir.path(), 0, binding, metas[0], MAX_VALUE_BYTES).unwrap();
        let mut visited = Vec::new();
        reader
            .visit_strided_frames(5, |bytes| {
                visited.push(bytes.to_vec());
                Ok(())
            })
            .unwrap();
        let expected: Vec<_> = frames.iter().step_by(5).cloned().collect();
        assert_eq!(visited, expected);

        // Flip a byte inside a sampled frame (index 10) and verify immediate `Corruption`.
        let seg_path = dir.path().join(segment_file_name(0));
        let mut raw = fs::read(&seg_path).unwrap();
        let mut pos = HEADER_BYTES as usize;
        for f in frames.iter().take(10) {
            pos += FRAME_OVERHEAD as usize + f.len();
        }
        raw[pos + 4 + 10] ^= 1;
        fs::write(&seg_path, &raw).unwrap();
        let reader =
            SegmentReader::open_strided(dir.path(), 0, binding, metas[0], MAX_VALUE_BYTES).unwrap();
        assert_eq!(
            reader
                .visit_strided_frames(5, |_| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        let tmp = make_temp_path(&dir.path().join("out.bin")).unwrap();
        assert_eq!(
            write_temp_file(&tmp, |w| w.write_all(b"durable").map_err(io_error)).unwrap(),
            7
        );
        assert_eq!(fs::read(&tmp).unwrap(), b"durable");
    }
}
