//! Bridge-owned streaming capture and retryable completion through the core Bulk Build job.
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildOptions, BulkBuildReport, BulkSource, BulkWorkerOptions, Error,
    ErrorKind, Index, IndexConfig, OperationOptions, Record, Result, Value,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use serde_json::{Value as JsonValue, json};
use xxhash_rust::xxh3::xxh3_64;

const DISK_LIMIT: u64 = 64 * 1024 * 1024 * 1024;
const IO_BUF_BYTES: usize = 256 * 1024;
const SAMPLE_READ_BUF_BYTES: usize = 16 * 1024;
/// Upper cap on retained `(hash, offset)` sample index entries (`131,072 * 16 B = 2 MiB`).
const MAX_SAMPLE_INDEX_ENTRIES: usize = 131_072;

/// Bounded deterministic hash reservoir retaining the smallest `cap` `(xxh3_64(id), position)`
/// entries so `CapturedSource` can supply a representative planning sample in `O(cap)` RAM.
struct SampleReservoir {
    cap: usize,
    heap: BinaryHeap<(u64, u64)>,
}

impl SampleReservoir {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            heap: BinaryHeap::new(),
        }
    }

    fn offer(&mut self, id: &[u8], pos: u64) {
        if self.cap == 0 {
            return;
        }
        let key = (xxh3_64(id), pos);
        if self.heap.len() < self.cap {
            self.heap.push(key);
        } else if self.heap.peek().is_some_and(|&max| key < max) {
            self.heap.pop();
            self.heap.push(key);
        }
    }

    fn into_sorted_positions(mut self, target: usize, total: u64) -> Vec<u64> {
        if target == 0 || total <= target as u64 {
            return Vec::new();
        }
        while self.heap.len() > target {
            self.heap.pop();
        }
        let mut positions: Vec<u64> = self.heap.into_iter().map(|(_, pos)| pos).collect();
        positions.sort_unstable();
        positions
    }
}

/// Buffers captured records in memory up to `memory_limit`, spilling sequentially to one
/// un-fsynced local file if exceeded.
enum CaptureSink {
    Memory {
        records: Vec<Record>,
        approx_bytes: usize,
        limit: usize,
        spill_path: PathBuf,
        max_sample_cap: usize,
    },
    Disk {
        writer: BufWriter<File>,
        path: PathBuf,
        count: u64,
        bytes: u64,
        sample: SampleReservoir,
    },
}

impl CaptureSink {
    fn new(spill_path: PathBuf, limit: usize, max_sample_cap: usize) -> Self {
        Self::Memory {
            records: Vec::new(),
            approx_bytes: 0,
            limit,
            spill_path,
            max_sample_cap: max_sample_cap.min(MAX_SAMPLE_INDEX_ENTRIES),
        }
    }

    fn append(&mut self, batch: Vec<Record>) -> Result<()> {
        let batch_bytes: usize = batch.iter().map(approx_record_bytes).sum();
        if let Self::Memory {
            records,
            approx_bytes,
            limit,
            spill_path,
            max_sample_cap,
        } = self
        {
            if approx_bytes.saturating_add(batch_bytes) <= *limit {
                *approx_bytes = approx_bytes.saturating_add(batch_bytes);
                records.extend(batch);
                return Ok(());
            }
            let path = spill_path.clone();
            let file = File::create(&path).map_err(io)?;
            let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, file);
            let mut count = 0_u64;
            let mut bytes = 0_u64;
            let mut sample = SampleReservoir::new(*max_sample_cap);
            for rec in std::mem::take(records) {
                let offset = bytes;
                bytes += write_record(&mut writer, &rec)?;
                sample.offer(rec.id(), offset);
                count += 1;
            }
            *self = Self::Disk {
                writer,
                path,
                count,
                bytes,
                sample,
            };
        }
        if let Self::Disk {
            writer,
            count,
            bytes,
            sample,
            ..
        } = self
        {
            for rec in batch {
                let offset = *bytes;
                *bytes += write_record(writer, &rec)?;
                sample.offer(rec.id(), offset);
                *count += 1;
            }
        }
        Ok(())
    }

    fn seal(
        self,
        config: &IndexConfig,
        options: BulkBuildOptions,
        worker: &BulkWorkerOptions,
    ) -> Result<(Arc<CapturedSource>, u64)> {
        match self {
            Self::Memory {
                records,
                approx_bytes,
                ..
            } => {
                let target = options
                    .recommended_sample_items(config, records.len() as u64, worker)
                    .unwrap_or(0)
                    .min(MAX_SAMPLE_INDEX_ENTRIES);
                let sample_indices = if target > 0 && records.len() > target {
                    let mut reservoir = SampleReservoir::new(target);
                    for (idx, rec) in records.iter().enumerate() {
                        reservoir.offer(rec.id(), idx as u64);
                    }
                    reservoir
                        .into_sorted_positions(target, records.len() as u64)
                        .into_iter()
                        .map(|idx| idx as usize)
                        .collect()
                } else {
                    Vec::new()
                };
                Ok((
                    Arc::new(CapturedSource::Memory {
                        records,
                        sample_indices,
                    }),
                    approx_bytes as u64,
                ))
            }
            Self::Disk {
                mut writer,
                path,
                count,
                bytes,
                sample,
            } => {
                writer.flush().map_err(io)?;
                let target = options
                    .recommended_sample_items(config, count, worker)
                    .unwrap_or(0)
                    .min(MAX_SAMPLE_INDEX_ENTRIES);
                let sample_offsets = sample.into_sorted_positions(target, count);
                Ok((
                    Arc::new(CapturedSource::Disk {
                        path,
                        count,
                        sample_offsets,
                    }),
                    bytes,
                ))
            }
        }
    }
}

enum CapturedSource {
    Memory {
        records: Vec<Record>,
        sample_indices: Vec<usize>,
    },
    Disk {
        path: PathBuf,
        count: u64,
        sample_offsets: Vec<u64>,
    },
}

#[derive(Clone)]
struct CapturedSourceHandle(Arc<CapturedSource>);

impl BulkSource for CapturedSourceHandle {
    type Records = CapturedIter;
    type Sample = CapturedSampleIter;

    fn records(&self) -> Self::Records {
        self.0.iter()
    }

    fn sample(&self) -> Option<(Self::Sample, u64)> {
        self.0.sample_iter()
    }
}

impl CapturedSource {
    fn iter(self: &Arc<Self>) -> CapturedIter {
        match self.as_ref() {
            Self::Memory { .. } => CapturedIter::Memory {
                source: Arc::clone(self),
                pos: 0,
            },
            Self::Disk { path, count, .. } => match File::open(path) {
                Ok(file) => CapturedIter::Disk {
                    reader: BufReader::with_capacity(IO_BUF_BYTES, file),
                    remaining: *count,
                },
                Err(e) => CapturedIter::Failed(Some(io(e))),
            },
        }
    }

    fn sample_iter(self: &Arc<Self>) -> Option<(CapturedSampleIter, u64)> {
        match self.as_ref() {
            Self::Memory {
                records,
                sample_indices,
            } if !sample_indices.is_empty() => Some((
                CapturedSampleIter::Memory {
                    source: Arc::clone(self),
                    pos: 0,
                },
                records.len() as u64,
            )),
            Self::Disk {
                path,
                count,
                sample_offsets,
            } if !sample_offsets.is_empty() => {
                let iter = match File::open(path) {
                    Ok(file) => CapturedSampleIter::Disk {
                        source: Arc::clone(self),
                        reader: BufReader::with_capacity(SAMPLE_READ_BUF_BYTES, file),
                        pos: 0,
                    },
                    Err(e) => CapturedSampleIter::Failed(Some(io(e))),
                };
                Some((iter, *count))
            }
            _ => None,
        }
    }
}

enum CapturedIter {
    Memory {
        source: Arc<CapturedSource>,
        pos: usize,
    },
    Disk {
        reader: BufReader<File>,
        remaining: u64,
    },
    Failed(Option<Error>),
}

impl Iterator for CapturedIter {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Memory { source, pos } => {
                let CapturedSource::Memory { records, .. } = source.as_ref() else {
                    unreachable!()
                };
                let rec = records.get(*pos)?.clone();
                *pos += 1;
                Some(Ok(rec))
            }
            Self::Disk { reader, remaining } => {
                if *remaining == 0 {
                    return None;
                }
                *remaining -= 1;
                Some(read_record(reader))
            }
            Self::Failed(err) => err.take().map(Err),
        }
    }
}

enum CapturedSampleIter {
    Memory {
        source: Arc<CapturedSource>,
        pos: usize,
    },
    Disk {
        source: Arc<CapturedSource>,
        reader: BufReader<File>,
        pos: usize,
    },
    Failed(Option<Error>),
}

impl Iterator for CapturedSampleIter {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Memory { source, pos } => {
                let CapturedSource::Memory {
                    records,
                    sample_indices,
                } = source.as_ref()
                else {
                    unreachable!()
                };
                let &idx = sample_indices.get(*pos)?;
                *pos += 1;
                Some(Ok(records[idx].clone()))
            }
            Self::Disk {
                source,
                reader,
                pos,
            } => {
                let CapturedSource::Disk { sample_offsets, .. } = source.as_ref() else {
                    unreachable!()
                };
                let &offset = sample_offsets.get(*pos)?;
                *pos += 1;
                if let Err(err) = reader.seek(SeekFrom::Start(offset)) {
                    return Some(Err(io(err)));
                }
                Some(read_record(reader))
            }
            Self::Failed(err) => err.take().map(Err),
        }
    }
}

fn approx_record_bytes(rec: &Record) -> usize {
    rec.id()
        .len()
        .saturating_add(rec.vector().len().saturating_mul(4))
        .saturating_add(rec.payload().map_or(0, Bytes::len))
        .saturating_add(64)
}

fn write_record(w: &mut impl Write, rec: &Record) -> Result<u64> {
    let mut written = 0_u64;
    let id = rec.id();
    w.write_all(&(id.len() as u32).to_le_bytes()).map_err(io)?;
    w.write_all(id).map_err(io)?;
    written += 4 + id.len() as u64;

    let vec = rec.vector();
    w.write_all(&(vec.len() as u32).to_le_bytes()).map_err(io)?;
    let mut vec_buf = [0_u8; 1024];
    for chunk in vec.chunks(256) {
        for (dst, &x) in vec_buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *dst = x.to_le_bytes();
        }
        w.write_all(&vec_buf[..chunk.len() * 4]).map_err(io)?;
    }
    written += 4 + (vec.len() * 4) as u64;

    let fields = rec.fields();
    w.write_all(&(fields.len() as u16).to_le_bytes())
        .map_err(io)?;
    written += 2;
    for val in fields {
        match val {
            Value::Null => {
                w.write_all(&[0]).map_err(io)?;
                written += 1;
            }
            Value::Bool(b) => {
                w.write_all(&[1, u8::from(*b)]).map_err(io)?;
                written += 2;
            }
            Value::I64(n) => {
                w.write_all(&[2]).map_err(io)?;
                w.write_all(&n.to_le_bytes()).map_err(io)?;
                written += 9;
            }
            Value::F64(x) => {
                w.write_all(&[3]).map_err(io)?;
                w.write_all(&x.to_le_bytes()).map_err(io)?;
                written += 9;
            }
            Value::String(s) => {
                let bytes = s.as_bytes();
                w.write_all(&[4]).map_err(io)?;
                w.write_all(&(bytes.len() as u32).to_le_bytes())
                    .map_err(io)?;
                w.write_all(bytes).map_err(io)?;
                written += 5 + bytes.len() as u64;
            }
            _ => return Err(Error::new(ErrorKind::InvalidArgument)),
        }
    }

    match rec.payload() {
        None => {
            w.write_all(&[0]).map_err(io)?;
            written += 1;
        }
        Some(p) => {
            w.write_all(&[1]).map_err(io)?;
            w.write_all(&(p.len() as u32).to_le_bytes()).map_err(io)?;
            w.write_all(p).map_err(io)?;
            written += 5 + p.len() as u64;
        }
    }
    Ok(written)
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b).map_err(io)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0_u8; 2];
    r.read_exact(&mut b).map_err(io)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut b = [0_u8; 1];
    r.read_exact(&mut b).map_err(io)?;
    Ok(b[0])
}

fn read_record(r: &mut impl Read) -> Result<Record> {
    let id_len = read_u32(r)? as usize;
    let mut id = vec![0_u8; id_len];
    r.read_exact(&mut id).map_err(io)?;

    let dim = read_u32(r)? as usize;
    let mut vec = Vec::with_capacity(dim);
    let mut vec_buf = [0_u8; 1024];
    let mut remaining = dim;
    while remaining > 0 {
        let take = remaining.min(256);
        let bytes = &mut vec_buf[..take * 4];
        r.read_exact(bytes).map_err(io)?;
        for &chunk in bytes.as_chunks::<4>().0 {
            vec.push(f32::from_le_bytes(chunk));
        }
        remaining -= take;
    }

    let nfields = read_u16(r)? as usize;
    let mut fields = Vec::with_capacity(nfields);
    for _ in 0..nfields {
        let val = match read_u8(r)? {
            0 => Value::Null,
            1 => Value::Bool(read_u8(r)? != 0),
            2 => {
                let mut b = [0_u8; 8];
                r.read_exact(&mut b).map_err(io)?;
                Value::I64(i64::from_le_bytes(b))
            }
            3 => {
                let mut b = [0_u8; 8];
                r.read_exact(&mut b).map_err(io)?;
                Value::F64(f64::from_le_bytes(b))
            }
            4 => {
                let len = read_u32(r)? as usize;
                let mut b = vec![0_u8; len];
                r.read_exact(&mut b).map_err(io)?;
                let s = String::from_utf8(b).map_err(|_| Error::new(ErrorKind::Corruption))?;
                Value::string(s)?
            }
            _ => return Err(Error::new(ErrorKind::Corruption)),
        };
        fields.push(val);
    }

    let mut rec = Record::new(Bytes::from(id), vec, fields)?;
    if read_u8(r)? != 0 {
        let plen = read_u32(r)? as usize;
        let mut p = vec![0_u8; plen];
        r.read_exact(&mut p).map_err(io)?;
        rec = rec.with_payload(Bytes::from(p))?;
    }
    Ok(rec)
}

/// Captures one finite input and retains the core job across Optimize retries.
pub(super) struct Build<B: Backend> {
    root: PathBuf,
    config: IndexConfig,
    options: BulkBuildOptions,
    worker: BulkWorkerOptions,
    capture: Option<CaptureSink>,
    source: Option<Arc<CapturedSource>>,
    job: Option<BulkBuildJob<B>>,
    /// Effective controls and completed phase observations; available even on failure.
    pub(super) report: JsonValue,
}

fn io(error: std::io::Error) -> Error {
    Error::with_source(ErrorKind::Other, error)
}

impl<B: Backend> Build<B> {
    pub(super) fn new(
        root: PathBuf,
        config: IndexConfig,
        experiment: Option<crate::routing::Experiment>,
        rounds: u8,
        refinement_memory_bytes: usize,
    ) -> Result<Self> {
        if !root.is_absolute() {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        fs::create_dir(&root).map_err(io)?;
        fs::create_dir(root.join("workspace")).map_err(io)?;
        let mut worker = BulkWorkerOptions::new()
            .with_workspace(root.join("workspace"))?
            .with_scratch_bytes(DISK_LIMIT)?;
        let mut options = BulkBuildOptions::new()
            .with_sample_items(1024)?
            .with_refinement_rounds(rounds)?;
        if let Some(experiment) = experiment {
            options = experiment.bulk_options(Some(rounds));
            worker = experiment.worker(root.join("workspace"));
        }
        // Reset owns the worker memory ceiling.
        worker = worker.with_memory_bytes(refinement_memory_bytes)?;
        let max_sample_cap = options
            .recommended_sample_items(&config, u64::MAX, &worker)
            .unwrap_or(0);
        let capture = CaptureSink::new(
            root.join("records.bin"),
            refinement_memory_bytes / 2,
            max_sample_cap,
        );
        let mut report = JsonValue::Object(crate::report::bulk_build_settings(&options, &worker));
        report["refinement_memory_bytes"] = json!(refinement_memory_bytes);
        Ok(Self {
            root,
            config,
            options,
            worker,
            capture: Some(capture),
            source: None,
            job: None,
            report,
        })
    }

    /// Consuming the sink closes capture on failure; unacknowledged input is not replayed.
    pub(super) async fn append(&mut self, records: Vec<Record>) -> Result<()> {
        let mut capture = self
            .capture
            .take()
            .ok_or_else(|| Error::new(ErrorKind::InvalidArgument))?;
        self.capture = Some(
            tokio::task::spawn_blocking(move || {
                capture.append(records)?;
                Ok::<_, Error>(capture)
            })
            .await
            .map_err(|e| Error::with_source(ErrorKind::Other, e))??,
        );
        Ok(())
    }

    /// Retains the sealed source across reservation errors and the job across completion errors.
    pub(super) async fn complete(
        &mut self,
        runtime: &Runtime<B>,
        control: OperationOptions,
    ) -> Result<Index<B>> {
        if let Some(capture) = self.capture.take() {
            let start = Instant::now();
            let (config, options, worker) =
                (self.config.clone(), self.options, self.worker.clone());
            let (source, bytes) =
                tokio::task::spawn_blocking(move || capture.seal(&config, options, &worker))
                    .await
                    .map_err(|e| Error::with_source(ErrorKind::Other, e))??;
            self.report["snapshot_seconds"] = json!(start.elapsed().as_secs_f64());
            self.report["source_bytes"] = json!(bytes);
            self.source = Some(source);
        }
        let source = self
            .source
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::new(ErrorKind::InvalidArgument))?;
        if self.job.is_none() {
            self.job = Some(
                runtime
                    .start_bulk_build("vdbbench", self.config.clone())
                    .await?,
            );
        }
        let start = Instant::now();
        let (index, stages) = self
            .job
            .as_ref()
            .expect("reserved build")
            .with_operation(control)
            .complete_with_report(
                CapturedSourceHandle(source),
                self.options,
                self.worker.clone(),
            )
            .await?;
        self.report
            .as_object_mut()
            .expect("build report object")
            .extend(completion_report(stages, start.elapsed()));
        // Reclaim spilled source file off the Tokio executor once the Active index is published.
        self.source = None;
        let spill_path = self.root.join("records.bin");
        let _ = tokio::task::spawn_blocking(move || {
            let _ = fs::remove_file(spill_path);
        })
        .await;
        Ok(index)
    }
}

/// Core stage timings describe only the successful completion call, including reused stages.
fn completion_report(
    stages: BulkBuildReport,
    elapsed: Duration,
) -> serde_json::Map<String, JsonValue> {
    let publish_seconds = stages.publish().as_secs_f64();
    let report = json!({
        "in_memory_mode": stages.in_memory_mode(),
        "records": stages.records(),
        "trees": stages.trees(),
        "partitions": stages.partitions(),
        "entries": stages.entries(),
        "scratch_written_bytes": stages.scratch_written_bytes(),
        "peak_scratch_bytes": stages.peak_scratch_bytes(),
        "plan_seconds": stages.plan().as_secs_f64(),
        "ingest_seconds": stages.ingest().as_secs_f64(),
        "construct_seconds": stages.construct().as_secs_f64(),
        "emit_seconds": stages.emit().as_secs_f64(),
        "prepare_load_seconds": (elapsed.as_secs_f64() - publish_seconds).max(0.0),
        "publish_seconds": publish_seconds,
        "rotation_seed": stages.rotation_seed(),
    });
    report
        .as_object()
        .expect("completion report object")
        .clone()
}

#[cfg(all(test, feature = "rocksdb"))]
mod tests {
    use super::*;
    use bytes::Bytes;
    use ktann::api::{Metric, RuntimeConfig};
    use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
    use tokio_util::sync::CancellationToken;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_completion_resumes_the_same_job() {
        let directory = tempfile::tempdir().unwrap();
        let mut options = rocksdb::Options::default();
        options.create_if_missing(true);
        let database = ktann_rocksdb::open_database(&options, directory.path().join("db")).unwrap();
        let backend = RocksDbBackend::new(database, BackendNamespace::new("resume").unwrap());
        let runtime = Runtime::new(
            backend,
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let mut build = Build::new(
            directory.path().join("build"),
            IndexConfig::new(2, Metric::L2).unwrap(),
            None,
            2,
            32 << 20,
        )
        .unwrap();
        build
            .append(vec![
                Record::new(Bytes::from_static(b"one"), vec![1., 2.], vec![]).unwrap(),
            ])
            .await
            .unwrap();
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(
            build
                .complete(
                    &runtime,
                    OperationOptions::default().with_cancellation(cancelled)
                )
                .await
                .is_err()
        );
        let identity = runtime
            .open_bulk_build("vdbbench")
            .await
            .unwrap()
            .logical_index_id();
        assert_eq!(
            runtime.open_index("vdbbench").await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        let index = build
            .complete(&runtime, OperationOptions::default())
            .await
            .unwrap();
        assert_eq!(index.logical_index_id(), identity);
        let record = index
            .get(
                Bytes::from_static(b"one"),
                ktann::api::GetOptions::default(),
            )
            .await
            .unwrap()
            .expect("published record");
        assert_eq!(record.vector(), &[1., 2.]);
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disk_captured_source_supplies_bounded_sample_for_bulk_build() {
        let directory = tempfile::tempdir().unwrap();
        let mut options = rocksdb::Options::default();
        options.create_if_missing(true);
        let database = ktann_rocksdb::open_database(&options, directory.path().join("db")).unwrap();
        let backend = RocksDbBackend::new(database, BackendNamespace::new("disk-sample").unwrap());
        let runtime = Runtime::new(
            backend,
            RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
        )
        .unwrap();
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let worker = BulkWorkerOptions::new()
            .with_workspace(directory.path().to_path_buf())
            .unwrap()
            .with_memory_bytes(32 * 1024)
            .unwrap();
        let bulk_opts = BulkBuildOptions::new().with_sample_items(16).unwrap();
        // Force `CaptureSink` to spill immediately (`limit = 1`) and retain a bounded sample
        // smaller than `240` (`recommended_sample_items = 120` at `32 KiB` and `dim = 2`).
        let mut sink = CaptureSink::new(directory.path().join("records.bin"), 1, 200);
        let batch: Vec<Record> = (0..240_u64)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![i as f32, 1.0],
                    vec![],
                )
                .unwrap()
            })
            .collect();
        sink.append(batch).unwrap();
        let (source, bytes) = sink.seal(&config, bulk_opts, &worker).unwrap();
        assert!(bytes > 0);
        let handle = CapturedSourceHandle(source);
        let (sample_iter, est) = handle.sample().expect("disk source must supply sample");
        assert_eq!(est, 240);
        let sampled_count = sample_iter.collect::<Result<Vec<_>>>().unwrap().len();
        assert_eq!(sampled_count, 120);

        let job = runtime
            .start_bulk_build("disk-sampled", config)
            .await
            .unwrap();
        let index = job.complete(handle, bulk_opts, worker).await.unwrap();
        let verified = index
            .verify(ktann::api::VerifyOptions::default())
            .await
            .unwrap();
        assert!(verified.complete && verified.issues.is_empty());
        assert_eq!(verified.objects.vector_records, 240);
        runtime.shutdown().await.unwrap();
    }
}
