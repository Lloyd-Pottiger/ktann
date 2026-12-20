//! External datasets for the optimized large ANN quality profile.

use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeListArray, ListArray, RecordBatch, UInt32Array, UInt64Array,
};
use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkSource, BulkWorkerOptions, Error, ErrorKind, IndexConfig, Record,
};
use md5::{Digest as _, Md5};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use xxhash_rust::xxh3::Xxh3;

use super::{BenchmarkDataset, checksum, update_vector};
use crate::report::{DatasetFileMetadata, DatasetMetadata, DatasetSourceMetadata};

const DEFAULT_CACHE_DIR: &str = "/tmp/vectordb_bench/dataset";
const STREAMING_BASE_THRESHOLD: usize = 2_000_000;
const PARQUET_READ_BATCH_ROWS: usize = 1_024;

type IdVectors = (Vec<Bytes>, Vec<Arc<[f32]>>);

/// Selects the decoder for a manifest-pinned external dataset.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
enum DatasetFormat {
    #[serde(rename = "vectordbbench_parquet")]
    VectorDbBenchParquet,
    #[serde(rename = "texmex_fvecs")]
    TexMexFvecs,
}

/// Pins dataset provenance, expected dimensions, and the query subset used by the large profile.
#[derive(Clone, Debug, Deserialize)]
struct Manifest {
    id: String,
    source_revision: String,
    format: DatasetFormat,
    metric: String,
    dimension: usize,
    base_vectors: usize,
    source_query_vectors: usize,
    benchmark_query_vectors: usize,
    ground_truth_neighbors: usize,
    files: Vec<ManifestFile>,
}

/// One required cached file, including its source location, length, and integrity check.
#[derive(Clone, Debug, Deserialize)]
struct ManifestFile {
    role: String,
    path: String,
    url: String,
    bytes: u64,
    checksum: FileChecksum,
}

/// Describes the source checksum; multipart S3 ETags also require the original part size.
#[derive(Clone, Debug, Deserialize)]
struct FileChecksum {
    algorithm: String,
    value: String,
    part_bytes: Option<usize>,
}

/// Re-iterable streaming Parquet base corpus for multi-million-vector datasets
/// that do not fit comfortably in host RAM alongside index construction.
#[derive(Clone, Debug)]
pub struct StreamingParquetBase {
    files: Vec<PathBuf>,
    dimension: usize,
    limit: usize,
    manifest_base_vectors: usize,
    base_files_digest: [u8; 16],
    identity: String,
}

impl StreamingParquetBase {
    fn new(
        files: Vec<PathBuf>,
        dimension: usize,
        limit: usize,
        manifest_base_vectors: usize,
        base_files_digest: [u8; 16],
    ) -> Self {
        let identity = streaming_base_identity(base_files_digest, limit);
        Self {
            files,
            dimension,
            limit,
            manifest_base_vectors,
            base_files_digest,
            identity,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_files(files: Vec<PathBuf>, dimension: usize, limit: usize) -> Self {
        Self::new(files, dimension, limit, limit, [0_u8; 16])
    }

    /// Returns the number of logical base vectors exposed by this view.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.limit
    }

    /// Returns the deterministic identity of the base corpus and row limit.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Returns whether this view covers the complete manifest base corpus.
    #[must_use]
    pub const fn is_full_corpus(&self) -> bool {
        self.limit == self.manifest_base_vectors
    }

    /// Returns a prefix view bounded to `limit` base vectors.
    pub(crate) fn with_limit(&self, limit: usize) -> Result<Self, String> {
        if limit == 0 || limit > self.limit {
            return Err(format!(
                "streaming base limit {limit} must be in 1..={}",
                self.limit
            ));
        }
        Ok(Self::new(
            self.files.clone(),
            self.dimension,
            limit,
            self.manifest_base_vectors,
            self.base_files_digest,
        ))
    }

    /// Opens a streaming pass over `(id, vector)` pairs for bounded exact-truth computation.
    pub(crate) fn iter_id_vectors(&self) -> ParquetRowIter {
        ParquetRowIter::full(self.files.clone(), self.dimension, self.limit)
    }

    /// Wraps this streaming base corpus as a [`BulkSource`] with bounded
    /// cross-shard sampling when building the full shuffled corpus.
    pub(crate) fn bulk_source(
        self: &Arc<Self>,
        config: &IndexConfig,
        options: BulkBuildOptions,
        worker: &BulkWorkerOptions,
    ) -> ParquetBulkSource {
        let sample_target = if self.is_full_corpus() {
            options
                .recommended_sample_items(config, self.limit as u64, worker)
                .unwrap_or(0)
        } else {
            0
        };
        ParquetBulkSource {
            base: Arc::clone(self),
            sample_target,
        }
    }
}

/// [`BulkSource`] adapter streaming Parquet shards directly into `BulkBuildJob::complete`.
#[derive(Clone)]
pub(crate) struct ParquetBulkSource {
    base: Arc<StreamingParquetBase>,
    sample_target: usize,
}

impl BulkSource for ParquetBulkSource {
    type Records = ParquetRecordIter;
    type Sample = ParquetRecordIter;

    fn records(&self) -> Self::Records {
        ParquetRecordIter::new(ParquetRowIter::full(
            self.base.files.clone(),
            self.base.dimension,
            self.base.limit,
        ))
    }

    fn sample(&self) -> Option<(Self::Sample, u64)> {
        if !self.base.is_full_corpus()
            || self.sample_target == 0
            || self.base.limit <= self.sample_target
            || self.base.files.is_empty()
        {
            return None;
        }
        let per_file = self.sample_target.div_ceil(self.base.files.len());
        Some((
            ParquetRecordIter::new(ParquetRowIter::sampled(
                self.base.files.clone(),
                self.base.dimension,
                self.sample_target,
                per_file,
            )),
            self.base.limit as u64,
        ))
    }

    fn splits(&self) -> Option<Vec<Box<dyn Iterator<Item = ktann::api::Result<Record>> + Send>>> {
        if !self.base.is_full_corpus() || self.base.files.len() < 2 {
            return None;
        }
        let splits = self
            .base
            .files
            .iter()
            .map(|path| {
                let iter = ParquetRecordIter::new(ParquetRowIter::single_file(
                    path.clone(),
                    self.base.dimension,
                ));
                Box::new(iter) as Box<dyn Iterator<Item = ktann::api::Result<Record>> + Send>
            })
            .collect();
        Some(splits)
    }
}

/// Streams `(id, vector)` rows lazily across one or more Parquet shard files.
pub(crate) struct ParquetRowIter {
    files: Vec<PathBuf>,
    file_index: usize,
    dimension: usize,
    remaining: Option<usize>,
    per_file_limit: Option<usize>,
    file_remaining: usize,
    reader: Option<ParquetRecordBatchReader>,
    current_path: Option<PathBuf>,
    current_batch: Option<BatchView>,
    scratch_vec: Vec<f32>,
    batch_row: usize,
    failed: bool,
}

/// Pre-resolved column handles for one Arrow `RecordBatch` so per-row decoding skips
/// column-name lookups, `ArrayRef` clones, and repeated Arrow downcasts.
struct BatchView {
    batch: RecordBatch,
    id_index: usize,
    emb_index: usize,
    num_rows: usize,
}

impl BatchView {
    fn new(batch: RecordBatch, path: &Path) -> Result<Self, String> {
        let schema = batch.schema();
        let id_index = schema
            .index_of("id")
            .map_err(|_| format!("{} has no id column", path.display()))?;
        let emb_index = schema
            .index_of("emb")
            .map_err(|_| format!("{} has no emb column", path.display()))?;
        let num_rows = batch.num_rows();
        Ok(Self {
            batch,
            id_index,
            emb_index,
            num_rows,
        })
    }

    fn decode_row(
        &self,
        row: usize,
        dimension: usize,
        path: &Path,
        scratch: &mut Vec<f32>,
    ) -> Result<(Bytes, Arc<[f32]>), String> {
        let id = integer_at(self.batch.column(self.id_index).as_ref(), row, path)?;
        let emb = vector_at_into(
            self.batch.column(self.emb_index).as_ref(),
            row,
            dimension,
            path,
            scratch,
        )?;
        Ok((encoded_id(id), emb))
    }
}

impl ParquetRowIter {
    fn full(files: Vec<PathBuf>, dimension: usize, limit: usize) -> Self {
        Self {
            files,
            file_index: 0,
            dimension,
            remaining: Some(limit),
            per_file_limit: None,
            file_remaining: 0,
            reader: None,
            current_path: None,
            current_batch: None,
            scratch_vec: Vec::with_capacity(dimension),
            batch_row: 0,
            failed: false,
        }
    }

    fn single_file(path: PathBuf, dimension: usize) -> Self {
        Self {
            files: vec![path],
            file_index: 0,
            dimension,
            remaining: None,
            per_file_limit: None,
            file_remaining: 0,
            reader: None,
            current_path: None,
            current_batch: None,
            scratch_vec: Vec::with_capacity(dimension),
            batch_row: 0,
            failed: false,
        }
    }

    fn sampled(files: Vec<PathBuf>, dimension: usize, total_limit: usize, per_file: usize) -> Self {
        Self {
            files,
            file_index: 0,
            dimension,
            remaining: Some(total_limit),
            per_file_limit: Some(per_file),
            file_remaining: 0,
            reader: None,
            current_path: None,
            current_batch: None,
            scratch_vec: Vec::with_capacity(dimension),
            batch_row: 0,
            failed: false,
        }
    }

    fn next_batch(&mut self) -> Result<bool, String> {
        loop {
            if let Some(reader) = self.reader.as_mut() {
                if self.per_file_limit.is_none() || self.file_remaining > 0 {
                    match reader.next() {
                        Some(Ok(batch)) => {
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            let path = self
                                .current_path
                                .as_deref()
                                .unwrap_or_else(|| Path::new("<parquet>"));
                            self.current_batch = Some(BatchView::new(batch, path)?);
                            self.batch_row = 0;
                            return Ok(true);
                        }
                        Some(Err(error)) => {
                            let display = self
                                .current_path
                                .as_ref()
                                .map_or_else(String::new, |p| p.display().to_string());
                            return Err(format!("read {display}: {error}"));
                        }
                        None => {}
                    }
                }
                self.reader = None;
                self.current_path = None;
            }
            if self.file_index >= self.files.len() {
                if self.per_file_limit.is_none()
                    && let Some(rem) = self.remaining
                    && rem > 0
                {
                    return Err(format!(
                        "streaming Parquet base ended with {rem} rows missing"
                    ));
                }
                return Ok(false);
            }
            let path = self.files[self.file_index].clone();
            self.file_index += 1;
            let file_limit = self
                .per_file_limit
                .map(|cap| self.remaining.map_or(cap, |rem| cap.min(rem)));
            if file_limit == Some(0) {
                return Ok(false);
            }
            let reader = open_parquet_vector_reader(&path, file_limit)?;
            self.file_remaining = file_limit.unwrap_or(usize::MAX);
            self.current_path = Some(path);
            self.reader = Some(reader);
        }
    }
}

impl Iterator for ParquetRowIter {
    type Item = Result<(Bytes, Arc<[f32]>), String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.remaining == Some(0) {
            return None;
        }
        loop {
            if let Some(batch) = self.current_batch.as_ref() {
                if self.batch_row < batch.num_rows && self.file_remaining > 0 {
                    let row = self.batch_row;
                    self.batch_row += 1;
                    if let Some(rem) = self.remaining.as_mut() {
                        *rem -= 1;
                    }
                    if self.per_file_limit.is_some() {
                        self.file_remaining -= 1;
                    }
                    let path = self
                        .current_path
                        .as_deref()
                        .unwrap_or_else(|| Path::new("<parquet>"));
                    let decoded =
                        batch.decode_row(row, self.dimension, path, &mut self.scratch_vec);
                    if decoded.is_err() {
                        self.failed = true;
                    }
                    return Some(decoded);
                }
                self.current_batch = None;
            }
            match self.next_batch() {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => {
                    self.failed = true;
                    return Some(Err(error));
                }
            }
        }
    }
}

/// Adapts [`ParquetRowIter`] into `ktann::api::Record` items for `BulkSource`.
pub(crate) struct ParquetRecordIter {
    rows: ParquetRowIter,
}

impl ParquetRecordIter {
    const fn new(rows: ParquetRowIter) -> Self {
        Self { rows }
    }
}

impl Iterator for ParquetRecordIter {
    type Item = ktann::api::Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.rows.next()?;
        Some(match item {
            Ok((id, vector)) => Record::new(id, vector, Vec::new()),
            Err(message) => Err(Error::with_source(
                ErrorKind::Corruption,
                std::io::Error::other(message),
            )),
        })
    }
}

/// Loads and validates one manifest-defined large-profile dataset from the shared cache.
///
/// # Errors
///
/// Returns an error when the manifest is invalid, a required file is absent or
/// fails its checksum, or its decoded vectors and supplied ground truth do not
/// match the declared shape.
pub fn load_large(name: &str) -> Result<BenchmarkDataset, String> {
    load_large_for_scenario(name, None, false)
}

/// Loads a large/xlarge dataset, streaming multi-million-vector Parquet base shards
/// lazily from disk instead of holding all base vectors in RAM.
///
/// When `reuse_index` is true and `requested_base_vectors` covers the full manifest
/// corpus, base shard files are not required on disk because queries and supplied
/// ground truth suffice to reopen and measure a persisted fixture.
pub(crate) fn load_large_for_scenario(
    name: &str,
    requested_base_vectors: Option<usize>,
    reuse_index: bool,
) -> Result<BenchmarkDataset, String> {
    let manifest = parse_manifest(name)?;
    validate_manifest(&manifest)?;
    let cache = cache_dir();
    let streaming = should_stream_base(&manifest);
    let effective_base = requested_base_vectors.unwrap_or(manifest.base_vectors);
    if effective_base == 0 || effective_base > manifest.base_vectors {
        return Err(format!(
            "requested base_vectors {effective_base} is outside manifest {} (1..={})",
            manifest.id, manifest.base_vectors
        ));
    }
    let need_base_files = !streaming || !reuse_index || effective_base != manifest.base_vectors;
    validate_files(&cache, &manifest, need_base_files)?;
    let source = DatasetSourceMetadata {
        manifest_id: manifest.id.clone(),
        source_revision: manifest.source_revision.clone(),
        files: manifest
            .files
            .iter()
            .map(|file| DatasetFileMetadata {
                role: file.role.clone(),
                path: file.path.clone(),
                bytes: file.bytes,
                checksum_algorithm: file.checksum.algorithm.clone(),
                checksum: file.checksum.value.clone(),
            })
            .collect(),
    };
    if streaming {
        let query_path = cache.join(&file_for(&manifest, "queries")?.path);
        let truth_path = cache.join(&file_for(&manifest, "ground_truth")?.path);
        let (_, queries) = read_parquet_vectors(
            &query_path,
            Some(manifest.benchmark_query_vectors),
            manifest.dimension,
        )?;
        let ground_truth = read_parquet_truth(
            &truth_path,
            manifest.benchmark_query_vectors,
            manifest.ground_truth_neighbors,
        )?;
        validate_streaming_metadata(&manifest, &queries, &ground_truth)?;
        let base_files: Vec<PathBuf> = base_files_for(&manifest)
            .map(|file| cache.join(&file.path))
            .collect();
        let base_digest = manifest_base_files_digest(&manifest);
        let base_source = Arc::new(StreamingParquetBase::new(
            base_files,
            manifest.dimension,
            manifest.base_vectors,
            manifest.base_vectors,
            base_digest,
        ));
        let checksum_xxh3_128 = streaming_dataset_checksum(base_source.identity(), &queries);
        return Ok(BenchmarkDataset {
            ids: Vec::new(),
            base: Vec::new(),
            base_source: Some(base_source),
            queries,
            ground_truth: Some(ground_truth),
            metadata: DatasetMetadata {
                name: manifest.id,
                base_vectors: manifest.base_vectors,
                query_vectors: manifest.benchmark_query_vectors,
                dimension: manifest.dimension,
                checksum_xxh3_128,
                source: Some(source),
            },
        });
    }
    let (ids, base, queries, ground_truth) = match manifest.format {
        DatasetFormat::VectorDbBenchParquet => load_parquet(&cache, &manifest)?,
        DatasetFormat::TexMexFvecs => load_texmex(&cache, &manifest)?,
    };
    validate_loaded(&manifest, &ids, &base, &queries, &ground_truth)?;
    let checksum_xxh3_128 = checksum(&ids, &base, &queries);
    Ok(BenchmarkDataset {
        ids,
        base,
        base_source: None,
        queries,
        ground_truth: Some(ground_truth),
        metadata: DatasetMetadata {
            name: manifest.id,
            base_vectors: manifest.base_vectors,
            query_vectors: manifest.benchmark_query_vectors,
            dimension: manifest.dimension,
            checksum_xxh3_128,
            source: Some(source),
        },
    })
}

fn should_stream_base(manifest: &Manifest) -> bool {
    manifest.format == DatasetFormat::VectorDbBenchParquet
        && (base_files_for(manifest).count() > 1
            || manifest.base_vectors > STREAMING_BASE_THRESHOLD)
}

fn manifest_base_files_digest(manifest: &Manifest) -> [u8; 16] {
    let mut hasher = Xxh3::new();
    hasher.update(&(manifest.id.len() as u64).to_le_bytes());
    hasher.update(manifest.id.as_bytes());
    hasher.update(&(manifest.dimension as u64).to_le_bytes());
    for file in base_files_for(manifest) {
        hasher.update(&(file.path.len() as u64).to_le_bytes());
        hasher.update(file.path.as_bytes());
        hasher.update(&file.bytes.to_le_bytes());
        hasher.update(&(file.checksum.algorithm.len() as u64).to_le_bytes());
        hasher.update(file.checksum.algorithm.as_bytes());
        hasher.update(&(file.checksum.value.len() as u64).to_le_bytes());
        hasher.update(file.checksum.value.as_bytes());
    }
    hasher.digest128().to_le_bytes()
}

fn streaming_base_identity(base_files_digest: [u8; 16], limit: usize) -> String {
    let mut hasher = Xxh3::new();
    hasher.update(&base_files_digest);
    hasher.update(&(limit as u64).to_le_bytes());
    format!("{:032x}", hasher.digest128())
}

/// Computes a deterministic dataset checksum for a streaming base corpus plus query window.
pub(crate) fn streaming_dataset_checksum(base_identity: &str, queries: &[Arc<[f32]>]) -> String {
    let mut hasher = Xxh3::new();
    hasher.update(&(base_identity.len() as u64).to_le_bytes());
    hasher.update(base_identity.as_bytes());
    hasher.update(&(queries.len() as u64).to_le_bytes());
    for vector in queries {
        update_vector(&mut hasher, vector);
    }
    format!("{:032x}", hasher.digest128())
}

fn parse_manifest(name: &str) -> Result<Manifest, String> {
    let bytes = match name {
        "cohere-1m" => include_str!("../../datasets/cohere-1m.json"),
        "cohere-10m" => include_str!("../../datasets/cohere-10m.json"),
        "sift-1m" => include_str!("../../datasets/sift-1m.json"),
        _ => return Err(format!("unknown large dataset `{name}`")),
    };
    serde_json::from_str(bytes).map_err(|error| format!("decode {name} dataset manifest: {error}"))
}

/// Rejects inconsistent dataset shape, unsupported metrics, and missing or ambiguous file roles.
fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    if manifest.dimension == 0
        || manifest.base_vectors < 500_000
        || manifest.benchmark_query_vectors == 0
        || manifest.benchmark_query_vectors > manifest.source_query_vectors
        || manifest.ground_truth_neighbors == 0
    {
        return Err(format!(
            "dataset manifest {} has invalid shape",
            manifest.id
        ));
    }
    if !matches!(manifest.metric.as_str(), "l2" | "cosine") {
        return Err(format!(
            "dataset manifest {} has invalid metric",
            manifest.id
        ));
    }
    let base_count = base_files_for(manifest).count();
    let valid_base_count = match manifest.format {
        DatasetFormat::VectorDbBenchParquet => base_count >= 1,
        DatasetFormat::TexMexFvecs => base_count == 1,
    };
    if !valid_base_count {
        return Err(format!(
            "dataset manifest {} has invalid base file count ({base_count})",
            manifest.id
        ));
    }
    for role in ["queries", "ground_truth"] {
        if manifest
            .files
            .iter()
            .filter(|file| file.role == role)
            .count()
            != 1
        {
            return Err(format!(
                "dataset manifest {} must declare one {role} file",
                manifest.id
            ));
        }
    }
    for file in &manifest.files {
        if !matches!(file.role.as_str(), "base" | "queries" | "ground_truth")
            || file.bytes == 0
            || file.path.is_empty()
            || file.url.is_empty()
            || Path::new(&file.path).is_absolute()
            || Path::new(&file.path)
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!(
                "dataset manifest {} has an invalid file entry",
                manifest.id
            ));
        }
    }
    Ok(())
}

fn cache_dir() -> PathBuf {
    env::var_os("KTANN_BENCH_DATASET_CACHE")
        .map_or_else(|| PathBuf::from(DEFAULT_CACHE_DIR), PathBuf::from)
}

fn base_files_for(manifest: &Manifest) -> impl Iterator<Item = &ManifestFile> {
    manifest.files.iter().filter(|file| file.role == "base")
}

fn file_for<'a>(manifest: &'a Manifest, role: &str) -> Result<&'a ManifestFile, String> {
    manifest
        .files
        .iter()
        .find(|file| file.role == role)
        .ok_or_else(|| format!("dataset manifest {} is missing {role}", manifest.id))
}

/// Verifies cached file sizes and source checksums before any dataset decoding.
fn validate_files(cache: &Path, manifest: &Manifest, include_base: bool) -> Result<(), String> {
    let required: Vec<&ManifestFile> = manifest
        .files
        .iter()
        .filter(|file| include_base || file.role != "base")
        .collect();
    if required.len() <= 1 {
        for file in required {
            validate_file(cache, file)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = required
            .into_iter()
            .map(|file| scope.spawn(move || validate_file(cache, file)))
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "dataset validation thread panicked".to_owned())??;
        }
        Ok(())
    })
}

fn validate_file(cache: &Path, file: &ManifestFile) -> Result<(), String> {
    let path = cache.join(&file.path);
    let metadata = path.metadata().map_err(|error| {
        format!(
            "dataset file {} is unavailable: {error}; see benchmarks/datasets/README.md",
            path.display()
        )
    })?;
    if metadata.len() != file.bytes {
        return Err(format!(
            "dataset file {} has {} bytes; expected {}",
            path.display(),
            metadata.len(),
            file.bytes
        ));
    }
    let actual = match file.checksum.algorithm.as_str() {
        "sha256" => sha256(&path)?,
        "s3_etag_md5" => s3_etag(&path, file.checksum.part_bytes)?,
        algorithm => return Err(format!("unsupported dataset checksum `{algorithm}`")),
    };
    if actual != file.checksum.value {
        return Err(format!(
            "dataset file {} failed {} checksum: got {actual}, expected {}",
            path.display(),
            file.checksum.algorithm,
            file.checksum.value
        ));
    }
    Ok(())
}

fn sha256(path: &Path) -> Result<String, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?,
    );
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|error| format!("checksum {}: {error}", path.display()))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!(
        "{:x}",
        bytes::Bytes::copy_from_slice(&hasher.finalize())
    ))
}

/// Reproduces the source S3 ETag, including multipart hashing with the recorded part size.
fn s3_etag(path: &Path, part_bytes: Option<usize>) -> Result<String, String> {
    let part_bytes = part_bytes.ok_or_else(|| "s3 ETag checksum needs part_bytes".to_owned())?;
    if part_bytes == 0 {
        return Err("s3 ETag part_bytes must be positive".to_owned());
    }
    let mut reader = BufReader::new(
        File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?,
    );
    let mut buffer = vec![0_u8; part_bytes];
    let mut parts = Vec::new();
    loop {
        let mut read = 0;
        while read < buffer.len() {
            let count = reader
                .read(&mut buffer[read..])
                .map_err(|error| format!("checksum {}: {error}", path.display()))?;
            if count == 0 {
                break;
            }
            read += count;
        }
        if read == 0 {
            break;
        }
        parts.push(Md5::digest(&buffer[..read]));
        if read < buffer.len() {
            break;
        }
    }
    if parts.len() == 1 {
        return Ok(format!("{:x}", parts[0]));
    }
    let mut combined = Md5::new();
    for part in &parts {
        combined.update(part);
    }
    Ok(format!("{:x}-{}", combined.finalize(), parts.len()))
}

type LoadedParts = (
    Vec<Bytes>,
    Vec<Arc<[f32]>>,
    Vec<Arc<[f32]>>,
    Vec<Vec<Bytes>>,
);

fn load_parquet(cache: &Path, manifest: &Manifest) -> Result<LoadedParts, String> {
    let base_path = cache.join(&file_for(manifest, "base")?.path);
    let query_path = cache.join(&file_for(manifest, "queries")?.path);
    let truth_path = cache.join(&file_for(manifest, "ground_truth")?.path);
    let (ids, base) = read_parquet_vectors(&base_path, None, manifest.dimension)?;
    let (_, queries) = read_parquet_vectors(
        &query_path,
        Some(manifest.benchmark_query_vectors),
        manifest.dimension,
    )?;
    let truth = read_parquet_truth(
        &truth_path,
        manifest.benchmark_query_vectors,
        manifest.ground_truth_neighbors,
    )?;
    Ok((ids, base, queries, truth))
}

fn open_parquet_vector_reader(
    path: &Path,
    limit: Option<usize>,
) -> Result<ParquetRecordBatchReader, String> {
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| format!("read {}: {error}", path.display()))?
        .with_batch_size(PARQUET_READ_BATCH_ROWS);
    let schema = builder.schema().clone();
    let id_index = schema
        .index_of("id")
        .map_err(|_| format!("{} has no id column", path.display()))?;
    let emb_index = schema
        .index_of("emb")
        .map_err(|_| format!("{} has no emb column", path.display()))?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), [id_index, emb_index]);
    builder = builder.with_projection(mask);
    if let Some(limit) = limit {
        builder = builder.with_limit(limit);
    }
    builder
        .build()
        .map_err(|error| format!("read {}: {error}", path.display()))
}

fn decode_parquet_row(
    batch: &RecordBatch,
    row: usize,
    dimension: usize,
    path: &Path,
) -> Result<(Bytes, Arc<[f32]>), String> {
    let id = batch
        .column_by_name("id")
        .ok_or_else(|| format!("{} has no id column", path.display()))?;
    let emb = batch
        .column_by_name("emb")
        .ok_or_else(|| format!("{} has no emb column", path.display()))?;
    Ok((
        encoded_id(integer_at(id.as_ref(), row, path)?),
        vector_at(emb.as_ref(), row, dimension, path)?,
    ))
}

fn read_parquet_vectors(
    path: &Path,
    limit: Option<usize>,
    dimension: usize,
) -> Result<IdVectors, String> {
    let reader = open_parquet_vector_reader(path, limit)?;
    let mut ids = Vec::new();
    let mut vectors = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|error| format!("read {}: {error}", path.display()))?;
        for row in 0..batch.num_rows() {
            if limit.is_some_and(|limit| vectors.len() >= limit) {
                return Ok((ids, vectors));
            }
            let (id, vector) = decode_parquet_row(&batch, row, dimension, path)?;
            ids.push(id);
            vectors.push(vector);
        }
    }
    Ok((ids, vectors))
}

fn read_parquet_truth(
    path: &Path,
    queries: usize,
    neighbors: usize,
) -> Result<Vec<Vec<Bytes>>, String> {
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| format!("read {}: {error}", path.display()))?
        .with_batch_size(PARQUET_READ_BATCH_ROWS);
    let neighbors_index = builder
        .schema()
        .index_of("neighbors_id")
        .map_err(|_| format!("{} has no neighbors_id column", path.display()))?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), [neighbors_index]);
    builder = builder.with_projection(mask).with_limit(queries);
    let reader = builder
        .build()
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut truth = Vec::with_capacity(queries);
    for batch in reader {
        let batch = batch.map_err(|error| format!("read {}: {error}", path.display()))?;
        let values = batch
            .column_by_name("neighbors_id")
            .ok_or_else(|| format!("{} has no neighbors_id column", path.display()))?;
        for row in 0..batch.num_rows() {
            if truth.len() == queries {
                return Ok(truth);
            }
            truth.push(integer_list_at(values.as_ref(), row, neighbors, path)?);
        }
    }
    Ok(truth)
}

fn integer_at(array: &dyn Array, row: usize, path: &Path) -> Result<u64, String> {
    if array.is_null(row) {
        return Err(format!("{} contains a NULL id", path.display()));
    }
    if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
        return u64::try_from(values.value(row))
            .map_err(|_| format!("{} contains a negative id", path.display()));
    }
    if let Some(values) = array.as_any().downcast_ref::<UInt64Array>() {
        return Ok(values.value(row));
    }
    if let Some(values) = array.as_any().downcast_ref::<Int32Array>() {
        return u64::try_from(values.value(row))
            .map_err(|_| format!("{} contains a negative id", path.display()));
    }
    if let Some(values) = array.as_any().downcast_ref::<UInt32Array>() {
        return Ok(u64::from(values.value(row)));
    }
    Err(format!("{} has a non-integer id column", path.display()))
}

fn encoded_id(id: u64) -> Bytes {
    Bytes::copy_from_slice(&id.to_be_bytes())
}

fn vector_at(
    array: &dyn Array,
    row: usize,
    dimension: usize,
    path: &Path,
) -> Result<Arc<[f32]>, String> {
    let mut scratch = Vec::with_capacity(dimension);
    vector_at_into(array, row, dimension, path, &mut scratch)
}

fn vector_at_into(
    array: &dyn Array,
    row: usize,
    dimension: usize,
    path: &Path,
    scratch: &mut Vec<f32>,
) -> Result<Arc<[f32]>, String> {
    let (values_arr, start, len) = if let Some(list) = array.as_any().downcast_ref::<ListArray>() {
        if list.is_null(row) {
            return Err(format!("{} contains a NULL vector", path.display()));
        }
        let offsets = list.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        (list.values().as_ref(), start, end - start)
    } else if let Some(list) = array.as_any().downcast_ref::<FixedSizeListArray>() {
        if list.is_null(row) {
            return Err(format!("{} contains a NULL vector", path.display()));
        }
        let len = list.value_length() as usize;
        (list.values().as_ref(), row * len, len)
    } else if let Some(list) = array.as_any().downcast_ref::<LargeListArray>() {
        if list.is_null(row) {
            return Err(format!("{} contains a NULL vector", path.display()));
        }
        let offsets = list.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        (list.values().as_ref(), start, end - start)
    } else {
        return Err(format!("{} has a non-list emb column", path.display()));
    };
    if len != dimension {
        return Err(format!("{} has an invalid vector shape", path.display()));
    }
    if let Some(values) = values_arr.as_any().downcast_ref::<Float32Array>() {
        let slice = &values.values()[start..start + len];
        if values.null_count() != 0 && (start..start + len).any(|i| values.is_null(i)) {
            return Err(format!("{} has an invalid vector shape", path.display()));
        }
        if slice.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "{} contains a non-finite vector component",
                path.display()
            ));
        }
        return Ok(Arc::from(slice));
    }
    if let Some(values) = values_arr.as_any().downcast_ref::<Float64Array>() {
        let slice = &values.values()[start..start + len];
        if values.null_count() != 0 && (start..start + len).any(|i| values.is_null(i)) {
            return Err(format!("{} has an invalid vector shape", path.display()));
        }
        scratch.clear();
        for &value in slice {
            let narrowed = value as f32;
            if !narrowed.is_finite() {
                return Err(format!(
                    "{} contains a non-finite vector component",
                    path.display()
                ));
            }
            scratch.push(narrowed);
        }
        return Ok(Arc::from(scratch.as_slice()));
    }
    Err(format!("{} has non-floating vectors", path.display()))
}

/// Reads a row from any Arrow list representation used by the source files.
fn list_value(
    array: &dyn Array,
    row: usize,
    path: &Path,
    column: &str,
) -> Result<ArrayRef, String> {
    if let Some(list) = array.as_any().downcast_ref::<ListArray>() {
        return Ok(list.value(row));
    }
    if let Some(list) = array.as_any().downcast_ref::<FixedSizeListArray>() {
        return Ok(list.value(row));
    }
    if let Some(list) = array.as_any().downcast_ref::<LargeListArray>() {
        return Ok(list.value(row));
    }
    Err(format!("{} has a non-list {column} column", path.display()))
}

fn integer_list_at(
    array: &dyn Array,
    row: usize,
    neighbors: usize,
    path: &Path,
) -> Result<Vec<Bytes>, String> {
    let values = list_value(array, row, path, "ground truth")?;
    if values.len() < neighbors {
        return Err(format!("{} has too few exact neighbors", path.display()));
    }
    (0..neighbors)
        .map(|index| integer_at(values.as_ref(), index, path).map(encoded_id))
        .collect()
}

fn load_texmex(cache: &Path, manifest: &Manifest) -> Result<LoadedParts, String> {
    let base = read_fvecs(
        &cache.join(&file_for(manifest, "base")?.path),
        manifest.dimension,
        manifest.base_vectors,
    )?;
    let queries = read_fvecs(
        &cache.join(&file_for(manifest, "queries")?.path),
        manifest.dimension,
        manifest.benchmark_query_vectors,
    )?;
    let ground_truth = read_ivecs(
        &cache.join(&file_for(manifest, "ground_truth")?.path),
        manifest.benchmark_query_vectors,
        manifest.ground_truth_neighbors,
    )?;
    let ids = (0..base.len()).map(|id| encoded_id(id as u64)).collect();
    Ok((ids, base, queries, ground_truth))
}

fn read_fvecs(path: &Path, dimension: usize, limit: usize) -> Result<Vec<Arc<[f32]>>, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?,
    );
    let mut vectors = Vec::with_capacity(limit);
    let mut bytes = vec![0_u8; dimension * size_of::<f32>()];
    for _ in 0..limit {
        let stored_dimension = read_i32(&mut reader, path)?;
        if usize::try_from(stored_dimension).ok() != Some(dimension) {
            return Err(format!("{} has an invalid fvecs dimension", path.display()));
        }
        reader
            .read_exact(&mut bytes)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        vectors.push(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect(),
        );
    }
    Ok(vectors)
}

fn read_ivecs(path: &Path, queries: usize, neighbors: usize) -> Result<Vec<Vec<Bytes>>, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?,
    );
    let mut truth = Vec::with_capacity(queries);
    for _ in 0..queries {
        let count = read_i32(&mut reader, path)?;
        if usize::try_from(count).ok() != Some(neighbors) {
            return Err(format!("{} has an invalid ivecs width", path.display()));
        }
        let mut row = Vec::with_capacity(neighbors);
        for _ in 0..neighbors {
            let id = read_i32(&mut reader, path)?;
            let id = u64::try_from(id)
                .map_err(|_| format!("{} contains a negative neighbor id", path.display()))?;
            row.push(encoded_id(id));
        }
        truth.push(row);
    }
    Ok(truth)
}

fn read_i32(reader: &mut impl Read, path: &Path) -> Result<i32, String> {
    let mut bytes = [0_u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    Ok(i32::from_le_bytes(bytes))
}

/// Checks query and ground-truth shape for a streaming manifest dataset.
fn validate_streaming_metadata(
    manifest: &Manifest,
    queries: &[Arc<[f32]>],
    truth: &[Vec<Bytes>],
) -> Result<(), String> {
    if queries.len() != manifest.benchmark_query_vectors
        || truth.len() != manifest.benchmark_query_vectors
        || truth
            .iter()
            .any(|neighbors| neighbors.len() != manifest.ground_truth_neighbors)
    {
        return Err(format!(
            "dataset {} does not match its manifest",
            manifest.id
        ));
    }
    Ok(())
}

/// Checks dataset-wide counts and references after row-level decoding.
fn validate_loaded(
    manifest: &Manifest,
    ids: &[Bytes],
    base: &[Arc<[f32]>],
    queries: &[Arc<[f32]>],
    truth: &[Vec<Bytes>],
) -> Result<(), String> {
    if ids.len() != manifest.base_vectors
        || base.len() != manifest.base_vectors
        || queries.len() != manifest.benchmark_query_vectors
        || truth.len() != manifest.benchmark_query_vectors
        || truth
            .iter()
            .any(|neighbors| neighbors.len() != manifest.ground_truth_neighbors)
    {
        return Err(format!(
            "dataset {} does not match its manifest",
            manifest.id
        ));
    }
    let unique: HashSet<&Bytes> = ids.iter().collect();
    if unique.len() != ids.len() {
        return Err(format!(
            "dataset {} contains duplicate base IDs",
            manifest.id
        ));
    }
    if truth
        .iter()
        .flatten()
        .any(|neighbor| !unique.contains(neighbor))
    {
        return Err(format!(
            "dataset {} ground truth references an unknown base ID",
            manifest.id
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::types::Float64Type;
    use arrow_array::{ArrayRef, Int64Array, ListArray, RecordBatch, StringArray};
    use ktann::api::{BulkBuildOptions, BulkSource, BulkWorkerOptions, IndexConfig, Metric};
    use parquet::arrow::ArrowWriter;

    use super::{
        DatasetFormat, StreamingParquetBase, base_files_for, encoded_id, parse_manifest, s3_etag,
        sha256, validate_manifest,
    };

    fn write_f64_parquet_shard(path: &Path, rows: &[(i64, Vec<f64>)]) {
        let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(rows.iter().map(|(id, _)| *id)));
        let emb: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(
            rows.iter()
                .map(|(_, vec)| Some(vec.iter().copied().map(Some).collect::<Vec<_>>())),
        ));
        let extra: ArrayRef = Arc::new(StringArray::from(vec!["unused"; rows.len()]));
        let batch = RecordBatch::try_from_iter([("id", ids), ("extra", extra), ("emb", emb)])
            .expect("record batch");
        let file = File::create(path).expect("create parquet shard");
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("parquet writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close parquet");
    }

    #[test]
    fn embedded_large_manifests_define_required_quality_inputs() {
        let cohere = parse_manifest("cohere-1m").expect("Cohere 1M manifest");
        let cohere_10m = parse_manifest("cohere-10m").expect("Cohere 10M manifest");
        let sift = parse_manifest("sift-1m").expect("SIFT manifest");
        validate_manifest(&cohere).expect("valid Cohere 1M manifest");
        validate_manifest(&cohere_10m).expect("valid Cohere 10M manifest");
        validate_manifest(&sift).expect("valid SIFT manifest");
        assert_eq!(cohere.format, DatasetFormat::VectorDbBenchParquet);
        assert_eq!(cohere.metric, "cosine");
        assert_eq!(cohere_10m.format, DatasetFormat::VectorDbBenchParquet);
        assert_eq!(cohere_10m.metric, "cosine");
        assert_eq!(cohere_10m.dimension, 768);
        assert_eq!(cohere_10m.base_vectors, 10_000_000);
        assert_eq!(cohere_10m.benchmark_query_vectors, 1_000);
        assert_eq!(cohere_10m.ground_truth_neighbors, 100);
        assert_eq!(base_files_for(&cohere_10m).count(), 10);
        assert_eq!(cohere_10m.files.len(), 12);
        assert_eq!(sift.format, DatasetFormat::TexMexFvecs);
        assert_eq!(sift.metric, "l2");
        assert!(cohere.base_vectors >= 1_000_000);
        assert!(sift.base_vectors >= 500_000);
        assert!(cohere.benchmark_query_vectors >= 1_000);
        assert!(sift.benchmark_query_vectors >= 1_000);
    }

    #[test]
    fn manifest_validation_rejects_bad_base_counts_and_unknown_roles() {
        let mut sift = parse_manifest("sift-1m").expect("SIFT manifest");
        let extra_base = sift.files[0].clone();
        sift.files.push(extra_base);
        assert!(validate_manifest(&sift).is_err());

        let mut cohere = parse_manifest("cohere-10m").expect("Cohere 10M manifest");
        cohere.files[0].role = "unknown".to_owned();
        assert!(validate_manifest(&cohere).is_err());
    }

    #[test]
    fn checksum_implementations_match_published_formats() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let single = directory.path().join("single");
        fs::write(&single, b"abc").expect("write single part");
        assert_eq!(
            s3_etag(&single, Some(8)).expect("single-part ETag"),
            "900150983cd24fb0d6963f7d28e17f72"
        );
        assert_eq!(
            sha256(&single).expect("SHA-256"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let multipart = directory.path().join("multipart");
        fs::write(&multipart, b"abcdefgh").expect("write multipart object");
        assert_eq!(
            s3_etag(&multipart, Some(4)).expect("multipart ETag"),
            "cb93ad6c9c920e2602b79a11ded63ddb-2"
        );
    }

    #[test]
    fn streaming_f64_parquet_source_streams_samples_and_rejects_overflow() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shard0 = dir.path().join("shard0.parquet");
        let shard1 = dir.path().join("shard1.parquet");
        let rows0: Vec<(i64, Vec<f64>)> = (0..60_i64)
            .map(|i| (i, vec![i as f64 + 1.0, 2.0, -0.5, 0.25]))
            .collect();
        let rows1: Vec<(i64, Vec<f64>)> = (60..120_i64)
            .map(|i| (i, vec![i as f64 + 1.0, 2.0, -0.5, 0.25]))
            .collect();
        write_f64_parquet_shard(&shard0, &rows0);
        write_f64_parquet_shard(&shard1, &rows1);

        let base = Arc::new(StreamingParquetBase::new(
            vec![shard0.clone(), shard1.clone()],
            4,
            120,
            120,
            [7_u8; 16],
        ));
        let config = IndexConfig::new(4, Metric::Cosine)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let options = BulkBuildOptions::new().with_sample_items(16).unwrap();
        let worker = BulkWorkerOptions::new()
            .with_workspace(dir.path().to_path_buf())
            .unwrap()
            .with_memory_bytes(32 * 1024)
            .unwrap();
        let source = base.bulk_source(&config, options, &worker);

        let all: Vec<_> = source
            .records()
            .collect::<ktann::api::Result<Vec<_>>>()
            .expect("stream all records");
        assert_eq!(all.len(), 120);
        assert_eq!(all[0].id(), encoded_id(0).as_ref());
        assert_eq!(all[0].vector(), &[1.0_f32, 2.0, -0.5, 0.25]);
        assert_eq!(all[119].id(), encoded_id(119).as_ref());

        // Cross-shard sampling skips full scan and draws evenly from both shards.
        let mut bounded_source = source.clone();
        bounded_source.sample_target = 20;
        let (sample_iter, est) = bounded_source.sample().expect("bounded sample");
        assert_eq!(est, 120);
        let sampled: Vec<_> = sample_iter
            .collect::<ktann::api::Result<Vec<_>>>()
            .expect("sample records");
        assert_eq!(sampled.len(), 20);
        assert!(sampled.iter().any(|r| r.id() == encoded_id(0).as_ref()));
        assert!(sampled.iter().any(|r| r.id() == encoded_id(60).as_ref()));

        // Truncated views change identity and disable cross-shard sampling.
        let truncated = Arc::new(base.with_limit(50).expect("truncate"));
        assert_ne!(truncated.identity(), base.identity());
        let mut truncated_source = truncated.bulk_source(&config, options, &worker);
        truncated_source.sample_target = 20;
        assert!(truncated_source.sample().is_none());
        assert_eq!(
            truncated_source
                .records()
                .collect::<ktann::api::Result<Vec<_>>>()
                .unwrap()
                .len(),
            50
        );

        // Overflowing f64 -> f32::INFINITY fails closed.
        let bad_shard = dir.path().join("bad.parquet");
        write_f64_parquet_shard(&bad_shard, &[(0, vec![1e300_f64, 1.0, 1.0, 1.0])]);
        let bad_base = StreamingParquetBase::new(vec![bad_shard], 4, 1, 1, [9_u8; 16]);
        assert!(bad_base.iter_id_vectors().next().unwrap().is_err());
    }

    #[cfg(feature = "rocksdb")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_f64_parquet_source_completes_bulk_build() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shard0 = dir.path().join("shard0.parquet");
        let shard1 = dir.path().join("shard1.parquet");
        let rows0: Vec<(i64, Vec<f64>)> = (0..100_i64)
            .map(|i| (i, vec![(i as f64 + 1.0), 1.0, (i % 7) as f64, 0.5]))
            .collect();
        let rows1: Vec<(i64, Vec<f64>)> = (100..200_i64)
            .map(|i| (i, vec![(i as f64 + 1.0), 1.0, (i % 7) as f64, 0.5]))
            .collect();
        write_f64_parquet_shard(&shard0, &rows0);
        write_f64_parquet_shard(&shard1, &rows1);

        let mut db_opts = rocksdb::Options::default();
        db_opts.create_if_missing(true);
        let db = ktann_rocksdb::open_database(&db_opts, dir.path().join("db")).unwrap();
        let backend = ktann_rocksdb::RocksDbBackend::new(
            db,
            ktann_rocksdb::BackendNamespace::new("cohere10m-stream").unwrap(),
        );
        let runtime =
            ktann::runtime::Runtime::new(backend, ktann::api::RuntimeConfig::read_only()).unwrap();
        let config = IndexConfig::new(4, Metric::Cosine)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let bulk_opts = BulkBuildOptions::new().with_sample_items(16).unwrap();
        let worker = BulkWorkerOptions::new()
            .with_workspace(dir.path().to_path_buf())
            .unwrap()
            .with_memory_bytes(64 * 1024)
            .unwrap();
        let base = Arc::new(StreamingParquetBase::new(
            vec![shard0, shard1],
            4,
            200,
            200,
            [1_u8; 16],
        ));
        let source = base.bulk_source(&config, bulk_opts, &worker);
        let splits = source
            .splits()
            .expect("multi-file source must expose splits");
        assert_eq!(splits.len(), 2);
        let split_count: usize = splits
            .into_iter()
            .map(|it| it.collect::<ktann::api::Result<Vec<_>>>().unwrap().len())
            .sum();
        assert_eq!(split_count, 200);
        let job = runtime
            .start_bulk_build("streaming-test", config)
            .await
            .unwrap();
        let index = job.complete(source, bulk_opts, worker).await.unwrap();
        let verified = index
            .verify(ktann::api::VerifyOptions::default())
            .await
            .unwrap();
        assert!(verified.complete && verified.issues.is_empty());
        assert_eq!(verified.objects.vector_records, 200);
        runtime.shutdown().await.unwrap();
    }
}
