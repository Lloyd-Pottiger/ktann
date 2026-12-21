//! Benchmark-only Unix socket bridge for spawned VectorDBBench clients.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, FieldId, FieldSchema, Index, IndexConfig, Metric, OperationOptions,
    Predicate, Record, RuntimeConfig, SearchOptions, SearchRequest, Value as FieldValue,
    VectorPrecision,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{RwLock, Semaphore};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::backend::{BackendCounters, MeasuredBackend};
use crate::resource::ResourceSnapshot;

mod bulk;

/// Length-prefixed frames carry JSON control requests or binary float32 inserts.
const MAX_FRAME: usize = 8 << 20;
const MAX_BATCH: usize = 50;
const MAX_CONNECTIONS: usize = 128;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(3600);

/// Private CLI options. A bridge owns exactly one isolated backend namespace.
struct Options {
    experiment: Option<crate::routing::Experiment>,
    socket: PathBuf,
    database: PathBuf,
    report: PathBuf,
    backend: String,
    preserve_index: bool,
    /// Optional `PartitionCache` budget overriding the Runtime default, for
    /// measuring cold or undersized-cache serving.
    partition_cache_bytes: Option<u64>,
    /// Persistent element precision for stored `VectorRecord` vectors.
    vector_precision: VectorPrecision,
}

fn parse_vector_precision(value: &str) -> Result<VectorPrecision, String> {
    match value {
        "f32" => Ok(VectorPrecision::F32),
        "f16" => Ok(VectorPrecision::F16),
        _ => Err(format!(
            "invalid --vector-precision {value:?}; expected f32 or f16"
        )),
    }
}

fn format_vector_precision(precision: VectorPrecision) -> &'static str {
    match precision {
        VectorPrecision::F32 => "f32",
        VectorPrecision::F16 => "f16",
        _ => "unknown",
    }
}

/// Parses the bridge's strict `--key value` options.
fn parse_options(arguments: &[std::ffi::OsString]) -> Result<Options, String> {
    let values = crate::cli::option_map(
        arguments,
        &[
            "routing-experiment",
            "socket",
            "database",
            "report",
            "backend",
            "preserve-index",
            "partition-cache-bytes",
            "vector-precision",
        ],
    )?;
    let path = |key: &str| values.get(key).map(PathBuf::from).unwrap_or_default();
    let options = Options {
        experiment: values
            .get("routing-experiment")
            .map(|json| crate::routing::Experiment::parse(json))
            .transpose()?,
        socket: path("socket"),
        database: path("database"),
        report: path("report"),
        backend: values
            .get("backend")
            .cloned()
            .unwrap_or_else(|| "rocksdb".into()),
        preserve_index: values
            .get("preserve-index")
            .map_or(Ok(false), |value| value.parse::<bool>())
            .map_err(|e| e.to_string())?,
        partition_cache_bytes: values
            .get("partition-cache-bytes")
            .map(|value| value.parse::<u64>())
            .transpose()
            .map_err(|e| e.to_string())?,
        vector_precision: values
            .get("vector-precision")
            .map_or(Ok(VectorPrecision::F32), |value| {
                parse_vector_precision(value)
            })?,
    };
    if options.socket.as_os_str().is_empty()
        || options.report.as_os_str().is_empty()
        || options.database.as_os_str().is_empty()
    {
        return Err("--socket, --database, and --report are required (database is the FDB namespace for foundationdb)".into());
    }
    Ok(options)
}

/// Runs a single bridge until shutdown or SIGINT, then closes the Runtime.
///
/// # Errors
/// Returns setup, protocol listener, shutdown, and report persistence failures.
pub fn run() -> Result<(), String> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    let options = parse_options(&arguments)?;
    // Bulk Build and publication produce settled topology before serving.
    let runtime_config = RuntimeConfig::read_only();
    let runtime_config = match options.partition_cache_bytes {
        Some(bytes) => runtime_config
            .with_partition_cache_bytes(bytes)
            .map_err(|e| e.to_string())?,
        None => runtime_config,
    };
    let runtime_config = if let Some(experiment) = &options.experiment {
        runtime_config
            .with_routing_working_bytes(experiment.routing_working_bytes)
            .map_err(|e| e.to_string())?
    } else {
        runtime_config
    };
    // Bind without unlinking: a stale path must never evict a live bridge.
    let executor = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    match options.backend.as_str() {
        #[cfg(feature = "rocksdb")]
        "rocksdb" => executor.block_on(async {
            use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
            let mut config = rocksdb::Options::default();
            config.create_if_missing(true);
            let db = ktann_rocksdb::open_database(&config, &options.database)
                .map_err(|e| e.to_string())?;
            let backend = RocksDbBackend::new(
                db,
                BackendNamespace::new("ktann-vdbbench").map_err(|e| e.to_string())?,
            );
            serve(
                backend,
                crate::cli::suite::ROCKSDB_RUNTIME_IDENTITY.into(),
                &options,
                runtime_config,
            )
            .await
        }),
        #[cfg(feature = "foundationdb")]
        "foundationdb" => {
            // Network guard outlives every database handle and Tokio task.
            let _network = crate::cli::suite::boot_foundationdb();
            let identity = crate::cli::suite::foundationdb_runtime_identity()?;
            executor.block_on(async {
                use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};
                let namespace = options.database.to_str().ok_or("namespace must be UTF-8")?;
                if !namespace.starts_with("ktann-vdbbench-") {
                    return Err("FDB namespace must start with ktann-vdbbench-".into());
                }
                let database =
                    foundationdb::Database::new(std::env::var("FDB_CLUSTER_FILE").ok().as_deref())
                        .map_err(|e| e.to_string())?;
                let backend = FoundationDbBackend::new(
                    database,
                    BackendNamespace::new(namespace).map_err(|e| e.to_string())?,
                );
                serve(backend, identity, &options, runtime_config).await
            })
        }
        _ => Err("backend unavailable; build with rocksdb and/or foundationdb features".into()),
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
/// Operations accepted by the VectorDBBench process bridge.
enum Operation {
    /// Reopens a frozen, already-published benchmark index without mutation.
    Resume {
        dataset: String,
        records: u64,
        leaf_beam: u32,
    },
    Reset {
        dimension: usize,
        metric: String,
        #[serde(default)]
        with_scalar_labels: bool,
        min_leaf_partition_entries: Option<u32>,
        max_leaf_partition_entries: Option<u32>,
        min_internal_partition_entries: Option<u32>,
        max_internal_partition_entries: Option<u32>,
        dataset: String,
        leaf_beam: Option<u32>,
        refinement_rounds: usize,
        refinement_memory_bytes: usize,
    },
    #[serde(skip_deserializing)]
    Insert {
        ids: Vec<i64>,
        vectors: Vec<Vec<f32>>,
        labels: Option<Vec<FieldValue>>,
    },
    Optimize {
        records: u64,
    },
    Search {
        vector: Vec<f32>,
        k: usize,
        filter: Option<SearchFilter>,
    },
    Health {},
    Shutdown {},
}

/// The two typed predicates supported by the benchmark adapter. Each request
/// owns its complete filter; a connection never retains predicate state.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum SearchFilter {
    NumGe { value: i64 },
    StrEqual { value: String },
}

impl SearchFilter {
    fn predicate(self) -> ktann::api::Result<Predicate> {
        let (field, op, value) = match self {
            Self::NumGe { value } => (
                FieldId(0),
                CompareOp::GreaterOrEqual,
                FieldValue::I64(value),
            ),
            Self::StrEqual { value } => (FieldId(1), CompareOp::Eq, FieldValue::string(value)?),
        };
        Ok(Predicate::Compare { field, op, value })
    }
}

/// Binary inserts use KTI, big-endian count/dimension, then little-endian
/// i64 IDs and row-major f32 values. A mandatory byte selects absent (0) or
/// present (1) labels; present labels each have a big-endian u16 byte length.
/// Validate the bounded shape and all labels before allocating vector rows.
fn decode_request(data: &[u8]) -> Result<Operation, String> {
    if !data.starts_with(b"KTI") {
        return serde_json::from_slice(data).map_err(|e| e.to_string());
    }
    if data.len() < 11 || data.len() > MAX_FRAME {
        return Err("invalid binary insert header".into());
    }
    let count = u32::from_be_bytes(data[3..7].try_into().unwrap()) as usize;
    let dimension = u32::from_be_bytes(data[7..11].try_into().unwrap()) as usize;
    if count == 0 || count > MAX_BATCH || dimension == 0 {
        return Err("invalid binary insert shape".into());
    }
    let vector_bytes = dimension.checked_mul(4).ok_or("binary insert overflow")?;
    let bytes = vector_bytes
        .checked_add(8)
        .and_then(|row| row.checked_mul(count))
        .and_then(|body| body.checked_add(11))
        .ok_or("binary insert overflow")?;
    if data.len() <= bytes {
        return Err("binary insert length does not match shape".into());
    }
    let mut tail = &data[bytes + 1..];
    let labels = match data[bytes] {
        0 => None,
        1 => {
            let mut labels = Vec::with_capacity(count);
            for _ in 0..count {
                let length = tail.get(..2).ok_or("truncated label length")?;
                let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
                tail = &tail[2..];
                let label = tail.get(..length).ok_or("truncated label")?;
                let label = std::str::from_utf8(label).map_err(|_| "invalid UTF-8 label")?;
                // Use the native field boundary rather than a second size policy.
                labels.push(FieldValue::string(label).map_err(|_| "label exceeds field limit")?);
                tail = &tail[length..];
            }
            Some(labels)
        }
        _ => return Err("invalid label presence byte".into()),
    };
    if !tail.is_empty() {
        return Err("trailing binary insert bytes".into());
    }
    let ids_end = 11 + count * 8;
    let ids = data[11..ids_end]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|id| i64::from_le_bytes(*id))
        .collect();
    let vectors = data[ids_end..bytes]
        .chunks_exact(vector_bytes)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect()
        })
        .collect();
    Ok(Operation::Insert {
        ids,
        vectors,
        labels,
    })
}

/// Lifecycle state is exclusive for mutation and shared for concurrent search.
struct State<B: Backend> {
    index: Option<Index<MeasuredBackend<B>>>,
    bulk: Option<bulk::Build<MeasuredBackend<B>>>,
    ready: bool,
    records: u64,
    dimension: usize,
    with_scalar_labels: bool,
    metric: String,
    dataset: String,
    search: SearchOptions,
    started: Option<Instant>,
    insert_seconds: f64,
    optimize_seconds: f64,
}

impl<B: Backend> Default for State<B> {
    fn default() -> Self {
        Self {
            index: None,
            bulk: None,
            ready: false,
            records: 0,
            dimension: 0,
            with_scalar_labels: false,
            metric: String::new(),
            dataset: String::new(),
            search: SearchOptions::default(),
            started: None,
            insert_seconds: 0.0,
            optimize_seconds: 0.0,
        }
    }
}

/// Fixed-size logarithmic histograms bound reporting memory even in long QPS tests.
struct Measurements {
    searches: u64,
    buckets: [u64; 64],
    search_seconds: f64,
    decode_seconds: f64,
    encode_seconds: f64,
    received_bytes: u64,
    sent_bytes: u64,
    budget: [u64; 4],
    exhausted: [u64; 2],
    last_search: Option<Instant>,
}

impl Default for Measurements {
    fn default() -> Self {
        Self {
            searches: 0,
            buckets: [0; 64],
            search_seconds: 0.0,
            decode_seconds: 0.0,
            encode_seconds: 0.0,
            received_bytes: 0,
            sent_bytes: 0,
            budget: [0; 4],
            exhausted: [0; 2],
            last_search: None,
        }
    }
}

/// Shared process owner. No KTANN handle crosses the Python process boundary.
struct Service<B: Backend> {
    experiment: Option<crate::routing::Experiment>,
    vector_precision: VectorPrecision,
    runtime: Runtime<MeasuredBackend<B>>,
    bulk_workspace: PathBuf,
    state: RwLock<State<B>>,
    measurements: Mutex<Measurements>,
    counters: BackendCounters,
    identity: String,
    limits: String,
    baseline: ResourceSnapshot,
    stop: CancellationToken,
}

/// Removes only the socket created by this process, including on setup failure.
struct SocketGuard(PathBuf);

impl Drop for SocketGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Owns the Unix socket and shared runtime for benchmark client connections.
async fn serve<B: Backend>(
    backend: B,
    identity: String,
    options: &Options,
    config: RuntimeConfig,
) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let listener = UnixListener::bind(&options.socket).map_err(|e| e.to_string())?;
    let _socket = SocketGuard(options.socket.clone());
    std::fs::set_permissions(&options.socket, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| e.to_string())?;
    let limits = format!(
        "hard={:?}; admission={:?}",
        backend.hard_limits(),
        backend.admission_budget()
    );
    let (backend, counters) = MeasuredBackend::new(backend);
    // Keep captured input and build files alive through retries and runtime shutdown.
    let workspace = tempfile::Builder::new()
        .prefix("ktann-vdbbench-")
        .tempdir()
        .map_err(|e| e.to_string())?;
    let service = Arc::new(Service {
        experiment: options.experiment.clone(),
        vector_precision: options.vector_precision,
        runtime: Runtime::new(backend, config).map_err(|e| e.to_string())?,
        bulk_workspace: workspace.path().join("bulk"),
        state: RwLock::new(State::default()),
        measurements: Mutex::new(Measurements::default()),
        counters,
        identity,
        limits,
        baseline: ResourceSnapshot::capture()?,
        stop: CancellationToken::new(),
    });
    let permits = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let mut tasks = JoinSet::new();
    let result = async {
        loop {
            tokio::select! {
                biased;
                _ = service.stop.cancelled() => break,
                signal = tokio::signal::ctrl_c() => { signal.map_err(|e| e.to_string())?; break; },
                Some(joined) = tasks.join_next(), if !tasks.is_empty() => { joined.map_err(|e| e.to_string())?; },
                permit = Arc::clone(&permits).acquire_owned() => {
                    let permit = permit.map_err(|e| e.to_string())?;
                    let accepted = tokio::select! { _ = service.stop.cancelled() => break, signal = tokio::signal::ctrl_c() => { signal.map_err(|e| e.to_string())?; break; }, accepted = listener.accept() => accepted };
                    let (stream, _) = accepted.map_err(|e| e.to_string())?;
                    let service = Arc::clone(&service);
                    tasks.spawn(async move { let _permit = permit; connection(stream, service).await; });
                }
            }
        }
        Ok::<(), String>(())
    }.await;
    service.stop.cancel();
    while let Some(joined) = tasks.join_next().await {
        joined.map_err(|e| e.to_string())?;
    }
    // Capture workload IO before deleting this bridge's dedicated Logical Index.
    let report = service.report(&options.backend).await;
    let cleanup = if options.preserve_index {
        Ok(())
    } else {
        service
            .runtime
            .drop_index("vdbbench")
            .await
            .map_err(|e| e.to_string())
    };
    let shutdown = service.runtime.shutdown().await.map_err(|e| e.to_string());
    let persisted = report.and_then(|report| write_report(&options.report, &report));
    result.and(cleanup).and(shutdown).and(persisted)
}

fn write_report(path: &Path, report: &Value) -> Result<(), String> {
    let temporary = path.with_extension("json.tmp");
    std::fs::write(
        &temporary,
        serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    std::fs::rename(temporary, path).map_err(|e| e.to_string())
}

async fn connection<B: Backend>(mut stream: UnixStream, service: Arc<Service<B>>) {
    while exchange(&mut stream, &service).await.is_ok() {}
}

/// Bounds socket IO while admitted operations retain exclusive access until they finish.
async fn exchange<B: Backend>(stream: &mut UnixStream, service: &Service<B>) -> Result<(), String> {
    let data = tokio::select! {
        _ = service.stop.cancelled() => return Err("bridge stopped".into()),
        result = tokio::time::timeout(REQUEST_TIMEOUT, async {
            let size = stream.read_u32().await.map_err(|e| e.to_string())? as usize;
            if size == 0 || size > MAX_FRAME {
                return Err("invalid frame length".into());
            }
            let mut data = vec![0; size];
            stream.read_exact(&mut data).await.map_err(|e| e.to_string())?;
            Ok::<_, String>(data)
        }) => result.map_err(|e| e.to_string())??,
    };
    let start = Instant::now();
    let parsed = decode_request(&data);
    let decoded = start.elapsed().as_secs_f64();
    let shutdown = matches!(&parsed, Ok(Operation::Shutdown {}));
    let result = match parsed {
        Ok(operation) => service.handle(operation).await,
        Err(error) => Err(("invalid_argument", error)),
    };
    let result = match result {
        Ok(value) => json!({"ok":true,"result":value}),
        Err((kind, message)) => {
            json!({"ok":false,"error":{"kind":kind,"message":message}})
        }
    };
    let start = Instant::now();
    let response = serde_json::to_vec(&result).map_err(|e| e.to_string())?;
    {
        let mut m = service
            .measurements
            .lock()
            .expect("measurement mutex poisoned");
        m.decode_seconds += decoded;
        m.encode_seconds += start.elapsed().as_secs_f64();
        m.received_bytes += data.len() as u64;
        m.sent_bytes += response.len() as u64;
    }
    tokio::select! {
        _ = service.stop.cancelled() => return Err("bridge stopped".into()),
        result = tokio::time::timeout(REQUEST_TIMEOUT, async {
            stream
                .write_u32(u32::try_from(response.len()).map_err(|e| e.to_string())?)
                .await
                .map_err(|e| e.to_string())?;
            stream.write_all(&response).await.map_err(|e| e.to_string())
        }) => result.map_err(|e| e.to_string())??,
    }
    if shutdown {
        service.stop.cancel();
    }
    Ok(())
}

/// Errors never invite automatic replay of inserts with unknown outcomes.
type BridgeResult = Result<Value, (&'static str, String)>;

fn api_error(error: ktann::api::Error) -> (&'static str, String) {
    ("ktann", format!("{:?}: {error}", error.kind()))
}

fn invalid(message: &str) -> (&'static str, String) {
    ("invalid_argument", message.into())
}

impl<B: Backend> Service<B> {
    async fn handle(&self, operation: Operation) -> BridgeResult {
        match operation {
            Operation::Health {} => {
                let Ok(state) = self.state.try_read() else {
                    return Ok(json!({"ready":false,"busy":true}));
                };
                Ok(
                    json!({"ready":state.ready,"records":state.records,"max_frame_bytes":MAX_FRAME,"max_batch":MAX_BATCH,"backend_identity":self.identity,"limits":self.limits}),
                )
            }
            Operation::Shutdown {} => Ok(json!({"shutdown":true})),
            Operation::Resume {
                dataset,
                records,
                leaf_beam,
            } => {
                if dataset.is_empty() || dataset.len() > 1024 {
                    return Err(invalid("dataset identity required (at most 1024 bytes)"));
                }
                let search = SearchOptions::default()
                    .with_leaf_beam_size(leaf_beam)
                    .map_err(api_error)?;
                let mut state = self.state.write().await;
                if state.dimension != 0 {
                    return Err(invalid("one case per bridge; restart before resume"));
                }
                let index = self
                    .runtime
                    .open_index("vdbbench")
                    .await
                    .map_err(api_error)?;
                state.dimension = index.config().dimension();
                state.with_scalar_labels = index.config().fields().len() == 2;
                state.metric = match index.config().metric() {
                    Metric::L2 => "L2",
                    Metric::Cosine => "COSINE",
                    _ => return Err(invalid("only L2 and COSINE are supported")),
                }
                .to_owned();
                state.dataset = dataset;
                // Fixture cardinality is supplied by the benchmark controller;
                // resume performs no full record scan or index mutation.
                state.records = records;
                state.search = search;
                state.index = Some(index);
                state.ready = true;
                Ok(json!({"resumed":true}))
            }
            Operation::Reset {
                dimension,
                metric,
                with_scalar_labels,
                min_leaf_partition_entries,
                max_leaf_partition_entries,
                min_internal_partition_entries,
                max_internal_partition_entries,
                dataset,
                leaf_beam,
                refinement_rounds,
                refinement_memory_bytes,
            } => {
                let rounds = u8::try_from(refinement_rounds).ok().filter(|&r| {
                    ktann::api::BulkBuildOptions::new()
                        .with_refinement_rounds(r)
                        .is_ok()
                });
                let Some(rounds) = rounds.filter(|_| refinement_memory_bytes > 0) else {
                    return Err(invalid(
                        "refinement requires valid rounds and positive memory bytes",
                    ));
                };
                if dataset.is_empty() || dataset.len() > 1024 {
                    return Err(invalid("dataset identity required (at most 1024 bytes)"));
                }
                let metric_kind = match metric.as_str() {
                    "L2" => Metric::L2,
                    "COSINE" => Metric::Cosine,
                    _ => return Err(invalid("only L2 and COSINE are supported")),
                };
                let config = IndexConfig::new(dimension, metric_kind)
                    .map(|c| c.with_vector_precision(self.vector_precision))
                    .and_then(|c| {
                        let minimum =
                            min_leaf_partition_entries.unwrap_or(c.min_leaf_partition_entries());
                        let maximum =
                            max_leaf_partition_entries.unwrap_or(c.max_leaf_partition_entries());
                        c.with_leaf_partition_entries(minimum, maximum)
                    })
                    .and_then(|c| {
                        let minimum = min_internal_partition_entries
                            .unwrap_or(c.min_internal_partition_entries());
                        let maximum = max_internal_partition_entries
                            .unwrap_or(c.max_internal_partition_entries());
                        c.with_internal_partition_entries(minimum, maximum)
                    })
                    .and_then(|c| {
                        let mut fields = vec![FieldSchema::new("id", DataType::I64)?];
                        if with_scalar_labels {
                            fields.push(FieldSchema::new("labels", DataType::String)?);
                        }
                        c.with_fields(fields)
                    })
                    .map_err(api_error)?;
                let mut search = SearchOptions::default();
                if let Some(beam) = leaf_beam {
                    search = search.with_leaf_beam_size(beam).map_err(api_error)?;
                }
                let mut state = self.state.write().await;
                // One case per bridge keeps all reported resource high-water marks attributable.
                if state.dimension != 0 {
                    return Err(invalid("one case per bridge; restart for another reset"));
                }
                self.runtime
                    .drop_index("vdbbench")
                    .await
                    .map_err(api_error)?;
                let root = self.bulk_workspace.clone();
                let experiment = self.experiment.clone();
                state.bulk = Some(
                    tokio::task::spawn_blocking(move || {
                        bulk::Build::new(root, config, experiment, rounds, refinement_memory_bytes)
                    })
                    .await
                    .map_err(|e| ("other", e.to_string()))?
                    .map_err(api_error)?,
                );
                state.dimension = dimension;
                state.with_scalar_labels = with_scalar_labels;
                state.metric = metric;
                state.dataset = dataset;
                state.search = search;
                Ok(json!({"created":true}))
            }
            Operation::Insert {
                ids,
                vectors,
                labels,
            } => {
                if ids.is_empty() || ids.len() != vectors.len() || ids.len() > MAX_BATCH {
                    return Err(invalid("batch must contain 1..50 paired IDs and vectors"));
                }
                let mut state = self.state.write().await;
                if state.ready {
                    return Err(invalid("inserts after optimize are unsupported"));
                }
                if state.dimension == 0 {
                    return Err(invalid("reset required"));
                }
                if labels.is_some() != state.with_scalar_labels
                    || labels
                        .as_ref()
                        .is_some_and(|labels| labels.len() != ids.len())
                {
                    return Err(invalid("labels must match the schema and batch size"));
                }
                let mut labels = labels.into_iter().flatten();
                let mut records = Vec::with_capacity(ids.len());
                for (id, vector) in ids.iter().zip(vectors) {
                    if vector.len() != state.dimension {
                        return Err(invalid("wrong vector dimension"));
                    }
                    let vector: Arc<[f32]> = vector.into();
                    let mut fields = vec![FieldValue::I64(*id)];
                    if let Some(label) = labels.next() {
                        fields.push(label);
                    }
                    let record =
                        Record::new(Bytes::copy_from_slice(&id.to_be_bytes()), vector, fields)
                            .map_err(api_error)?;
                    records.push(record);
                }
                let start = Instant::now();
                state.started.get_or_insert(start);
                state
                    .bulk
                    .as_mut()
                    .ok_or_else(|| invalid("reset required"))?
                    .append(records)
                    .await
                    .map_err(api_error)?;
                state.insert_seconds += start.elapsed().as_secs_f64();
                state.records += ids.len() as u64;
                Ok(json!({"inserted":ids.len()}))
            }
            Operation::Optimize { records } => {
                let mut state = self.state.write().await;
                if state.records != records || records == 0 {
                    return Err(invalid("optimize record count mismatch or empty dataset"));
                }
                if state.ready {
                    return Ok(json!({"ready":true,"records":state.records}));
                }
                let start = Instant::now();
                let result = async {
                    let control = OperationOptions::default()
                        .with_deadline(start + REQUEST_TIMEOUT)
                        .with_cancellation(self.stop.clone());
                    if state.index.is_none() {
                        state.index = Some(
                            state
                                .bulk
                                .as_mut()
                                .ok_or_else(|| invalid("reset required"))?
                                .complete(&self.runtime, control)
                                .await
                                .map_err(api_error)?,
                        );
                    }
                    let resources =
                        ResourceSnapshot::capture().map_err(|error| ("other", error))?;
                    state.bulk.as_mut().expect("published build").report["ready_peak_rss_bytes"] =
                        json!(resources.peak_rss_bytes());
                    crate::resource::trim_unused_heap();
                    state.ready = true;
                    Ok(json!({"ready":true,"records":state.records}))
                }
                .await;
                state.optimize_seconds += start.elapsed().as_secs_f64();
                result
            }
            Operation::Search { vector, k, filter } => {
                let state = self.state.read().await;
                if !state.ready {
                    return Err(invalid("optimize must succeed before search"));
                }
                let index = state
                    .index
                    .as_ref()
                    .expect("ready bridge owns a published index");
                let mut request = SearchRequest::new(vector, k)
                    .map_err(api_error)?
                    .with_options(state.search);
                if let Some(filter) = filter {
                    request = request.with_predicate(filter.predicate().map_err(api_error)?);
                }
                let start = Instant::now();
                let result = index.search(request).await.map_err(api_error)?;
                let elapsed = start.elapsed();
                let ids: Vec<i64> = result
                    .hits
                    .iter()
                    .map(|hit| {
                        i64::from_be_bytes(
                            hit.id()
                                .as_ref()
                                .try_into()
                                .expect("bridge owns eight-byte Record IDs"),
                        )
                    })
                    .collect();
                let mut m = self
                    .measurements
                    .lock()
                    .expect("measurement mutex poisoned");
                m.searches += 1;
                m.search_seconds += elapsed.as_secs_f64();
                m.last_search = Some(Instant::now());
                let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
                let bucket = (64 - nanos.leading_zeros()).min(63) as usize;
                m.buckets[bucket] += 1;
                let u = result.usage;
                for (sum, value) in m.budget.iter_mut().zip([
                    u64::from(u.scanned_tree_keys),
                    u64::from(u.visited_partitions),
                    u.visited_leaf_entries,
                    u64::from(u.exact_rerank_candidates),
                ]) {
                    *sum += value;
                }
                let e = result.exhausted;
                for (sum, value) in m
                    .exhausted
                    .iter_mut()
                    .zip([e.scanned_tree_keys, e.visited_partitions])
                {
                    *sum += u64::from(value);
                }
                drop(m);
                Ok(json!({"ids":ids,"ktann_seconds":elapsed.as_secs_f64()}))
            }
        }
    }

    async fn report(&self, backend: &str) -> Result<Value, String> {
        let state = self.state.read().await;
        let m = self
            .measurements
            .lock()
            .expect("measurement mutex poisoned");
        let resources = ResourceSnapshot::capture()?;
        let runtime_config = self.runtime.config();
        let index_config = state.index.as_ref().map(Index::config);
        let mut cumulative = 0;
        let p50 = m.buckets.iter().position(|count| {
            cumulative += count;
            cumulative >= m.searches.div_ceil(2)
        });
        Ok(json!({
            "label": "KTANN plus benchmark bridge — companion report (not VectorDBBench canonical metrics)",
            "backend": backend,
            "backend_identity": self.identity,
            "backend_limits": self.limits,
            "dataset": state.dataset,
            "with_scalar_labels": state.with_scalar_labels,
            "dimension": state.dimension,
            "metric": state.metric,
            "records": state.records,
            "ready": state.ready,
            "configuration": {
                "routing_experiment": self.experiment,
                "vector_precision": index_config
                    .map(|config| format_vector_precision(config.vector_precision())),
                "min_leaf_partition_entries": index_config.map(IndexConfig::min_leaf_partition_entries),
                "max_leaf_partition_entries": index_config.map(IndexConfig::max_leaf_partition_entries),
                "min_internal_partition_entries": index_config.map(IndexConfig::min_internal_partition_entries),
                "max_internal_partition_entries": index_config.map(IndexConfig::max_internal_partition_entries),
                "write_beam_size": runtime_config.write_beam_size(),
                "maintenance_workers": runtime_config.maintenance_workers(),
                "partition_cache_bytes": runtime_config.partition_cache_bytes(),
                "foreground_limit": runtime_config.foreground_operation_limit(),
                "foreground_attempts": runtime_config.foreground_attempts(),
                "fixup_attempts": runtime_config.fixup_attempts(),
            },
            "continuous_first_insert_through_final_search_seconds": state.started.zip(m.last_search).map(|(a,b)| b.duration_since(a).as_secs_f64()),
            "phases": {
                "input_staging_seconds": state.insert_seconds,
                "optimize_seconds": state.optimize_seconds,
                "ktann_search_seconds_sum": m.search_seconds
            },
            "searches": m.searches,
            "ktann_search_p50_upper_bound_seconds": p50.filter(|_| m.searches > 0).map(|i| 2f64.powi(i as i32) / 1e9),
            "search_latency_log2_nanoseconds_histogram": m.buckets.to_vec(),
            "search_budgets": {
                "scanned_tree_keys": runtime_config.default_search_budgets().scanned_tree_keys(),
                "visited_partitions": runtime_config.default_search_budgets().visited_partitions(),
                "leaf_beam": state.search.resolved_leaf_beam_size(runtime_config.default_leaf_beam_size()),
                "exact_rerank_candidates": "KTANN default derived from k"
            },
            "search_usage_totals": m.budget,
            "search_exhaustion_counts": m.exhausted,
            "build_mode": "bulk",
            "bulk_build": state.bulk.as_ref().map(|build| &build.report),
            "resource": { "peak_rss_bytes": resources.peak_rss_bytes(), "cpu_seconds": resources.cpu_seconds_since(self.baseline) },
            "backend_io": self.counters.snapshot(),
            "bridge": {
                "decode_seconds": m.decode_seconds, "encode_seconds": m.encode_seconds,
                "received_body_bytes": m.received_bytes, "sent_body_bytes": m.sent_bytes,
                "max_frame_bytes": MAX_FRAME, "max_batch": MAX_BATCH, "max_connections": MAX_CONNECTIONS
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{Operation, parse_options};

    #[test]
    fn options_reject_duplicate_flags() {
        let arguments = [
            "--socket",
            "a.sock",
            "--database",
            "db",
            "--report",
            "r.json",
            "--socket",
            "b.sock",
        ]
        .map(std::ffi::OsString::from);
        assert_eq!(
            parse_options(&arguments).err(),
            Some("duplicate option --socket".to_owned())
        );
        assert!(parse_options(&arguments[..6]).is_ok());
    }

    #[test]
    fn binary_insert_preserves_bits_and_rejects_incomplete_or_excess_bodies() {
        let mut frame = b"KTI".to_vec();
        frame.extend_from_slice(&2_u32.to_be_bytes());
        frame.extend_from_slice(&2_u32.to_be_bytes());
        for id in [i64::MIN, i64::MAX] {
            frame.extend_from_slice(&id.to_le_bytes());
        }
        for value in [-0.0_f32, f32::MAX, 1.25, -2.5] {
            frame.extend_from_slice(&value.to_le_bytes());
        }
        frame.push(0);
        let request = super::decode_request(&frame).unwrap();
        let super::Operation::Insert {
            ids,
            vectors,
            labels,
        } = request
        else {
            panic!("insert expected");
        };
        assert!(labels.is_none());
        assert_eq!(ids, [i64::MIN, i64::MAX]);
        assert_eq!(vectors[0][0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(vectors, [vec![-0.0, f32::MAX], vec![1.25, -2.5]]);
        for end in 0..frame.len() {
            assert!(super::decode_request(&frame[..end]).is_err());
        }
        let mut trailing = frame.clone();
        trailing.push(0);
        assert!(super::decode_request(&trailing).is_err());
        for (count, dimension) in [(0, 2), (51, 2), (2, 0), (2, u32::MAX)] {
            let mut bad = frame.clone();
            bad[3..7].copy_from_slice(&u32::to_be_bytes(count));
            bad[7..11].copy_from_slice(&u32::to_be_bytes(dimension));
            assert!(super::decode_request(&bad).is_err());
        }
        frame[0] = b'X';
        assert!(super::decode_request(&frame).is_err());
    }

    #[test]
    fn label_frames_validate_utf8_lengths_and_exact_tail() {
        let mut base = b"KTI".to_vec();
        base.extend_from_slice(&1_u32.to_be_bytes());
        base.extend_from_slice(&1_u32.to_be_bytes());
        base.extend_from_slice(&7_i64.to_le_bytes());
        base.extend_from_slice(&1_f32.to_le_bytes());
        base.push(1);
        for label in ["".to_owned(), "é".to_owned(), "界".repeat(341) + "a"] {
            let mut frame = base.clone();
            frame.extend_from_slice(&u16::try_from(label.len()).unwrap().to_be_bytes());
            frame.extend_from_slice(label.as_bytes());
            let super::Operation::Insert { labels, .. } = super::decode_request(&frame).unwrap()
            else {
                panic!("insert expected");
            };
            assert_eq!(labels.unwrap(), [super::FieldValue::string(label).unwrap()]);
            for end in base.len()..frame.len() {
                assert!(super::decode_request(&frame[..end]).is_err());
            }
            frame.push(0);
            assert!(super::decode_request(&frame).is_err());
        }
        for tail in [
            vec![0, 1, 0xff],
            vec![4, 1],
            [vec![4, 1], vec![b'a'; 1025]].concat(),
        ] {
            let mut frame = base.clone();
            frame.extend(tail);
            assert!(super::decode_request(&frame).is_err());
        }
        *base.last_mut().unwrap() = 2;
        assert!(super::decode_request(&base).is_err());
    }

    #[test]
    fn request_rejects_unknown_operations_fields_and_noninteger_ids() {
        assert!(serde_json::from_str::<Operation>(r#"{"op":"health"}"#).is_ok());
        for input in [
            r#"{"op":"health","unexpected":true}"#,
            r#"{"op":"shutdown","unexpected":true}"#,
            r#"{"op":"delete","id":1}"#,
            r#"{"op":"search","vector":[1],"k":1,"filter":{}}"#,
            r#"{"op":"search","vector":[1],"k":1,"id_min":1}"#,
            r#"{"op":"search","vector":[1],"k":1,"filter":{"type":"str_equal","value":1}}"#,
            r#"{"op":"search","vector":[1],"k":1,"filter":{"type":"num_ge","value":1.5}}"#,
            r#"{"op":"search","vector":[1],"k":1,"filter":{"type":"str_equal","value":"x","field":"other"}}"#,
            r#"{"op":"insert","ids":[1.5],"vectors":[[1]]}"#,
            r#"{"op":"insert","ids":[9223372036854775808],"vectors":[[1]]}"#,
        ] {
            assert!(serde_json::from_str::<Operation>(input).is_err(), "{input}");
        }
    }

    #[test]
    fn vector_precision_parser_accepts_canonical_names_only() {
        assert_eq!(
            super::parse_vector_precision("f32").unwrap(),
            ktann::api::VectorPrecision::F32
        );
        assert_eq!(
            super::parse_vector_precision("f16").unwrap(),
            ktann::api::VectorPrecision::F16
        );
        for invalid in ["", "F16", "F32", "bf16", "int8"] {
            assert!(super::parse_vector_precision(invalid).is_err(), "{invalid}");
        }
    }
}
