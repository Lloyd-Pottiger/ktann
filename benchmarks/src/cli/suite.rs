//! The `run` command: suite orchestration and isolated scenario workers.
//!
//! The public `run` command never measures scenarios in its own process. It
//! launches one hidden worker per scenario so process-global metrics, the
//! Partition Cache, and peak RSS each have an unambiguous owner. Scenario
//! execution needs a Backend adapter, so this module exists only when one is
//! compiled in.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};
#[cfg(feature = "foundationdb")]
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::{option_map, required, write_json};
use crate::report::{BenchmarkReport, BenchmarkSuite};
use crate::runner;
use crate::scenario::{self, ScenarioSpec};

const IMPORT_LIFECYCLE_SCENARIO: &str = "import-to-search-lifecycle";

/// Suite selection and output destination.
#[derive(Clone, Debug)]
struct RunOptions {
    profile: String,
    scenario: Option<String>,
    output: Option<PathBuf>,
    execution: ExecutionOptions,
}

/// Inputs for one isolated scenario process.
#[derive(Debug, Deserialize, Serialize)]
struct WorkerOptions {
    profile: String,
    scenario: String,
    reproduction_command: String,
    execution: ExecutionOptions,
}

/// Execution settings shared by the suite and its scenario workers.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExecutionOptions {
    routing_experiment: Option<crate::routing::Experiment>,
    backend: String,
    worker_threads: usize,
    rocksdb_block_cache_bytes: Option<usize>,
    rocksdb_path: Option<PathBuf>,
    reuse_index: bool,
    overrides: ScenarioOverrides,
}

impl ExecutionOptions {
    fn parse(values: &BTreeMap<String, String>) -> Result<Self, String> {
        let backend = required(values, "backend")?;
        if backend != "rocksdb" && backend != "foundationdb" {
            return Err("--backend must be rocksdb or foundationdb".to_owned());
        }
        if values.contains_key("reuse-index") && !values.contains_key("rocksdb-path") {
            return Err("--reuse-index requires --rocksdb-path".to_owned());
        }
        if backend != "rocksdb"
            && (values.contains_key("rocksdb-block-cache-bytes")
                || values.contains_key("rocksdb-path"))
        {
            return Err("RocksDB cache and fixture options require --backend rocksdb".to_owned());
        }
        Ok(Self {
            routing_experiment: values
                .get("routing-experiment")
                .map(|json| crate::routing::Experiment::parse(json))
                .transpose()?,
            backend,
            worker_threads: match values.get("worker-threads") {
                Some(value) => parse_positive(value, "worker-threads")?,
                None => default_worker_threads(),
            },
            rocksdb_block_cache_bytes: values
                .get("rocksdb-block-cache-bytes")
                .map(|value| parse_positive(value, "rocksdb-block-cache-bytes"))
                .transpose()?,
            rocksdb_path: values.get("rocksdb-path").map(PathBuf::from),
            reuse_index: match values.get("reuse-index").map(String::as_str) {
                None | Some("false") => false,
                Some("true") => true,
                Some(_) => return Err("--reuse-index must be true or false".to_owned()),
            },
            overrides: ScenarioOverrides::parse(values)?,
        })
    }
}

/// Declares each optional scenario override once: its field, CLI flag, and
/// parser, plus whether `apply` copies it onto the scenario (`copy`) or
/// `run_worker` validates it against the scenario first (`checked`).
macro_rules! scenario_overrides {
    ($($field:ident: $type:ty = $flag:literal, $parse:path, $apply:ident;)*) => {
        /// Optional per-scenario overrides selected on the command line.
        #[derive(Clone, Debug, Deserialize, Serialize)]
        struct ScenarioOverrides {
            $($field: Option<$type>,)*
        }

        impl ScenarioOverrides {
            /// CLI flags owned by this table.
            const FLAGS: &[&str] = &[$($flag),*];

            fn parse(values: &BTreeMap<String, String>) -> Result<Self, String> {
                Ok(Self {
                    $($field: values.get($flag).map(|value| $parse(value, $flag)).transpose()?,)*
                })
            }

            /// Copies every present `copy` override onto the scenario.
            fn apply(&self, scenario: &mut ScenarioSpec) {
                $(scenario_overrides!(@$apply self, scenario, $field);)*
            }
        }
    };
    (@copy $self:ident, $scenario:ident, $field:ident) => {
        if let Some(value) = &$self.$field {
            $scenario.$field = value.clone();
        }
    };
    (@checked $self:ident, $scenario:ident, $field:ident) => {};
}

scenario_overrides! {
    write_beam_size: u32 = "write-beam-size", parse_positive_u32, copy;
    refinement_rounds: usize = "refinement-rounds", parse_nonnegative, checked;
    base_vectors: usize = "base-vectors", parse_positive, copy;
    query_vectors: usize = "query-vectors", parse_positive, copy;
    query_offset: usize = "query-offset", parse_nonnegative, copy;
    min_leaf_partition_entries: u32 = "min-leaf-partition-entries", parse_positive_u32, copy;
    max_leaf_partition_entries: u32 = "max-leaf-partition-entries", parse_positive_u32, copy;
    min_internal_partition_entries: u32 =
        "min-internal-partition-entries", parse_positive_u32, copy;
    max_internal_partition_entries: u32 =
        "max-internal-partition-entries", parse_positive_u32, copy;
    query_concurrency: Vec<usize> = "query-concurrency", parse_positive_list, checked;
    partition_cache_bytes: u64 = "partition-cache-bytes", parse_u64, copy;
    warmup_operations: usize = "warmup-operations", parse_nonnegative, copy;
    measured_operations: usize = "measured-operations", parse_positive, copy;
    leaf_beam_size: u32 = "leaf-beam-size", parse_positive_u32, checked;
    maintenance_workers: usize = "maintenance-workers", parse_nonnegative, copy;
    import_batch_size: usize = "import-batch-size", parse_positive, copy;
}

/// Flags accepted by `run` in addition to the override table and `--output`.
const EXECUTION_OPTIONS: &[&str] = &[
    "routing-experiment",
    "backend",
    "profile",
    "scenario",
    "worker-threads",
    "rocksdb-block-cache-bytes",
    "rocksdb-path",
    "reuse-index",
];

/// Executes the public `run` command.
pub(super) fn run(arguments: &[OsString]) -> Result<(), String> {
    run_suite(parse_run_options(arguments)?)
}

/// Validates public suite options at the process boundary.
fn parse_run_options(arguments: &[OsString]) -> Result<RunOptions, String> {
    let values = option_map(
        arguments,
        &[EXECUTION_OPTIONS, ScenarioOverrides::FLAGS, &["output"]].concat(),
    )?;
    let profile = values
        .get("profile")
        .cloned()
        .unwrap_or_else(|| "smoke".to_owned());
    let scenario = values.get("scenario").cloned();
    let execution = ExecutionOptions::parse(&values)?;
    if execution.rocksdb_path.is_some()
        && ((!scenario::is_large_profile(&profile)
            && scenario.as_deref() != Some("quality-routing-smoke"))
            || scenario.is_none())
    {
        return Err("--rocksdb-path requires --profile large|xlarge and one --scenario".to_owned());
    }
    if !scenario::is_large_profile(&profile)
        && scenario.as_deref() != Some("quality-routing-smoke")
        && (execution.overrides.query_concurrency.is_some()
            || execution.overrides.leaf_beam_size.is_some())
    {
        return Err(
            "--query-concurrency and --leaf-beam-size require --profile large|xlarge".to_owned(),
        );
    }
    if (execution.overrides.maintenance_workers.is_some()
        || execution.overrides.import_batch_size.is_some())
        && !scenario::is_large_profile(&profile)
        && scenario.as_deref() != Some(IMPORT_LIFECYCLE_SCENARIO)
    {
        return Err(format!(
            "lifecycle overrides require --scenario {IMPORT_LIFECYCLE_SCENARIO}"
        ));
    }
    Ok(RunOptions {
        profile,
        scenario,
        output: values.get("output").map(PathBuf::from),
        execution,
    })
}

/// Parses a strictly positive host-sized bound.
fn parse_positive(value: &str, name: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("--{name} must be a positive integer"))
}

/// Parses a positive 32-bit bound passed through to the public configuration.
fn parse_positive_u32(value: &str, name: &str) -> Result<u32, String> {
    value
        .parse()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("--{name} must be a positive 32-bit integer"))
}

/// Parses a comma-separated list of strictly positive host-sized bounds.
fn parse_positive_list(value: &str, name: &str) -> Result<Vec<usize>, String> {
    value
        .split(',')
        .map(|item| parse_positive(item, name))
        .collect()
}

/// Parses a nonnegative 64-bit quantity.
fn parse_u64(value: &str, name: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("--{name} must be a nonnegative 64-bit integer"))
}

/// Parses a nonnegative host-sized bound.
fn parse_nonnegative(value: &str, name: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("--{name} must be a nonnegative integer"))
}

/// Bounds the default executor size to keep runs comparable on large hosts.
fn default_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(2, usize::from)
        .clamp(2, 8)
}

/// Runs every selected scenario in a fresh subprocess and assembles one suite.
fn run_suite(options: RunOptions) -> Result<(), String> {
    let all = scenario::scenarios(&options.profile)?;
    let selected: Vec<_> = all
        .into_iter()
        .filter(|scenario| {
            options
                .scenario
                .as_ref()
                .is_none_or(|selected| scenario.name == selected)
        })
        .collect();
    if selected.is_empty() {
        return Err(format!(
            "profile `{}` has no scenario `{}`",
            options.profile,
            options.scenario.as_deref().unwrap_or("")
        ));
    }
    let reproduction_command = render_command(std::env::args_os());
    let executable = std::env::current_exe()
        .map_err(|error| format!("resolve benchmark executable: {error}"))?;
    let mut reports = Vec::with_capacity(selected.len());
    for scenario in selected {
        // The public CLI owns parsing and validation. Workers receive that typed
        // request directly, without a second CLI contract to keep in sync.
        let request = WorkerOptions {
            profile: options.profile.clone(),
            scenario: scenario.name.to_owned(),
            reproduction_command: reproduction_command.clone(),
            execution: options.execution.clone(),
        };
        let request = serde_json::to_string(&request)
            .map_err(|error| format!("encode worker request: {error}"))?;
        let mut command = Command::new(&executable);
        command
            .arg("__worker")
            .arg(request)
            .stderr(Stdio::inherit());
        let output = command
            .output()
            .map_err(|error| format!("start scenario {}: {error}", scenario.name))?;
        if !output.status.success() {
            return Err(format!(
                "scenario {} failed with status {}",
                scenario.name, output.status
            ));
        }
        let report: BenchmarkReport = serde_json::from_slice(&output.stdout)
            .map_err(|error| format!("decode scenario {} report: {error}", scenario.name))?;
        reports.push(report);
    }
    let suite = BenchmarkSuite {
        reproduction_command,
        reports,
    };
    write_json(options.output.as_deref(), &suite)
}

/// Decodes one worker request, builds its Tokio runtime, and executes exactly
/// one isolated scenario.
pub(super) fn run_worker(arguments: &[OsString]) -> Result<(), String> {
    let [request] = arguments else {
        return Err("worker requires one serialized request".to_owned());
    };
    let request = request.to_str().ok_or("worker request must be UTF-8")?;
    let options: WorkerOptions =
        serde_json::from_str(request).map_err(|error| format!("decode worker request: {error}"))?;
    let mut scenario = scenario::scenarios(&options.profile)?
        .into_iter()
        .find(|scenario| scenario.name == options.scenario)
        .ok_or_else(|| format!("unknown scenario `{}`", options.scenario))?;
    let overrides = &options.execution.overrides;
    overrides.apply(&mut scenario);
    if let Some(experiment) = &options.execution.routing_experiment {
        if scenario.leaf_beam_sweep.is_empty() {
            return Err("--routing-experiment requires a quality scenario".into());
        }
        scenario.maintenance_workers = 0;
        scenario.routing_experiment = Some(experiment.clone());
    }
    if options.execution.rocksdb_path.is_some() {
        if scenario.leaf_beam_sweep.is_empty() {
            return Err("--rocksdb-path requires a quality scenario".to_owned());
        }
        scenario.persisted_index = options.execution.rocksdb_path.clone();
        scenario.reuse_index = options.execution.reuse_index;
    }
    if let Some(concurrency) = &overrides.query_concurrency {
        if scenario.leaf_beam_sweep.is_empty() {
            return Err("--query-concurrency requires a quality scenario".to_owned());
        }
        scenario.query_concurrency_sweep = concurrency.clone();
    }
    if let Some(beam) = overrides.leaf_beam_size {
        if scenario.leaf_beam_sweep.is_empty() {
            return Err("--leaf-beam-size requires a quality scenario".to_owned());
        }
        scenario.leaf_beam_sweep = vec![beam];
    }
    if let Some(rounds) = overrides.refinement_rounds {
        let valid_rounds = u8::try_from(rounds).ok().is_some_and(|r| {
            ktann::api::BulkBuildOptions::new()
                .with_refinement_rounds(r)
                .is_ok()
        });
        if !valid_rounds || scenario.leaf_beam_sweep.is_empty() || !scenario.uses_bulk_build() {
            return Err(
                "--refinement-rounds requires a Bulk Build quality sweep and valid rounds"
                    .to_owned(),
            );
        }
        scenario.refinement_rounds = Some(rounds);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(options.execution.worker_threads)
        .enable_all()
        .build()
        .map_err(|error| format!("build Tokio runtime: {error}"))?;
    let report = runtime.block_on(run_backend(&options, &scenario))?;
    serde_json::to_writer(io::stdout().lock(), &report)
        .map_err(|error| format!("write worker report: {error}"))?;
    Ok(())
}

/// Dispatches a worker to the selected compile-time Backend adapter.
async fn run_backend(
    options: &WorkerOptions,
    scenario: &ScenarioSpec,
) -> Result<BenchmarkReport, String> {
    match options.execution.backend.as_str() {
        "rocksdb" => run_rocksdb(options, scenario).await,
        "foundationdb" => run_foundationdb(options, scenario).await,
        _ => Err(format!("unknown backend `{}`", options.execution.backend)),
    }
}

#[cfg(feature = "rocksdb")]
/// Linked RocksDB adapter version identity reported by benchmark harnesses.
pub(crate) const ROCKSDB_RUNTIME_IDENTITY: &str = "rust-rocksdb=0.24.0; rocksdb=10.4.2";

#[cfg(feature = "rocksdb")]
/// Opens an isolated RocksDB database and measures one scenario.
async fn run_rocksdb(
    options: &WorkerOptions,
    scenario: &ScenarioSpec,
) -> Result<BenchmarkReport, String> {
    use ktann_rocksdb::{BackendNamespace, RocksDbBackend, RocksDbConfig};
    use rocksdb::{BlockBasedOptions, Cache, Options};

    let temporary = if options.execution.rocksdb_path.is_none() {
        Some(tempfile::tempdir().map_err(|error| format!("create RocksDB tempdir: {error}"))?)
    } else {
        None
    };
    let directory = options
        .execution
        .rocksdb_path
        .as_deref()
        .or_else(|| temporary.as_ref().map(tempfile::TempDir::path))
        .expect("persistent or temporary directory");
    if options.execution.rocksdb_path.is_some() {
        if options.execution.reuse_index {
            if !directory.join("fixture.json").is_file() {
                return Err("persisted index has no completed fixture manifest".to_owned());
            }
        } else {
            std::fs::create_dir(directory)
                .map_err(|error| format!("create fresh persisted index directory: {error}"))?;
        }
    }
    let database_path = directory.join("database");
    let mut database_options = Options::default();
    database_options.create_if_missing(!options.execution.reuse_index);
    // RocksDB owns raw-vector residency independently of the Partition Cache.
    let cache_bytes = options
        .execution
        .rocksdb_block_cache_bytes
        .unwrap_or(8 * 1024 * 1024);
    let cache = Cache::new_lru_cache(cache_bytes);
    let mut table_options = BlockBasedOptions::default();
    table_options.set_block_cache(&cache);
    database_options.set_block_based_table_factory(&table_options);
    let database = ktann_rocksdb::open_database(&database_options, &database_path)
        .map_err(|error| format!("open RocksDB: {error}"))?;
    let config = RocksDbConfig::default();
    let config = if let Some(limit) = scenario.blocking_resource_limit {
        config
            .with_blocking_resource_limit(limit)
            .map_err(|error| format!("RocksDB config: {error:?}"))?
    } else {
        config
    };
    // Report the effective adapter limit even when the scenario uses its default.
    let mut effective_scenario = scenario.clone();
    effective_scenario.blocking_resource_limit = Some(config.blocking_resource_limit());
    let backend = RocksDbBackend::with_config(
        database.clone(),
        BackendNamespace::new("ktann-benchmark")
            .map_err(|error| format!("namespace: {error:?}"))?,
        config,
    );
    let report = runner::run_scenario(
        "rocksdb",
        format!("{ROCKSDB_RUNTIME_IDENTITY}; block-cache-bytes={cache_bytes}"),
        backend,
        &effective_scenario,
        options.reproduction_command.clone(),
        options.execution.worker_threads,
    )
    .await?;
    eprintln!(
        "rocksdb block cache: capacity={cache_bytes} usage={} pinned={}",
        cache.get_usage(),
        cache.get_pinned_usage()
    );
    Ok(report)
}

#[cfg(not(feature = "rocksdb"))]
/// Reports that this executable lacks RocksDB support.
async fn run_rocksdb(
    _options: &WorkerOptions,
    _scenario: &ScenarioSpec,
) -> Result<BenchmarkReport, String> {
    Err("RocksDB support requires the `rocksdb` feature".to_owned())
}

#[cfg(feature = "foundationdb")]
/// Measures one scenario in a unique, subsequently cleared FDB namespace.
async fn run_foundationdb(
    options: &WorkerOptions,
    scenario: &ScenarioSpec,
) -> Result<BenchmarkReport, String> {
    use foundationdb::Database;
    use ktann::storage::backend::{Backend as _, WriteTxn as _};
    use ktann::storage::keys::KeyRange;
    use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};

    let _network = boot_foundationdb();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let started_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("read system time for FoundationDB namespace: {error}"))?
        .as_nanos();
    let namespace_text = format!(
        "ktann-benchmark-{}-{started_nanos}-{}",
        std::process::id(),
        scenario.name
    );
    let namespace =
        BackendNamespace::new(&namespace_text).map_err(|error| format!("namespace: {error:?}"))?;
    let database = Database::new(cluster_file.as_deref())
        .map_err(|error| format!("open FoundationDB: {error}"))?;
    let backend = FoundationDbBackend::new(database, namespace.clone());
    let result = runner::run_scenario(
        "foundationdb",
        foundationdb_runtime_identity()?,
        backend,
        scenario,
        options.reproduction_command.clone(),
        options.execution.worker_threads,
    )
    .await;

    // Time plus PID prevents an abnormal prior run from being reopened after
    // PID reuse. Successful and ordinary failed runs still clear their
    // persistent namespace before the worker exits.
    let cleanup = async {
        let cleanup_backend = FoundationDbBackend::new(
            Database::new(cluster_file.as_deref())
                .map_err(|error| format!("open FoundationDB cleanup handle: {error}"))?,
            namespace,
        );
        let mut transaction = cleanup_backend
            .begin_write()
            .await
            .map_err(|error| format!("begin FoundationDB cleanup: {error:?}"))?;
        transaction
            .clear_range(&KeyRange::new(Vec::new(), vec![0xff]))
            .await
            .map_err(|error| format!("clear FoundationDB benchmark namespace: {error:?}"))?;
        transaction
            .commit()
            .await
            .map_err(|error| format!("commit FoundationDB cleanup: {error:?}"))?;
        Ok::<(), String>(())
    }
    .await;

    // Scenario failure is the primary diagnostic. Cleanup is nevertheless a
    // required postcondition after success, and a secondary failure is kept
    // visible so persistent nightly data cannot accumulate unnoticed.
    match (result, cleanup) {
        (Ok(report), Ok(())) => Ok(report),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup_error)) => Err(format!(
            "{error}; FoundationDB namespace cleanup also failed: {cleanup_error}"
        )),
    }
}

#[cfg(feature = "foundationdb")]
#[expect(
    unsafe_code,
    reason = "the FoundationDB binding requires one process-global network boot"
)]
/// Boots the single FoundationDB network owned by one worker process.
pub(crate) fn boot_foundationdb() -> foundationdb::api::NetworkAutoStop {
    // SAFETY: a worker executes exactly one scenario, boots the process-global
    // network once, and retains this guard until all handles have been dropped.
    unsafe { foundationdb::boot() }
}

/// Returns the linked client version and the connected servers' versions and
/// storage engine used by this run.
///
/// Rejects the `memory` storage engine: it is not the engine KTANN targets,
/// and a store that fills its fixed memory cap throttles every read and write
/// to a standstill instead of failing.
#[cfg(feature = "foundationdb")]
pub(crate) fn foundationdb_runtime_identity() -> Result<String, String> {
    let client = foundationdb_client_version();
    let (server, engine) = Command::new("fdbcli")
        .args(["--exec", "status json"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| serde_json::from_slice::<serde_json::Value>(&output.stdout).ok())
        .and_then(|status| {
            let processes = status.pointer("/cluster/processes")?.as_object()?;
            let mut versions: Vec<_> = processes
                .values()
                .filter_map(|process| process.get("version")?.as_str())
                .map(str::to_owned)
                .collect();
            versions.sort();
            versions.dedup();
            let engine = status
                .pointer("/cluster/configuration/storage_engine")?
                .as_str()?
                .to_owned();
            (!versions.is_empty()).then(|| (versions.join(","), engine))
        })
        .ok_or_else(|| {
            "read FoundationDB server version and storage engine with `fdbcli --exec status json`"
                .to_owned()
        })?;
    if engine == "memory" {
        return Err(
            "FoundationDB uses the `memory` storage engine; benchmarks require a disk-backed \
             engine (run `.github/scripts/setup-foundationdb.sh server` or \
             `fdbcli --exec 'configure ssd-redwood-1 storage_migration_type=aggressive'`)"
                .to_owned(),
        );
    }
    Ok(format!(
        "foundationdb-client={client}; foundationdb-server={server}; storage-engine={engine}; api=730"
    ))
}

/// Reads the FoundationDB C client's static version string.
#[cfg(feature = "foundationdb")]
#[expect(
    unsafe_code,
    reason = "FoundationDB exposes its linked client version only through this C API"
)]
fn foundationdb_client_version() -> String {
    // SAFETY: FoundationDB documents this as a process-lifetime NUL-terminated
    // string owned by the client library; the pointer is never freed by Rust.
    let pointer = unsafe { foundationdb_sys::fdb_get_client_version() };
    if pointer.is_null() {
        return "unavailable".to_owned();
    }
    // SAFETY: the non-null pointer above refers to the documented C string.
    unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(not(feature = "foundationdb"))]
/// Reports that this executable lacks FoundationDB support.
async fn run_foundationdb(
    _options: &WorkerOptions,
    _scenario: &ScenarioSpec,
) -> Result<BenchmarkReport, String> {
    Err("FoundationDB support requires the `foundationdb` feature".to_owned())
}

/// Renders the current invocation with conservative POSIX shell quoting.
fn render_command(arguments: impl IntoIterator<Item = OsString>) -> String {
    arguments
        .into_iter()
        .map(|argument| shell_quote(&argument))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Quotes one argument so the recorded command preserves its boundary.
fn shell_quote(value: &OsStr) -> String {
    let value = value.to_string_lossy();
    if value
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || b"-_./:=+".contains(&byte))
    {
        value.into_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{ScenarioOverrides, parse_run_options, shell_quote};

    #[test]
    fn every_copy_override_reaches_the_scenario() {
        let copied = [
            ("write-beam-size", 7),
            ("base-vectors", 11),
            ("query-vectors", 13),
            ("query-offset", 17),
            ("min-leaf-partition-entries", 19),
            ("max-leaf-partition-entries", 23),
            ("min-internal-partition-entries", 29),
            ("max-internal-partition-entries", 31),
            ("partition-cache-bytes", 37),
            ("warmup-operations", 41),
            ("measured-operations", 43),
            ("maintenance-workers", 47),
            ("import-batch-size", 53),
        ];
        let values: BTreeMap<String, String> = copied
            .iter()
            .map(|(flag, value)| ((*flag).to_owned(), value.to_string()))
            .collect();
        let mut scenario = crate::scenario::scenarios("smoke")
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        ScenarioOverrides::parse(&values)
            .unwrap()
            .apply(&mut scenario);
        let applied = [
            u64::from(scenario.write_beam_size),
            scenario.base_vectors as u64,
            scenario.query_vectors as u64,
            scenario.query_offset as u64,
            u64::from(scenario.min_leaf_partition_entries),
            u64::from(scenario.max_leaf_partition_entries),
            u64::from(scenario.min_internal_partition_entries),
            u64::from(scenario.max_internal_partition_entries),
            scenario.partition_cache_bytes,
            scenario.warmup_operations as u64,
            scenario.measured_operations as u64,
            scenario.maintenance_workers as u64,
            scenario.import_batch_size as u64,
        ];
        assert_eq!(applied, copied.map(|(_, value)| value));
    }

    #[test]
    fn native_cache_and_fixture_controls_are_validated() {
        let parse = |arguments: &[&str]| {
            parse_run_options(
                &arguments
                    .iter()
                    .map(std::ffi::OsString::from)
                    .collect::<Vec<_>>(),
            )
        };
        let options = parse(&[
            "--backend",
            "rocksdb",
            "--profile",
            "large",
            "--scenario",
            "quality-sift-1m",
            "--rocksdb-block-cache-bytes",
            "4096",
            "--warmup-operations",
            "0",
            "--rocksdb-path",
            "/tmp/fixture",
            "--reuse-index",
            "true",
        ])
        .unwrap();
        assert_eq!(options.execution.rocksdb_block_cache_bytes, Some(4096));
        assert_eq!(options.execution.overrides.warmup_operations, Some(0));
        assert!(options.execution.reuse_index);
        assert_eq!(options.execution.overrides.measured_operations, None);
        for arguments in [
            vec!["--backend", "rocksdb", "--rocksdb-block-cache-bytes", "0"],
            vec!["--backend", "rocksdb", "--measured-operations", "0"],
            vec!["--backend", "rocksdb", "--measured-operations", "invalid"],
            vec![
                "--backend",
                "foundationdb",
                "--rocksdb-block-cache-bytes",
                "4096",
            ],
            vec!["--backend", "rocksdb", "--reuse-index", "true"],
            vec!["--backend", "rocksdb", "--rocksdb-path", "/tmp/fixture"],
            vec![
                "--backend",
                "rocksdb",
                "--profile",
                "large",
                "--rocksdb-path",
                "/tmp/fixture",
            ],
        ] {
            assert!(parse(&arguments).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn large_search_diagnostics_parse_and_reject_invalid_counts() {
        let arguments = [
            "--backend",
            "rocksdb",
            "--profile",
            "large",
            "--query-concurrency",
            "1,4,16,4",
            "--partition-cache-bytes",
            "0",
            "--leaf-beam-size",
            "32",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_run_options(&arguments).expect("large diagnostics");
        assert_eq!(
            options.execution.overrides.query_concurrency,
            Some(vec![1, 4, 16, 4])
        );
        assert_eq!(options.execution.overrides.partition_cache_bytes, Some(0));
        assert_eq!(options.execution.overrides.leaf_beam_size, Some(32));
        for counts in ["", "0", "1,0", "1,", "-1"] {
            let arguments = [
                "--backend",
                "rocksdb",
                "--profile",
                "large",
                "--query-concurrency",
                counts,
            ]
            .map(std::ffi::OsString::from);
            assert!(parse_run_options(&arguments).is_err(), "{counts}");
        }
        let arguments =
            ["--backend", "rocksdb", "--query-concurrency", "1"].map(std::ffi::OsString::from);
        assert!(parse_run_options(&arguments).is_err());
    }

    #[test]
    fn refinement_rounds_option_accepts_zero_rounds() {
        let arguments = [
            "--backend",
            "rocksdb",
            "--scenario",
            "quality-cohere-1m",
            "--refinement-rounds",
            "0",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_run_options(&arguments).expect("refinement rounds option");
        assert_eq!(options.execution.overrides.refinement_rounds, Some(0));
        let mut invalid = arguments;
        invalid[5] = "-1".into();
        assert!(parse_run_options(&invalid).is_err());
    }

    #[test]
    fn lifecycle_parser_accepts_diagnostic_overrides() {
        let arguments = [
            "--backend",
            "rocksdb",
            "--scenario",
            "import-to-search-lifecycle",
            "--maintenance-workers",
            "0",
            "--import-batch-size",
            "25",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_run_options(&arguments).expect("valid lifecycle overrides");
        assert_eq!(options.execution.overrides.maintenance_workers, Some(0));
        assert_eq!(options.execution.overrides.import_batch_size, Some(25));
    }

    #[test]
    fn lifecycle_overrides_require_the_lifecycle_scenario() {
        let arguments =
            ["--backend", "rocksdb", "--maintenance-workers", "0"].map(std::ffi::OsString::from);
        assert_eq!(
            parse_run_options(&arguments).map(|_| ()),
            Err("lifecycle overrides require --scenario import-to-search-lifecycle".to_owned())
        );
    }

    #[test]
    fn lifecycle_overrides_are_allowed_for_large_diagnostics() {
        let arguments = [
            "--backend",
            "rocksdb",
            "--profile",
            "large",
            "--maintenance-workers",
            "0",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_run_options(&arguments).expect("large diagnostic override");
        assert_eq!(options.profile, "large");
        assert_eq!(options.execution.overrides.maintenance_workers, Some(0));
    }

    #[test]
    fn shell_quote_preserves_argument_boundaries() {
        assert_eq!(shell_quote(std::ffi::OsStr::new("plain")), "plain");
        assert_eq!(
            shell_quote(std::ffi::OsStr::new("two words")),
            "'two words'"
        );
        assert_eq!(shell_quote(std::ffi::OsStr::new("a'b")), "'a'\\''b'");
    }

    #[test]
    fn xlarge_profile_accepts_persisted_fixture_and_refinement_options() {
        let arguments = [
            "--backend",
            "rocksdb",
            "--profile",
            "xlarge",
            "--scenario",
            "quality-cohere-10m",
            "--rocksdb-path",
            "/tmp/cohere-10m-fixture",
            "--reuse-index",
            "true",
            "--refinement-rounds",
            "2",
            "--leaf-beam-size",
            "64",
            "--query-concurrency",
            "1,8",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_run_options(&arguments).expect("xlarge options");
        assert_eq!(options.profile, "xlarge");
        assert_eq!(options.scenario.as_deref(), Some("quality-cohere-10m"));
        assert_eq!(options.execution.overrides.refinement_rounds, Some(2));
        assert_eq!(options.execution.overrides.leaf_beam_size, Some(64));
        assert_eq!(
            options.execution.overrides.query_concurrency,
            Some(vec![1, 8])
        );
        assert!(options.execution.reuse_index);
    }
}
