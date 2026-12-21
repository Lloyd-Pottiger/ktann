//! Command-line orchestration for isolated runs and report comparison.
//!
//! The `run` command and its isolated scenario workers live in `suite`. The
//! public `compare` command accepts only complete, comparable suites.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use crate::compare::{self, ComparisonPolicy};
use crate::report::BenchmarkSuite;

#[cfg(feature = "backend")]
pub(crate) mod suite;

/// Parses and executes one `ktann-bench` command.
///
/// # Errors
///
/// Returns an error for invalid options, unavailable Backend features,
/// scenario failures, incomparable reports, or JSON/file IO failures.
pub fn run<I, T>(arguments: I) -> Result<(), String>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let mut arguments = arguments.into_iter().map(Into::into);
    let _program = arguments.next();
    let command = arguments
        .next()
        .and_then(|value| value.into_string().ok())
        .ok_or_else(usage)?;
    let arguments: Vec<OsString> = arguments.collect();
    match command.as_str() {
        #[cfg(feature = "backend")]
        "run" => suite::run(&arguments),
        #[cfg(not(feature = "backend"))]
        "run" => Err("`run` requires the `rocksdb` or `foundationdb` feature".to_owned()),
        "summarize-routing" => summarize_routing(&arguments),
        "compare" => compare_reports(parse_compare_options(&arguments)?),
        // Each public suite scenario executes in a fresh process so metrics
        // recorder state, Partition Cache, and peak RSS cannot leak between
        // reports. This command is intentionally absent from the public help.
        #[cfg(feature = "backend")]
        "__worker" => suite::run_worker(&arguments),
        _ => Err(usage()),
    }
}

/// Report paths and comparison thresholds.
#[derive(Clone, Debug)]
struct CompareOptions {
    baseline: PathBuf,
    candidate: PathBuf,
    output: Option<PathBuf>,
    policy: ComparisonPolicy,
}

/// Validates report paths and material-regression thresholds.
fn parse_compare_options(arguments: &[OsString]) -> Result<CompareOptions, String> {
    let defaults = ComparisonPolicy::default();
    let values = option_map(
        arguments,
        &[
            "baseline",
            "candidate",
            "output",
            "maximum-relative-regression",
            "maximum-recall-drop",
            "maximum-rejection-rate-increase",
        ],
    )?;
    let maximum_relative_regression = values
        .get("maximum-relative-regression")
        .map_or(Ok(defaults.maximum_relative_regression), |value| {
            parse_number(value, "maximum-relative-regression")
        })?;
    let maximum_recall_drop = values
        .get("maximum-recall-drop")
        .map_or(Ok(defaults.maximum_recall_drop), |value| {
            parse_number(value, "maximum-recall-drop")
        })?;
    let maximum_rejection_rate_increase = values
        .get("maximum-rejection-rate-increase")
        .map_or(Ok(defaults.maximum_rejection_rate_increase), |value| {
            parse_number(value, "maximum-rejection-rate-increase")
        })?;
    Ok(CompareOptions {
        baseline: PathBuf::from(required(&values, "baseline")?),
        candidate: PathBuf::from(required(&values, "candidate")?),
        output: values.get("output").map(PathBuf::from),
        policy: ComparisonPolicy {
            maximum_relative_regression,
            maximum_recall_drop,
            maximum_rejection_rate_increase,
        },
    })
}

/// Parses strict `--key value` pairs and rejects unknown or duplicate keys.
pub(crate) fn option_map(
    arguments: &[OsString],
    allowed: &[&str],
) -> Result<BTreeMap<String, String>, String> {
    if !arguments.len().is_multiple_of(2) {
        return Err("every option must have a value".to_owned());
    }
    let mut values = BTreeMap::new();
    for pair in arguments.as_chunks::<2>().0.iter() {
        let key = pair[0]
            .to_str()
            .and_then(|value| value.strip_prefix("--"))
            .ok_or_else(|| "options must use --key value syntax".to_owned())?;
        let value = pair[1]
            .to_str()
            .ok_or_else(|| format!("--{key} is not valid UTF-8"))?;
        if !allowed.contains(&key) {
            return Err(format!("unknown option --{key}"));
        }
        if values.insert(key.to_owned(), value.to_owned()).is_some() {
            return Err(format!("duplicate option --{key}"));
        }
    }
    Ok(values)
}

/// Returns one required option after the shared parser has validated its key.
fn required(values: &BTreeMap<String, String>, key: &str) -> Result<String, String> {
    values
        .get(key)
        .cloned()
        .ok_or_else(|| format!("missing --{key}"))
}

/// Parses a finite nonnegative comparison threshold.
fn parse_number(value: &str, name: &str) -> Result<f64, String> {
    value
        .parse()
        .ok()
        .filter(|value: &f64| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| format!("--{name} must be finite and nonnegative"))
}

/// Loads two suites, applies the explicit policy, and emits structured findings.
fn compare_reports(options: CompareOptions) -> Result<(), String> {
    let baseline: BenchmarkSuite = read_json(&options.baseline)?;
    let candidate: BenchmarkSuite = read_json(&options.candidate)?;
    let comparison = compare::compare(&baseline, &candidate, options.policy)?;
    write_json(options.output.as_deref(), &comparison)?;
    if comparison.failed() {
        Err("material benchmark regressions detected".to_owned())
    } else {
        Ok(())
    }
}

/// Reads one complete JSON artifact for comparison.
fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|error| format!("decode {}: {error}", path.display()))
}

/// Writes one complete JSON document atomically to stdout or the requested path.
fn write_json<T: serde::Serialize>(path: Option<&Path>, value: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("encode benchmark JSON: {error}"))?;
    if let Some(path) = path {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary = tempfile::NamedTempFile::new_in(parent)
            .map_err(|error| format!("create temporary output: {error}"))?;
        temporary
            .write_all(&bytes)
            .map_err(|error| format!("write temporary output: {error}"))?;
        temporary
            .persist(path)
            .map_err(|error| format!("persist {}: {}", path.display(), error.error))?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&bytes)
            .and_then(|()| stdout.write_all(b"\n"))
            .map_err(|error| format!("write stdout: {error}"))?;
    }
    Ok(())
}

/// Returns the stable help shown for missing or unknown public commands.
fn usage() -> String {
    "usage:\n  ktann-bench run --backend rocksdb|foundationdb [--profile smoke|full|large|xlarge|diagnostic] [--routing-experiment JSON] [--scenario NAME] [--worker-threads N] [--query-concurrency N,...] [--partition-cache-bytes N] [--leaf-beam-size N] [--warmup-operations N] [--measured-operations N] [--rocksdb-block-cache-bytes N] [--rocksdb-path PATH] [--reuse-index true|false] [--write-beam-size N] [--refinement-rounds 0..5] [--base-vectors N] [--query-vectors N] [--query-offset N] [--min-leaf-partition-entries N] [--max-leaf-partition-entries N] [--min-internal-partition-entries N] [--max-internal-partition-entries N] [--maintenance-workers N] [--import-batch-size N] [--output PATH]\n  ktann-bench summarize-routing --inputs PATH,PATH,...\n  ktann-bench compare --baseline PATH --candidate PATH [--maximum-relative-regression N] [--maximum-recall-drop N] [--maximum-rejection-rate-increase N] [--output PATH]".to_owned()
}

/// Summarizes routing matrix rows without treating unequal recall as a speedup.
fn summarize_routing(arguments: &[OsString]) -> Result<(), String> {
    let values = option_map(arguments, &["inputs"])?;
    println!(
        "file\tleaf_max\tinternal_max\tbeam\tclients\trecall_mean\trecall_min\tQPS\tp95_ms\tlogical_read_bytes\tpeak_RSS_bytes"
    );
    for path in required(&values, "inputs")?.split(',') {
        let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let suite: BenchmarkSuite =
            serde_json::from_slice(&bytes).map_err(|e| format!("decode {path}: {e}"))?;
        for report in suite.reports {
            if report.configuration.routing_experiment.is_none() {
                return Err(format!("{path} is not a routing experiment"));
            }
            let crate::report::ReportMeasurements::QualitySweep(sweep) = report.measurements else {
                return Err(format!("{path} is not a quality sweep"));
            };
            let process_peak = sweep
                .routing_setup
                .as_ref()
                .and_then(|setup| setup["measured_process_peak_rss_bytes"].as_u64());
            for point in sweep.points {
                let measured = point.measurements;
                let recall = measured
                    .recall_at_k
                    .ok_or_else(|| format!("{path} has no final recall"))?;
                let search = measured
                    .operations
                    .get(&crate::report::OperationClass::Search)
                    .ok_or_else(|| format!("{path} has no search measurements"))?;
                println!(
                    "{path}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.3}\t{}\t{}",
                    report.configuration.max_leaf_partition_entries,
                    report.configuration.max_internal_partition_entries,
                    point.leaf_beam_size,
                    point.concurrency,
                    recall.mean,
                    recall.min,
                    measured.throughput_per_second,
                    search.latency_ms.p95,
                    measured.backend_io.bytes_read,
                    measured
                        .peak_rss_bytes
                        .or(process_peak)
                        .map_or_else(|| "unavailable".into(), |bytes| bytes.to_string())
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{option_map, parse_compare_options};

    #[test]
    fn option_parser_rejects_duplicates() {
        let arguments = ["--profile", "smoke", "--profile", "full"].map(std::ffi::OsString::from);
        assert_eq!(
            option_map(&arguments, &["profile"]),
            Err("duplicate option --profile".to_owned())
        );
    }

    #[test]
    fn option_parser_rejects_unknown_keys() {
        let arguments = ["--profiel", "full"].map(std::ffi::OsString::from);
        assert_eq!(
            option_map(&arguments, &["profile"]),
            Err("unknown option --profiel".to_owned())
        );
    }

    #[test]
    fn compare_parser_honors_documented_threshold_names() {
        let arguments = [
            "--baseline",
            "base.json",
            "--candidate",
            "candidate.json",
            "--maximum-relative-regression",
            "0.10",
            "--maximum-recall-drop",
            "0.01",
            "--maximum-rejection-rate-increase",
            "0.03",
        ]
        .map(std::ffi::OsString::from);
        let options = parse_compare_options(&arguments).expect("documented options");
        assert_eq!(options.policy.maximum_relative_regression, 0.10);
        assert_eq!(options.policy.maximum_recall_drop, 0.01);
        assert_eq!(options.policy.maximum_rejection_rate_increase, 0.03);
    }
}
