//! Material-regression comparison for reports from equivalent environments.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::report::{
    AdmissionSummary, BackendIo, BenchmarkReport, BenchmarkSuite, BudgetSummary, CacheSummary,
    Distribution, LifecycleMeasurements, OperationClass, OperationSummary, PhaseResources,
    QualityPoint, QualitySweepMeasurements, RecallSummary, ReportMeasurements, SearchPhase,
    SteadyStateMeasurements, WriteAttribution, aggregate_rejection_rate,
};

/// Sub-millisecond p95 movement is not stable enough to classify by ratio.
const MINIMUM_LATENCY_REGRESSION_MS: f64 = 1.0;

/// Explicit policy for distinguishing material movement from ordinary noise.
#[derive(Clone, Copy, Debug)]
pub struct ComparisonPolicy {
    /// Maximum relative increase for latency, CPU, RSS, and logical work.
    pub maximum_relative_regression: f64,
    /// Maximum absolute decrease in recall@k.
    pub maximum_recall_drop: f64,
    /// Maximum absolute increase in admission-rejection rate.
    pub maximum_rejection_rate_increase: f64,
}

impl Default for ComparisonPolicy {
    fn default() -> Self {
        Self {
            maximum_relative_regression: 0.20,
            maximum_recall_drop: 0.02,
            maximum_rejection_rate_increase: 0.05,
        }
    }
}

/// Machine-readable result of comparing two benchmark suites.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ComparisonReport {
    /// Material regressions that make the comparison fail.
    pub regressions: Vec<String>,
    /// Non-failing context such as unavailable resource observations.
    pub notes: Vec<String>,
}

impl ComparisonReport {
    /// Returns whether any material regression was found.
    #[must_use]
    pub fn failed(&self) -> bool {
        !self.regressions.is_empty()
    }
}

/// Compares scenario reports only when their inputs and host are equivalent.
///
/// # Errors
///
/// Returns an error when policy values are invalid or the suites differ in
/// scenario set, inputs, Backend limits, or runtime fingerprint.
pub fn compare(
    baseline: &BenchmarkSuite,
    candidate: &BenchmarkSuite,
    policy: ComparisonPolicy,
) -> Result<ComparisonReport, String> {
    if !policy.maximum_relative_regression.is_finite()
        || policy.maximum_relative_regression < 0.0
        || !policy.maximum_recall_drop.is_finite()
        || policy.maximum_recall_drop < 0.0
        || !policy.maximum_rejection_rate_increase.is_finite()
        || policy.maximum_rejection_rate_increase < 0.0
    {
        return Err("comparison thresholds must be finite and nonnegative".to_owned());
    }
    let baseline = by_key(&baseline.reports)?;
    let candidate = by_key(&candidate.reports)?;
    if baseline.keys().ne(candidate.keys()) {
        return Err("baseline and candidate scenario sets differ".to_owned());
    }

    let mut result = ComparisonReport::default();
    for (key, baseline) in baseline {
        let candidate = candidate
            .get(&key)
            .ok_or_else(|| format!("candidate is missing scenario {key}"))?;
        ensure_comparable(baseline, candidate)?;
        Comparison {
            result: &mut result,
            key: &key,
            policy,
        }
        .report(baseline, candidate);
    }
    Ok(result)
}

/// Indexes scenario reports and rejects ambiguous duplicate comparison keys.
fn by_key(reports: &[BenchmarkReport]) -> Result<BTreeMap<String, &BenchmarkReport>, String> {
    let mut keyed = BTreeMap::new();
    for report in reports {
        let key = format!(
            "{}/{}",
            report.configuration.backend, report.configuration.scenario
        );
        if keyed.insert(key.clone(), report).is_some() {
            return Err(format!("duplicate scenario {key}"));
        }
    }
    Ok(keyed)
}

/// Timing comparisons are meaningful only under identical workload and host facts.
fn ensure_comparable(
    baseline: &BenchmarkReport,
    candidate: &BenchmarkReport,
) -> Result<(), String> {
    baseline.validate()?;
    candidate.validate()?;
    // Compare the schema type as a whole so adding a workload or admission
    // input cannot silently leave the comparability contract incomplete.
    if baseline.configuration != candidate.configuration || baseline.dataset != candidate.dataset {
        return Err(format!(
            "scenario {}/{} has incomparable inputs",
            baseline.configuration.backend, baseline.configuration.scenario
        ));
    }
    if baseline.environment != candidate.environment {
        return Err(format!(
            "scenario {}/{} has a different hardware/runtime fingerprint",
            baseline.configuration.backend, baseline.configuration.scenario
        ));
    }
    if std::mem::discriminant(&baseline.measurements)
        != std::mem::discriminant(&candidate.measurements)
    {
        return Err(format!(
            "scenario {}/{} has different measurement kinds",
            baseline.configuration.backend, baseline.configuration.scenario
        ));
    }
    Ok(())
}

/// Converts an optional byte count to the floating-point comparison domain.
fn bytes(value: Option<u64>) -> Option<f64> {
    value.map(|value| value as f64)
}

/// Returns whether `candidate` is a material relative increase over `baseline`.
fn increased(baseline: f64, candidate: f64, threshold: f64) -> bool {
    (baseline == 0.0 && candidate > 0.0)
        || (baseline > 0.0 && candidate > baseline * (1.0 + threshold))
}

/// Compares one scenario (or quality-sweep point) under one policy.
///
/// Every finding is labeled with `key`; relative comparisons use the policy's
/// `maximum_relative_regression` unless a method states otherwise.
struct Comparison<'a> {
    result: &'a mut ComparisonReport,
    key: &'a str,
    policy: ComparisonPolicy,
}

impl Comparison<'_> {
    /// Records a failing finding for this key.
    fn regression(&mut self, detail: impl std::fmt::Display) {
        self.result
            .regressions
            .push(format!("{}: {detail}", self.key));
    }

    /// Records an availability change once, even when several families report it.
    fn availability_changed(&mut self, metric: &str) {
        let message = format!("{}: {metric} availability changed", self.key);
        if !self.result.regressions.contains(&message) {
            self.result.regressions.push(message);
        }
    }

    /// Applies every supported comparison family to one comparable scenario pair.
    fn report(&mut self, baseline: &BenchmarkReport, candidate: &BenchmarkReport) {
        match (&baseline.measurements, &candidate.measurements) {
            (
                ReportMeasurements::SteadyState(baseline),
                ReportMeasurements::SteadyState(candidate),
            ) => self.steady_state(baseline, candidate),
            (ReportMeasurements::Lifecycle(baseline), ReportMeasurements::Lifecycle(candidate)) => {
                self.lifecycle(baseline, candidate);
            }
            (
                ReportMeasurements::QualitySweep(baseline),
                ReportMeasurements::QualitySweep(candidate),
            ) => self.quality_sweep(baseline, candidate),
            _ => self.regression("measurement kind changed"),
        }
    }

    /// Compares like-for-like points on one explicitly ordered quality curve.
    fn quality_sweep(
        &mut self,
        baseline: &QualitySweepMeasurements,
        candidate: &QualitySweepMeasurements,
    ) {
        if baseline.construction.is_some() != candidate.construction.is_some() {
            return self.regression("index reuse changed");
        }
        if let (Some(baseline), Some(candidate)) = (&baseline.construction, &candidate.construction)
        {
            self.increase(
                "construction wall seconds",
                baseline.wall_seconds,
                candidate.wall_seconds,
            );
            self.optional(
                "construction CPU seconds",
                baseline.cpu_seconds,
                candidate.cpu_seconds,
            );
            self.optional(
                "construction peak RSS bytes",
                bytes(baseline.peak_rss_bytes),
                bytes(candidate.peak_rss_bytes),
            );
        }
        let point = |point: &QualityPoint| (point.concurrency, point.leaf_beam_size);
        if baseline
            .points
            .iter()
            .map(point)
            .ne(candidate.points.iter().map(point))
        {
            return self.regression("quality sweep points changed");
        }
        for (baseline, candidate) in baseline.points.iter().zip(&candidate.points) {
            let key = format!(
                "{}/concurrency={}/leaf_beam={}",
                self.key, baseline.concurrency, baseline.leaf_beam_size
            );
            Comparison {
                result: &mut *self.result,
                key: &key,
                policy: self.policy,
            }
            .steady_state(&baseline.measurements, &candidate.measurements);
        }
    }

    /// Compares one pair of steady-state scenario measurements.
    fn steady_state(
        &mut self,
        baseline: &SteadyStateMeasurements,
        candidate: &SteadyStateMeasurements,
    ) {
        self.operations(&baseline.operations, &candidate.operations);
        self.decrease(
            "throughput",
            baseline.throughput_per_second,
            candidate.throughput_per_second,
        );
        self.optional("CPU seconds", baseline.cpu_seconds, candidate.cpu_seconds);
        self.increase(
            "maintenance drain seconds",
            baseline.maintenance_drain_seconds,
            candidate.maintenance_drain_seconds,
        );
        self.distributions(
            "search stage",
            &baseline.search_stages_ms,
            &candidate.search_stages_ms,
        );
        self.budgets(&baseline.search_budgets, &candidate.search_budgets);
        self.cache(&baseline.cache, &candidate.cache);
        self.admission(&baseline.backend_admission, &candidate.backend_admission);
        self.backend_io(&baseline.backend_io, &candidate.backend_io);
        self.optional(
            "peak RSS bytes",
            bytes(baseline.peak_rss_bytes),
            bytes(candidate.peak_rss_bytes),
        );
        self.recall(
            "",
            baseline.recall_at_k.as_ref(),
            candidate.recall_at_k.as_ref(),
        );
        match (
            baseline.write_amplification.as_ref(),
            candidate.write_amplification.as_ref(),
        ) {
            (Some(baseline), Some(candidate)) => {
                for (metric, baseline, candidate) in [
                    (
                        "logical mutations/write",
                        baseline.logical_mutations_per_write,
                        candidate.logical_mutations_per_write,
                    ),
                    (
                        "write retries",
                        baseline.write_retries as f64,
                        candidate.write_retries as f64,
                    ),
                    (
                        "logical bytes/write",
                        baseline.logical_bytes_per_write,
                        candidate.logical_bytes_per_write,
                    ),
                ] {
                    self.increase(metric, baseline, candidate);
                }
            }
            (None, None) => {}
            _ => self.regression("write amplification availability changed"),
        }
    }

    /// Compares the phase boundaries unique to import-to-search lifecycle cases.
    fn lifecycle(&mut self, baseline: &LifecycleMeasurements, candidate: &LifecycleMeasurements) {
        self.increase(
            "lifecycle case wall seconds",
            baseline.case_wall_seconds,
            candidate.case_wall_seconds,
        );
        self.optional(
            "lifecycle case CPU seconds",
            baseline.case_cpu_seconds,
            candidate.case_cpu_seconds,
        );
        self.optional(
            "lifecycle case peak RSS bytes",
            bytes(baseline.case_peak_rss_bytes),
            bytes(candidate.case_peak_rss_bytes),
        );
        let (base_import, cand_import) = (&baseline.import, &candidate.import);
        self.decrease(
            "import records/second",
            base_import.records_per_second,
            cand_import.records_per_second,
        );
        self.distribution(
            "import batch latency",
            &base_import.batch_latency_ms,
            &cand_import.batch_latency_ms,
        );
        self.count_maps(
            "import batch failure",
            &base_import.batch_failures,
            &cand_import.batch_failures,
        );
        // Any loss of accepted records is material, independent of the policy.
        self.decrease_beyond(
            "import accepted records",
            base_import.accepted_records as f64,
            cand_import.accepted_records as f64,
            0.0,
        );
        self.admission(&base_import.admission, &cand_import.admission);
        self.phase_resources("import", &base_import.resources, &cand_import.resources);
        self.increase(
            "finish-to-stable seconds",
            baseline.convergence.from_import_finish_seconds,
            candidate.convergence.from_import_finish_seconds,
        );
        self.phase_resources(
            "convergence",
            &baseline.convergence.resources,
            &candidate.convergence.resources,
        );
        self.phase_resources("cache reset", &baseline.cache_reset, &candidate.cache_reset);
        self.increase(
            "convergence maintenance drain seconds",
            baseline.convergence.maintenance_drain_seconds,
            candidate.convergence.maintenance_drain_seconds,
        );
        for (name, baseline, candidate) in [
            (
                "immediate search",
                &baseline.immediate_search,
                &candidate.immediate_search,
            ),
            (
                "stable cold search",
                &baseline.stable_cold_search,
                &candidate.stable_cold_search,
            ),
            (
                "stable warm search",
                &baseline.stable_warm_search,
                &candidate.stable_warm_search,
            ),
        ] {
            self.lifecycle_search(name, baseline, candidate);
        }
    }

    /// Compares one fixed lifecycle query pass without mixing cache states.
    fn lifecycle_search(&mut self, phase: &str, baseline: &SearchPhase, candidate: &SearchPhase) {
        self.distribution(
            &format!("{phase} latency"),
            &baseline.search.latency_ms,
            &candidate.search.latency_ms,
        );
        self.increase(
            &format!("{phase} admission rejections"),
            baseline.search.rejected as f64,
            candidate.search.rejected as f64,
        );
        self.non_admission_errors(
            &format!("{phase} error"),
            &baseline.search.errors,
            &candidate.search.errors,
        );
        self.optional(
            &format!("{phase} first-query latency"),
            baseline.first_query_latency_ms,
            candidate.first_query_latency_ms,
        );
        self.decrease(
            &format!("{phase} throughput"),
            baseline.throughput_per_second,
            candidate.throughput_per_second,
        );
        self.recall(
            &format!("{phase} "),
            baseline.recall_at_k.as_ref(),
            candidate.recall_at_k.as_ref(),
        );
        self.budgets(&baseline.search_budgets, &candidate.search_budgets);
        self.distributions(
            &format!("{phase} search stage"),
            &baseline.search_stages_ms,
            &candidate.search_stages_ms,
        );
        self.cache(&baseline.cache, &candidate.cache);
        self.admission(&baseline.backend_admission, &candidate.backend_admission);
        let (base_truncation, cand_truncation) = (&baseline.truncation, &candidate.truncation);
        for (name, baseline, candidate) in [
            (
                "scanned Tree Keys",
                base_truncation.scanned_tree_keys,
                cand_truncation.scanned_tree_keys,
            ),
            (
                "visited partitions",
                base_truncation.visited_partitions,
                cand_truncation.visited_partitions,
            ),
        ] {
            self.increase(
                &format!("{phase} {name} truncation"),
                baseline as f64,
                candidate as f64,
            );
        }
        self.phase_resources(phase, &baseline.resources, &candidate.resources);
    }

    /// Compares recall availability and its absolute mean and minimum drop.
    fn recall(
        &mut self,
        prefix: &str,
        baseline: Option<&RecallSummary>,
        candidate: Option<&RecallSummary>,
    ) {
        let maximum_drop = self.policy.maximum_recall_drop;
        match (baseline, candidate) {
            (Some(baseline), Some(candidate)) => {
                if baseline.mean - candidate.mean > maximum_drop {
                    self.regression(format_args!(
                        "{prefix}mean recall dropped from {:.4} to {:.4}",
                        baseline.mean, candidate.mean
                    ));
                }
                if baseline.min - candidate.min > maximum_drop {
                    self.regression(format_args!(
                        "{prefix}minimum recall dropped from {:.4} to {:.4}",
                        baseline.min, candidate.min
                    ));
                }
            }
            (None, None) => {}
            _ => self.regression(format_args!("{prefix}recall availability changed")),
        }
    }

    /// Compares phase-local CPU, Backend IO, and maintenance work.
    fn phase_resources(
        &mut self,
        phase: &str,
        baseline: &PhaseResources,
        candidate: &PhaseResources,
    ) {
        self.increase(
            &format!("{phase} wall seconds"),
            baseline.wall_seconds,
            candidate.wall_seconds,
        );
        self.optional(
            &format!("{phase} CPU seconds"),
            baseline.cpu_seconds,
            candidate.cpu_seconds,
        );
        self.backend_io(&baseline.backend_io, &candidate.backend_io);
        self.write_attribution(phase, &baseline.writes, &candidate.writes);
        let (base_maintenance, cand_maintenance) = (&baseline.maintenance, &candidate.maintenance);
        for (name, baseline, candidate) in [
            (
                "admission",
                &base_maintenance.admission,
                &cand_maintenance.admission,
            ),
            (
                "execution",
                &base_maintenance.execution,
                &cand_maintenance.execution,
            ),
            ("step", &base_maintenance.steps, &cand_maintenance.steps),
        ] {
            self.count_maps(&format!("{phase} Fixup {name}"), baseline, candidate);
        }
    }

    /// Compares operation-attributed write attempts, work, retries, and commit wait.
    fn write_attribution(
        &mut self,
        phase: &str,
        baseline: &WriteAttribution,
        candidate: &WriteAttribution,
    ) {
        for (name, baseline, candidate) in [
            ("attempt", &baseline.attempts, &candidate.attempts),
            ("retry", &baseline.retries, &candidate.retries),
            (
                "mutation operation",
                &baseline.mutation_operations,
                &candidate.mutation_operations,
            ),
            (
                "mutation byte",
                &baseline.mutation_bytes,
                &candidate.mutation_bytes,
            ),
        ] {
            self.count_maps(&format!("{phase} write {name}"), baseline, candidate);
        }
        self.distributions(
            &format!("{phase} write commit wait"),
            &baseline.commit_wait_ms,
            &candidate.commit_wait_ms,
        );
    }

    /// Compares each stable outcome category without hiding shifts in equal totals.
    fn count_maps(
        &mut self,
        metric: &str,
        baseline: &BTreeMap<String, u64>,
        candidate: &BTreeMap<String, u64>,
    ) {
        for category in baseline
            .keys()
            .chain(candidate.keys())
            .collect::<BTreeSet<_>>()
        {
            self.increase(
                &format!("{metric} {category}"),
                baseline.get(category).copied().unwrap_or_default() as f64,
                candidate.get(category).copied().unwrap_or_default() as f64,
            );
        }
    }

    /// Compares stable operation errors while admission uses its aggregate policy.
    fn non_admission_errors(
        &mut self,
        metric: &str,
        baseline: &BTreeMap<String, u64>,
        candidate: &BTreeMap<String, u64>,
    ) {
        let without_admission = |errors: &BTreeMap<String, u64>| {
            errors
                .iter()
                .filter(|(category, _)| category.as_str() != "LimitExceeded")
                .map(|(category, count)| (category.clone(), *count))
                .collect::<BTreeMap<_, _>>()
        };
        self.count_maps(
            metric,
            &without_admission(baseline),
            &without_admission(candidate),
        );
    }

    /// Compares accepted latency and admission outcomes without amplifying count noise.
    fn operations(
        &mut self,
        baseline: &BTreeMap<OperationClass, OperationSummary>,
        candidate: &BTreeMap<OperationClass, OperationSummary>,
    ) {
        for (class, base_summary) in baseline {
            let class_name = class.as_str();
            let cand_summary = candidate
                .get(class)
                .expect("validated reports have identical operation classes");
            self.distribution(
                &format!("{class_name} latency"),
                &base_summary.latency_ms,
                &cand_summary.latency_ms,
            );
            self.non_admission_errors(
                &format!("{class_name} error"),
                &base_summary.errors,
                &cand_summary.errors,
            );
        }
        let baseline_rate = aggregate_rejection_rate(baseline);
        let candidate_rate = aggregate_rejection_rate(candidate);
        if candidate_rate > baseline_rate + self.policy.maximum_rejection_rate_increase {
            self.regression(format_args!(
                "aggregate rejection rate increased from {baseline_rate:.4} to {candidate_rate:.4}"
            ));
        }
    }

    /// Compares named p95 distributions and treats a missing series as regression.
    fn distributions(
        &mut self,
        family: &str,
        baseline: &BTreeMap<String, Distribution>,
        candidate: &BTreeMap<String, Distribution>,
    ) {
        let names: BTreeSet<_> = baseline.keys().chain(candidate.keys()).collect();
        for name in names {
            let metric = format!("{family} {name}");
            match (baseline.get(name), candidate.get(name)) {
                (Some(baseline), Some(candidate)) => {
                    self.distribution(&metric, baseline, candidate);
                }
                _ => self.availability_changed(&metric),
            }
        }
    }

    /// Compares both usage and exhaustion for every public Search Budget.
    fn budgets(
        &mut self,
        baseline: &BTreeMap<String, BudgetSummary>,
        candidate: &BTreeMap<String, BudgetSummary>,
    ) {
        let names: BTreeSet<_> = baseline.keys().chain(candidate.keys()).collect();
        for name in names {
            match (baseline.get(name), candidate.get(name)) {
                (Some(baseline), Some(candidate)) => {
                    self.increase(
                        &format!("search budget {name} usage p95"),
                        baseline.usage.p95,
                        candidate.usage.p95,
                    );
                    self.increase(
                        &format!("search budget {name} exhausted searches"),
                        baseline.exhausted_searches as f64,
                        candidate.exhausted_searches as f64,
                    );
                }
                _ => self.availability_changed(&format!("search budget {name}")),
            }
        }
    }

    /// Compares miss/stale-miss ratio, installation work, and accounted capacity.
    fn cache(&mut self, baseline: &CacheSummary, candidate: &CacheSummary) {
        self.increase(
            "cache miss ratio",
            cache_miss_ratio(&baseline.lookups),
            cache_miss_ratio(&candidate.lookups),
        );
        self.increase(
            "cache installations",
            baseline.installs.values().sum::<u64>() as f64,
            candidate.installs.values().sum::<u64>() as f64,
        );
        self.optional(
            "cache accounted bytes",
            bytes(baseline.accounted_bytes),
            bytes(candidate.accounted_bytes),
        );
    }

    /// Compares Backend blocking admission p95 distributions.
    fn admission(&mut self, baseline: &AdmissionSummary, candidate: &AdmissionSummary) {
        self.distribution(
            "blocking wait",
            &baseline.blocking_wait_ms,
            &candidate.blocking_wait_ms,
        );
        self.distribution(
            "blocking held",
            &baseline.blocking_held_ms,
            &candidate.blocking_held_ms,
        );
    }

    /// Compares one distribution without treating a missing series as zero work.
    ///
    /// Material p95 movement must clear both the relative threshold and
    /// [`MINIMUM_LATENCY_REGRESSION_MS`].
    fn distribution(&mut self, metric: &str, baseline: &Distribution, candidate: &Distribution) {
        match (baseline.count > 0, candidate.count > 0) {
            (true, true) => {
                if candidate.p95 - baseline.p95 >= MINIMUM_LATENCY_REGRESSION_MS {
                    self.increase(&format!("{metric} p95"), baseline.p95, candidate.p95);
                }
            }
            (false, false) => {}
            _ => self.regression(format_args!("{metric} availability changed")),
        }
    }

    /// Compares every Backend-boundary logical IO and commit outcome counter.
    fn backend_io(&mut self, baseline: &BackendIo, candidate: &BackendIo) {
        let counters = |io: &BackendIo| {
            [
                ("read transactions", io.read_transactions),
                ("write transactions", io.write_transactions),
                ("point-read keys", io.point_read_keys),
                ("scans", io.scans),
                ("items read", io.items_read),
                ("bytes read", io.bytes_read),
                ("mutation operations", io.mutation_operations),
                ("mutation bytes", io.mutation_bytes),
                ("range clears", io.range_clears),
                ("commits", io.commits),
                ("retryable commits", io.retryable_commits),
                ("unknown commits", io.unknown_commits),
                ("failed commits", io.failed_commits),
            ]
        };
        for ((name, baseline), (_, candidate)) in
            counters(baseline).into_iter().zip(counters(candidate))
        {
            self.increase(
                &format!("Backend {name}"),
                baseline as f64,
                candidate as f64,
            );
        }
    }

    /// Compares an optional host observation and reports availability changes.
    fn optional(&mut self, metric: &str, baseline: Option<f64>, candidate: Option<f64>) {
        match (baseline, candidate) {
            (Some(baseline), Some(candidate)) => self.increase(metric, baseline, candidate),
            (None, None) => self.result.notes.push(format!(
                "{}: {metric} unavailable in both reports",
                self.key
            )),
            _ => self.regression(format_args!("{metric} availability changed")),
        }
    }

    /// Records a material increase in a metric where lower is better.
    fn increase(&mut self, metric: &str, baseline: f64, candidate: f64) {
        if increased(baseline, candidate, self.policy.maximum_relative_regression) {
            self.regression(format_args!(
                "{metric} increased from {baseline:.4} to {candidate:.4}"
            ));
        }
    }

    /// Records a material decrease in a metric where higher is better.
    fn decrease(&mut self, metric: &str, baseline: f64, candidate: f64) {
        self.decrease_beyond(
            metric,
            baseline,
            candidate,
            self.policy.maximum_relative_regression,
        );
    }

    /// Records a decrease larger than `threshold` in a metric where higher is better.
    fn decrease_beyond(&mut self, metric: &str, baseline: f64, candidate: f64, threshold: f64) {
        if baseline > 0.0 && candidate < baseline * (1.0 - threshold) {
            self.regression(format_args!(
                "{metric} decreased from {baseline:.4} to {candidate:.4}"
            ));
        }
    }
}

/// Returns the fraction of lookups that failed to yield a reusable entry.
fn cache_miss_ratio(lookups: &BTreeMap<String, u64>) -> f64 {
    let total = lookups.values().sum::<u64>();
    if total == 0 {
        return 0.0;
    }
    let misses = lookups
        .iter()
        .filter(|(labels, _)| {
            labels.contains("result=miss") || labels.contains("result=stale_miss")
        })
        .map(|(_, count)| *count)
        .sum::<u64>();
    misses as f64 / total as f64
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::report::{
        BenchmarkReport, BenchmarkSuite, BudgetConfiguration, BudgetSummary, Configuration,
        DatasetMetadata, Distribution, Environment, LifecycleMeasurements, OperationClass,
        OperationSummary, QualityPoint, QualitySweepMeasurements, RecallSummary,
        ReportMeasurements, SearchBudgetConfiguration, SteadyStateMeasurements, WorkloadDispatch,
        WriteAmplification,
    };

    use super::{Comparison, ComparisonPolicy, ComparisonReport, compare};

    fn budget_configuration(runtime_default: u32, effective_limit: u32) -> BudgetConfiguration {
        BudgetConfiguration {
            runtime_default,
            request_override: None,
            effective_limit,
        }
    }

    /// Produces the smallest complete report whose fields remain easy to vary.
    fn report() -> BenchmarkReport {
        BenchmarkReport {
            generated_unix_seconds: 1,
            reproduction_command: "ktann-bench run".to_owned(),
            git_revision: "revision".to_owned(),
            environment: Environment {
                operating_system: "os".to_owned(),
                cpu_model: "cpu".to_owned(),
                logical_cpus: 8,
                memory_bytes: Some(16 << 30),
                rustc: "rustc 1.85.0\nbinary: rustc".to_owned(),
                build_profile: "release".to_owned(),
                build_features: "rocksdb".to_owned(),
                rustflags: "-Ctarget-cpu=native".to_owned(),
                backend_runtime: "rocksdb=10.4.2".to_owned(),
                tokio_worker_threads: 4,
            },
            configuration: Configuration {
                routing_experiment: None,
                query_offset: 0,
                backend: "rocksdb".to_owned(),
                scenario: "ann".to_owned(),
                profile: "smoke".to_owned(),
                seed: 38,
                dimension: 16,
                metric: "l2".to_owned(),
                index_field_count: 2,
                tree_key_field_count: 1,
                search_percent: 100,
                hot_updates: false,
                min_leaf_partition_entries: 8,
                max_leaf_partition_entries: 32,
                min_internal_partition_entries: 8,
                max_internal_partition_entries: 32,
                partition_cache_bytes: 1024,
                foreground_limit: 8,
                maintenance_workers: 2,
                convergence_maintenance_workers: None,
                fixup_queue_capacity: 1_024,
                mutation_attempt_limit: 32,
                maintenance_attempt_limit: 32,
                search_budgets: SearchBudgetConfiguration {
                    scanned_tree_keys: budget_configuration(4_096, 4_096),
                    visited_partitions: budget_configuration(1_024, 1_024),
                },
                write_beam_size: 8,
                refinement_rounds: None,
                leaf_beam_size_override: None,
                leaf_beam_sweep: Vec::new(),
                query_concurrency_sweep: Vec::new(),
                blocking_resource_limit: Some(2),
                backend_max_mutations: 100,
                backend_max_mutation_bytes: 1_000,
                backend_mutation_key_overhead_bytes: 16,
                concurrency: 4,
                dispatch: WorkloadDispatch::Continuous,
                warmup_operations: 10,
                measured_operations: 100,
                k: 10,
                import_batch_size: None,
            },
            dataset: DatasetMetadata {
                name: "clustered".to_owned(),
                base_vectors: 100,
                query_vectors: 10,
                dimension: 16,
                checksum_xxh3_128: "checksum".to_owned(),
                source: None,
            },
            topology: Default::default(),
            measurements: ReportMeasurements::SteadyState(Box::new(SteadyStateMeasurements {
                cpu_seconds: Some(1.0),
                peak_rss_bytes: Some(1_000),
                throughput_per_second: 100.0,
                operations: BTreeMap::from([(
                    OperationClass::Search,
                    OperationSummary {
                        attempted: 100,
                        accepted: 100,
                        latency_ms: Distribution {
                            count: 100,
                            p95: 10.0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )]),
                recall_at_k: Some(RecallSummary {
                    queries: 10,
                    mean: 0.9,
                    min: 0.8,
                }),
                write_amplification: Some(WriteAmplification {
                    successful_writes: 10,
                    logical_mutations_per_write: 5.0,
                    logical_bytes_per_write: 500.0,
                    write_retries: 0,
                }),
                ..Default::default()
            })),
        }
    }

    fn steady_mut(report: &mut BenchmarkReport) -> &mut SteadyStateMeasurements {
        let ReportMeasurements::SteadyState(measurements) = &mut report.measurements else {
            panic!("fixture is not steady-state")
        };
        measurements
    }

    fn suite(report: BenchmarkReport) -> BenchmarkSuite {
        BenchmarkSuite {
            reproduction_command: "ktann-bench run".to_owned(),
            reports: vec![report],
        }
    }

    #[test]
    fn quality_curves_compare_identical_beam_points_independently() {
        let mut baseline = report();
        baseline.configuration.leaf_beam_sweep = vec![1, 32];
        let ReportMeasurements::SteadyState(measurements) = baseline.measurements else {
            panic!("steady fixture")
        };
        baseline.measurements =
            ReportMeasurements::QualitySweep(Box::new(QualitySweepMeasurements {
                routing_setup: None,
                construction: Some(Default::default()),
                points: vec![
                    QualityPoint {
                        leaf_beam_size: 1,
                        concurrency: 16,
                        measurements: (*measurements).clone(),
                    },
                    QualityPoint {
                        leaf_beam_size: 32,
                        concurrency: 16,
                        measurements: (*measurements).clone(),
                    },
                ],
            }));
        let mut candidate = baseline.clone();
        let ReportMeasurements::QualitySweep(sweep) = &mut candidate.measurements else {
            panic!("quality fixture")
        };
        sweep.points[1].measurements.throughput_per_second = 50.0;

        let comparison = compare(
            &suite(baseline),
            &suite(candidate),
            ComparisonPolicy::default(),
        )
        .expect("comparable curves");
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("leaf_beam=32")
                    && regression.contains("throughput"))
        );
    }

    #[test]
    fn quality_comparison_rejects_changed_point_concurrency() {
        let mut baseline = report();
        let ReportMeasurements::SteadyState(measurements) = baseline.measurements else {
            panic!("steady fixture")
        };
        baseline.measurements =
            ReportMeasurements::QualitySweep(Box::new(QualitySweepMeasurements {
                routing_setup: None,
                construction: Some(Default::default()),
                points: vec![QualityPoint {
                    leaf_beam_size: 32,
                    concurrency: 4,
                    measurements: *measurements,
                }],
            }));
        let mut candidate = baseline.clone();
        let ReportMeasurements::QualitySweep(sweep) = &mut candidate.measurements else {
            panic!("quality fixture")
        };
        sweep.points[0].concurrency = 16;
        let comparison = compare(
            &suite(baseline),
            &suite(candidate),
            ComparisonPolicy::default(),
        )
        .expect("comparison");
        assert!(
            comparison
                .regressions
                .iter()
                .any(|r| r.contains("quality sweep points changed"))
        );
    }

    #[test]
    fn quality_comparison_requires_matching_construction_presence() {
        for baseline_built in [false, true] {
            for candidate_built in [false, true] {
                let baseline = QualitySweepMeasurements {
                    routing_setup: None,
                    construction: baseline_built.then(Default::default),
                    ..Default::default()
                };
                let candidate = QualitySweepMeasurements {
                    routing_setup: None,
                    construction: candidate_built.then(Default::default),
                    ..Default::default()
                };
                let mut result = ComparisonReport::default();
                Comparison {
                    result: &mut result,
                    key: "fixture",
                    policy: ComparisonPolicy::default(),
                }
                .quality_sweep(&baseline, &candidate);
                assert_eq!(
                    result.regressions.is_empty(),
                    baseline_built == candidate_built
                );
            }
        }
    }

    #[test]
    fn quality_comparison_includes_construction_cost() {
        let mut baseline = report();
        baseline.configuration.leaf_beam_sweep = vec![1];
        let ReportMeasurements::SteadyState(measurements) = baseline.measurements else {
            panic!("steady fixture")
        };
        let construction = crate::report::ConstructionMeasurements {
            bulk: None,
            wall_seconds: 10.0,
            ..Default::default()
        };
        baseline.measurements =
            ReportMeasurements::QualitySweep(Box::new(QualitySweepMeasurements {
                routing_setup: None,
                construction: Some(construction),
                points: vec![QualityPoint {
                    leaf_beam_size: 1,
                    concurrency: 16,
                    measurements: *measurements,
                }],
            }));
        let mut candidate = baseline.clone();
        let ReportMeasurements::QualitySweep(sweep) = &mut candidate.measurements else {
            panic!("quality fixture")
        };
        sweep
            .construction
            .as_mut()
            .expect("fresh construction")
            .wall_seconds = 20.0;
        let comparison = compare(
            &suite(baseline),
            &suite(candidate),
            ComparisonPolicy::default(),
        )
        .expect("comparable curves");
        assert!(
            comparison
                .regressions
                .iter()
                .any(|r| r.contains("construction wall seconds"))
        );
    }

    /// Updates the mutually exclusive operation outcomes as one valid summary.
    fn set_operation_outcomes(
        summary: &mut OperationSummary,
        accepted: u64,
        rejected: u64,
        other_failures: u64,
    ) {
        assert_eq!(accepted + rejected + other_failures, summary.attempted);
        summary.accepted = accepted;
        summary.rejected = rejected;
        summary.latency_ms.count = accepted;
        summary.errors.clear();
        if rejected > 0 {
            summary.errors.insert("LimitExceeded".to_owned(), rejected);
        }
        if other_failures > 0 {
            summary.errors.insert("Backend".to_owned(), other_failures);
        }
    }

    #[test]
    fn rejects_different_runtime_or_workload_inputs() {
        let baseline = suite(report());
        let mut changed_budget = report();
        changed_budget.configuration.backend_max_mutations += 1;
        assert!(
            compare(
                &baseline,
                &suite(changed_budget),
                ComparisonPolicy::default()
            )
            .is_err()
        );

        let mut changed_traversal = report();
        changed_traversal.configuration.leaf_beam_size_override = Some(16);
        assert!(
            compare(
                &baseline,
                &suite(changed_traversal),
                ComparisonPolicy::default()
            )
            .is_err()
        );

        let mut changed_runtime = report();
        changed_runtime.environment.tokio_worker_threads += 1;
        assert!(
            compare(
                &baseline,
                &suite(changed_runtime),
                ComparisonPolicy::default()
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_internally_inconsistent_operation_results() {
        let baseline = suite(report());
        let mut inconsistent = report();
        steady_mut(&mut inconsistent)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture")
            .accepted = 99;

        assert!(compare(&baseline, &suite(inconsistent), ComparisonPolicy::default()).is_err());
    }

    #[test]
    fn reports_material_resource_and_throughput_regressions() {
        let baseline = suite(report());
        let mut candidate = report();
        let measurements = steady_mut(&mut candidate);
        measurements.throughput_per_second = 70.0;
        measurements.cpu_seconds = Some(1.3);
        measurements.peak_rss_bytes = Some(1_300);
        measurements
            .write_amplification
            .as_mut()
            .expect("fixture has write amplification")
            .logical_bytes_per_write = 700.0;

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        assert_eq!(comparison.regressions.len(), 4);
    }

    #[test]
    fn recall_uses_an_absolute_drop_threshold() {
        let baseline = suite(report());
        let mut candidate = report();
        steady_mut(&mut candidate)
            .recall_at_k
            .as_mut()
            .expect("fixture has recall")
            .mean = 0.87;

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        assert_eq!(comparison.regressions.len(), 1);
        assert!(comparison.regressions[0].contains("mean recall dropped"));
    }

    #[test]
    fn lifecycle_comparison_catches_minimum_recall_and_failure_category_shifts() {
        let mut baseline_report = report();
        let mut baseline_lifecycle = LifecycleMeasurements::default();
        for phase in [
            &mut baseline_lifecycle.immediate_search,
            &mut baseline_lifecycle.stable_cold_search,
            &mut baseline_lifecycle.stable_warm_search,
        ] {
            phase.search.attempted = 100;
            phase.search.accepted = 100;
            phase.search.latency_ms.count = 100;
        }
        baseline_lifecycle.stable_warm_search.recall_at_k = Some(RecallSummary {
            queries: 10,
            mean: 0.9,
            min: 0.8,
        });
        baseline_lifecycle
            .import
            .batch_failures
            .insert("Backend".to_owned(), 1);
        baseline_report.measurements = ReportMeasurements::Lifecycle(Box::new(baseline_lifecycle));

        let baseline = suite(baseline_report.clone());
        let mut candidate = baseline_report;
        let ReportMeasurements::Lifecycle(lifecycle) = &mut candidate.measurements else {
            panic!("fixture is not lifecycle")
        };
        lifecycle
            .stable_warm_search
            .recall_at_k
            .as_mut()
            .expect("recall fixture")
            .min = 0.7;
        lifecycle.import.batch_failures.clear();
        lifecycle
            .import
            .batch_failures
            .insert("CommitOutcomeUnknown".to_owned(), 1);

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("minimum recall dropped"))
        );
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("CommitOutcomeUnknown"))
        );
    }

    #[test]
    fn lifecycle_comparison_catches_write_and_fixup_attribution_growth() {
        let mut baseline_report = report();
        let mut baseline_lifecycle = LifecycleMeasurements::default();
        for phase in [
            &mut baseline_lifecycle.immediate_search,
            &mut baseline_lifecycle.stable_cold_search,
            &mut baseline_lifecycle.stable_warm_search,
        ] {
            phase.search.attempted = 100;
            phase.search.accepted = 100;
            phase.search.latency_ms.count = 100;
        }
        let resources = &mut baseline_lifecycle.import.resources;
        resources
            .writes
            .attempts
            .insert("operation=batch_mutate,outcome=committed".to_owned(), 10);
        resources
            .writes
            .retries
            .insert("operation=batch_mutate".to_owned(), 2);
        resources
            .writes
            .mutation_operations
            .insert("operation=batch_mutate,outcome=committed".to_owned(), 100);
        resources
            .writes
            .mutation_bytes
            .insert("operation=batch_mutate,outcome=committed".to_owned(), 1_000);
        resources.writes.commit_wait_ms.insert(
            "operation=batch_mutate,outcome=committed".to_owned(),
            Distribution {
                count: 10,
                mean: 1.0,
                min: 1.0,
                p50: 1.0,
                p95: 1.0,
                p99: 1.0,
                max: 1.0,
            },
        );
        resources
            .maintenance
            .steps
            .insert("kind=split,result=drained".to_owned(), 10);
        baseline_report.measurements = ReportMeasurements::Lifecycle(Box::new(baseline_lifecycle));

        let baseline = suite(baseline_report.clone());
        let mut candidate = baseline_report;
        let ReportMeasurements::Lifecycle(lifecycle) = &mut candidate.measurements else {
            panic!("fixture is not lifecycle")
        };
        let resources = &mut lifecycle.import.resources;
        *resources
            .writes
            .attempts
            .get_mut("operation=batch_mutate,outcome=committed")
            .expect("attempt fixture") = 20;
        *resources
            .writes
            .retries
            .get_mut("operation=batch_mutate")
            .expect("retry fixture") = 4;
        *resources
            .writes
            .mutation_operations
            .get_mut("operation=batch_mutate,outcome=committed")
            .expect("mutation fixture") = 200;
        *resources
            .writes
            .mutation_bytes
            .get_mut("operation=batch_mutate,outcome=committed")
            .expect("byte fixture") = 2_000;
        resources
            .writes
            .commit_wait_ms
            .get_mut("operation=batch_mutate,outcome=committed")
            .expect("commit wait fixture")
            .p95 = 2.0;
        *resources
            .maintenance
            .steps
            .get_mut("kind=split,result=drained")
            .expect("Fixup step fixture") = 20;

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        for expected in [
            "import write attempt",
            "import write retry",
            "import write mutation operation",
            "import write mutation byte",
            "import write commit wait",
            "import Fixup step",
        ] {
            assert!(
                comparison
                    .regressions
                    .iter()
                    .any(|regression| regression.contains(expected)),
                "missing regression for {expected}: {:?}",
                comparison.regressions
            );
        }
    }

    #[test]
    fn aggregate_rejection_rate_uses_an_absolute_noise_threshold() {
        let baseline = suite(report());
        let mut noisy = report();
        let noisy_search = steady_mut(&mut noisy)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture");
        set_operation_outcomes(noisy_search, 96, 4, 0);
        assert!(
            compare(&baseline, &suite(noisy), ComparisonPolicy::default())
                .expect("reports are comparable")
                .regressions
                .is_empty()
        );

        let mut material = report();
        let material_search = steady_mut(&mut material)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture");
        set_operation_outcomes(material_search, 94, 6, 0);
        let comparison = compare(&baseline, &suite(material), ComparisonPolicy::default())
            .expect("reports are comparable");
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("rejection rate"))
        );
    }

    #[test]
    fn opposing_per_class_admission_noise_does_not_change_the_aggregate() {
        let mut baseline_report = report();
        baseline_report.configuration.search_percent = 50;
        let search = steady_mut(&mut baseline_report)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("search fixture");
        search.attempted = 50;
        set_operation_outcomes(search, 25, 25, 0);
        let mut write = OperationSummary {
            attempted: 50,
            ..Default::default()
        };
        set_operation_outcomes(&mut write, 25, 25, 0);
        steady_mut(&mut baseline_report)
            .operations
            .insert(OperationClass::Write, write);

        let baseline = suite(baseline_report.clone());
        let mut candidate = baseline_report;
        set_operation_outcomes(
            steady_mut(&mut candidate)
                .operations
                .get_mut(&OperationClass::Search)
                .expect("search fixture"),
            21,
            29,
            0,
        );
        set_operation_outcomes(
            steady_mut(&mut candidate)
                .operations
                .get_mut(&OperationClass::Write)
                .expect("write fixture"),
            29,
            21,
            0,
        );

        assert!(
            compare(&baseline, &suite(candidate), ComparisonPolicy::default())
                .expect("reports are comparable")
                .regressions
                .is_empty()
        );
    }

    #[test]
    fn latency_requires_material_relative_and_absolute_movement() {
        let baseline = suite(report());
        let mut noisy = report();
        steady_mut(&mut noisy)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture")
            .latency_ms
            .p95 = 10.9;
        assert!(
            compare(&baseline, &suite(noisy), ComparisonPolicy::default())
                .expect("reports are comparable")
                .regressions
                .is_empty()
        );

        let mut material = report();
        steady_mut(&mut material)
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture")
            .latency_ms
            .p95 = 13.0;
        assert!(
            compare(&baseline, &suite(material), ComparisonPolicy::default())
                .expect("reports are comparable")
                .regressions
                .iter()
                .any(|regression| regression.contains("search latency"))
        );
    }

    #[test]
    fn reports_disappearing_scenario_measurements() {
        let mut baseline_report = report();
        steady_mut(&mut baseline_report)
            .backend_admission
            .blocking_wait_ms = Distribution {
            count: 1,
            p95: 1.0,
            ..Default::default()
        };
        let baseline = suite(baseline_report);
        let mut candidate = report();
        let measurements = steady_mut(&mut candidate);
        measurements.cpu_seconds = None;
        measurements.recall_at_k = None;
        measurements.write_amplification = None;

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        assert_eq!(comparison.regressions.len(), 4);
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("CPU seconds availability"))
        );
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("recall availability"))
        );
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("write amplification availability"))
        );
        assert!(
            comparison
                .regressions
                .iter()
                .any(|regression| regression.contains("blocking wait availability"))
        );
    }

    #[test]
    fn compares_steady_measurement_families() {
        let mut baseline_report = report();
        let measurements = steady_mut(&mut baseline_report);
        measurements.maintenance_drain_seconds = 1.0;
        measurements.search_stages_ms.insert(
            "exact_reranking".to_owned(),
            Distribution {
                count: 1,
                p95: 1.0,
                ..Default::default()
            },
        );
        measurements.search_budgets.insert(
            "visited_partitions".to_owned(),
            BudgetSummary {
                usage: Distribution {
                    p95: 10.0,
                    ..Default::default()
                },
                exhausted_searches: 0,
            },
        );
        measurements
            .cache
            .lookups
            .insert("level=leaf,result=hit".to_owned(), 100);
        measurements.backend_admission.blocking_wait_ms = Distribution {
            count: 1,
            p95: 1.0,
            ..Default::default()
        };
        measurements.backend_io.bytes_read = 100;

        let baseline = suite(baseline_report.clone());
        let mut candidate = baseline_report;
        let measurements = steady_mut(&mut candidate);
        measurements.maintenance_drain_seconds = 2.0;
        let operation = measurements
            .operations
            .get_mut(&OperationClass::Search)
            .expect("operation fixture");
        set_operation_outcomes(operation, 99, 0, 1);
        measurements
            .search_stages_ms
            .get_mut("exact_reranking")
            .expect("stage fixture")
            .p95 = 2.0;
        measurements
            .search_budgets
            .get_mut("visited_partitions")
            .expect("budget fixture")
            .exhausted_searches = 1;
        measurements
            .cache
            .lookups
            .insert("level=leaf,result=miss".to_owned(), 1);
        measurements.backend_admission.blocking_wait_ms.p95 = 2.0;
        measurements.backend_io.bytes_read = 200;

        let comparison = compare(&baseline, &suite(candidate), ComparisonPolicy::default())
            .expect("reports are comparable");
        for expected in [
            "maintenance drain",
            "search error Backend",
            "search stage exact_reranking",
            "exhausted searches",
            "cache miss ratio",
            "blocking wait",
            "Backend bytes read",
        ] {
            assert!(
                comparison
                    .regressions
                    .iter()
                    .any(|regression| regression.contains(expected)),
                "missing regression for {expected}: {:?}",
                comparison.regressions
            );
        }
    }
}
