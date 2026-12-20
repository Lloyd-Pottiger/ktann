//! Index construction, Structure Maintenance convergence, and invariant verification.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, ErrorKind, Index, IndexConfig, Mutation, OperationOptions,
    Record, Value, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;

use crate::backend::{BackendCounters, MeasuredBackend, subtract};
use crate::dataset::BenchmarkDataset;
use crate::metrics::MetricCapture;
use crate::report::{ConstructionMeasurements, ConstructionPhase, PartitionStateCounts, Topology};
use crate::resource::ResourceSnapshot;
use crate::runner::{error_at, phase_announced, phase_completed, phase_resources, phase_started};
use crate::scenario::{ScenarioSpec, index_config, is_large_profile};

/// Default worker memory ceiling for streaming multi-million-vector Bulk Builds (`2 GiB`).
const DEFAULT_BULK_MEMORY_BYTES: usize = 2 << 30;
/// Default scratch disk ceiling for streaming multi-million-vector Bulk Builds (`64 GiB`).
const DEFAULT_BULK_SCRATCH_BYTES: u64 = 64 << 30;
/// Default planning sample floor for Bulk Builds without a routing experiment override.
const DEFAULT_BULK_SAMPLE_ITEMS: usize = 1_024;

/// Materializes bounded mutation batches before the first submission timer.
pub(super) fn mutation_batches(
    dataset: &BenchmarkDataset,
    batch_size: usize,
    phase: &str,
) -> Result<Vec<Vec<Mutation>>, String> {
    dataset
        .ids
        .chunks(batch_size)
        .zip(dataset.base.chunks(batch_size))
        .map(|(ids, vectors)| mutation_batch(ids, vectors, &[Value::I64(0), Value::I64(0)], phase))
        .collect()
}

/// Builds one bounded batch of insert mutations from aligned dataset rows.
fn mutation_batch(
    ids: &[Bytes],
    vectors: &[Arc<[f32]>],
    fields: &[Value],
    phase: &str,
) -> Result<Vec<Mutation>, String> {
    ids.iter()
        .zip(vectors)
        .map(|(id, vector)| {
            Record::new(id.clone(), Arc::clone(vector), fields.to_vec())
                .map(Mutation::Insert)
                .map_err(|error| error_at(phase, error))
        })
        .collect()
}

/// Creates and measures a fresh Logical Index before the search interval.
pub(super) async fn prepare_index<B: Backend>(
    runtime: &Runtime<MeasuredBackend<B>>,
    backend_counters: &BackendCounters,
    metric_capture: &MetricCapture,
    spec: &ScenarioSpec,
    dataset: &BenchmarkDataset,
) -> Result<
    (
        Index<MeasuredBackend<B>>,
        Topology,
        ConstructionMeasurements,
    ),
    String,
> {
    if spec.uses_bulk_build() {
        return prepare_bulk_index(runtime, backend_counters, metric_capture, spec, dataset).await;
    }
    let index_config = index_config(spec)?;
    let index = runtime
        .create_index("benchmark", index_config)
        .await
        .map_err(|error| error_at("create index", error))?;

    // Dataset/index creation is excluded. Import keeps streaming its batches;
    // constructing every batch before this boundary would change memory use.
    drop(metric_capture.snapshot());
    let backend_before = backend_counters.snapshot();
    let resources_before = ResourceSnapshot::capture()?;
    let import_started = phase_started(spec, "import");
    load_index(&index, dataset, spec).await?;
    let import_completed = Instant::now();
    let import_seconds = import_completed
        .duration_since(import_started)
        .as_secs_f64();
    phase_completed(spec, "import", import_started);
    let import_after = ResourceSnapshot::capture()?;
    let import_backend = backend_counters.snapshot();
    let import_metrics = metric_capture.snapshot();
    let import_backlog = metric_capture.fixup_backlog();

    let deadline = Instant::now() + settle_timeout(spec);
    let (topology, _) = settle_and_drain_topology(&index, spec, metric_capture, deadline).await?;
    let completed = Instant::now();
    let convergence_seconds = completed.duration_since(import_completed).as_secs_f64();
    let wall_seconds = completed.duration_since(import_started).as_secs_f64();
    let resources_after = ResourceSnapshot::capture()?;
    let backend_after = backend_counters.snapshot();
    let convergence_metrics = metric_capture.snapshot();
    let convergence_backlog = metric_capture.fixup_backlog();
    // Render the captured phase samples only after the continuous timer stops.
    let import = ConstructionPhase {
        resources: phase_resources(
            import_seconds,
            resources_before,
            import_after,
            subtract(&import_backend, &backend_before),
            &import_metrics,
            import_backlog,
        ),
        admission: import_metrics.admission_summary(),
        cache: import_metrics.cache_summary(),
    };
    drop(import_metrics);
    log_import_diagnostics(spec, &import);
    let convergence = ConstructionPhase {
        resources: phase_resources(
            convergence_seconds,
            import_after,
            resources_after,
            subtract(&backend_after, &import_backend),
            &convergence_metrics,
            convergence_backlog,
        ),
        admission: convergence_metrics.admission_summary(),
        cache: convergence_metrics.cache_summary(),
    };
    let construction = ConstructionMeasurements {
        bulk: None,
        wall_seconds,
        cpu_seconds: Some(resources_after.cpu_seconds_since(resources_before)),
        peak_rss_bytes: Some(resources_after.peak_rss_bytes()),
        import,
        convergence,
    };
    Ok((index, topology, construction))
}

/// Renders the same captured import interval that is retained in the report.
fn log_import_diagnostics(spec: &ScenarioSpec, import: &ConstructionPhase) {
    let attempts = &import.resources.writes.attempts;
    if !attempts.is_empty() {
        eprintln!("[{}] import write attempts: {attempts:?}", spec.name);
    }
    for (labels, wait) in &import.resources.writes.commit_wait_ms {
        eprintln!(
            "[{}] import commit wait {labels}: count={} mean={:.3}ms p95={:.3}ms",
            spec.name, wait.count, wait.mean, wait.p95,
        );
    }
    let steps = &import.resources.maintenance.steps;
    if !steps.is_empty() {
        eprintln!("[{}] import-phase fixup steps: {steps:?}", spec.name);
    }
}

/// Protects reports from measurements produced by corrupt persistent state.
pub(super) async fn verify_measured_state<B: Backend>(
    index: &Index<MeasuredBackend<B>>,
    spec: &ScenarioSpec,
) -> Result<(), String> {
    let started = phase_started(spec, "final verification");
    let report = index
        .verify(verify_options(spec)?)
        .await
        .map_err(|error| error_at("verify measured state", error))?;
    if !report.complete || !report.issues.is_empty() {
        return Err(format!(
            "post-run verification failed: complete={}, issues={}",
            report.complete,
            report.issues.len()
        ));
    }
    phase_completed(spec, "final verification", started);
    Ok(())
}

/// Loads ordinary atomic mutation batches, retrying only definite exhaustion.
async fn load_index<B: Backend>(
    index: &Index<MeasuredBackend<B>>,
    dataset: &BenchmarkDataset,
    spec: &ScenarioSpec,
) -> Result<(), String> {
    if dataset.base_source.is_some() {
        return Err("streaming datasets require Bulk Build construction".to_owned());
    }
    let batch_size = if is_large_profile(spec.profile) {
        spec.import_batch_size
    } else {
        50
    };
    let fields = if is_large_profile(spec.profile) {
        Vec::new()
    } else {
        vec![Value::I64(0), Value::I64(0)]
    };
    for (ids, vectors) in dataset
        .ids
        .chunks(batch_size)
        .zip(dataset.base.chunks(batch_size))
    {
        let mutations = mutation_batch(ids, vectors, &fields, "construct load record")?;
        let mut attempts = 0_u32;
        loop {
            match index.batch_mutate(mutations.clone()).await {
                Ok(_) => break,
                Err(error) if error.kind() == ErrorKind::ContentionExhausted && attempts < 32 => {
                    attempts += 1;
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                Err(error) => return Err(error_at("load records", error)),
            }
        }
    }
    Ok(())
}

/// Waits briefly for background Fixup Workers to pick up persisted
/// `MaintenanceHint` recovery pages after an unsettled topology audit.
///
/// Search is strictly read-only, so convergence relies on automatic background
/// hint scanning rather than issuing probe searches.
async fn await_hint_settlement(metric_capture: &MetricCapture, deadline: Instant) {
    const QUIET_POLL_WINDOW: Duration = Duration::from_millis(250);
    const POLL_INTERVAL: Duration = Duration::from_millis(10);

    let wait_until = (Instant::now() + QUIET_POLL_WINDOW).min(deadline);
    while Instant::now() < wait_until {
        if metric_capture.fixup_backlog() > 0 {
            return;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Returns whether aggregate topology could be a fully settled search tree.
fn topology_is_settled(topology: &Topology, config: &IndexConfig) -> bool {
    let leaf_entries = topology.entries_by_level.get(&1).copied().unwrap_or(0);
    topology.partitions > 1
        && topology.entries > topology.vector_records
        && leaf_entries == topology.vector_records
        && topology
            .max_entries_by_level
            .iter()
            .all(|(level, count)| *count <= config.max_partition_entries(*level))
        && topology.actionable_partitions == 0
        && topology.partition_states.transitional() == 0
}

/// Records a topology audit and returns consecutive unchanged settlement rounds.
fn observe_topology_progress(
    topology: &Topology,
    previous_topology: &mut Option<Topology>,
    unchanged_rounds: &mut u32,
) -> u32 {
    if previous_topology.as_ref() == Some(topology) {
        *unchanged_rounds = unchanged_rounds.saturating_add(1);
    } else {
        *unchanged_rounds = 0;
    }
    *previous_topology = Some(topology.clone());
    *unchanged_rounds
}

/// Returns whether an unsettled topology that stayed unchanged for
/// `unchanged_rounds` audits over `unchanged_for` has conclusively stalled.
///
/// A partition can become actionable with no direct Fixup offer: a count
/// change no single writer observed crossing a threshold, or the source leaf
/// of a delete or move-out, which foreground writes never read. Its
/// Maintenance Hint is then admitted by the hint confirmation scan that every
/// write schedules about `1 s` later, so no progress is conclusive only after
/// the topology stayed unchanged for longer than that.
fn progress_is_stalled(unchanged_rounds: u32, unchanged_for: Duration) -> bool {
    const MIN_UNCHANGED_ROUNDS: u32 = 2;
    // Coupled by value to the Runtime's private `HINT_CONFIRMATION_DELAY`
    // (`1 s`, `src/runtime/fixup/scanner.rs`): this window must exceed it plus
    // one scan and admission, so raise it whenever that delay grows.
    const HINT_CONFIRMATION_WINDOW: Duration = Duration::from_secs(2);
    unchanged_rounds >= MIN_UNCHANGED_ROUNDS && unchanged_for >= HINT_CONFIRMATION_WINDOW
}

/// Drains scheduled work and accepts the first complete settled topology audit.
pub(super) async fn settle_and_drain_topology<B: Backend>(
    index: &Index<MeasuredBackend<B>>,
    spec: &ScenarioSpec,
    metric_capture: &MetricCapture,
    deadline: Instant,
) -> Result<(Topology, f64), String> {
    let mut maintenance_drain_seconds = 0.0;
    let mut round = 1_u32;
    let mut previous_topology = None;
    let mut unchanged_rounds = 0_u32;
    let mut unchanged_since = Instant::now();
    loop {
        let drain_phase = format!("maintenance drain {round}");
        let drain_started = Instant::now();
        phase_announced(spec, &drain_phase);
        wait_for_maintenance_until(metric_capture, deadline).await?;
        let drain_elapsed = drain_started.elapsed();
        maintenance_drain_seconds += drain_elapsed.as_secs_f64();
        phase_completed(spec, &drain_phase, drain_started);

        let verify_phase = format!("topology verification {round}");
        let verify_started = phase_started(spec, &verify_phase);
        let topology = verified_topology(index, spec, "verify topology", deadline).await?;
        phase_completed(spec, &verify_phase, verify_started);
        eprintln!(
            "[{}] topology: records={}, partitions={}, actionable={}, transitional={}, max_entries_by_level={:?}",
            spec.name,
            topology.vector_records,
            topology.partitions,
            topology.actionable_partitions,
            topology.partition_states.transitional(),
            topology.max_entries_by_level,
        );
        if topology_is_settled(&topology, index.config()) {
            return Ok((topology, maintenance_drain_seconds));
        }
        let unchanged =
            observe_topology_progress(&topology, &mut previous_topology, &mut unchanged_rounds);
        if unchanged == 0 {
            unchanged_since = Instant::now();
        }
        if progress_is_stalled(unchanged, unchanged_since.elapsed()) {
            return Err(format!(
                "topology made no observable progress across {unchanged_rounds} settlement rounds \
                 ({:.1}s): records={}, partitions={}, entries={}, actionable={}, transitional={}, \
                 max_entries_by_level={:?}",
                unchanged_since.elapsed().as_secs_f64(),
                topology.vector_records,
                topology.partitions,
                topology.entries,
                topology.actionable_partitions,
                topology.partition_states.transitional(),
                topology.max_entries_by_level,
            ));
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "topology did not settle: records={}, partitions={}, entries={}, \
                 actionable={}, transitional={}, max_entries_by_level={:?}",
                topology.vector_records,
                topology.partitions,
                topology.entries,
                topology.actionable_partitions,
                topology.partition_states.transitional(),
                topology.max_entries_by_level,
            ));
        }
        let settle_phase = format!("maintenance hint settlement {round}");
        let settle_started = phase_started(spec, &settle_phase);
        await_hint_settlement(metric_capture, deadline).await;
        maintenance_drain_seconds += settle_started.elapsed().as_secs_f64();
        phase_completed(spec, &settle_phase, settle_started);
        round = round.saturating_add(1);
    }
}

/// Verifies persistent state and returns its observable topology counts.
pub(super) async fn verified_topology<B: Backend>(
    index: &Index<MeasuredBackend<B>>,
    spec: &ScenarioSpec,
    phase: &str,
    deadline: Instant,
) -> Result<Topology, String> {
    let report = index
        .with_operation(OperationOptions::default().with_deadline(deadline))
        .verify(verify_options(spec)?)
        .await
        .map_err(|error| error_at(phase, error))?;
    if !report.complete || !report.issues.is_empty() {
        return Err(format!(
            "{phase} failed: complete={}, issues={}",
            report.complete,
            report.issues.len()
        ));
    }
    Ok(Topology {
        vector_records: report.objects.vector_records,
        partitions: report.topology.partitions,
        entries: report.objects.entries,
        trees: report.topology.trees,
        max_level: report.topology.max_level,
        partitions_by_level: report.topology.partitions_by_level,
        entries_by_level: report.topology.entries_by_level,
        max_entries_by_level: report.topology.max_entries_by_level,
        partition_states: PartitionStateCounts {
            ready: report.topology.partition_states.ready,
            receiving_split: report.topology.partition_states.receiving_split,
            draining_split: report.topology.partition_states.draining_split,
        },
        actionable_partitions: report.topology.actionable_partitions,
    })
}

/// Applies larger verification bounds to the million-plus-vector profiles.
fn verify_options(spec: &ScenarioSpec) -> Result<VerifyOptions, String> {
    if is_large_profile(spec.profile) {
        let objects = u64::try_from(spec.base_vectors)
            .unwrap_or(u64::MAX)
            .saturating_mul(10)
            .max(10_000_000);
        VerifyOptions::default()
            .with_object_limit(objects)
            .and_then(|options| options.with_memory_limit_bytes(1 << 30))
            .map_err(|error| error_at("configure verification", error))
    } else {
        Ok(VerifyOptions::default())
    }
}

/// Returns the bounded setup and maintenance-drain allowance for a profile.
pub(super) fn settle_timeout(spec: &ScenarioSpec) -> Duration {
    match spec.profile {
        "smoke" => Duration::from_secs(30),
        "large" | "xlarge" => Duration::from_secs(6 * 60 * 60),
        _ => Duration::from_secs(120),
    }
}

/// Waits until all maintenance caused before the accounting boundary finishes.
pub(super) async fn wait_for_maintenance(
    metric_capture: &MetricCapture,
    timeout: Duration,
) -> Result<(), String> {
    wait_for_maintenance_until(metric_capture, Instant::now() + timeout).await
}

/// Waits for maintenance without extending an existing absolute deadline.
async fn wait_for_maintenance_until(
    metric_capture: &MetricCapture,
    deadline: Instant,
) -> Result<(), String> {
    let mut backlog = metric_capture.fixup_backlog();
    while backlog > 0 {
        if Instant::now() >= deadline {
            return Err(format!(
                "Structure Maintenance did not drain: backlog={backlog}"
            ));
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        backlog = metric_capture.fixup_backlog();
    }
    Ok(())
}

/// Bulk Build uses final refined centroids before partition encoding and publication.
/// All construction and verification are outside the measured query interval.
async fn prepare_bulk_index<B: Backend>(
    runtime: &Runtime<MeasuredBackend<B>>,
    backend_counters: &BackendCounters,
    capture: &MetricCapture,
    spec: &ScenarioSpec,
    dataset: &BenchmarkDataset,
) -> Result<
    (
        Index<MeasuredBackend<B>>,
        Topology,
        ConstructionMeasurements,
    ),
    String,
> {
    let root = tempfile::tempdir().map_err(|e| e.to_string())?;
    let config = index_config(spec)?;
    let workspace = root.path().join("workspace");
    std::fs::create_dir(&workspace).map_err(|e| e.to_string())?;
    let rounds = spec
        .refinement_rounds
        .map(|rounds| {
            u8::try_from(rounds).map_err(|_| "refinement rounds exceed u8 range".to_owned())
        })
        .transpose()?;
    let (bulk_options, worker) = if let Some(experiment) = spec.routing_experiment.as_ref() {
        (
            experiment.bulk_options(rounds),
            experiment.worker(workspace),
        )
    } else {
        let mut options = BulkBuildOptions::new()
            .with_sample_items(DEFAULT_BULK_SAMPLE_ITEMS)
            .map_err(|e| error_at("configure bulk build", e))?;
        if let Some(rounds) = rounds {
            options = options
                .with_refinement_rounds(rounds)
                .map_err(|e| error_at("configure bulk refinement", e))?;
        }
        let worker = BulkWorkerOptions::new()
            .with_workspace(workspace)
            .and_then(|worker| worker.with_memory_bytes(DEFAULT_BULK_MEMORY_BYTES))
            .and_then(|worker| worker.with_scratch_bytes(DEFAULT_BULK_SCRATCH_BYTES))
            .map_err(|e| error_at("configure bulk worker", e))?;
        (options, worker)
    };
    let settings = crate::report::bulk_build_settings(&bulk_options, &worker);
    drop(capture.snapshot());
    let before = backend_counters.snapshot();
    let resources = ResourceSnapshot::capture()?;
    let started = phase_started(spec, "bulk build");
    let job = runtime
        .start_bulk_build("benchmark", config.clone())
        .await
        .map_err(|e| error_at("reserve bulk index", e))?;
    let (capture_seconds, index, stages) = if let Some(source) = dataset.base_source.as_ref() {
        let bulk_source = source.bulk_source(&config, bulk_options, &worker);
        let capture_seconds = started.elapsed().as_secs_f64();
        let (index, stages) = job
            .complete_with_report(bulk_source, bulk_options, worker)
            .await
            .map_err(|e| error_at("complete bulk index", e))?;
        (capture_seconds, index, stages)
    } else {
        let records: Arc<Vec<Record>> = Arc::new(
            dataset
                .ids
                .iter()
                .zip(&dataset.base)
                .map(|(id, vector)| Record::new(id.clone(), Arc::clone(vector), vec![]))
                .collect::<ktann::api::Result<Vec<_>>>()
                .map_err(|e| error_at("capture bulk source", e))?,
        );
        let capture_seconds = started.elapsed().as_secs_f64();
        let (index, stages) = job
            .complete_with_report(
                move || {
                    let recs = Arc::clone(&records);
                    (0..recs.len()).map(move |i| Ok(recs[i].clone()))
                },
                bulk_options,
                worker,
            )
            .await
            .map_err(|e| error_at("complete bulk index", e))?;
        (capture_seconds, index, stages)
    };
    phase_completed(spec, "bulk build", started);
    let imported = ResourceSnapshot::capture()?;
    let imported_io = backend_counters.snapshot();
    let import_seconds = started.elapsed().as_secs_f64();
    let metrics = capture.snapshot();
    let import = ConstructionPhase {
        resources: phase_resources(
            import_seconds,
            resources,
            imported,
            subtract(&imported_io, &before),
            &metrics,
            capture.fixup_backlog(),
        ),
        admission: metrics.admission_summary(),
        cache: metrics.cache_summary(),
    };
    let verification = Instant::now();
    let topology = verified_topology(
        &index,
        spec,
        "verify bulk index",
        Instant::now() + settle_timeout(spec),
    )
    .await?;
    let after = ResourceSnapshot::capture()?;
    let metrics = capture.snapshot();
    let convergence = ConstructionPhase {
        resources: phase_resources(
            verification.elapsed().as_secs_f64(),
            imported,
            after,
            subtract(&backend_counters.snapshot(), &imported_io),
            &metrics,
            capture.fixup_backlog(),
        ),
        admission: metrics.admission_summary(),
        cache: metrics.cache_summary(),
    };
    let mut bulk = serde_json::json!({
        "capture_seconds": capture_seconds,
        "plan_seconds": stages.plan.as_secs_f64(),
        "ingest_seconds": stages.ingest.as_secs_f64(),
        "construct_seconds": stages.construct.as_secs_f64(),
        "emit_seconds": stages.emit.as_secs_f64(),
        "publish_seconds": stages.publish.as_secs_f64(),
        "in_memory_mode": stages.in_memory_mode,
        "scratch_written_bytes": stages.scratch_written_bytes,
        "peak_scratch_bytes": stages.peak_scratch_bytes,
        "rotation_seed": stages.rotation_seed,
    });
    bulk.as_object_mut()
        .expect("bulk report object")
        .extend(settings);
    let measurements = ConstructionMeasurements {
        bulk: Some(bulk),
        wall_seconds: started.elapsed().as_secs_f64(),
        cpu_seconds: Some(after.cpu_seconds_since(resources)),
        peak_rss_bytes: Some(after.peak_rss_bytes()),
        import,
        convergence,
    };
    Ok((index, topology, measurements))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn topology_settlement_rejects_insufficient_leaf_capacity() {
        let topology = Topology {
            vector_records: 1_000_000,
            partitions: 1_089,
            entries: 1_001_088,
            trees: 1,
            max_level: Some(3),
            partitions_by_level: BTreeMap::from([(1, 1_085), (2, 3), (3, 1)]),
            entries_by_level: BTreeMap::from([(1, 1_000_000), (2, 1_085), (3, 3)]),
            max_entries_by_level: BTreeMap::from([(1, 1_842), (2, 512), (3, 3)]),
            partition_states: Default::default(),
            actionable_partitions: 0,
        };

        assert!(topology_is_settled(
            &topology,
            &ktann::api::IndexConfig::new(2, ktann::api::Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(64, 1_842)
                .unwrap()
        ));
        assert!(!topology_is_settled(
            &topology,
            &ktann::api::IndexConfig::new(2, ktann::api::Metric::L2).unwrap()
        ));
    }

    #[test]
    fn topology_progress_counts_completed_unchanged_rediscoveries() {
        let first = Topology {
            vector_records: 1_000_000,
            partitions: 1_000,
            ..Default::default()
        };
        let mut previous = None;
        let mut unchanged_rounds = 0;

        assert_eq!(
            observe_topology_progress(&first, &mut previous, &mut unchanged_rounds),
            0
        );
        assert_eq!(
            observe_topology_progress(&first, &mut previous, &mut unchanged_rounds),
            1
        );

        let progressed = Topology {
            partitions: 1_001,
            ..first
        };
        assert_eq!(
            observe_topology_progress(&progressed, &mut previous, &mut unchanged_rounds),
            0
        );
        assert_eq!(
            observe_topology_progress(&progressed, &mut previous, &mut unchanged_rounds),
            1
        );
        assert_eq!(
            observe_topology_progress(&progressed, &mut previous, &mut unchanged_rounds),
            2
        );
    }

    #[test]
    fn unchanged_audits_stall_only_after_the_hint_confirmation_window() {
        // Two quick unchanged audits (about 0.5 s) can precede the hint
        // confirmation scan that admits an unoffered actionable partition.
        assert!(!progress_is_stalled(2, Duration::from_millis(510)));
        assert!(!progress_is_stalled(8, Duration::from_millis(1_900)));
        assert!(!progress_is_stalled(1, Duration::from_secs(5)));
        assert!(progress_is_stalled(2, Duration::from_secs(2)));
    }

    #[test]
    fn verify_options_scales_object_limit_for_ten_million_vectors() {
        let large = crate::scenario::scenarios("large").unwrap().remove(0);
        let xlarge = crate::scenario::scenarios("xlarge").unwrap().remove(0);
        assert_eq!(verify_options(&large).unwrap().object_limit(), 10_000_000);
        assert_eq!(verify_options(&xlarge).unwrap().object_limit(), 100_000_000);
    }
}
