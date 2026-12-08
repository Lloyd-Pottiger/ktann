//! Emission helpers for the `ktann.*` metric namespace.
//!
//! Each helper emits one documented series with labels taken only from the
//! bounded enums in [`super::labels`]. All helpers are no-ops until a metrics
//! recorder is installed, and every [`Key`] is prebuilt once (as a `static` for
//! unlabeled and hot search/cache series, or lazily in a [`std::sync::LazyLock`]
//! table for wider enum products) so emission never allocates or hashes per
//! call.

use std::time::{Duration, Instant};

use metrics::{Key, Level, Metadata};

use crate::api::{ErrorKind, SearchBudgetExhaustion, SearchBudgetUsage, VerifyReport};
use crate::search::cache::PartitionKind;

use super::labels::{
    ALL_VERIFY_ISSUES, BudgetDimension, CacheInstallResult, CacheLookupResult, FixupAdmission,
    FixupExecution, FixupKind, FixupStepResult, MutationStage, Operation, OperationOutcome,
    SearchStage, VerifyCompletion, WriteAttemptOutcome, verify_issue_index,
};

/// The metric names of the `ktann.*` namespace; the inventory table in
/// [`super`](crate::observe) documents kind and labels of each series.
pub(crate) mod names {
    pub(crate) const OPERATION_TOTAL: &str = "ktann.operation.total";
    pub(crate) const OPERATION_DURATION: &str = "ktann.operation.duration";
    pub(crate) const FOREGROUND_ADMISSION: &str = "ktann.foreground.admission";
    pub(crate) const WRITE_RETRIES: &str = "ktann.write.retries";
    pub(crate) const WRITE_ATTEMPTS: &str = "ktann.write.attempts";
    pub(crate) const WRITE_MUTATIONS: &str = "ktann.write.mutations";
    pub(crate) const WRITE_MUTATION_BYTES: &str = "ktann.write.mutation_bytes";
    pub(crate) const WRITE_COMMIT_DURATION: &str = "ktann.write.commit.duration";
    pub(crate) const SEARCH_LEAF_ENTRIES: &str = "ktann.search.leaf_entries";
    pub(crate) const SEARCH_BUDGET_USAGE: &str = "ktann.search.budget.usage";
    pub(crate) const SEARCH_BUDGET_EXHAUSTED: &str = "ktann.search.budget.exhausted";
    pub(crate) const SEARCH_STAGE_DURATION: &str = "ktann.search.stage.duration";
    pub(crate) const ROUTING_GRAPH_LOADS: &str = "ktann.routing.graph_loads";
    pub(crate) const ROUTING_RESTORE_SECONDS: &str = "ktann.routing.restore_seconds";
    pub(crate) const MUTATION_STAGE_DURATION: &str = "ktann.mutation.stage.duration";
    pub(crate) const CACHE_LOOKUP: &str = "ktann.cache.lookup";
    pub(crate) const CACHE_INSTALL: &str = "ktann.cache.install";
    pub(crate) const CACHE_BYTES: &str = "ktann.cache.bytes";
    pub(crate) const FIXUP_ADMISSION: &str = "ktann.fixup.admission";
    pub(crate) const FIXUP_BACKLOG: &str = "ktann.fixup.backlog";
    pub(crate) const FIXUP_EXECUTION: &str = "ktann.fixup.execution";
    pub(crate) const FIXUP_STEPS: &str = "ktann.fixup.steps";
    pub(crate) const FIXUP_DRAIN_ENTRIES: &str = "ktann.fixup.drain.entries";
    pub(crate) const FIXUP_STATE_AGE: &str = "ktann.fixup.state_age";
    pub(crate) const FIXUP_RECOVERY_SATURATED: &str = "ktann.fixup.recovery.saturated";
    pub(crate) const BLOOM_FILL_RATIO: &str = "ktann.bloom.fill_ratio";
    pub(crate) const VERIFY_REPORTS: &str = "ktann.verify.reports";
    pub(crate) const VERIFY_ISSUES: &str = "ktann.verify.issues";
}

static METADATA: Metadata<'static> =
    Metadata::new(module_path!(), Level::INFO, Some(module_path!()));

#[inline]
fn increment_counter(key: &Key, value: u64) {
    metrics::with_recorder(|recorder| recorder.register_counter(key, &METADATA)).increment(value);
}

#[inline]
fn record_histogram(key: &Key, value: f64) {
    metrics::with_recorder(|recorder| recorder.register_histogram(key, &METADATA)).record(value);
}

#[inline]
fn set_gauge(key: &Key, value: f64) {
    metrics::with_recorder(|recorder| recorder.register_gauge(key, &METADATA)).set(value);
}

#[inline]
fn adjust_gauge(key: &Key, delta: isize) {
    match delta.cmp(&0) {
        std::cmp::Ordering::Greater => {
            metrics::with_recorder(|recorder| recorder.register_gauge(key, &METADATA))
                .increment(delta as f64);
        }
        std::cmp::Ordering::Less => {
            metrics::with_recorder(|recorder| recorder.register_gauge(key, &METADATA))
                .decrement(delta.unsigned_abs() as f64);
        }
        std::cmp::Ordering::Equal => {}
    }
}

/// Prebuilt [`Key`] tables for every bounded `ktann.*` series.
///
/// `metrics` macros only promote keys to statics when the metric name and every
/// label key/value are string literals; passing `const &str` names or enum label
/// values allocates a `Vec<Label>` and runs `rapidhash` on every emission, even
/// under the no-op recorder. Unlabeled series and hot search/cache series live
/// in compile-time `static` arrays; wider labeled products are built once on
/// first use via [`std::sync::LazyLock`]. All lookups remain compatible with
/// both global and thread-local recorders.
mod keys {
    use std::sync::LazyLock;

    use metrics::{Key, Label};

    use crate::search::cache::PartitionKind;

    use super::super::labels::{
        ALL_VERIFY_ISSUES, BudgetDimension, CacheInstallResult, CacheLookupResult, FixupAdmission,
        FixupExecution, FixupKind, FixupStepResult, MutationStage, Operation, OperationOutcome,
        SearchStage, VerifyCompletion, WriteAttemptOutcome, cache_level, key, verify_issue,
    };
    use super::names;

    const fn label(label_key: &'static str, label_value: &'static str) -> Label {
        Label::from_static_parts(label_key, label_value)
    }

    const fn cache_row(level: PartitionKind, results: [&'static str; 3]) -> [[Label; 2]; 3] {
        let level_str = cache_level(level);
        [
            [label(key::LEVEL, level_str), label(key::RESULT, results[0])],
            [label(key::LEVEL, level_str), label(key::RESULT, results[1])],
            [label(key::LEVEL, level_str), label(key::RESULT, results[2])],
        ]
    }

    const fn keys_row_3(name: &'static str, row: &'static [[Label; 2]; 3]) -> [Key; 3] {
        [
            Key::from_static_parts(name, &row[0]),
            Key::from_static_parts(name, &row[1]),
            Key::from_static_parts(name, &row[2]),
        ]
    }

    // Unlabeled compile-time static keys.
    pub(super) static ROUTING_GRAPH_LOADS: Key = Key::from_static_name(names::ROUTING_GRAPH_LOADS);
    pub(super) static ROUTING_RESTORE_SECONDS: Key =
        Key::from_static_name(names::ROUTING_RESTORE_SECONDS);
    pub(super) static SEARCH_LEAF_ENTRIES: Key = Key::from_static_name(names::SEARCH_LEAF_ENTRIES);
    pub(super) static CACHE_BYTES: Key = Key::from_static_name(names::CACHE_BYTES);
    pub(super) static FIXUP_BACKLOG: Key = Key::from_static_name(names::FIXUP_BACKLOG);
    pub(super) static BLOOM_FILL_RATIO: Key = Key::from_static_name(names::BLOOM_FILL_RATIO);

    // Hot search and cache compile-time static keys.
    static SEARCH_STAGE_LABELS: [[Label; 1]; 2] = [
        [label(key::STAGE, SearchStage::ALL[0].as_str())],
        [label(key::STAGE, SearchStage::ALL[1].as_str())],
    ];

    pub(super) static SEARCH_STAGE_DURATION: [Key; 2] = [
        Key::from_static_parts(names::SEARCH_STAGE_DURATION, &SEARCH_STAGE_LABELS[0]),
        Key::from_static_parts(names::SEARCH_STAGE_DURATION, &SEARCH_STAGE_LABELS[1]),
    ];

    static BUDGET_DIMENSION_LABELS: [[Label; 1]; 3] = [
        [label(key::DIMENSION, BudgetDimension::ALL[0].as_str())],
        [label(key::DIMENSION, BudgetDimension::ALL[1].as_str())],
        [label(key::DIMENSION, BudgetDimension::ALL[2].as_str())],
    ];

    pub(super) static SEARCH_BUDGET_USAGE: [Key; 3] = [
        Key::from_static_parts(names::SEARCH_BUDGET_USAGE, &BUDGET_DIMENSION_LABELS[0]),
        Key::from_static_parts(names::SEARCH_BUDGET_USAGE, &BUDGET_DIMENSION_LABELS[1]),
        Key::from_static_parts(names::SEARCH_BUDGET_USAGE, &BUDGET_DIMENSION_LABELS[2]),
    ];

    pub(super) static SEARCH_BUDGET_EXHAUSTED: [Key; 3] = [
        Key::from_static_parts(names::SEARCH_BUDGET_EXHAUSTED, &BUDGET_DIMENSION_LABELS[0]),
        Key::from_static_parts(names::SEARCH_BUDGET_EXHAUSTED, &BUDGET_DIMENSION_LABELS[1]),
        Key::from_static_parts(names::SEARCH_BUDGET_EXHAUSTED, &BUDGET_DIMENSION_LABELS[2]),
    ];

    const CACHE_LOOKUP_RESULTS: [&str; 3] = [
        CacheLookupResult::ALL[0].as_str(),
        CacheLookupResult::ALL[1].as_str(),
        CacheLookupResult::ALL[2].as_str(),
    ];

    static CACHE_LOOKUP_LABELS: [[[Label; 2]; 3]; 4] = [
        cache_row(PartitionKind::ALL[0], CACHE_LOOKUP_RESULTS),
        cache_row(PartitionKind::ALL[1], CACHE_LOOKUP_RESULTS),
        cache_row(PartitionKind::ALL[2], CACHE_LOOKUP_RESULTS),
        cache_row(PartitionKind::ALL[3], CACHE_LOOKUP_RESULTS),
    ];

    pub(super) static CACHE_LOOKUP: [[Key; 3]; 4] = [
        keys_row_3(names::CACHE_LOOKUP, &CACHE_LOOKUP_LABELS[0]),
        keys_row_3(names::CACHE_LOOKUP, &CACHE_LOOKUP_LABELS[1]),
        keys_row_3(names::CACHE_LOOKUP, &CACHE_LOOKUP_LABELS[2]),
        keys_row_3(names::CACHE_LOOKUP, &CACHE_LOOKUP_LABELS[3]),
    ];

    const CACHE_INSTALL_RESULTS: [&str; 3] = [
        CacheInstallResult::ALL[0].as_str(),
        CacheInstallResult::ALL[1].as_str(),
        CacheInstallResult::ALL[2].as_str(),
    ];

    static CACHE_INSTALL_LABELS: [[[Label; 2]; 3]; 4] = [
        cache_row(PartitionKind::ALL[0], CACHE_INSTALL_RESULTS),
        cache_row(PartitionKind::ALL[1], CACHE_INSTALL_RESULTS),
        cache_row(PartitionKind::ALL[2], CACHE_INSTALL_RESULTS),
        cache_row(PartitionKind::ALL[3], CACHE_INSTALL_RESULTS),
    ];

    pub(super) static CACHE_INSTALL: [[Key; 3]; 4] = [
        keys_row_3(names::CACHE_INSTALL, &CACHE_INSTALL_LABELS[0]),
        keys_row_3(names::CACHE_INSTALL, &CACHE_INSTALL_LABELS[1]),
        keys_row_3(names::CACHE_INSTALL, &CACHE_INSTALL_LABELS[2]),
        keys_row_3(names::CACHE_INSTALL, &CACHE_INSTALL_LABELS[3]),
    ];

    /// Flat row-major table of prehashed two-label keys built once on first use.
    pub(super) struct KeyTable2D {
        cols: usize,
        keys: Box<[Key]>,
    }

    impl KeyTable2D {
        fn new<R: Copy, C: Copy>(
            name: &'static str,
            rows: &[R],
            row_key: &'static str,
            row_value: fn(R) -> &'static str,
            cols: &[C],
            col_key: &'static str,
            col_value: fn(C) -> &'static str,
        ) -> Self {
            let mut keys = Vec::with_capacity(rows.len() * cols.len());
            for &row in rows {
                let rv = row_value(row);
                for &col in cols {
                    keys.push(Key::from_parts(
                        name,
                        vec![label(row_key, rv), label(col_key, col_value(col))],
                    ));
                }
            }
            Self {
                cols: cols.len(),
                keys: keys.into_boxed_slice(),
            }
        }

        #[inline]
        pub(super) fn get(&self, row: usize, col: usize) -> &Key {
            &self.keys[row * self.cols + col]
        }
    }

    fn keys_1d<T: Copy>(
        name: &'static str,
        values: &[T],
        label_key: &'static str,
        label_value: fn(T) -> &'static str,
    ) -> Box<[Key]> {
        values
            .iter()
            .map(|&value| Key::from_parts(name, vec![label(label_key, label_value(value))]))
            .collect()
    }

    fn operation_outcome_table(name: &'static str) -> KeyTable2D {
        KeyTable2D::new(
            name,
            Operation::ALL,
            key::OPERATION,
            Operation::as_str,
            &OperationOutcome::ALL,
            key::OUTCOME,
            OperationOutcome::as_str,
        )
    }

    fn write_attempt_table(name: &'static str) -> KeyTable2D {
        KeyTable2D::new(
            name,
            Operation::ALL,
            key::OPERATION,
            Operation::as_str,
            WriteAttemptOutcome::ALL,
            key::OUTCOME,
            WriteAttemptOutcome::as_str,
        )
    }

    // Lazily prebuilt labeled tables for foreground, write, fixup, and verify series.
    pub(super) static FOREGROUND_ADMISSION: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        Operation::ALL
            .iter()
            .map(|&op| {
                Key::from_parts(
                    names::FOREGROUND_ADMISSION,
                    vec![
                        label(key::OPERATION, op.as_str()),
                        label(key::OUTCOME, "rejected"),
                    ],
                )
            })
            .collect()
    });

    pub(super) static OPERATION_TOTAL: LazyLock<KeyTable2D> =
        LazyLock::new(|| operation_outcome_table(names::OPERATION_TOTAL));

    pub(super) static OPERATION_DURATION: LazyLock<KeyTable2D> =
        LazyLock::new(|| operation_outcome_table(names::OPERATION_DURATION));

    pub(super) static WRITE_RETRIES: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::WRITE_RETRIES,
            Operation::ALL,
            key::OPERATION,
            Operation::as_str,
        )
    });

    pub(super) static WRITE_ATTEMPTS: LazyLock<KeyTable2D> =
        LazyLock::new(|| write_attempt_table(names::WRITE_ATTEMPTS));

    pub(super) static WRITE_MUTATIONS: LazyLock<KeyTable2D> =
        LazyLock::new(|| write_attempt_table(names::WRITE_MUTATIONS));

    pub(super) static WRITE_MUTATION_BYTES: LazyLock<KeyTable2D> =
        LazyLock::new(|| write_attempt_table(names::WRITE_MUTATION_BYTES));

    pub(super) static WRITE_COMMIT_DURATION: LazyLock<KeyTable2D> =
        LazyLock::new(|| write_attempt_table(names::WRITE_COMMIT_DURATION));

    pub(super) static MUTATION_STAGE_DURATION: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::MUTATION_STAGE_DURATION,
            MutationStage::ALL,
            key::STAGE,
            MutationStage::as_str,
        )
    });

    pub(super) static FIXUP_ADMISSION: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::FIXUP_ADMISSION,
            FixupAdmission::ALL,
            key::OUTCOME,
            FixupAdmission::as_str,
        )
    });

    pub(super) static FIXUP_EXECUTION: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::FIXUP_EXECUTION,
            FixupExecution::ALL,
            key::OUTCOME,
            FixupExecution::as_str,
        )
    });

    pub(super) static FIXUP_STEPS: LazyLock<KeyTable2D> = LazyLock::new(|| {
        KeyTable2D::new(
            names::FIXUP_STEPS,
            FixupKind::ALL,
            key::KIND,
            FixupKind::as_str,
            FixupStepResult::ALL,
            key::RESULT,
            FixupStepResult::as_str,
        )
    });

    pub(super) static FIXUP_DRAIN_ENTRIES: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::FIXUP_DRAIN_ENTRIES,
            FixupKind::ALL,
            key::KIND,
            FixupKind::as_str,
        )
    });

    pub(super) static FIXUP_STATE_AGE: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::FIXUP_STATE_AGE,
            FixupKind::ALL,
            key::KIND,
            FixupKind::as_str,
        )
    });

    pub(super) static FIXUP_RECOVERY_SATURATED: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::FIXUP_RECOVERY_SATURATED,
            &OperationOutcome::ALL,
            key::OUTCOME,
            OperationOutcome::as_str,
        )
    });

    pub(super) static VERIFY_REPORTS: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::VERIFY_REPORTS,
            VerifyCompletion::ALL,
            key::OUTCOME,
            VerifyCompletion::as_str,
        )
    });

    pub(super) static VERIFY_ISSUES: LazyLock<Box<[Key]>> = LazyLock::new(|| {
        keys_1d(
            names::VERIFY_ISSUES,
            &ALL_VERIFY_ISSUES,
            key::KIND,
            verify_issue,
        )
    });
}

/// Counts one Runtime foreground admission rejection.
pub(crate) fn foreground_admission_rejected(operation: Operation) {
    increment_counter(&keys::FOREGROUND_ADMISSION[operation.index()], 1);
}

/// Records one successful search stage's elapsed time.
pub(crate) fn search_stage_finished(stage: SearchStage, duration: Duration) {
    record_histogram(
        &keys::SEARCH_STAGE_DURATION[stage.index()],
        duration.as_secs_f64(),
    );
}

/// Records one cold partition-local HNSW graph restoration and its latency.
pub(crate) fn routing_graph_restored(duration: Duration) {
    increment_counter(&keys::ROUTING_GRAPH_LOADS, 1);
    record_histogram(&keys::ROUTING_RESTORE_SECONDS, duration.as_secs_f64());
}

/// Records one finished foreground operation's outcome and latency.
pub(crate) fn operation_finished(
    operation: Operation,
    outcome: OperationOutcome,
    duration: Duration,
) {
    let row = operation.index();
    let col = outcome.index();
    increment_counter(keys::OPERATION_TOTAL.get(row, col), 1);
    record_histogram(
        keys::OPERATION_DURATION.get(row, col),
        duration.as_secs_f64(),
    );
}

/// Counts one whole-attempt write retry.
pub(crate) fn write_retried(operation: Operation) {
    increment_counter(&keys::WRITE_RETRIES[operation.index()], 1);
}

/// Records one completed whole write attempt and its exact logical mutations.
pub(crate) fn write_attempt_finished(
    operation: Operation,
    outcome: WriteAttemptOutcome,
    mutations: usize,
    mutation_bytes: usize,
) {
    let row = operation.index();
    let col = outcome.index();
    increment_counter(keys::WRITE_ATTEMPTS.get(row, col), 1);
    if mutations > 0 {
        increment_counter(
            keys::WRITE_MUTATIONS.get(row, col),
            u64::try_from(mutations).unwrap_or(u64::MAX),
        );
        increment_counter(
            keys::WRITE_MUTATION_BYTES.get(row, col),
            u64::try_from(mutation_bytes).unwrap_or(u64::MAX),
        );
    }
}

/// Records the native commit wait of one whole write attempt.
pub(crate) fn write_commit_finished(
    operation: Operation,
    outcome: WriteAttemptOutcome,
    duration: Duration,
) {
    record_histogram(
        keys::WRITE_COMMIT_DURATION.get(operation.index(), outcome.index()),
        duration.as_secs_f64(),
    );
}

/// Measures an attempt phase, including early errors and cancelled futures.
///
/// Elapsed times include awaited work and overlap other concurrent operations;
/// their sum is service/wait time, not a decomposition of process wall time.
pub(crate) fn mutation_stage_started(stage: MutationStage) -> MutationStageTimer {
    MutationStageTimer {
        stage,
        started: Instant::now(),
    }
}

/// Scope-owned observation so unsuccessful attempts retain their elapsed cost.
pub(crate) struct MutationStageTimer {
    stage: MutationStage,
    started: Instant,
}

impl Drop for MutationStageTimer {
    fn drop(&mut self) {
        record_histogram(
            &keys::MUTATION_STAGE_DURATION[self.stage.index()],
            self.started.elapsed().as_secs_f64(),
        );
    }
}

/// Accumulates non-contiguous spans of one mutation stage (such as early and
/// post-routing prefetch RTTs) into one histogram sample on drop, emitting
/// nothing if the stage never started.
pub(crate) struct MutationStageAccumulator {
    stage: MutationStage,
    accumulated: Duration,
    active: Option<Instant>,
    started_any: bool,
}

impl MutationStageAccumulator {
    pub(crate) const fn new(stage: MutationStage) -> Self {
        Self {
            stage,
            accumulated: Duration::ZERO,
            active: None,
            started_any: false,
        }
    }

    pub(crate) fn start(&mut self) {
        debug_assert!(self.active.is_none());
        self.started_any = true;
        self.active = Some(Instant::now());
    }

    pub(crate) fn pause(&mut self) {
        if let Some(started) = self.active.take() {
            self.accumulated += started.elapsed();
        }
    }
}

impl Drop for MutationStageAccumulator {
    fn drop(&mut self) {
        self.pause();
        if self.started_any {
            record_histogram(
                &keys::MUTATION_STAGE_DURATION[self.stage.index()],
                self.accumulated.as_secs_f64(),
            );
        }
    }
}

/// Records logical search work and exhaustion of the remaining budgets.
pub(crate) fn search_budget(usage: &SearchBudgetUsage, exhausted: &SearchBudgetExhaustion) {
    record_histogram(
        &keys::SEARCH_LEAF_ENTRIES,
        usage.visited_leaf_entries as f64,
    );
    for (dimension, used) in [
        (BudgetDimension::ScannedTreeKeys, usage.scanned_tree_keys),
        (BudgetDimension::VisitedPartitions, usage.visited_partitions),
        (
            BudgetDimension::ExactRerankCandidates,
            usage.exact_rerank_candidates,
        ),
    ] {
        record_histogram(
            &keys::SEARCH_BUDGET_USAGE[dimension.index()],
            f64::from(used),
        );
    }
    for (dimension, prevented) in [
        (
            BudgetDimension::ScannedTreeKeys,
            exhausted.scanned_tree_keys,
        ),
        (
            BudgetDimension::VisitedPartitions,
            exhausted.visited_partitions,
        ),
    ] {
        if prevented {
            increment_counter(&keys::SEARCH_BUDGET_EXHAUSTED[dimension.index()], 1);
        }
    }
}

/// Counts one Partition Cache lookup by level and result.
pub(crate) fn cache_lookup(level: PartitionKind, result: CacheLookupResult) {
    cache_lookup_batch(level, result, 1);
}

/// Counts a batch of Partition Cache lookups by level and result.
pub(crate) fn cache_lookup_batch(level: PartitionKind, result: CacheLookupResult, count: u64) {
    if count == 0 {
        return;
    }
    increment_counter(&keys::CACHE_LOOKUP[level.index()][result.index()], count);
}

/// Counts a batch of Partition Cache installs by level and result.
pub(crate) fn cache_install_batch(level: PartitionKind, result: CacheInstallResult, count: u64) {
    if count == 0 {
        return;
    }
    increment_counter(&keys::CACHE_INSTALL[level.index()][result.index()], count);
}

/// Publishes the currently accounted bytes of all cached bodies.
pub(crate) fn cache_bytes(bytes: u64) {
    set_gauge(&keys::CACHE_BYTES, bytes as f64);
}

/// Counts Fixup queue offers by admission outcome.
pub(crate) fn fixup_admission(result: FixupAdmission, count: u64) {
    increment_counter(&keys::FIXUP_ADMISSION[result.index()], count);
}

/// Adjusts the current Fixup backlog gauge (pending plus running) by `delta`.
///
/// Using additive gauge deltas avoids serializing metric publication behind a
/// lock while guaranteeing quiescent convergence across concurrent updates.
pub(crate) fn fixup_backlog_delta(delta: isize) {
    adjust_gauge(&keys::FIXUP_BACKLOG, delta);
}

/// Counts one saturated transient-error hint-recovery wave per error category.
pub(crate) fn fixup_recovery_saturated(kind: ErrorKind) {
    increment_counter(
        &keys::FIXUP_RECOVERY_SATURATED[OperationOutcome::Error(kind).index()],
        1,
    );
}

/// Counts one finished Fixup execution's outcome.
pub(crate) fn fixup_execution(result: FixupExecution) {
    increment_counter(&keys::FIXUP_EXECUTION[result.index()], 1);
}

/// Counts one Fixup state-machine advance result.
pub(crate) fn fixup_step(kind: FixupKind, result: FixupStepResult) {
    increment_counter(keys::FIXUP_STEPS.get(kind.index(), result.index()), 1);
}

/// Records one committed structural drain step and how many entries it moved.
pub(crate) fn fixup_drain_step(kind: FixupKind, entries: usize) {
    fixup_step(kind, FixupStepResult::Drained);
    let entries = u32::try_from(entries).unwrap_or(u32::MAX);
    record_histogram(&keys::FIXUP_DRAIN_ENTRIES[kind.index()], f64::from(entries));
}

/// Records a partition state's diagnostic age in seconds when both Unix-epoch
/// millisecond timestamps are known and the state started at or before `now`.
pub(crate) fn fixup_state_age(kind: FixupKind, now_unix_millis: u64, started_at_unix_millis: u64) {
    if now_unix_millis == 0 || started_at_unix_millis == 0 {
        return;
    }
    if let Some(age) = now_unix_millis.checked_sub(started_at_unix_millis) {
        record_histogram(
            &keys::FIXUP_STATE_AGE[kind.index()],
            Duration::from_millis(age).as_secs_f64(),
        );
    }
}

/// Records the set-bit ratio of one Bloom filter after a membership
/// expansion.
pub(crate) fn bloom_fill_ratio(ratio: f64) {
    record_histogram(&keys::BLOOM_FILL_RATIO, ratio);
}

/// Records one verification report's completeness and per-kind issue counts.
pub(crate) fn verify_report(report: &VerifyReport) {
    let completion = if report.complete {
        VerifyCompletion::Complete
    } else {
        VerifyCompletion::Incomplete
    };
    increment_counter(&keys::VERIFY_REPORTS[completion.index()], 1);
    for kind in ALL_VERIFY_ISSUES {
        let count = report
            .issues
            .iter()
            .filter(|issue| issue.kind == kind)
            .count() as u64;
        if count > 0 {
            increment_counter(&keys::VERIFY_ISSUES[verify_issue_index(kind)], count);
        }
    }
}

#[cfg(test)]
mod tests {
    use metrics::{Key, Label};
    use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};

    use super::super::labels::{cache_level, key, verify_issue};
    use super::*;
    use crate::api::{VerifyIssue, VerifyIssueKind, VerifyObjectCounts};

    fn recorder() -> (DebuggingRecorder, Snapshotter) {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        (recorder, snapshotter)
    }

    fn assert_key_matches(
        actual: &Key,
        name: &'static str,
        labels: &[(&'static str, &'static str)],
    ) {
        let expected_labels: Vec<Label> = labels.iter().map(|&(k, v)| Label::new(k, v)).collect();
        let expected = Key::from_parts(name, expected_labels);
        assert_eq!(actual, &expected);
        assert_eq!(actual.get_hash(), expected.get_hash());
        assert_eq!(actual.name(), expected.name());
        let actual_pairs: Vec<(&str, &str)> = actual
            .labels()
            .map(|label| (label.key(), label.value()))
            .collect();
        assert_eq!(actual_pairs, labels);
    }

    #[test]
    fn static_keys_match_dynamic_names_labels_and_hashes() {
        assert_key_matches(&keys::ROUTING_GRAPH_LOADS, names::ROUTING_GRAPH_LOADS, &[]);
        assert_key_matches(
            &keys::ROUTING_RESTORE_SECONDS,
            names::ROUTING_RESTORE_SECONDS,
            &[],
        );
        assert_key_matches(&keys::SEARCH_LEAF_ENTRIES, names::SEARCH_LEAF_ENTRIES, &[]);
        assert_key_matches(&keys::CACHE_BYTES, names::CACHE_BYTES, &[]);
        assert_key_matches(&keys::FIXUP_BACKLOG, names::FIXUP_BACKLOG, &[]);
        assert_key_matches(&keys::BLOOM_FILL_RATIO, names::BLOOM_FILL_RATIO, &[]);

        for &operation in Operation::ALL {
            let op_idx = operation.index();
            assert_key_matches(
                &keys::FOREGROUND_ADMISSION[op_idx],
                names::FOREGROUND_ADMISSION,
                &[
                    (key::OPERATION, operation.as_str()),
                    (key::OUTCOME, "rejected"),
                ],
            );
            assert_key_matches(
                &keys::WRITE_RETRIES[op_idx],
                names::WRITE_RETRIES,
                &[(key::OPERATION, operation.as_str())],
            );
            for outcome in OperationOutcome::ALL {
                let labels = [
                    (key::OPERATION, operation.as_str()),
                    (key::OUTCOME, outcome.as_str()),
                ];
                let out_idx = outcome.index();
                assert_key_matches(
                    keys::OPERATION_TOTAL.get(op_idx, out_idx),
                    names::OPERATION_TOTAL,
                    &labels,
                );
                assert_key_matches(
                    keys::OPERATION_DURATION.get(op_idx, out_idx),
                    names::OPERATION_DURATION,
                    &labels,
                );
            }
            for &outcome in WriteAttemptOutcome::ALL {
                let labels = [
                    (key::OPERATION, operation.as_str()),
                    (key::OUTCOME, outcome.as_str()),
                ];
                let out_idx = outcome.index();
                assert_key_matches(
                    keys::WRITE_ATTEMPTS.get(op_idx, out_idx),
                    names::WRITE_ATTEMPTS,
                    &labels,
                );
                assert_key_matches(
                    keys::WRITE_MUTATIONS.get(op_idx, out_idx),
                    names::WRITE_MUTATIONS,
                    &labels,
                );
                assert_key_matches(
                    keys::WRITE_MUTATION_BYTES.get(op_idx, out_idx),
                    names::WRITE_MUTATION_BYTES,
                    &labels,
                );
                assert_key_matches(
                    keys::WRITE_COMMIT_DURATION.get(op_idx, out_idx),
                    names::WRITE_COMMIT_DURATION,
                    &labels,
                );
            }
        }

        for &stage in SearchStage::ALL {
            assert_key_matches(
                &keys::SEARCH_STAGE_DURATION[stage.index()],
                names::SEARCH_STAGE_DURATION,
                &[(key::STAGE, stage.as_str())],
            );
        }

        for &stage in MutationStage::ALL {
            assert_key_matches(
                &keys::MUTATION_STAGE_DURATION[stage.index()],
                names::MUTATION_STAGE_DURATION,
                &[(key::STAGE, stage.as_str())],
            );
        }

        for &dimension in BudgetDimension::ALL {
            let labels = [(key::DIMENSION, dimension.as_str())];
            assert_key_matches(
                &keys::SEARCH_BUDGET_USAGE[dimension.index()],
                names::SEARCH_BUDGET_USAGE,
                &labels,
            );
            assert_key_matches(
                &keys::SEARCH_BUDGET_EXHAUSTED[dimension.index()],
                names::SEARCH_BUDGET_EXHAUSTED,
                &labels,
            );
        }

        for level in PartitionKind::ALL {
            let level_idx = level.index();
            for &result in CacheLookupResult::ALL {
                assert_key_matches(
                    &keys::CACHE_LOOKUP[level_idx][result.index()],
                    names::CACHE_LOOKUP,
                    &[
                        (key::LEVEL, cache_level(level)),
                        (key::RESULT, result.as_str()),
                    ],
                );
            }
            for &result in CacheInstallResult::ALL {
                assert_key_matches(
                    &keys::CACHE_INSTALL[level_idx][result.index()],
                    names::CACHE_INSTALL,
                    &[
                        (key::LEVEL, cache_level(level)),
                        (key::RESULT, result.as_str()),
                    ],
                );
            }
        }

        for &admission in FixupAdmission::ALL {
            assert_key_matches(
                &keys::FIXUP_ADMISSION[admission.index()],
                names::FIXUP_ADMISSION,
                &[(key::OUTCOME, admission.as_str())],
            );
        }

        for &execution in FixupExecution::ALL {
            assert_key_matches(
                &keys::FIXUP_EXECUTION[execution.index()],
                names::FIXUP_EXECUTION,
                &[(key::OUTCOME, execution.as_str())],
            );
        }

        for &kind in FixupKind::ALL {
            let kind_idx = kind.index();
            assert_key_matches(
                &keys::FIXUP_DRAIN_ENTRIES[kind_idx],
                names::FIXUP_DRAIN_ENTRIES,
                &[(key::KIND, kind.as_str())],
            );
            assert_key_matches(
                &keys::FIXUP_STATE_AGE[kind_idx],
                names::FIXUP_STATE_AGE,
                &[(key::KIND, kind.as_str())],
            );
            for &result in FixupStepResult::ALL {
                assert_key_matches(
                    keys::FIXUP_STEPS.get(kind_idx, result.index()),
                    names::FIXUP_STEPS,
                    &[(key::KIND, kind.as_str()), (key::RESULT, result.as_str())],
                );
            }
        }

        for outcome in OperationOutcome::ALL {
            assert_key_matches(
                &keys::FIXUP_RECOVERY_SATURATED[outcome.index()],
                names::FIXUP_RECOVERY_SATURATED,
                &[(key::OUTCOME, outcome.as_str())],
            );
        }

        for &completion in VerifyCompletion::ALL {
            assert_key_matches(
                &keys::VERIFY_REPORTS[completion.index()],
                names::VERIFY_REPORTS,
                &[(key::OUTCOME, completion.as_str())],
            );
        }

        for kind in ALL_VERIFY_ISSUES {
            assert_key_matches(
                &keys::VERIFY_ISSUES[verify_issue_index(kind)],
                names::VERIFY_ISSUES,
                &[(key::KIND, verify_issue(kind))],
            );
        }
    }

    #[test]
    fn fixup_state_age_records_known_nonnegative_ages() {
        for (now, started, seconds) in [
            (7_000, 1_000, Some(6.0)),
            (1_000, 1_000, Some(0.0)),
            (1_001, 1_000, Some(0.001)),
            (0, 1_000, None),
            (1_000, 0, None),
            (0, 0, None),
            (999, 1_000, None),
        ] {
            let (recorder, snapshotter) = recorder();
            metrics::with_local_recorder(&recorder, || {
                fixup_state_age(FixupKind::Split, now, started);
            });
            let values = snapshotter.snapshot().into_vec();
            if let Some(seconds) = seconds {
                assert_eq!(values.len(), 1);
                let (key, _, _, value) = &values[0];
                assert_eq!(key.key().name(), names::FIXUP_STATE_AGE);
                assert_eq!(*value, DebugValue::Histogram(vec![seconds.into()]));
            } else {
                assert!(
                    values.is_empty(),
                    "invalid age sample: now={now}, started={started}"
                );
            }
        }
    }

    #[test]
    fn mutation_stages_retain_errors_and_cancelled_work() {
        use std::future::{Future, pending};
        use std::task::{Context, Waker};

        let (recorder, snapshotter) = recorder();
        metrics::with_local_recorder(&recorder, || {
            let fail = || -> Result<(), ()> {
                let _timer = mutation_stage_started(MutationStage::Apply);
                Err(())
            };
            assert!(fail().is_err());

            let mut cancelled = Box::pin(async {
                let _timer = mutation_stage_started(MutationStage::Routing);
                pending::<()>().await;
            });
            assert!(
                cancelled
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            drop(cancelled);
        });
        let values = snapshotter.snapshot().into_vec();
        assert_eq!(values.len(), 2);
        for (key, _, _, value) in values {
            assert_eq!(key.key().name(), names::MUTATION_STAGE_DURATION);
            let DebugValue::Histogram(samples) = value else {
                panic!("duration histogram")
            };
            assert_eq!(samples.len(), 1);
        }
    }

    #[test]
    fn emissions_use_only_allowlisted_labels() {
        let (recorder, snapshotter) = recorder();
        metrics::with_local_recorder(&recorder, || {
            operation_finished(
                Operation::Search,
                OperationOutcome::Ok,
                Duration::from_millis(3),
            );
            foreground_admission_rejected(Operation::Search);
            write_retried(Operation::SplitFixup);
            search_budget(
                &SearchBudgetUsage {
                    scanned_tree_keys: 4,
                    visited_partitions: 2,
                    visited_leaf_entries: 9,
                    exact_rerank_candidates: 1,
                },
                &SearchBudgetExhaustion {
                    scanned_tree_keys: true,
                    ..Default::default()
                },
            );
            search_stage_finished(SearchStage::ApproximateSelection, Duration::from_millis(1));
            routing_graph_restored(Duration::from_millis(2));
            drop(mutation_stage_started(MutationStage::Routing));
            cache_lookup(PartitionKind::Leaf, CacheLookupResult::Hit);
            cache_install_batch(PartitionKind::Internal, CacheInstallResult::SkippedStale, 1);
            cache_bytes(512);
            fixup_admission(FixupAdmission::Duplicate, 2);
            fixup_backlog_delta(3);
            fixup_backlog_delta(-1);
            fixup_recovery_saturated(ErrorKind::Backend);
            fixup_execution(FixupExecution::Settled);
            fixup_state_age(FixupKind::Split, 7_000, 1_000);
            bloom_fill_ratio(0.25);
            verify_report(&VerifyReport {
                complete: false,
                issues: vec![VerifyIssue {
                    kind: VerifyIssueKind::Membership,
                    logical_index_id: crate::api::LogicalIndexId::new(7).expect("nonzero id"),
                    tree_key_hash: [7_u8; 32],
                    partition_key: crate::api::PartitionKey::new(1).expect("nonzero key"),
                    record_id: None,
                }],
                objects: VerifyObjectCounts::default(),
                topology: Default::default(),
            });
        });

        let snapshot = snapshotter.snapshot();
        let mut seen_names = Vec::new();
        for (key, _unit, _description, _value) in snapshot.into_vec() {
            let name = key.key().name().to_owned();
            seen_names.push(name.clone());
            assert!(
                name.starts_with("ktann."),
                "name {name} leaves the namespace"
            );
            for label in key.key().labels() {
                let value = label.value();
                assert!(
                    value.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'),
                    "label value {value:?} is not a bounded enum"
                );
            }
        }
        // Every documented family was exercised above.
        for expected in [
            names::OPERATION_TOTAL,
            names::OPERATION_DURATION,
            names::FOREGROUND_ADMISSION,
            names::WRITE_RETRIES,
            names::SEARCH_LEAF_ENTRIES,
            names::SEARCH_BUDGET_USAGE,
            names::SEARCH_BUDGET_EXHAUSTED,
            names::SEARCH_STAGE_DURATION,
            names::ROUTING_GRAPH_LOADS,
            names::ROUTING_RESTORE_SECONDS,
            names::MUTATION_STAGE_DURATION,
            names::CACHE_LOOKUP,
            names::CACHE_INSTALL,
            names::CACHE_BYTES,
            names::FIXUP_ADMISSION,
            names::FIXUP_BACKLOG,
            names::FIXUP_EXECUTION,
            names::FIXUP_STATE_AGE,
            names::FIXUP_RECOVERY_SATURATED,
            names::BLOOM_FILL_RATIO,
            names::VERIFY_REPORTS,
            names::VERIFY_ISSUES,
        ] {
            assert!(
                seen_names.iter().any(|name| name == expected),
                "missing series {expected}"
            );
        }
    }
}
