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
    SearchStage, VerifyCompletion, WriteAttemptOutcome, error_kind_index, verify_issue_index,
};

/// The metric names of the `ktann.*` namespace (documented in
/// `docs/design/runtime-operations.md` section 5).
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
    pub(crate) const MUTATION_STAGE_DURATION: &str = "ktann.mutation.stage.duration";
    pub(crate) const CACHE_LOOKUP: &str = "ktann.cache.lookup";
    pub(crate) const CACHE_INSTALL: &str = "ktann.cache.install";
    pub(crate) const CACHE_BYTES: &str = "ktann.cache.bytes";
    pub(crate) const FIXUP_ADMISSION: &str = "ktann.fixup.admission";
    pub(crate) const FIXUP_BACKLOG: &str = "ktann.fixup.backlog";
    pub(crate) const FIXUP_EXECUTION: &str = "ktann.fixup.execution";
    pub(crate) const FIXUP_STEPS: &str = "ktann.fixup.steps";
    pub(crate) const FIXUP_DRAIN_ENTRIES: &str = "ktann.fixup.drain.entries";
    pub(crate) const FIXUP_RECOVERY_SATURATED: &str = "ktann.fixup.recovery.saturated";
    pub(crate) const VERIFY_REPORTS: &str = "ktann.verify.reports";
    pub(crate) const VERIFY_ISSUES: &str = "ktann.verify.issues";
    #[cfg(feature = "benchmark")]
    pub(crate) const ROUTING_DISTANCES: &str = "ktann.routing.distances";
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
        ALL_ERROR_KINDS, ALL_VERIFY_ISSUES, BudgetDimension, CacheInstallResult, CacheLookupResult,
        FixupAdmission, FixupExecution, FixupKind, FixupStepResult, MutationStage, Operation,
        OperationOutcome, SearchStage, VerifyCompletion, WriteAttemptOutcome, cache_level,
        error_kind, key, verify_issue,
    };
    use super::names;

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
                        vec![
                            Label::from_static_parts(row_key, rv),
                            Label::from_static_parts(col_key, col_value(col)),
                        ],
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

    /// Generates zero-allocation prebuilt [`Key`] statics and [`LazyLock`] tables.
    macro_rules! define_keys {
        (@len [$($i:literal),+]) => { [$($i),+].len() };
        (@labels_1d $lk:expr, $lv:expr, $lf:path, [$($i:literal),+]) => {
            [$([Label::from_static_parts($lk, $lf(($lv)[$i]))],)+]
        };
        (@row_labels $rk:expr, $rv:expr, $ck:expr, $cv:expr, $cf:path, [$($c:literal),+]) => {
            [$([
                Label::from_static_parts($rk, $rv),
                Label::from_static_parts($ck, $cf(($cv)[$c])),
            ],)+]
        };
        (@keys $name:expr, $labels:expr, [$($i:literal),+]) => {
            [$(Key::from_static_parts($name, &$labels[$i]),)+]
        };
        ($(#[$meta:meta])* static $ident:ident; $($rest:tt)*) => {
            $(#[$meta])*
            pub(super) static $ident: Key = Key::from_static_name(names::$ident);
            define_keys!($($rest)*);
        };
        (static_1d ($lk:expr, $lv:expr, $lf:path, $is:tt) => [$($ident:ident),+ $(,)?]; $($rest:tt)*) => {
            const _: () = assert!(($lv).len() == define_keys!(@len $is));
            $(
                pub(super) static $ident: [Key; ($lv).len()] = {
                    static LABELS: [[Label; 1]; ($lv).len()] =
                        define_keys!(@labels_1d $lk, $lv, $lf, $is);
                    define_keys!(@keys names::$ident, LABELS, $is)
                };
            )+
            define_keys!($($rest)*);
        };
        (static_2d $ident:ident => ($rk:expr, $rv:expr, $rf:path, [$($r:literal),+]), ($ck:expr, $cv:expr, $cf:path, $cs:tt); $($rest:tt)*) => {
            const _: () = {
                assert!(($rv).len() == [$($r),+].len());
                assert!(($cv).len() == define_keys!(@len $cs));
            };
            pub(super) static $ident: [[Key; ($cv).len()]; ($rv).len()] = {
                static LABELS: [[[Label; 2]; ($cv).len()]; ($rv).len()] = [
                    $(define_keys!(@row_labels $rk, $rf(($rv)[$r]), $ck, $cv, $cf, $cs),)+
                ];
                [$(define_keys!(@keys names::$ident, LABELS[$r], $cs),)+]
            };
            define_keys!($($rest)*);
        };
        (lazy_1d $ident:ident => ($lk:expr, $lv:expr, $lf:path) $(, ($fk:expr, $fv:expr))?; $($rest:tt)*) => {
            pub(super) static $ident: LazyLock<Box<[Key]>> = LazyLock::new(|| {
                ($lv)
                    .iter()
                    .map(|&v| {
                        Key::from_parts(
                            names::$ident,
                            vec![
                                Label::from_static_parts($lk, $lf(v)),
                                $(Label::from_static_parts($fk, $fv),)?
                            ],
                        )
                    })
                    .collect()
            });
            define_keys!($($rest)*);
        };
        (lazy_2d ($rk:expr, $rv:expr, $rf:path), ($ck:expr, $cv:expr, $cf:path) => [$($ident:ident),+ $(,)?]; $($rest:tt)*) => {
            $(
                pub(super) static $ident: LazyLock<KeyTable2D> = LazyLock::new(|| {
                    KeyTable2D::new(names::$ident, $rv, $rk, $rf, $cv, $ck, $cf)
                });
            )+
            define_keys!($($rest)*);
        };
        () => {};
    }

    define_keys! {
        // Unlabeled compile-time static keys.
        static SEARCH_LEAF_ENTRIES;
        static CACHE_BYTES;
        static FIXUP_BACKLOG;
        #[cfg(feature = "benchmark")]
        static ROUTING_DISTANCES;

        // Hot search and cache compile-time static keys.
        static_1d (key::STAGE, SearchStage::ALL, SearchStage::as_str, [0, 1]) => [
            SEARCH_STAGE_DURATION,
        ];
        static_1d (key::DIMENSION, BudgetDimension::ALL, BudgetDimension::as_str, [0, 1, 2]) => [
            SEARCH_BUDGET_USAGE,
            SEARCH_BUDGET_EXHAUSTED,
        ];
        static_2d CACHE_LOOKUP =>
            (key::LEVEL, PartitionKind::ALL, cache_level, [0, 1, 2]),
            (key::RESULT, CacheLookupResult::ALL, CacheLookupResult::as_str, [0, 1, 2]);
        static_2d CACHE_INSTALL =>
            (key::LEVEL, PartitionKind::ALL, cache_level, [0, 1, 2]),
            (key::RESULT, CacheInstallResult::ALL, CacheInstallResult::as_str, [0, 1, 2]);

        // Lazily prebuilt labeled tables for foreground, write, fixup, and verify series.
        lazy_1d FOREGROUND_ADMISSION =>
            (key::OPERATION, Operation::FOREGROUND, Operation::as_str),
            (key::OUTCOME, "rejected");
        lazy_1d WRITE_RETRIES => (key::OPERATION, Operation::WRITE, Operation::as_str);
        lazy_1d MUTATION_STAGE_DURATION => (key::STAGE, MutationStage::ALL, MutationStage::as_str);
        lazy_1d FIXUP_ADMISSION => (key::OUTCOME, FixupAdmission::ALL, FixupAdmission::as_str);
        lazy_1d FIXUP_EXECUTION => (key::OUTCOME, FixupExecution::ALL, FixupExecution::as_str);
        lazy_1d FIXUP_DRAIN_ENTRIES => (key::KIND, FixupKind::ALL, FixupKind::as_str);
        lazy_1d FIXUP_RECOVERY_SATURATED => (key::OUTCOME, ALL_ERROR_KINDS, error_kind);
        lazy_1d VERIFY_REPORTS => (key::OUTCOME, VerifyCompletion::ALL, VerifyCompletion::as_str);
        lazy_1d VERIFY_ISSUES => (key::KIND, &ALL_VERIFY_ISSUES, verify_issue);

        lazy_2d (key::OPERATION, Operation::FOREGROUND, Operation::as_str),
                (key::OUTCOME, OperationOutcome::ALL, OperationOutcome::as_str) => [
            OPERATION_TOTAL,
            OPERATION_DURATION,
        ];
        lazy_2d (key::OPERATION, Operation::WRITE, Operation::as_str),
                (key::OUTCOME, WriteAttemptOutcome::ALL, WriteAttemptOutcome::as_str) => [
            WRITE_ATTEMPTS,
            WRITE_MUTATIONS,
            WRITE_MUTATION_BYTES,
            WRITE_COMMIT_DURATION,
        ];
        lazy_2d (key::KIND, FixupKind::ALL, FixupKind::as_str),
                (key::RESULT, FixupStepResult::ALL, FixupStepResult::as_str) => [
            FIXUP_STEPS,
        ];
    }
}

/// Counts one Runtime foreground admission rejection.
pub(crate) fn foreground_admission_rejected(operation: Operation) {
    let Some(index) = operation.foreground_index() else {
        debug_assert!(
            false,
            "background operation cannot hit foreground admission"
        );
        return;
    };
    increment_counter(&keys::FOREGROUND_ADMISSION[index], 1);
}

/// Records one successful search stage's elapsed time.
pub(crate) fn search_stage_finished(stage: SearchStage, duration: Duration) {
    record_histogram(
        &keys::SEARCH_STAGE_DURATION[stage.index()],
        duration.as_secs_f64(),
    );
}

/// Records one finished foreground operation's outcome and latency.
pub(crate) fn operation_finished(
    operation: Operation,
    outcome: OperationOutcome,
    duration: Duration,
) {
    let Some(row) = operation.foreground_index() else {
        debug_assert!(false, "background operation cannot emit ktann.operation.*");
        return;
    };
    let col = outcome.index();
    increment_counter(keys::OPERATION_TOTAL.get(row, col), 1);
    record_histogram(
        keys::OPERATION_DURATION.get(row, col),
        duration.as_secs_f64(),
    );
}

/// Counts one whole-attempt write retry.
pub(crate) fn write_retried(operation: Operation) {
    let Some(index) = operation.write_index() else {
        debug_assert!(false, "read-only operation cannot emit ktann.write.*");
        return;
    };
    increment_counter(&keys::WRITE_RETRIES[index], 1);
}

/// Records one completed whole write attempt and its exact logical mutations.
pub(crate) fn write_attempt_finished(
    operation: Operation,
    outcome: WriteAttemptOutcome,
    mutations: usize,
    mutation_bytes: usize,
) {
    let Some(row) = operation.write_index() else {
        debug_assert!(false, "read-only operation cannot emit ktann.write.*");
        return;
    };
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
    let Some(row) = operation.write_index() else {
        debug_assert!(false, "read-only operation cannot emit ktann.write.*");
        return;
    };
    record_histogram(
        keys::WRITE_COMMIT_DURATION.get(row, outcome.index()),
        duration.as_secs_f64(),
    );
}

/// Accumulates one or more spans of one mutation stage (such as continuous
/// routing/apply phases or non-contiguous prefetch RTTs) into one histogram
/// sample on drop, emitting nothing if the stage never started.
///
/// Elapsed times include awaited work and overlap other concurrent operations;
/// their sum is service/wait time, not a decomposition of process wall time.
pub(crate) struct MutationStageAccumulator {
    stage: MutationStage,
    accumulated: Duration,
    active: Option<Instant>,
    started_any: bool,
}

impl MutationStageAccumulator {
    /// Creates an initially paused accumulator that emits nothing unless started.
    pub(crate) const fn new(stage: MutationStage) -> Self {
        Self {
            stage,
            accumulated: Duration::ZERO,
            active: None,
            started_any: false,
        }
    }

    /// Creates an accumulator already timing `stage` so early errors and
    /// cancelled futures retain their elapsed cost on drop.
    pub(crate) fn started(stage: MutationStage) -> Self {
        Self {
            stage,
            accumulated: Duration::ZERO,
            active: Some(Instant::now()),
            started_any: true,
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
        (
            BudgetDimension::ExactRerankCandidates,
            exhausted.exact_rerank_candidates,
        ),
    ] {
        if prevented {
            increment_counter(&keys::SEARCH_BUDGET_EXHAUSTED[dimension.index()], 1);
        }
    }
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

/// Adjusts the currently accounted bytes of all cached bodies by
/// `current - previous`.
///
/// Additive gauge deltas allow multiple `Runtime` instances in one process to
/// compose cleanly and converge to zero as caches drop.
pub(crate) fn cache_bytes_delta(current: u64, previous: u64) {
    match current.cmp(&previous) {
        std::cmp::Ordering::Greater => {
            metrics::with_recorder(|recorder| {
                recorder.register_gauge(&keys::CACHE_BYTES, &METADATA)
            })
            .increment((current - previous) as f64);
        }
        std::cmp::Ordering::Less => {
            metrics::with_recorder(|recorder| {
                recorder.register_gauge(&keys::CACHE_BYTES, &METADATA)
            })
            .decrement((previous - current) as f64);
        }
        std::cmp::Ordering::Equal => {}
    }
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
    increment_counter(&keys::FIXUP_RECOVERY_SATURATED[error_kind_index(kind)], 1);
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

/// Counts centroid distance evaluations performed during routing.
#[cfg(feature = "benchmark")]
pub(crate) fn record_routing_distances(count: u64) {
    increment_counter(&keys::ROUTING_DISTANCES, count);
}

#[cfg(test)]
mod tests {
    use metrics::{Key, Label};
    use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};

    use super::super::labels::{ALL_ERROR_KINDS, cache_level, error_kind, key, verify_issue};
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
        assert_key_matches(&keys::SEARCH_LEAF_ENTRIES, names::SEARCH_LEAF_ENTRIES, &[]);
        assert_key_matches(&keys::CACHE_BYTES, names::CACHE_BYTES, &[]);
        assert_key_matches(&keys::FIXUP_BACKLOG, names::FIXUP_BACKLOG, &[]);
        #[cfg(feature = "benchmark")]
        assert_key_matches(&keys::ROUTING_DISTANCES, names::ROUTING_DISTANCES, &[]);

        for &operation in Operation::FOREGROUND {
            let op_idx = operation
                .foreground_index()
                .expect("foreground operation slot");
            assert_key_matches(
                &keys::FOREGROUND_ADMISSION[op_idx],
                names::FOREGROUND_ADMISSION,
                &[
                    (key::OPERATION, operation.as_str()),
                    (key::OUTCOME, "rejected"),
                ],
            );
            for &outcome in OperationOutcome::ALL {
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
        }

        for &operation in Operation::WRITE {
            let op_idx = operation.write_index().expect("write operation slot");
            assert_key_matches(
                &keys::WRITE_RETRIES[op_idx],
                names::WRITE_RETRIES,
                &[(key::OPERATION, operation.as_str())],
            );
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
            for &result in FixupStepResult::ALL {
                assert_key_matches(
                    keys::FIXUP_STEPS.get(kind_idx, result.index()),
                    names::FIXUP_STEPS,
                    &[(key::KIND, kind.as_str()), (key::RESULT, result.as_str())],
                );
            }
        }

        for &kind in ALL_ERROR_KINDS {
            assert_key_matches(
                &keys::FIXUP_RECOVERY_SATURATED[error_kind_index(kind)],
                names::FIXUP_RECOVERY_SATURATED,
                &[(key::OUTCOME, error_kind(kind))],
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
    fn mutation_stages_retain_errors_and_cancelled_work() {
        use std::future::{Future, pending};
        use std::task::{Context, Waker};

        let (recorder, snapshotter) = recorder();
        metrics::with_local_recorder(&recorder, || {
            let fail = || -> Result<(), ()> {
                let _timer = MutationStageAccumulator::started(MutationStage::Apply);
                Err(())
            };
            assert!(fail().is_err());

            let mut cancelled = Box::pin(async {
                let _timer = MutationStageAccumulator::started(MutationStage::Routing);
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
            drop(MutationStageAccumulator::started(MutationStage::Routing));
            cache_lookup_batch(PartitionKind::Leaf, CacheLookupResult::Hit, 1);
            cache_install_batch(PartitionKind::Internal, CacheInstallResult::SkippedStale, 1);
            cache_bytes_delta(512, 0);
            fixup_admission(FixupAdmission::Duplicate, 2);
            fixup_backlog_delta(3);
            fixup_backlog_delta(-1);
            fixup_recovery_saturated(ErrorKind::Backend);
            fixup_execution(FixupExecution::Settled);
            verify_report(&VerifyReport {
                complete: false,
                issues: vec![VerifyIssue {
                    kind: VerifyIssueKind::Membership,
                    logical_index_id: crate::api::LogicalIndexId::new(7).expect("nonzero id"),
                    tree_key_hash: [7_u8; 32],
                    partition_key: Some(crate::api::PartitionKey::new(1).expect("nonzero key")),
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
            names::MUTATION_STAGE_DURATION,
            names::CACHE_LOOKUP,
            names::CACHE_INSTALL,
            names::CACHE_BYTES,
            names::FIXUP_ADMISSION,
            names::FIXUP_BACKLOG,
            names::FIXUP_EXECUTION,
            names::FIXUP_RECOVERY_SATURATED,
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
