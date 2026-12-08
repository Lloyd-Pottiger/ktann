//! Metrics, tracing, and telemetry privacy.
//!
//! Emissions use the `metrics` and `tracing` facades. Labels come only from
//! bounded enums. Traces contain Logical Index IDs, Partition Keys, stable
//! Tree Key hashes, bounded labels, counts, and error kinds. Raw caller data
//! and adapter error sources are never recorded.
//!
//! Series use the `ktann.*` namespace. Durations are seconds, sizes are bytes,
//! and ratios are in `0.0..=1.0`. Names and span nesting are internal details.
//!
//! # Metric inventory
//!
//! | Name | Kind | Labels |
//! | --- | --- | --- |
//! | `ktann.operation.total` | counter | operation, outcome |
//! | `ktann.operation.duration` | histogram | operation, outcome |
//! | `ktann.foreground.admission` | counter | operation, outcome |
//! | `ktann.write.retries` | counter | operation |
//! | `ktann.mutation.stage.duration` | histogram | stage |
//! | `ktann.write.attempts` | counter | operation, outcome |
//! | `ktann.write.mutations` | counter | operation, outcome |
//! | `ktann.write.mutation_bytes` | counter | operation, outcome |
//! | `ktann.write.commit.duration` | histogram | operation, outcome |
//! | `ktann.search.leaf_entries` | histogram | — |
//! | `ktann.search.budget.usage` | histogram | dimension |
//! | `ktann.search.budget.exhausted` | counter | dimension |
//! | `ktann.search.stage.duration` | histogram | stage |
//! | `ktann.routing.graph_loads` | counter | — |
//! | `ktann.routing.restore_seconds` | histogram | — |
//! | `ktann.cache.lookup` | counter | level, result |
//! | `ktann.cache.install` | counter | level, result |
//! | `ktann.cache.bytes` | gauge | — |
//! | `ktann.fixup.admission` | counter | outcome |
//! | `ktann.fixup.backlog` | gauge | — |
//! | `ktann.fixup.execution` | counter | outcome |
//! | `ktann.fixup.steps` | counter | kind, result |
//! | `ktann.fixup.drain.entries` | histogram | kind |
//! | `ktann.fixup.state_age` | histogram | kind |
//! | `ktann.fixup.recovery.saturated` | counter | outcome |
//! | `ktann.bloom.fill_ratio` | histogram | — |
//! | `ktann.verify.reports` | counter | outcome |
//! | `ktann.verify.issues` | counter | kind |
//!
//! Backend adapters additionally emit `ktann.backend.commit`
//! {backend, outcome} and, for RocksDB, `ktann.backend.blocking.wait` and
//! `ktann.backend.blocking.held` {backend}; those names are adapter-local
//! because adapters are separate crates.

pub(crate) mod labels;
pub(crate) mod metrics;
pub(crate) mod trace;

#[cfg(test)]
pub(crate) mod test_support {
    use metrics_util::CompositeKey;
    use metrics_util::debugging::{DebugValue, Snapshotter};

    /// Returns all recorded counter `(key, value)` pairs from `snapshotter`.
    pub(crate) fn snapshot_counters(snapshotter: &Snapshotter) -> Vec<(CompositeKey, u64)> {
        snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .filter_map(|(key, _, _, value)| match value {
                DebugValue::Counter(count) => Some((key, count)),
                _ => None,
            })
            .collect()
    }

    /// Sums recorded counter values matching `name` and all `required` labels.
    pub(crate) fn counter_sum(
        counters: &[(CompositeKey, u64)],
        name: &str,
        required: &[(&str, &str)],
    ) -> u64 {
        counters
            .iter()
            .filter(|(key, _)| {
                key.key().name() == name
                    && required.iter().all(|&(rk, rv)| {
                        key.key()
                            .labels()
                            .any(|label| label.key() == rk && label.value() == rv)
                    })
            })
            .map(|(_, count)| *count)
            .sum()
    }
}
