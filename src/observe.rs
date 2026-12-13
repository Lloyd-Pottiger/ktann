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
//! See `docs/design/runtime-operations.md` section 5 for the authoritative
//! `ktann.*` metric inventory, label allowlist, and redaction contract;
//! `metrics::names` defines the crate-emitted series names. Backend adapters
//! additionally emit adapter-local `ktann.backend.*` series.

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
