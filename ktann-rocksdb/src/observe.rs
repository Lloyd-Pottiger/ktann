//! Privacy-safe adapter metrics (design `runtime-operations.md` section 5).
//!
//! The adapter emits through the `metrics` facade under the same `ktann.*`
//! namespace as the core library. Labels stay within the documented
//! allowlist: `backend` is the fixed adapter name and `outcome` a bounded
//! commit category. No key, value, namespace, or native error text ever
//! becomes a label. Every [`Key`] is prebuilt at compile time so emission
//! neither allocates nor hashes at runtime.

use std::time::Duration;

use ktann::api::ErrorKind;
use metrics::{Key, Label, Level, Metadata};

/// The fixed `backend` label of this adapter.
const BACKEND: &str = "rocksdb";

/// Native commit outcomes by backend and bounded outcome.
const COMMIT: &str = "ktann.backend.commit";
/// Async wait for a bounded native blocking slot, in seconds.
const BLOCKING_WAIT: &str = "ktann.backend.blocking.wait";
/// Duration an in-flight native RocksDB call held its blocking permit, in seconds.
const BLOCKING_HELD: &str = "ktann.backend.blocking.held";

static METADATA: Metadata<'static> =
    Metadata::new(module_path!(), Level::INFO, Some(module_path!()));

static BACKEND_LABELS: [Label; 1] = [Label::from_static_parts("backend", BACKEND)];

static COMMIT_LABELS: [[Label; 2]; 4] = [
    [
        Label::from_static_parts("backend", BACKEND),
        Label::from_static_parts("outcome", CommitOutcome::Committed.as_str()),
    ],
    [
        Label::from_static_parts("backend", BACKEND),
        Label::from_static_parts("outcome", CommitOutcome::Retryable.as_str()),
    ],
    [
        Label::from_static_parts("backend", BACKEND),
        Label::from_static_parts("outcome", CommitOutcome::Unknown.as_str()),
    ],
    [
        Label::from_static_parts("backend", BACKEND),
        Label::from_static_parts("outcome", CommitOutcome::Failed.as_str()),
    ],
];

static COMMIT_KEYS: [Key; 4] = [
    Key::from_static_parts(COMMIT, &COMMIT_LABELS[0]),
    Key::from_static_parts(COMMIT, &COMMIT_LABELS[1]),
    Key::from_static_parts(COMMIT, &COMMIT_LABELS[2]),
    Key::from_static_parts(COMMIT, &COMMIT_LABELS[3]),
];

static BLOCKING_WAIT_KEY: Key = Key::from_static_parts(BLOCKING_WAIT, &BACKEND_LABELS);
static BLOCKING_HELD_KEY: Key = Key::from_static_parts(BLOCKING_HELD, &BACKEND_LABELS);

#[derive(Clone, Copy)]
enum CommitOutcome {
    Committed,
    Retryable,
    Unknown,
    Failed,
}

impl CommitOutcome {
    fn from_result(result: &ktann::api::Result<()>) -> Self {
        match result {
            Ok(()) => Self::Committed,
            Err(error) => match error.kind() {
                ErrorKind::RetryableAbort => Self::Retryable,
                ErrorKind::CommitOutcomeUnknown => Self::Unknown,
                _ => Self::Failed,
            },
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Committed => "committed",
            Self::Retryable => "retryable",
            Self::Unknown => "unknown",
            Self::Failed => "failed",
        }
    }

    const fn key(self) -> &'static Key {
        match self {
            Self::Committed => &COMMIT_KEYS[0],
            Self::Retryable => &COMMIT_KEYS[1],
            Self::Unknown => &COMMIT_KEYS[2],
            Self::Failed => &COMMIT_KEYS[3],
        }
    }
}

/// Counts one native commit by its bounded outcome category.
pub(crate) fn commit(result: &ktann::api::Result<()>) {
    let key = CommitOutcome::from_result(result).key();
    metrics::with_recorder(|recorder| recorder.register_counter(key, &METADATA)).increment(1);
}

/// Records one async wait for a native blocking permit.
pub(crate) fn blocking_wait(duration: Duration) {
    metrics::with_recorder(|recorder| recorder.register_histogram(&BLOCKING_WAIT_KEY, &METADATA))
        .record(duration.as_secs_f64());
}

/// Records the duration an in-flight native call held its blocking permit.
pub(crate) fn blocking_held(duration: Duration) {
    metrics::with_recorder(|recorder| recorder.register_histogram(&BLOCKING_HELD_KEY, &METADATA))
        .record(duration.as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_key_matches(
        actual: &Key,
        name: &'static str,
        labels: &[(&'static str, &'static str)],
    ) {
        let expected_labels: Vec<Label> = labels.iter().map(|&(k, v)| Label::new(k, v)).collect();
        let expected = Key::from_parts(name, expected_labels);
        assert_eq!(actual, &expected);
        assert_eq!(actual.get_hash(), expected.get_hash());
        let actual_pairs: Vec<(&str, &str)> = actual
            .labels()
            .map(|label| (label.key(), label.value()))
            .collect();
        assert_eq!(actual_pairs, labels);
    }

    #[test]
    fn static_keys_match_dynamic_names_labels_and_hashes() {
        for outcome in [
            CommitOutcome::Committed,
            CommitOutcome::Retryable,
            CommitOutcome::Unknown,
            CommitOutcome::Failed,
        ] {
            assert_key_matches(
                outcome.key(),
                COMMIT,
                &[("backend", BACKEND), ("outcome", outcome.as_str())],
            );
        }
        assert_key_matches(&BLOCKING_WAIT_KEY, BLOCKING_WAIT, &[("backend", BACKEND)]);
        assert_key_matches(&BLOCKING_HELD_KEY, BLOCKING_HELD, &[("backend", BACKEND)]);
    }
}
