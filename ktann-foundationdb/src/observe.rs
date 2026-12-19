//! Privacy-safe adapter metrics (design `runtime-operations.md` section 5).
//!
//! The adapter emits through the `metrics` facade under the same `ktann.*`
//! namespace as the core library. Labels stay within the documented
//! allowlist: `backend` is the fixed adapter name and `outcome` a bounded
//! commit category. No key, value, namespace, or native error text ever
//! becomes a label. Every [`Key`] is prebuilt at compile time so emission
//! neither allocates nor hashes at runtime.

use ktann::storage::backend::{adapter_commit_keys, adapter_commit_labels, record_adapter_commit};
use metrics::{Key, Label, Level, Metadata};

/// The fixed `backend` label of this adapter.
const BACKEND: &str = "foundationdb";

static METADATA: Metadata<'static> =
    Metadata::new(module_path!(), Level::INFO, Some(module_path!()));

static COMMIT_LABELS: [[Label; 2]; 4] = adapter_commit_labels(BACKEND);
static COMMIT_KEYS: [Key; 4] = adapter_commit_keys(&COMMIT_LABELS);

/// Counts one native commit by its bounded outcome category.
pub(crate) fn commit(result: &ktann::api::Result<()>) {
    record_adapter_commit(&COMMIT_KEYS, &METADATA, result);
}

#[cfg(test)]
mod tests {
    use ktann::storage::backend::{AdapterCommitOutcome, BACKEND_COMMIT_METRIC};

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
        for outcome in AdapterCommitOutcome::ALL {
            assert_key_matches(
                &COMMIT_KEYS[outcome.index()],
                BACKEND_COMMIT_METRIC,
                &[("backend", BACKEND), ("outcome", outcome.as_str())],
            );
        }
    }
}
