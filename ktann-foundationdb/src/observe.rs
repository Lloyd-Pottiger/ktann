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
