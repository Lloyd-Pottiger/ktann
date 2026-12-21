//! Shared KTANN test fixtures. Transactions use the production memory adapter.

use bytes::Bytes;
use ktann::api::{Index, LogicalIndexId, RuntimeConfig, VerifyOptions, VerifyReport};
use ktann::storage::keys;
use ktann::storage::values::IndexManifest;
use ktann::storage::{ReadLogicalTxn, backend::Backend};

#[allow(
    unused_imports,
    reason = "each integration suite uses a different subset"
)]
pub use ktann_memory::test_support::{
    CommitFault, CommitOutcome, Durability, HistoryEntry, TestConfig,
};
#[allow(
    unused_imports,
    reason = "each integration suite uses a different subset"
)]
pub use ktann_memory::{MemoryBackend, MemoryReadTxn, MemoryWriteTxn};

pub mod audit;
pub mod builders;
pub mod hook_backend;
pub mod oracle;
mod rng;
pub mod topology_probe;

/// A Runtime configuration without background maintenance workers.
///
/// Tests that drive the split/merge state machines one bounded transition at
/// a time — or assert exact intermediate topology under fixtures — use this
/// configuration so demand-driven Fixup scheduling cannot race their manual
/// drives. Scheduling itself is covered by `tests/runtime_ops/maintenance_scheduling.rs`.
pub fn manual_maintenance_config() -> RuntimeConfig {
    RuntimeConfig::read_only()
}

#[allow(unused_imports, reason = "only replay suites draw seeded randomness")]
pub use rng::Rng;

/// Reads the persisted Index Manifest of one Logical Index through a fresh
/// committed snapshot.
pub async fn read_manifest<B: Backend>(backend: &B, index: LogicalIndexId) -> IndexManifest {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    let raw = txn
        .get_raw(Bytes::from(keys::manifest_key(index)))
        .await
        .expect("read manifest")
        .expect("manifest must exist");
    IndexManifest::decode_for_id(index, &raw).expect("valid manifest")
}

/// Runs a default full public verification; an operation error fails the test.
pub async fn verify<B: Backend>(index: &Index<B>) -> VerifyReport {
    index
        .verify(VerifyOptions::default())
        .await
        .expect("verify")
}

/// Asserts that a verification report covered everything and found no issue.
#[track_caller]
pub fn assert_clean(report: &VerifyReport) {
    assert!(
        report.complete && report.issues.is_empty(),
        "verification not clean: complete={} issues={:?}",
        report.complete,
        report.issues
    );
}
