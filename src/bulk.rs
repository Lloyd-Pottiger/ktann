//! Segmented input snapshots, deterministic shard planning, and bounded bulk construction.
//!
//! Input snapshots remain caller owned. Bulk Build runs as deterministic stage primitives
//! that exchange Stage Artifacts, partition serving emission into the Build Units of one
//! Unit Plan, and publish once the complete set of Unit Receipts verifies.

pub(crate) mod artifact;
pub(crate) mod clustering;
pub(crate) mod digest;
pub(crate) mod files;
pub(crate) mod graphs;
mod input;
pub(crate) mod plan;
pub(crate) mod receipt;
pub(crate) mod sharded;
pub(crate) mod spill;
pub(crate) mod stage;

pub use artifact::{ArtifactKey, StageArtifact};
pub use digest::LtHash;
pub use files::{INPUT_MANIFEST_BYTES, InputManifest};
pub use input::{InputReader, InputSnapshot, InputSnapshotWriter};
pub(crate) use plan::ShardPlan;
pub use receipt::{PartitionSpan, UnitReceipt, WriterGrant};
pub use stage::{BuildPlan, ShardMap, UnitKind, UnitPlan, UnitSpec};

/// Locks `m`, recovering the guard if a panicking holder poisoned it.
///
/// Bulk Build mutexes guard caches, queues, and slots whose contents stay structurally valid
/// at every unlock point, and a panicking task already fails its stage, so poisoning carries no
/// extra information.
pub(crate) fn lock_mutex<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
