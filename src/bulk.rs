//! Deterministic shard planning, bounded local shuffle storage, and Bulk Build stage primitives.
//!
//! Bulk Build runs as deterministic, source-agnostic stage primitives that exchange opaque
//! Stage Artifacts, partition serving emission into the Build Units of one Shard Map, and
//! publish once the complete set of Unit Receipts verifies.

pub(crate) mod artifact;
pub(crate) mod clustering;
pub(crate) mod digest;
pub(crate) mod graphs;
pub(crate) mod plan;
pub(crate) mod receipt;
pub(crate) mod sharded;
pub(crate) mod spill;
pub(crate) mod stage;

pub use artifact::{ArtifactKey, StageArtifact};
pub(crate) use plan::ShardPlan;
pub use receipt::{UnitReceipt, WriterGrant};
pub use stage::{BuildPlan, ShardMap, UnitKind, UnitSpec};

/// Locks `m`, recovering the guard if a panicking holder poisoned it.
///
/// Bulk Build mutexes guard caches, queues, and slots whose contents stay structurally valid
/// at every unlock point, and a panicking task already fails its stage, so poisoning carries no
/// extra information.
pub(crate) fn lock_mutex<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
