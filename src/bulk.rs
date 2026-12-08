//! Segmented input snapshots, deterministic shard planning, and bounded bulk construction.
//!
//! Input snapshots remain caller owned. Bulk Build execution streams input segments
//! directly into sharded leaf construction, intra-shard flat balanced Lloyd refinement,
//! and backend KV batches.

pub(crate) mod clustering;
pub(crate) mod digest;
pub(crate) mod files;
pub(crate) mod graphs;
mod input;
pub(crate) mod plan;
pub(crate) mod sharded;

pub(crate) use digest::LtHash;
pub use files::{INPUT_MANIFEST_BYTES, InputManifest};
pub use input::{InputReader, InputSnapshot, InputSnapshotWriter};
pub(crate) use plan::ShardPlan;

/// Locks `m`, recovering the guard if a panicking holder poisoned it.
///
/// Bulk Build mutexes guard caches, queues, and slots whose contents stay structurally valid
/// at every unlock point, and a panicking task already fails its stage, so poisoning carries no
/// extra information.
pub(crate) fn lock_mutex<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
