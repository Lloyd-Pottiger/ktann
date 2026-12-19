//! Deterministic shard planning, bounded local shuffle storage, and Bulk Build stage primitives.
//!
//! Bulk Build runs as deterministic, source-agnostic stage primitives: a backend-free
//! [`BuildSpec`] drives the pure planning and scatter stages (single-driver
//! [`BuildSpec::plan_from_sample`] or distributed two-stage [`CoarsePlan`] / [`PlanBucket`],
//! plus scatter, summary merge, and shard-map derivation) synchronously into plain
//! concatenable row shuffles and compact barrier tokens ([`BuildPlan`], [`ScatterSummary`],
//! [`ShardMap`]), [`BulkBuildJob`](crate::api::BulkBuildJob) executes the two waves of fenced
//! Build Units ([`ShardUpper`] and plain location shuffles between waves), and publication
//! verifies the complete set of [`UnitReceipt`]s.

pub(crate) mod artifact;
pub(crate) mod clustering;
pub(crate) mod plan;
pub(crate) mod plan_two_stage;
pub(crate) mod receipt;
pub(crate) mod refine;
pub(crate) mod sharded;
pub(crate) mod spec;
pub(crate) mod spill;
pub(crate) mod stage;

pub(crate) use plan::ShardPlan;
pub use plan_two_stage::{CoarsePlan, PlanBucket};
pub use receipt::{UnitReceipt, WriterGrant};
pub use spec::BuildSpec;
pub use stage::{BuildPlan, ScatterSummary, ShardMap, ShardUpper, UnitKind, UnitSpec};

/// Locks `m`, recovering the guard if a panicking holder poisoned it.
///
/// Bulk Build mutexes guard caches, queues, and slots whose contents stay structurally valid
/// at every unlock point, and a panicking task already fails its stage, so poisoning carries no
/// extra information.
pub(crate) fn lock_mutex<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Acquires a shared read guard on `l`, recovering if a panicking holder poisoned it.
pub(crate) fn read_rwlock<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Acquires an exclusive write guard on `l`, recovering if a panicking holder poisoned it.
pub(crate) fn write_rwlock<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Returns a [`crate::api::ErrorKind::Corruption`] error for Bulk Build modules.
pub(crate) fn corrupt() -> crate::api::Error {
    crate::api::Error::new(crate::api::ErrorKind::Corruption)
}

/// Returns a [`crate::api::ErrorKind::InvalidArgument`] error for Bulk Build modules.
pub(crate) fn invalid() -> crate::api::Error {
    crate::api::Error::invalid_argument()
}
