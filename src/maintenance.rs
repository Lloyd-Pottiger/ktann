//! Foreground routing and searchable split and merge state machines.
//!
//! This module owns record routing, exact foreground membership changes,
//! binary K-means tree shape, and the persistent split/merge state machines
//! (design `maintenance.md`). `routing` implements state-aware descent from a
//! tree root to one write-accepting Leaf Partition with observed-parent and
//! root-slot validation, plus lazy empty-root tree creation. `mutation`
//! orchestrates public insert, replacement upsert, delete, and atomic batches
//! over the storage module's typed membership operations with whole-operation
//! retries. `training` implements the deterministic binary K-means split
//! training (ADR 0015) whose target centroids the split state machine
//! publishes. `drain` holds the two-phase bounded drain batch machinery both
//! state machines share. `split` drives the bounded expose-then-drain split
//! state machine (ADR 0014) that `routing` routes through; `merge` drives the
//! bounded reselect-then-drain merge state machine (ADR 0008), extending the
//! same rules to `Merging`.

pub(crate) mod drain;
pub(crate) mod fixup;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod graph_topology;
#[cfg(not(feature = "test-support"))]
#[expect(
    dead_code,
    reason = "graph_topology::advance is exposed for integration tests under feature = \"test-support\""
)]
pub(crate) mod graph_topology;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod merge;
#[cfg(not(feature = "test-support"))]
#[expect(
    dead_code,
    reason = "step-level merge helpers are exposed for integration tests under feature = \"test-support\""
)]
pub(crate) mod merge;
pub(crate) mod mutation;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod routing;
#[cfg(not(feature = "test-support"))]
#[expect(
    dead_code,
    reason = "Route inspection accessors are exposed for integration tests under feature = \"test-support\""
)]
pub(crate) mod routing;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod split;
#[cfg(not(feature = "test-support"))]
#[expect(
    dead_code,
    unused_imports,
    reason = "step-level split helpers are exposed for integration tests under feature = \"test-support\""
)]
pub(crate) mod split;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod training;
#[cfg(not(feature = "test-support"))]
pub(crate) mod training;
