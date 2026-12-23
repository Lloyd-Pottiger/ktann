//! Runtime operations integration test suite.
//!
//! Covers concurrent workload interleaving, background Fixup scheduling,
//! persistent MaintenanceHint recovery, and indexes dropped by another Runtime.
//! Process-global metrics/tracing audits live in `tests/observability.rs` so
//! concurrent runtime tests cannot perturb the global recorder.

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod concurrency;
mod maintenance_scheduling;
mod remote_drop;
