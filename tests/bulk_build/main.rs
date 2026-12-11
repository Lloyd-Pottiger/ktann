//! Bulk Build and serving integration test suite.
//!
//! Covers segmented Input Snapshots, sharded single-worker Bulk Build execution,
//! publication, reclamation, graph serving, MIPS geometry, and filtered routing.

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod artifacts;
mod common;
mod complete;
mod graphs;
mod load;
mod mips;
mod parity;
mod routing;
mod routing_verify;
