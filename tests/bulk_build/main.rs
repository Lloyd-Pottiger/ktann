//! Bulk Build and serving integration test suite.
//!
//! Covers segmented Input Snapshots, sharded collaborative Bulk Build execution,
//! publication, reclamation, graph serving, MIPS geometry, and filtered routing.

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod artifacts;
mod serving;
