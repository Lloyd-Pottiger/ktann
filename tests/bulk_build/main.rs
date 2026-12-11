//! Bulk Build and serving integration test suite.
//!
//! Covers segmented Input Snapshots, the local driver and the external-engine
//! stage primitives, publication, graph serving, MIPS geometry, and filtered
//! routing.

mod artifacts;
#[path = "../support/bulk_driver.rs"]
mod bulk_driver;
mod common;
mod complete;
mod distributed;
mod graphs;
mod load;
mod mips;
mod parity;
mod routing;
mod routing_verify;
