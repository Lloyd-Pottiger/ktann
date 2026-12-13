//! Bulk Build and serving integration test suite.
//!
//! Covers the local driver and source-agnostic external-engine stage primitives,
//! publication, graph serving, MIPS geometry, and filtered routing.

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
