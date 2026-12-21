//! Bulk Build and serving integration test suite.
//!
//! Covers the local driver and source-agnostic external-engine stage primitives,
//! publication, MIPS geometry, and filtered routing.

#[path = "../support/bulk_driver.rs"]
mod bulk_driver;
mod common;
mod complete;
mod distributed;
#[path = "../support/hook_backend.rs"]
mod hook_backend;
mod load;
mod mips;
mod parity;
mod routing;
