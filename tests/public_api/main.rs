//! Public API integration test suite.
//!
//! Covers request/config validation, index lifecycle, reads, mutations, retries,
//! bounded search, and read-only verification through the public `ktann` surface.

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod api_contract;
mod lifecycle;
mod mutations;
mod reads;
mod search;
mod verify;
mod write_retries;
