//! Reproducible whole-system performance baselines for KTANN.
//!
//! Report comparison and routing summaries build without a Backend adapter;
//! scenario execution and the VectorDBBench bridge require the `rocksdb` or
//! `foundationdb` feature (which imply the internal `backend` feature).

#![deny(unsafe_code)]

#[cfg(feature = "backend")]
mod backend;
pub mod cli;
mod compare;
#[cfg(feature = "backend")]
mod dataset;
#[cfg(feature = "backend")]
mod metrics;
mod report;
#[cfg(feature = "backend")]
mod resource;
mod routing;
#[cfg(feature = "backend")]
mod runner;
#[cfg(feature = "backend")]
mod scenario;

#[cfg(feature = "backend")]
pub mod bridge;

#[cfg(feature = "backend")]
#[path = "../../tests/support/oracle.rs"]
#[expect(
    dead_code,
    reason = "shared oracle also exposes integration-only filter helpers"
)]
mod oracle;
