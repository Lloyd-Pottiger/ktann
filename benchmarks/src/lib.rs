//! Reproducible whole-system performance baselines for KTANN.

#![deny(unsafe_code)]

mod backend;
pub mod cli;
mod compare;
mod dataset;
mod metrics;
mod report;
mod resource;
mod routing;
mod runner;
mod scenario;

pub mod bridge;

#[path = "../../tests/support/oracle.rs"]
#[expect(
    dead_code,
    reason = "shared oracle also exposes integration-only filter helpers"
)]
mod oracle;
