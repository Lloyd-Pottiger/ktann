//! Deterministic shard planning, bounded local shuffle storage, and Bulk Build stage primitives.
//!
//! Bulk Build runs as deterministic, source-agnostic stage primitives: a backend-free
//! [`BuildSpec`] drives the pure planning and scatter stages (single-driver
//! [`BuildSpec::plan_from_sample`] or distributed two-stage [`CoarsePlan`] / [`PlanBucket`],
//! plus scatter, summary merge, and shard-map derivation) synchronously into plain
//! concatenable row shuffles and compact barrier tokens ([`BuildPlan`], [`ScatterSummary`],
//! [`ShardMap`]), [`BulkBuildJob`](crate::api::BulkBuildJob) executes the two waves of fenced
//! Build Units ([`ShardUpper`] and plain location shuffles between waves), and publication
//! verifies the complete set of [`UnitReceipt`]s.

pub(crate) mod artifact;
pub(crate) mod clustering;
pub(crate) mod plan;
pub(crate) mod plan_two_stage;
pub(crate) mod receipt;
pub(crate) mod refine;
pub(crate) mod sharded;
pub(crate) mod spec;
pub(crate) mod spill;
pub(crate) mod stage;
#[cfg(test)]
mod test_support;

pub(crate) use plan::ShardPlan;
pub use plan_two_stage::{CoarsePlan, PlanBucket};
pub use receipt::{UnitReceipt, WriterGrant};
pub use spec::BuildSpec;
pub use stage::{BuildPlan, ScatterSummary, ShardMap, ShardUpper, UnitKind, UnitSpec};
