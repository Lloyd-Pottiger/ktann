//! Backend transaction contract, logical codecs, and typed storage operations.
//!
//! This module owns raw Logical Keys and persistent values. Algorithms access
//! index storage through typed operations. The [`keys`] submodule defines the
//! Logical Key namespace and canonical Tree Key codec; [`values`] encodes and
//! decodes persistent values; [`backend`] defines the backend-neutral
//! transactional KV contract; and [`topology`] implements atomic partition
//! transitions and entry moves (ADR 0014).

pub mod backend;
pub mod graph_transitions;
pub mod keys;
pub(crate) mod maintenance_hints;
pub mod membership;
mod operations;
#[cfg(test)]
pub(crate) mod test_support;
pub mod topology;
mod tree_key;
pub mod tree_manifest;
pub mod values;

pub use backend::TransactionSize;
pub(crate) use keys::{PartitionMetaKey, PartitionMetaKind};
pub use operations::{
    LogicalRange, LogicalScanCursor, LogicalScanItem, LogicalScanPage, MutationBuilder,
    ReadLogicalTxn, RecordGroupRead, WriteLogicalTxn,
};
pub(crate) use operations::{LogicalReader, mutation_affected_bytes};

/// Shared format of index storage and bulk artifacts emitted and accepted by this build.
pub const FORMAT_VERSION: u16 = 1;
