//! Caller-visible values, validation, configuration, and errors.
//!
//! The types in this module are independent of any storage backend. Values
//! which depend on a Logical Index's immutable configuration expose explicit
//! validation methods so callers can reject an operation before opening a
//! storage transaction.

mod bulk;
mod config;
mod error;
mod identifiers;
mod index;
mod operation;
mod record;
mod schema;
mod search;
mod verify;

pub use bulk::{
    BulkBuildJob, BulkBuildOptions, BulkBuildReport, BulkBuildStatus, BulkWorkerOptions, UnitOutput,
};
pub(crate) use config::MAX_DIMENSION;
pub use config::{IndexConfig, RuntimeConfig};
pub use error::{Error, ErrorKind, Result};
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use identifiers::TreeId;
#[cfg(not(feature = "test-support"))]
pub(crate) use identifiers::TreeId;
pub use identifiers::{FieldId, IndexName, LogicalIndexId, PartitionKey};
pub use index::Index;
pub use operation::{
    GetOptions, Mutation, MutationOutcome, OperationOptions, UpsertResult, validate_mutations,
};
pub(crate) use operation::{validate_id, validate_ids};
pub use record::{PayloadProjection, Record, StoredRecord};
pub use schema::{CompareOp, DataType, FieldSchema, Metric, Predicate, Value};
pub(crate) use search::{MAX_K, MAX_VISITED_PARTITIONS};
pub use search::{
    SearchBudgetExhaustion, SearchBudgetUsage, SearchBudgets, SearchHit, SearchOptions,
    SearchOutcome, SearchRequest,
};
pub use verify::{
    VerifyIssue, VerifyIssueKind, VerifyMode, VerifyObjectCounts, VerifyOptions,
    VerifyPartitionStateCounts, VerifyReport, VerifyTopology,
};

pub(crate) use record::{MAX_PAYLOAD_BYTES, MAX_RECORD_ID_BYTES};
#[cfg(test)]
pub(crate) use schema::typed_order;
pub(crate) use schema::{MAX_FIELDS, MAX_STRING_BYTES};
