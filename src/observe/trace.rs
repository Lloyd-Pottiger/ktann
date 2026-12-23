//! Span and event construction under the redaction policy of
//! [`crate::observe`].
//!
//! Spans and events carry only Logical Index IDs, Tree IDs, Partition Keys,
//! bounded label strings from [`super::labels`], counts, and
//! error kinds. Error sources are never recorded: an adapter-native source
//! may embed backend-internal strings, so events record only the stable
//! [`ErrorKind`].

use tracing::Span;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, TreeId};

use super::labels::{FixupKind, Operation, error_kind};

/// One foreground operation span: the operation label and, when the caller
/// knows it, the Logical Index ID.
pub(crate) fn operation_span(operation: Operation, index: Option<LogicalIndexId>) -> Span {
    tracing::debug_span!(
        "ktann.operation",
        operation = operation.as_str(),
        logical_index_id = index.map(LogicalIndexId::get),
    )
}

/// One Fixup execution span: the rediscovery identity (`LogicalIndexId`,
/// `TreeId`, `PartitionKey`), never the raw Tree Key.
pub(crate) fn fixup_span(index: LogicalIndexId, partition: PartitionKey, tree_id: TreeId) -> Span {
    tracing::debug_span!(
        "ktann.fixup",
        logical_index_id = index.get(),
        partition_key = partition.get(),
        tree_id = tree_id.get(),
        kind = tracing::field::Empty,
    )
}

/// Emits the levelled completion event for one failed operation.
///
/// Corruption is an operator-visible integrity failure and logs at ERROR; a
/// commit of unknown outcome requires the documented recovery protocol and
/// logs at WARN; every other failure is an ordinary operation result at
/// DEBUG. Only the stable error kind is recorded.
pub(crate) fn operation_failed(operation: Operation, error: &Error) {
    let kind = error_kind(error.kind());
    match error.kind() {
        ErrorKind::Corruption => {
            tracing::error!(
                operation = operation.as_str(),
                error_kind = kind,
                "ktann.operation failed"
            );
        }
        ErrorKind::CommitOutcomeUnknown => {
            tracing::warn!(
                operation = operation.as_str(),
                error_kind = kind,
                "ktann.operation failed"
            );
        }
        _ => {
            tracing::debug!(
                operation = operation.as_str(),
                error_kind = kind,
                "ktann.operation failed"
            );
        }
    }
}

/// Emits one whole-attempt retry event before the backoff wait.
pub(crate) fn write_retrying(operation: Operation, attempt: u32) {
    tracing::debug!(operation = operation.as_str(), attempt, "ktann.write retry");
}

/// Records the state machine a Fixup execution resolved to.
pub(crate) fn fixup_kind(span: &Span, kind: FixupKind) {
    span.record("kind", kind.as_str());
}

/// Emits the ERROR event of maintenance work stopped by corruption, matching
/// foreground [`operation_failed`].
///
/// `partition` is the hinted partition that does not decode or whose Fixup hit
/// the corruption, `None` when a whole hint page or confirmation batch failed.
pub(crate) fn fixup_corruption(index: LogicalIndexId, partition: Option<(TreeId, PartitionKey)>) {
    tracing::error!(
        logical_index_id = index.get(),
        tree_id = partition.map(|(tree_id, _)| tree_id.get()),
        partition_key = partition.map(|(_, partition)| partition.get()),
        error_kind = error_kind(ErrorKind::Corruption),
        "ktann.fixup failed"
    );
}

/// Emits a structured warning when persistent-hint recovery backoff saturates
/// for an index while continuing capped low-frequency retries.
pub(crate) fn fixup_recovery_backoff_saturated(
    index: LogicalIndexId,
    kind: ErrorKind,
    attempt: u32,
) {
    tracing::warn!(
        logical_index_id = index.get(),
        error_kind = error_kind(kind),
        attempt,
        "ktann.fixup recovery backoff saturated; continuing capped retries"
    );
}
