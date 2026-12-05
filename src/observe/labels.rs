//! Bounded label values: the documented allowlist of design
//! `runtime-operations.md` section 5 as closed enums, under the redaction
//! policy of [`crate::observe`].
//!
//! Every metric label value and bounded trace field is a `&'static str`
//! produced here; no constructor in this module accepts caller data.

use crate::api::{ErrorKind, VerifyIssueKind};
use crate::search::cache::PartitionKind;

/// The metric label keys used across the `ktann.*` namespace.
pub(crate) mod key {
    /// One observed operation.
    pub(crate) const OPERATION: &str = "operation";
    /// The outcome of one operation, report, or commit.
    pub(crate) const OUTCOME: &str = "outcome";
    /// One Search Budget dimension.
    pub(crate) const DIMENSION: &str = "dimension";
    /// One measured search stage.
    pub(crate) const STAGE: &str = "stage";
    /// The Partition Cache level.
    pub(crate) const LEVEL: &str = "level";
    /// The bounded result of one cache access.
    pub(crate) const RESULT: &str = "result";
    /// The Fixup state machine or verification issue kind.
    pub(crate) const KIND: &str = "kind";
}

/// Verifies at compile time that every element of a dense variant list maps
/// back to its exact ordinal slot.
macro_rules! assert_dense_all {
    ($all:expr, $index_fn:expr) => {
        const _: () = {
            let all = $all;
            let mut i = 0;
            while i < all.len() {
                assert!($index_fn(all[i]) == i);
                i += 1;
            }
        };
    };
}

/// One measured search stage (key `stage`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SearchStage {
    /// Tree Key enumeration, tree traversal, and RaBitQ candidate selection.
    ApproximateSelection,
    /// Original Vector Record loading and exact-distance reranking.
    ExactReranking,
}

impl SearchStage {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 2] = [Self::ApproximateSelection, Self::ExactReranking];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Returns the bounded metric label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ApproximateSelection => "approximate_selection",
            Self::ExactReranking => "exact_reranking",
        }
    }
}

assert_dense_all!(SearchStage::ALL, SearchStage::index);

/// Disjoint phases of one foreground mutation attempt.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MutationStage {
    /// Snapshot routing and update-protected route validation.
    Routing,
    /// Existing Location reads and advisory membership prefetch.
    Prefetch,
    /// Input-order membership construction, buffered writes and discoveries.
    Apply,
}

impl MutationStage {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 3] = [Self::Routing, Self::Prefetch, Self::Apply];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Returns the bounded metric label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Routing => "routing",
            Self::Prefetch => "prefetch",
            Self::Apply => "apply",
        }
    }
}

assert_dense_all!(MutationStage::ALL, MutationStage::index);

/// One observed foreground operation or maintenance write step (key
/// `operation`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Operation {
    /// `Runtime::create_index`.
    CreateIndex,
    /// Bulk Build lifecycle operation.
    AbortBulkBuild,
    /// Bulk Build lifecycle operation.
    BulkBuildStatus,
    /// Bulk Build lifecycle operation.
    OpenBulkBuild,
    /// Bulk Build lifecycle operation.
    StartBulkBuild,
    /// Durable preparation and loading.
    RunBulkBuild,
    /// Sealed validation and atomic publication.
    PublishBulkBuild,
    /// Reclaim build-owned files.
    CleanupBulkBuild,
    /// `Runtime::open_index`.
    OpenIndex,
    /// `Runtime::drop_index`.
    DropIndex,
    /// `Index::insert`.
    Insert,
    /// `Index::upsert`.
    Upsert,
    /// `Index::delete`.
    Delete,
    /// `Index::batch_mutate`.
    BatchMutate,
    /// `Index::get`.
    Get,
    /// `Index::batch_get`.
    BatchGet,
    /// `Index::search`.
    Search,
    /// `Index::verify`.
    Verify,
    /// One split Fixup write step.
    SplitFixup,
    /// One merge Fixup write step.
    MergeFixup,
}

impl Operation {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 20] = [
        Self::CreateIndex,
        Self::AbortBulkBuild,
        Self::BulkBuildStatus,
        Self::OpenBulkBuild,
        Self::StartBulkBuild,
        Self::RunBulkBuild,
        Self::PublishBulkBuild,
        Self::CleanupBulkBuild,
        Self::OpenIndex,
        Self::DropIndex,
        Self::Insert,
        Self::Upsert,
        Self::Delete,
        Self::BatchMutate,
        Self::Get,
        Self::BatchGet,
        Self::Search,
        Self::Verify,
        Self::SplitFixup,
        Self::MergeFixup,
    ];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CreateIndex => "create_index",
            Self::AbortBulkBuild => "abort_bulk_build",
            Self::BulkBuildStatus => "bulk_build_status",
            Self::OpenBulkBuild => "open_bulk_build",
            Self::StartBulkBuild => "start_bulk_build",
            Self::RunBulkBuild => "run_bulk_build",
            Self::PublishBulkBuild => "publish_bulk_build",
            Self::CleanupBulkBuild => "cleanup_bulk_build",
            Self::OpenIndex => "open_index",
            Self::DropIndex => "drop_index",
            Self::Insert => "insert",
            Self::Upsert => "upsert",
            Self::Delete => "delete",
            Self::BatchMutate => "batch_mutate",
            Self::Get => "get",
            Self::BatchGet => "batch_get",
            Self::Search => "search",
            Self::Verify => "verify",
            Self::SplitFixup => "split_fixup",
            Self::MergeFixup => "merge_fixup",
        }
    }
}

assert_dense_all!(Operation::ALL, Operation::index);

/// The terminal result of one whole write attempt (key `outcome`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WriteAttemptOutcome {
    /// The native commit completed successfully.
    Committed,
    /// The attempt definitely aborted and may be retried whole.
    RetryableAbort,
    /// The native commit outcome is unknown and must not be retried blindly.
    CommitOutcomeUnknown,
    /// The attempt ended with another terminal error.
    Failed,
}

impl WriteAttemptOutcome {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 4] = [
        Self::Committed,
        Self::RetryableAbort,
        Self::CommitOutcomeUnknown,
        Self::Failed,
    ];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Classifies one completed whole attempt.
    pub(crate) fn from_result<T>(result: &crate::api::Result<T>) -> Self {
        match result {
            Ok(_) => Self::Committed,
            Err(error) => Self::from_error(error.kind()),
        }
    }

    /// Classifies one failed step or commit result.
    pub(crate) const fn from_error(kind: ErrorKind) -> Self {
        match kind {
            ErrorKind::RetryableAbort => Self::RetryableAbort,
            ErrorKind::CommitOutcomeUnknown => Self::CommitOutcomeUnknown,
            _ => Self::Failed,
        }
    }

    /// Returns the bounded metric label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Committed => "committed",
            Self::RetryableAbort => "retryable_abort",
            Self::CommitOutcomeUnknown => "commit_outcome_unknown",
            Self::Failed => "failed",
        }
    }
}

assert_dense_all!(WriteAttemptOutcome::ALL, WriteAttemptOutcome::index);

/// The outcome of one operation (key `outcome`): success or the stable
/// [`ErrorKind`] category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OperationOutcome {
    /// The operation succeeded.
    Ok,
    /// The operation failed with the stable error category.
    Error(ErrorKind),
}

impl OperationOutcome {
    /// Every bounded outcome in canonical ordinal order.
    pub(crate) const ALL: [Self; 23] = [
        Self::Ok,
        Self::Error(ErrorKind::InvalidArgument),
        Self::Error(ErrorKind::IndexAlreadyExists),
        Self::Error(ErrorKind::IndexBuilding),
        Self::Error(ErrorKind::BulkBuildSuperseded),
        Self::Error(ErrorKind::BulkBuildBusy),
        Self::Error(ErrorKind::IndexNotFound),
        Self::Error(ErrorKind::IndexDropping),
        Self::Error(ErrorKind::RecordAlreadyExists),
        Self::Error(ErrorKind::UnsupportedFormat),
        Self::Error(ErrorKind::Unsupported),
        Self::Error(ErrorKind::TransactionTooLarge),
        Self::Error(ErrorKind::LimitExceeded),
        Self::Error(ErrorKind::ContentionExhausted),
        Self::Error(ErrorKind::RetryableAbort),
        Self::Error(ErrorKind::CommitOutcomeUnknown),
        Self::Error(ErrorKind::IdExhausted),
        Self::Error(ErrorKind::DeadlineExceeded),
        Self::Error(ErrorKind::Cancelled),
        Self::Error(ErrorKind::RuntimeClosed),
        Self::Error(ErrorKind::Backend),
        Self::Error(ErrorKind::Other),
        Self::Error(ErrorKind::Corruption),
    ];

    /// Returns the dense ordinal of this outcome in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Ok => 0,
            Self::Error(kind) => match kind {
                ErrorKind::InvalidArgument => 1,
                ErrorKind::IndexAlreadyExists => 2,
                ErrorKind::IndexBuilding => 3,
                ErrorKind::BulkBuildSuperseded => 4,
                ErrorKind::BulkBuildBusy => 5,
                ErrorKind::IndexNotFound => 6,
                ErrorKind::IndexDropping => 7,
                ErrorKind::RecordAlreadyExists => 8,
                ErrorKind::UnsupportedFormat => 9,
                ErrorKind::Unsupported => 10,
                ErrorKind::TransactionTooLarge => 11,
                ErrorKind::LimitExceeded => 12,
                ErrorKind::ContentionExhausted => 13,
                ErrorKind::RetryableAbort => 14,
                ErrorKind::CommitOutcomeUnknown => 15,
                ErrorKind::IdExhausted => 16,
                ErrorKind::DeadlineExceeded => 17,
                ErrorKind::Cancelled => 18,
                ErrorKind::RuntimeClosed => 19,
                ErrorKind::Backend => 20,
                ErrorKind::Other => 21,
                ErrorKind::Corruption => 22,
            },
        }
    }

    /// Classifies one operation result.
    pub(crate) fn from_result<T>(result: &crate::api::Result<T>) -> Self {
        match result {
            Ok(_) => Self::Ok,
            Err(error) => Self::Error(error.kind()),
        }
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error(kind) => error_kind(kind),
        }
    }
}

assert_dense_all!(OperationOutcome::ALL, OperationOutcome::index);

/// The bounded label value of one stable error category.
pub(crate) const fn error_kind(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::InvalidArgument => "invalid_argument",
        ErrorKind::IndexAlreadyExists => "index_already_exists",
        ErrorKind::IndexBuilding => "index_building",
        ErrorKind::BulkBuildSuperseded => "bulk_build_superseded",
        ErrorKind::BulkBuildBusy => "bulk_build_busy",
        ErrorKind::IndexNotFound => "index_not_found",
        ErrorKind::IndexDropping => "index_dropping",
        ErrorKind::RecordAlreadyExists => "record_already_exists",
        ErrorKind::UnsupportedFormat => "unsupported_format",
        ErrorKind::Unsupported => "unsupported",
        ErrorKind::TransactionTooLarge => "transaction_too_large",
        ErrorKind::LimitExceeded => "limit_exceeded",
        ErrorKind::ContentionExhausted => "contention_exhausted",
        ErrorKind::RetryableAbort => "retryable_abort",
        ErrorKind::CommitOutcomeUnknown => "commit_outcome_unknown",
        ErrorKind::IdExhausted => "id_exhausted",
        ErrorKind::DeadlineExceeded => "deadline_exceeded",
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::RuntimeClosed => "runtime_closed",
        ErrorKind::Backend => "backend",
        ErrorKind::Other => "other",
        ErrorKind::Corruption => "corruption",
    }
}

/// One Search Budget dimension (key `dimension`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BudgetDimension {
    /// Tree Keys decoded and checked from the directory.
    ScannedTreeKeys,
    /// Distinct partition bodies logically visited.
    VisitedPartitions,
    /// Vector Records read and exactly reranked.
    ExactRerankCandidates,
}

impl BudgetDimension {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 3] = [
        Self::ScannedTreeKeys,
        Self::VisitedPartitions,
        Self::ExactRerankCandidates,
    ];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ScannedTreeKeys => "scanned_tree_keys",
            Self::VisitedPartitions => "visited_partitions",
            Self::ExactRerankCandidates => "exact_rerank_candidates",
        }
    }
}

assert_dense_all!(BudgetDimension::ALL, BudgetDimension::index);

/// Every Partition Cache level in canonical ordinal order.
pub(crate) const ALL_CACHE_LEVELS: [PartitionKind; 4] = [
    PartitionKind::Leaf,
    PartitionKind::Internal,
    PartitionKind::Synopsis,
    PartitionKind::Record,
];

/// Returns the dense ordinal of one Partition Cache level in [`ALL_CACHE_LEVELS`].
pub(crate) const fn cache_level_index(kind: PartitionKind) -> usize {
    match kind {
        PartitionKind::Leaf => 0,
        PartitionKind::Internal => 1,
        PartitionKind::Synopsis => 2,
        PartitionKind::Record => 3,
    }
}

assert_dense_all!(ALL_CACHE_LEVELS, cache_level_index);

/// The bounded label value of one Partition Cache level (key `level`).
pub(crate) const fn cache_level(kind: PartitionKind) -> &'static str {
    match kind {
        PartitionKind::Leaf => "leaf",
        PartitionKind::Internal => "internal",
        PartitionKind::Synopsis => "synopsis",
        PartitionKind::Record => "record",
    }
}

/// The result of one Partition Cache lookup (key `result`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CacheLookupResult {
    /// The cached body matched the snapshot Header epoch.
    Hit,
    /// A cached older epoch was evicted and reported as a miss.
    StaleMiss,
    /// Nothing usable was cached, or a cached newer epoch missed without
    /// eviction.
    Miss,
}

impl CacheLookupResult {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 3] = [Self::Hit, Self::StaleMiss, Self::Miss];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::StaleMiss => "stale_miss",
            Self::Miss => "miss",
        }
    }
}

assert_dense_all!(CacheLookupResult::ALL, CacheLookupResult::index);

/// The result of one Partition Cache install (key `result`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CacheInstallResult {
    /// The body was published.
    Installed,
    /// The body exceeded the cache capacity and was skipped.
    SkippedOversized,
    /// A racing fill already published a newer epoch; the stale body was
    /// skipped.
    SkippedStale,
}

impl CacheInstallResult {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 3] = [Self::Installed, Self::SkippedOversized, Self::SkippedStale];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Installed => "installed",
            Self::SkippedOversized => "skipped_oversized",
            Self::SkippedStale => "skipped_stale",
        }
    }
}

assert_dense_all!(CacheInstallResult::ALL, CacheInstallResult::index);

/// One Fixup state machine (key `kind`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FixupKind {
    /// The split state machine.
    Split,
    /// The merge state machine.
    Merge,
}

impl FixupKind {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 2] = [Self::Split, Self::Merge];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Merge => "merge",
        }
    }
}

assert_dense_all!(FixupKind::ALL, FixupKind::index);

/// The result of one Fixup state-machine advance call (key `result`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FixupStepResult {
    /// The state machine found no work for the partition.
    Idle,
    /// A durable split or merge transition began.
    Began,
    /// Both split targets became exposed and draining began.
    Exposed,
    /// One structural drain transaction committed.
    Drained,
    /// The durable split or merge transition completed.
    Completed,
    /// A merging source currently has no legal target.
    Stalled,
    /// The advance call returned an error.
    Failed,
}

impl FixupStepResult {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 7] = [
        Self::Idle,
        Self::Began,
        Self::Exposed,
        Self::Drained,
        Self::Completed,
        Self::Stalled,
        Self::Failed,
    ];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Returns the bounded metric label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Began => "began",
            Self::Exposed => "exposed",
            Self::Drained => "drained",
            Self::Completed => "completed",
            Self::Stalled => "stalled",
            Self::Failed => "failed",
        }
    }
}

assert_dense_all!(FixupStepResult::ALL, FixupStepResult::index);

/// The outcome of offering one Fixup key (key `outcome`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FixupAdmission {
    /// The key took a queue slot.
    Enqueued,
    /// The key was already pending or running; the offer coalesced.
    Duplicate,
    /// The queue was full; the offer was dropped.
    Saturated,
}

impl FixupAdmission {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 3] = [Self::Enqueued, Self::Duplicate, Self::Saturated];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Enqueued => "enqueued",
            Self::Duplicate => "duplicate",
            Self::Saturated => "saturated",
        }
    }
}

assert_dense_all!(FixupAdmission::ALL, FixupAdmission::index);

/// The outcome of one Fixup execution (key `outcome`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FixupExecution {
    /// The partition reached a state with no work for either state machine.
    Settled,
    /// The partition is `Merging` with no legal target.
    Stalled,
    /// The step budget was consumed by successful progress and work was
    /// returned to the queue.
    Yielded,
    /// Execution stopped early because of an error, cancellation, or backend
    /// release.
    Retired,
}

impl FixupExecution {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 4] = [Self::Settled, Self::Stalled, Self::Yielded, Self::Retired];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::Stalled => "stalled",
            Self::Yielded => "yielded",
            Self::Retired => "retired",
        }
    }
}

assert_dense_all!(FixupExecution::ALL, FixupExecution::index);

/// The completeness outcome of one verification report (key `outcome`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VerifyCompletion {
    /// The full Logical Index was verified.
    Complete,
    /// A reached limit stopped the audit early.
    Incomplete,
}

impl VerifyCompletion {
    /// Every variant in declaration order.
    pub(crate) const ALL: [Self; 2] = [Self::Complete, Self::Incomplete];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The bounded label value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Incomplete => "incomplete",
        }
    }
}

assert_dense_all!(VerifyCompletion::ALL, VerifyCompletion::index);

/// Every verification issue kind in canonical ordinal order.
pub(crate) const ALL_VERIFY_ISSUES: [VerifyIssueKind; 6] = [
    VerifyIssueKind::InvalidEncoding,
    VerifyIssueKind::Reachability,
    VerifyIssueKind::Membership,
    VerifyIssueKind::CountMismatch,
    VerifyIssueKind::RecordProjectionMismatch,
    VerifyIssueKind::SynopsisNotConservative,
];

/// Returns the dense ordinal of one verification issue kind in
/// [`ALL_VERIFY_ISSUES`].
pub(crate) const fn verify_issue_index(kind: VerifyIssueKind) -> usize {
    match kind {
        VerifyIssueKind::InvalidEncoding => 0,
        VerifyIssueKind::Reachability => 1,
        VerifyIssueKind::Membership => 2,
        VerifyIssueKind::CountMismatch => 3,
        VerifyIssueKind::RecordProjectionMismatch => 4,
        VerifyIssueKind::SynopsisNotConservative => 5,
    }
}

assert_dense_all!(ALL_VERIFY_ISSUES, verify_issue_index);

/// The bounded label value of one verification issue kind (key `kind`).
pub(crate) const fn verify_issue(kind: VerifyIssueKind) -> &'static str {
    match kind {
        VerifyIssueKind::InvalidEncoding => "invalid_encoding",
        VerifyIssueKind::Reachability => "reachability",
        VerifyIssueKind::Membership => "membership",
        VerifyIssueKind::CountMismatch => "count_mismatch",
        VerifyIssueKind::RecordProjectionMismatch => "record_projection_mismatch",
        VerifyIssueKind::SynopsisNotConservative => "synopsis_not_conservative",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every label value is non-empty lowercase snake_case: bounded,
    /// exporter-safe, and free of caller data by shape.
    fn assert_bounded(values: &[&'static str]) {
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        for window in sorted.windows(2) {
            assert_ne!(window[0], window[1], "duplicate label value");
        }
        for value in values {
            assert!(!value.is_empty());
            assert!(
                value
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'_'),
                "label value {value:?} is not snake_case"
            );
        }
    }

    #[test]
    fn label_values_are_bounded_snake_case() {
        assert_bounded(&SearchStage::ALL.map(SearchStage::as_str));
        assert_bounded(&MutationStage::ALL.map(MutationStage::as_str));
        assert_bounded(&Operation::ALL.map(Operation::as_str));
        assert_bounded(&WriteAttemptOutcome::ALL.map(WriteAttemptOutcome::as_str));
        assert_bounded(&OperationOutcome::ALL.map(OperationOutcome::as_str));
        assert_bounded(&BudgetDimension::ALL.map(BudgetDimension::as_str));
        assert_bounded(&ALL_CACHE_LEVELS.map(cache_level));
        assert_bounded(&CacheLookupResult::ALL.map(CacheLookupResult::as_str));
        assert_bounded(&CacheInstallResult::ALL.map(CacheInstallResult::as_str));
        assert_bounded(&FixupKind::ALL.map(FixupKind::as_str));
        assert_bounded(&FixupStepResult::ALL.map(FixupStepResult::as_str));
        assert_bounded(&FixupAdmission::ALL.map(FixupAdmission::as_str));
        assert_bounded(&FixupExecution::ALL.map(FixupExecution::as_str));
        assert_bounded(&VerifyCompletion::ALL.map(VerifyCompletion::as_str));
        assert_bounded(&ALL_VERIFY_ISSUES.map(verify_issue));
    }

    #[test]
    fn outcome_classification_reads_the_error_kind() {
        let ok: crate::api::Result<()> = Ok(());
        assert_eq!(OperationOutcome::from_result(&ok), OperationOutcome::Ok);
        let err: crate::api::Result<()> = Err(crate::api::Error::new(ErrorKind::Corruption));
        assert_eq!(OperationOutcome::from_result(&err).as_str(), "corruption");
    }
}
