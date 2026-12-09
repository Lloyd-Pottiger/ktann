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

/// Declares a closed `#[repr(u8)]` metric label enum with dense `ALL`,
/// `index()`, `as_str()`, and a compile-time ordinal consistency check.
macro_rules! define_label_enum {
    (
        $(#[$enum_meta:meta])*
        pub(crate) enum $name:ident {
            $(
                $(#[$var_meta:meta])*
                $variant:ident => $label:literal,
            )+
        }
    ) => {
        $(#[$enum_meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub(crate) enum $name {
            $(
                $(#[$var_meta])*
                $variant,
            )+
        }

        impl $name {
            /// Every variant in declaration order.
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant,)+];

            /// Returns the dense ordinal of this variant in [`Self::ALL`].
            pub(crate) const fn index(self) -> usize {
                self as usize
            }

            /// Returns the bounded metric label value.
            pub(crate) const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }
        }

        assert_dense_all!($name::ALL, $name::index);
    };
}

define_label_enum! {
    /// One measured search stage (key `stage`).
    pub(crate) enum SearchStage {
        /// Tree Key enumeration, tree traversal, and RaBitQ candidate selection.
        ApproximateSelection => "approximate_selection",
        /// Original Vector Record loading and exact-distance reranking.
        ExactReranking => "exact_reranking",
    }
}

define_label_enum! {
    /// Disjoint phases of one foreground mutation attempt.
    pub(crate) enum MutationStage {
        /// Snapshot routing and update-protected route validation.
        Routing => "routing",
        /// Existing Location reads and advisory membership prefetch.
        Prefetch => "prefetch",
        /// Input-order membership construction, buffered writes and discoveries.
        Apply => "apply",
    }
}

define_label_enum! {
    /// One observed foreground operation or maintenance write step (key `operation`).
    ///
    /// Variants are grouped into three contiguous bands so foreground-only and
    /// write-only metric tables prebuild only reachable series:
    /// - `0..8`: read-only or wrapper foreground operations (`FOREGROUND` only)
    /// - `8..18`: mutating foreground operations (`FOREGROUND` and `WRITE`)
    /// - `18..21`: background maintenance write steps (`WRITE` only)
    pub(crate) enum Operation {
        /// Bulk Build lifecycle operation.
        AbortBulkBuild => "abort_bulk_build",
        /// Bulk Build lifecycle operation.
        BulkBuildStatus => "bulk_build_status",
        /// Bulk Build lifecycle operation.
        OpenBulkBuild => "open_bulk_build",
        /// `Runtime::open_index`.
        OpenIndex => "open_index",
        /// `Index::get`.
        Get => "get",
        /// `Index::batch_get`.
        BatchGet => "batch_get",
        /// `Index::search`.
        Search => "search",
        /// `Index::verify`.
        Verify => "verify",
        /// `Runtime::create_index`.
        CreateIndex => "create_index",
        /// Bulk Build lifecycle operation.
        StartBulkBuild => "start_bulk_build",
        /// Durable preparation and loading.
        RunBulkBuild => "run_bulk_build",
        /// Sealed validation and atomic publication.
        PublishBulkBuild => "publish_bulk_build",
        /// Reclaim build-owned files.
        CleanupBulkBuild => "cleanup_bulk_build",
        /// `Runtime::drop_index`.
        DropIndex => "drop_index",
        /// `Index::insert`.
        Insert => "insert",
        /// `Index::upsert`.
        Upsert => "upsert",
        /// `Index::delete`.
        Delete => "delete",
        /// `Index::batch_mutate`.
        BatchMutate => "batch_mutate",
        /// One split Fixup write step.
        SplitFixup => "split_fixup",
        /// One merge Fixup write step.
        MergeFixup => "merge_fixup",
        /// One asynchronous partition-local graph Fixup write step.
        GraphFixup => "graph_fixup",
    }
}

impl Operation {
    const WRITE_OFFSET: usize = Self::CreateIndex as usize;
    const FOREGROUND_LEN: usize = Self::SplitFixup as usize;

    /// Foreground operations emitted on `ktann.operation.*` and
    /// `ktann.foreground.*` series.
    pub(crate) const FOREGROUND: &'static [Self] = Self::ALL.split_at(Self::FOREGROUND_LEN).0;

    /// Mutating operations (foreground writes and background Fixups) emitted on
    /// `ktann.write.*` series.
    pub(crate) const WRITE: &'static [Self] = Self::ALL.split_at(Self::WRITE_OFFSET).1;

    /// Returns this operation's dense slot in [`Self::FOREGROUND`], or `None`
    /// for background-only Fixup steps.
    pub(crate) const fn foreground_index(self) -> Option<usize> {
        let index = self.index();
        if index < Self::FOREGROUND_LEN {
            Some(index)
        } else {
            None
        }
    }

    /// Returns this operation's dense slot in [`Self::WRITE`], or `None` for
    /// read-only foreground operations.
    pub(crate) const fn write_index(self) -> Option<usize> {
        self.index().checked_sub(Self::WRITE_OFFSET)
    }
}

const _: () = {
    let mut i = 0;
    while i < Operation::FOREGROUND.len() {
        assert!(matches!(Operation::FOREGROUND[i].foreground_index(), Some(idx) if idx == i));
        i += 1;
    }
    let mut j = Operation::FOREGROUND.len();
    while j < Operation::ALL.len() {
        assert!(Operation::ALL[j].foreground_index().is_none());
        j += 1;
    }
    let mut k = 0;
    while k < Operation::WRITE_OFFSET {
        assert!(Operation::ALL[k].write_index().is_none());
        k += 1;
    }
    let mut m = 0;
    while m < Operation::WRITE.len() {
        assert!(matches!(Operation::WRITE[m].write_index(), Some(idx) if idx == m));
        m += 1;
    }
};

define_label_enum! {
    /// The terminal result of one whole write attempt (key `outcome`).
    pub(crate) enum WriteAttemptOutcome {
        /// The native commit completed successfully.
        Committed => "committed",
        /// The attempt definitely aborted and may be retried whole.
        RetryableAbort => "retryable_abort",
        /// The native commit outcome is unknown and must not be retried blindly.
        CommitOutcomeUnknown => "commit_outcome_unknown",
        /// The attempt ended with another terminal error.
        Failed => "failed",
    }
}

impl WriteAttemptOutcome {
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
}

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

define_label_enum! {
    /// One Search Budget dimension (key `dimension`).
    pub(crate) enum BudgetDimension {
        /// Tree Keys decoded and checked from the directory.
        ScannedTreeKeys => "scanned_tree_keys",
        /// Distinct partition bodies logically visited.
        VisitedPartitions => "visited_partitions",
        /// Vector Records read and exactly reranked.
        ExactRerankCandidates => "exact_rerank_candidates",
    }
}

assert_dense_all!(PartitionKind::ALL, PartitionKind::index);

/// The bounded label value of one Partition Cache level (key `level`).
pub(crate) const fn cache_level(kind: PartitionKind) -> &'static str {
    match kind {
        PartitionKind::Leaf => "leaf",
        PartitionKind::Internal => "internal",
        PartitionKind::Synopsis => "synopsis",
        PartitionKind::Record => "record",
    }
}

define_label_enum! {
    /// The result of one Partition Cache lookup (key `result`).
    pub(crate) enum CacheLookupResult {
        /// The cached body matched the snapshot Header epoch.
        Hit => "hit",
        /// A cached older epoch was evicted and reported as a miss.
        StaleMiss => "stale_miss",
        /// Nothing usable was cached, or a cached newer epoch missed without eviction.
        Miss => "miss",
    }
}

define_label_enum! {
    /// The result of one Partition Cache install (key `result`).
    pub(crate) enum CacheInstallResult {
        /// The body was published.
        Installed => "installed",
        /// The body exceeded the cache capacity and was skipped.
        SkippedOversized => "skipped_oversized",
        /// A racing fill already published a newer epoch; the stale body was skipped.
        SkippedStale => "skipped_stale",
    }
}

define_label_enum! {
    /// One Fixup state machine (key `kind`).
    pub(crate) enum FixupKind {
        /// The split state machine.
        Split => "split",
        /// The merge state machine.
        Merge => "merge",
        /// Asynchronous partition-local graph build, rebuild, or drop.
        Graph => "graph",
    }
}

define_label_enum! {
    /// The result of one Fixup state-machine advance call (key `result`).
    pub(crate) enum FixupStepResult {
        /// The state machine found no work for the partition.
        Idle => "idle",
        /// A durable split or merge transition began.
        Began => "began",
        /// Both split targets became exposed and draining began.
        Exposed => "exposed",
        /// One structural drain transaction committed.
        Drained => "drained",
        /// The durable split or merge transition completed.
        Completed => "completed",
        /// A merging source currently has no legal target.
        Stalled => "stalled",
        /// The advance call returned an error.
        Failed => "failed",
    }
}

define_label_enum! {
    /// The outcome of offering one Fixup key (key `outcome`).
    pub(crate) enum FixupAdmission {
        /// The key took a queue slot.
        Enqueued => "enqueued",
        /// The key was already pending or running; the offer coalesced.
        Duplicate => "duplicate",
        /// The queue was full; the offer was dropped.
        Saturated => "saturated",
    }
}

define_label_enum! {
    /// The outcome of one Fixup execution (key `outcome`).
    pub(crate) enum FixupExecution {
        /// The partition reached a state with no work for either state machine.
        Settled => "settled",
        /// The partition is `Merging` with no legal target.
        Stalled => "stalled",
        /// The step budget was consumed by successful progress and work was returned to the queue.
        Yielded => "yielded",
        /// Execution stopped early because of an error, cancellation, or backend release.
        Retired => "retired",
    }
}

define_label_enum! {
    /// The completeness outcome of one verification report (key `outcome`).
    pub(crate) enum VerifyCompletion {
        /// The full Logical Index was verified.
        Complete => "complete",
        /// A reached limit stopped the audit early.
        Incomplete => "incomplete",
    }
}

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

    fn assert_enum_bounded<T: Copy>(all: &[T], as_str: fn(T) -> &'static str) {
        let values: Vec<&'static str> = all.iter().copied().map(as_str).collect();
        assert_bounded(&values);
    }

    #[test]
    fn label_values_are_bounded_snake_case() {
        assert_enum_bounded(SearchStage::ALL, SearchStage::as_str);
        assert_enum_bounded(MutationStage::ALL, MutationStage::as_str);
        assert_enum_bounded(Operation::ALL, Operation::as_str);
        assert_enum_bounded(WriteAttemptOutcome::ALL, WriteAttemptOutcome::as_str);
        assert_enum_bounded(&OperationOutcome::ALL, OperationOutcome::as_str);
        assert_enum_bounded(BudgetDimension::ALL, BudgetDimension::as_str);
        assert_enum_bounded(&PartitionKind::ALL, cache_level);
        assert_enum_bounded(CacheLookupResult::ALL, CacheLookupResult::as_str);
        assert_enum_bounded(CacheInstallResult::ALL, CacheInstallResult::as_str);
        assert_enum_bounded(FixupKind::ALL, FixupKind::as_str);
        assert_enum_bounded(FixupStepResult::ALL, FixupStepResult::as_str);
        assert_enum_bounded(FixupAdmission::ALL, FixupAdmission::as_str);
        assert_enum_bounded(FixupExecution::ALL, FixupExecution::as_str);
        assert_enum_bounded(VerifyCompletion::ALL, VerifyCompletion::as_str);
        assert_enum_bounded(&ALL_VERIFY_ISSUES, verify_issue);
    }

    #[test]
    fn outcome_classification_reads_the_error_kind() {
        let ok: crate::api::Result<()> = Ok(());
        assert_eq!(OperationOutcome::from_result(&ok), OperationOutcome::Ok);
        let err: crate::api::Result<()> = Err(crate::api::Error::new(ErrorKind::Corruption));
        assert_eq!(OperationOutcome::from_result(&err).as_str(), "corruption");
    }
}
