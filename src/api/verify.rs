//! Bounded read-only verification request and report values.

use std::collections::BTreeMap;
use std::fmt;

use bytes::Bytes;

use super::{Error, LogicalIndexId, MAX_RECORD_ID_BYTES, PartitionKey, Result, TreeId};
use crate::runtime::verify::records::RecordConservation;
use crate::runtime::verify::shard;
use crate::runtime::verify::topology::TopologyConservation;

const DEFAULT_ISSUES: usize = 100;
pub(crate) const MAX_ISSUES: usize = 10_000;
const DEFAULT_OBJECTS: u64 = 1_000_000;
const DEFAULT_MEMORY_BYTES: u64 = 64 * 1_024 * 1_024;
const MAX_MEMORY_BYTES: u64 = 1_024 * 1_024 * 1_024;

/// Snapshot consistency mode for a verification audit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum VerifyMode {
    /// Audits one single backend read snapshot end to end.
    ///
    /// Safe alongside concurrent Foreground Mutations and Structure
    /// Maintenance. Fails closed on snapshot expiry, deadline, or cancellation
    /// without returning a cross-snapshot conclusion.
    #[default]
    SingleSnapshot,
    /// Renews the read snapshot proactively at scan-page boundaries.
    ///
    /// Re-validates the Active Index Manifest on each renewal so large
    /// full-index and single-tree audits complete on short-snapshot backends
    /// such as FoundationDB when writes are paused or against a read-only or
    /// restored cluster. Assumes no concurrent mutations; concurrent writes or
    /// maintenance may produce transient false positives.
    Quiescent,
}

/// Resource limits for one read-only verification.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VerifyOptions {
    issue_limit: usize,
    object_limit: u64,
    memory_limit_bytes: u64,
    mode: VerifyMode,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            issue_limit: DEFAULT_ISSUES,
            object_limit: DEFAULT_OBJECTS,
            memory_limit_bytes: DEFAULT_MEMORY_BYTES,
            mode: VerifyMode::default(),
        }
    }
}

impl VerifyOptions {
    /// Sets the independent positive issue limit.
    pub fn with_issue_limit(mut self, limit: usize) -> Result<Self> {
        self.issue_limit = limit;
        self.validate()?;
        Ok(self)
    }

    /// Sets the independent positive visited logical-object limit.
    pub fn with_object_limit(mut self, limit: u64) -> Result<Self> {
        self.object_limit = limit;
        self.validate()?;
        Ok(self)
    }

    /// Sets the independent positive resident-memory limit.
    pub fn with_memory_limit_bytes(mut self, limit: u64) -> Result<Self> {
        self.memory_limit_bytes = limit;
        self.validate()?;
        Ok(self)
    }

    /// Sets the snapshot consistency mode for full-index and single-tree audits.
    #[must_use]
    pub const fn with_mode(mut self, mode: VerifyMode) -> Self {
        self.mode = mode;
        self
    }

    /// Validates all hard safety limits.
    pub fn validate(&self) -> Result<()> {
        if self.issue_limit == 0
            || self.issue_limit > MAX_ISSUES
            || self.object_limit == 0
            || self.memory_limit_bytes == 0
            || self.memory_limit_bytes > MAX_MEMORY_BYTES
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Returns the maximum number of reported issues.
    #[must_use]
    pub const fn issue_limit(&self) -> usize {
        self.issue_limit
    }

    /// Returns the maximum visited logical-object count.
    #[must_use]
    pub const fn object_limit(&self) -> u64 {
        self.object_limit
    }

    /// Returns the maximum resident-memory byte count.
    #[must_use]
    pub const fn memory_limit_bytes(&self) -> u64 {
        self.memory_limit_bytes
    }

    /// Returns the snapshot consistency mode.
    #[must_use]
    pub const fn mode(&self) -> VerifyMode {
        self.mode
    }
}

/// A stable coarse verification issue category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VerifyIssueKind {
    /// Persistent bytes are malformed, noncanonical, or unsupported here.
    InvalidEncoding,
    /// A reachable object is missing or an unreachable object exists.
    Reachability,
    /// A child or Leaf Entry has invalid or duplicate membership.
    Membership,
    /// A stored exact count disagrees with its logical entries.
    CountMismatch,
    /// Vector Record, Record Location, and Leaf Entry projections disagree.
    RecordProjectionMismatch,
}

/// Safe verification identifiers for one issue.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub struct VerifyIssue {
    /// Stable coarse issue category.
    pub kind: VerifyIssueKind,
    /// Logical Index ID containing the issue.
    pub logical_index_id: LogicalIndexId,
    /// Stable hash of the Tree Key, never the raw Tree Key.
    pub tree_key_hash: [u8; 32],
    /// Partition Key containing or referencing the issue; `None` when the
    /// issue is not attributable to one partition.
    pub partition_key: Option<PartitionKey>,
    /// Optional opaque Record ID for programmatic correlation.
    pub record_id: Option<Bytes>,
}

impl fmt::Debug for VerifyIssue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyIssue")
            .field("kind", &self.kind)
            .field("logical_index_id", &self.logical_index_id)
            .field("tree_key_hash", &self.tree_key_hash)
            .field("partition_key", &self.partition_key)
            .field("record_id", &self.record_id.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// Decoded logical-object counts observed by verification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct VerifyObjectCounts {
    /// Total decoded logical objects charged to the object limit.
    pub total: u64,
    /// Vector Records decoded.
    pub vector_records: u64,
    /// Record Locations decoded.
    pub record_locations: u64,
    /// Internal and Leaf Entries decoded.
    pub entries: u64,
}

/// Verified Partition Header counts grouped by persistent state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct VerifyPartitionStateCounts {
    /// Ready partitions.
    pub ready: u64,
    /// Receiving split targets.
    pub receiving_split: u64,
    /// Draining split source partitions.
    pub draining_split: u64,
}

/// Verified tree-shape facts observed from persistent directory and Headers.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct VerifyTopology {
    /// Tree Manifests decoded by the audit.
    pub trees: u64,
    /// Partition Headers decoded by the audit.
    pub partitions: u64,
    /// Highest observed partition level, or `None` for an empty Sharded Forest.
    pub max_level: Option<u32>,
    /// Partition Header counts keyed by their positive tree level.
    pub partitions_by_level: BTreeMap<u32, u64>,
    /// Exact Header entry-count sums keyed by tree level.
    pub entries_by_level: BTreeMap<u32, u64>,
    /// Largest exact Header entry count observed at each tree level.
    pub max_entries_by_level: BTreeMap<u32, u32>,
    /// Partition Header counts grouped by persistent state.
    pub partition_states: VerifyPartitionStateCounts,
    /// Partitions whose committed Header can advance Structure Maintenance.
    pub actionable_partitions: u64,
}

/// The bounded result of one read-only verification snapshot.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct VerifyReport {
    /// Whether the full Logical Index was verified before any limit was reached.
    pub complete: bool,
    /// Ordered bounded issues.
    pub issues: Vec<VerifyIssue>,
    /// Decoded logical-object counts.
    pub objects: VerifyObjectCounts,
    /// Verified tree-shape facts derived from authoritative persistent state.
    pub topology: VerifyTopology,
}

/// One disjoint keyspace slice audited by [`super::Index::verify_shard`].
///
/// Together, one [`Self::Metadata`] shard, a contiguous gapless partition of
/// [`Self::Records`] covering `[None, None)`, and a contiguous gapless
/// partition of [`Self::Partitions`] covering `[None, None)` audit every key
/// owned by a Logical Index. `Debug` redacts Record ID bounds.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum VerifyShardRange {
    /// Audits namespace and index allocators, Manifest (`0x00`), Tree
    /// Manifests (`0x03`), `TreeReverse` (`0x04`), `BuildState` (`0x06`) and
    /// `UnitAttempt` (`0x09`) absence, `MaintenanceHint`s (`0x08`), and
    /// unassigned key families.
    Metadata,
    /// Audits `RecordGroup` (`0x01`) for Record IDs in the half-open interval
    /// `[start, end)`.
    Records {
        /// Inclusive lower Record ID bound, or `None` for the family start.
        start: Option<Bytes>,
        /// Exclusive upper Record ID bound, or `None` for the family end.
        end: Option<Bytes>,
    },
    /// Audits `Partition` (`0x05`) merged with `LeafCounter` (`0x02`) for
    /// `(TreeId, PartitionKey)` pairs in the half-open interval `[start, end)`.
    Partitions {
        /// Inclusive lower `(TreeId, PartitionKey)` bound, or `None` for the
        /// family start.
        start: Option<(TreeId, PartitionKey)>,
        /// Exclusive upper `(TreeId, PartitionKey)` bound, or `None` for the
        /// family end.
        end: Option<(TreeId, PartitionKey)>,
    },
}

impl VerifyShardRange {
    /// Validates shard boundary framing and strict `start < end` ordering.
    ///
    /// # Errors
    ///
    /// Returns [`super::ErrorKind::InvalidArgument`] when a Record ID bound is
    /// empty or exceeds `MAX_RECORD_ID_BYTES`, or when `start >= end`.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Metadata => Ok(()),
            Self::Records { start, end } => {
                for bound in [start.as_ref(), end.as_ref()].into_iter().flatten() {
                    if bound.is_empty() || bound.len() > MAX_RECORD_ID_BYTES {
                        return Err(Error::invalid_argument());
                    }
                }
                if let (Some(s), Some(e)) = (start, end)
                    && s >= e
                {
                    return Err(Error::invalid_argument());
                }
                Ok(())
            }
            Self::Partitions { start, end } => {
                if let (Some(s), Some(e)) = (start, end)
                    && s >= e
                {
                    return Err(Error::invalid_argument());
                }
                Ok(())
            }
        }
    }

    /// Encodes this shard range into its canonical versioned, checksummed
    /// binary form for shipping across workers.
    ///
    /// # Errors
    ///
    /// Returns [`super::ErrorKind::InvalidArgument`] when the range fails
    /// [`Self::validate`].
    pub fn to_bytes(&self) -> Result<Bytes> {
        shard::encode_shard_range(self)
    }

    /// Decodes a shard range produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`super::ErrorKind::UnsupportedFormat`] on format version
    /// mismatch or [`super::ErrorKind::Corruption`] on malformed bytes or
    /// checksum failure.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        shard::decode_shard_range(bytes)
    }
}

impl fmt::Debug for VerifyShardRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metadata => formatter.write_str("VerifyShardRange::Metadata"),
            Self::Records { start, end } => formatter
                .debug_struct("VerifyShardRange::Records")
                .field("start", &start.as_ref().map(|_| "[REDACTED]"))
                .field("end", &end.as_ref().map(|_| "[REDACTED]"))
                .finish(),
            Self::Partitions { start, end } => formatter
                .debug_struct("VerifyShardRange::Partitions")
                .field("start", start)
                .field("end", end)
                .finish(),
        }
    }
}

/// Compact, serializable output of one [`super::Index::verify_shard`] worker.
///
/// Carries shard-local counts, topology totals, bounded redacted issues, and
/// fixed-size commutative `u128` conservation digests reduced by
/// [`merge_verify_shards`].
#[derive(Clone, Eq, PartialEq)]
pub struct VerifyShardSummary {
    logical_index_id: LogicalIndexId,
    manifest_digest: [u8; 32],
    range: VerifyShardRange,
    complete: bool,
    issues: Vec<VerifyIssue>,
    objects: VerifyObjectCounts,
    topology: VerifyTopology,
    records: RecordConservation,
    topology_conservation: TopologyConservation,
    key_allocator_high_water: Option<u64>,
}

impl VerifyShardSummary {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor packs validated shard outputs without exposing private conservation types"
    )]
    pub(crate) fn from_parts(
        logical_index_id: LogicalIndexId,
        manifest_digest: [u8; 32],
        range: VerifyShardRange,
        complete: bool,
        issues: Vec<VerifyIssue>,
        objects: VerifyObjectCounts,
        topology: VerifyTopology,
        records: RecordConservation,
        topology_conservation: TopologyConservation,
        key_allocator_high_water: Option<u64>,
    ) -> Self {
        Self {
            logical_index_id,
            manifest_digest,
            range,
            complete,
            issues,
            objects,
            topology,
            records,
            topology_conservation,
            key_allocator_high_water,
        }
    }

    /// Returns the audited Logical Index ID.
    #[must_use]
    pub const fn logical_index_id(&self) -> LogicalIndexId {
        self.logical_index_id
    }

    /// Returns the audited keyspace shard range.
    #[must_use]
    pub const fn range(&self) -> &VerifyShardRange {
        &self.range
    }

    /// Returns whether this shard finished without reaching any resource limit.
    #[must_use]
    pub const fn complete(&self) -> bool {
        self.complete
    }

    /// Returns shard-local bounded issues collected during the scan.
    #[must_use]
    pub fn issues(&self) -> &[VerifyIssue] {
        &self.issues
    }

    /// Returns decoded logical-object counts observed in this shard.
    #[must_use]
    pub const fn objects(&self) -> VerifyObjectCounts {
        self.objects
    }

    /// Returns verified tree-shape totals observed in this shard.
    #[must_use]
    pub const fn topology(&self) -> &VerifyTopology {
        &self.topology
    }

    /// Encodes this shard summary into its canonical versioned, checksummed
    /// binary form for transport to the reducer.
    ///
    /// # Errors
    ///
    /// Returns [`super::ErrorKind::LimitExceeded`] when a field exceeds wire
    /// length limits or [`super::ErrorKind::InvalidArgument`] on invalid range
    /// bounds.
    pub fn to_bytes(&self) -> Result<Bytes> {
        shard::encode_shard_summary(self)
    }

    /// Decodes a shard summary produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`super::ErrorKind::UnsupportedFormat`] on format version
    /// mismatch or [`super::ErrorKind::Corruption`] on malformed bytes or
    /// checksum failure.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        shard::decode_shard_summary(bytes)
    }

    pub(crate) const fn manifest_digest(&self) -> [u8; 32] {
        self.manifest_digest
    }

    pub(crate) const fn records_conservation(&self) -> RecordConservation {
        self.records
    }

    pub(crate) const fn topology_conservation(&self) -> TopologyConservation {
        self.topology_conservation
    }

    pub(crate) const fn key_allocator_high_water(&self) -> Option<u64> {
        self.key_allocator_high_water
    }

    pub(crate) fn into_issues(self) -> Vec<VerifyIssue> {
        self.issues
    }
}

impl fmt::Debug for VerifyShardSummary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyShardSummary")
            .field("logical_index_id", &self.logical_index_id)
            .field("range", &self.range)
            .field("complete", &self.complete)
            .field("issues", &self.issues.len())
            .field("objects", &self.objects)
            .field("topology", &self.topology)
            .finish_non_exhaustive()
    }
}

/// Pure reducer combining a complete, disjoint, gapless set of
/// [`VerifyShardSummary`] results into one [`VerifyReport`].
///
/// Validates that every shard belongs to the same Logical Index and Active
/// Manifest, covers `Metadata` exactly once, and partitions both `Records` and
/// `Partitions` from `None` to `None` with no gaps or overlaps. When every
/// shard completed without truncation, evaluates all global membership,
/// projection, directory bijection, root, edge, split-pair, and `KeyAllocator`
/// conservation equations in `O(shards)` RAM.
///
/// # Errors
///
/// Returns [`super::ErrorKind::InvalidArgument`] when `shards` is empty, mixes
/// different Logical Indexes or manifests, omits a family, or contains gapped
/// or overlapping ranges.
pub fn merge_verify_shards(
    shards: impl IntoIterator<Item = VerifyShardSummary>,
) -> Result<VerifyReport> {
    shard::merge_verify_shards(shards)
}
