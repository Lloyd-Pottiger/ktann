//! `O(1)`-RAM streaming Record Group validation and Record–Location–Leaf
//! multiset conservation.
//!
//! Within `RecordGroup`, `Record`, `Location`, and `Payload` keys for a given
//! Record ID are strictly adjacent in key order, so group-internal invariants
//! (exact `Record` + `Location` pairing and no orphan `Payload`) are validated
//! in `O(1)` memory by tracking only the active Record ID.
//!
//! Cross-range conservation between `RecordGroup` and `LeafEntry` uses two
//! [`MultisetDigest`] sums plus exact entry counts:
//! - `membership_sum` hashes `(tree_id, leaf_partition, record_id)` to prove
//!   exact 1-to-1 `(Record, Location, LeafEntry)` membership without buffering
//!   per-record state.
//! - `projection_sum` hashes `(tree_id, leaf_partition, record_id,
//!   leaf_fields_fingerprint, tree_key_hash)` to prove exact non-Tree-Key field
//!   projection equality and distinguish projection drift from membership
//!   defects. The record side hashes the record's projected Tree Key; the leaf
//!   side hashes the `TreeManifest` Tree Key of the tree holding the entry
//!   (`[0; 32]` for an orphan tree with no `TreeManifest`), so the sums also
//!   prove that every record's projected Tree Key names the tree holding its
//!   `LeafEntry`.
//!
//! Full bit-exact RaBitQ verification against each leaf's `LeafCenter` is
//! performed per leaf by scoped `Index::verify_partition`.

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId, VerifyIssueKind};
use crate::search::rabitq;
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{TreeKey, tree_key_hash};
use crate::storage::values::{IndexManifest, LeafEntry, RecordLocation, VectorRecord, source};

use super::Context;

/// Domain-separates the Leaf Entry projection fingerprint.
const ENTRY_FINGERPRINT_DOMAIN: u64 = 0x4b54_414e_4e01_b1a2;

/// Streaming accumulator for the single Record ID currently being scanned in
/// `RecordGroup`.
struct CurrentGroup {
    id: Bytes,
    has_record: bool,
    /// Projected `(tree_key_hash, canonical_leaf_fields_fingerprint)` derived
    /// from the decoded `VectorRecord`; `None` if no record arrived or
    /// projection failed (already reported).
    projection: Option<([u8; 32], [u8; 16])>,
    location: Option<(TreeId, PartitionKey)>,
    has_payload: bool,
}

impl CurrentGroup {
    fn new(id: Bytes) -> Self {
        Self {
            id,
            has_record: false,
            projection: None,
            location: None,
            has_payload: false,
        }
    }
}

/// Commutative `O(1)`-RAM Record–Location–Leaf conservation accumulators,
/// shared by single-process `Index::verify` and distributed shard reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RecordConservation {
    pub(crate) record_count: u64,
    pub(crate) leaf_count: u64,
    pub(crate) record_membership_sum: MultisetDigest,
    pub(crate) leaf_membership_sum: MultisetDigest,
    pub(crate) record_projection_sum: MultisetDigest,
    pub(crate) leaf_projection_sum: MultisetDigest,
    /// Disabled only if a stored `VectorRecord` failed re-projection (already
    /// reported as `RecordProjectionMismatch`), avoiding duplicate cascades.
    pub(crate) projection_check_valid: bool,
}

impl Default for RecordConservation {
    fn default() -> Self {
        Self {
            record_count: 0,
            leaf_count: 0,
            record_membership_sum: MultisetDigest::ZERO,
            leaf_membership_sum: MultisetDigest::ZERO,
            record_projection_sum: MultisetDigest::ZERO,
            leaf_projection_sum: MultisetDigest::ZERO,
            projection_check_valid: true,
        }
    }
}

impl RecordConservation {
    /// Folds another disjoint shard's record/leaf conservation accumulators
    /// into `self`.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.record_count = self.record_count.saturating_add(other.record_count);
        self.leaf_count = self.leaf_count.saturating_add(other.leaf_count);
        self.record_membership_sum += other.record_membership_sum;
        self.leaf_membership_sum += other.leaf_membership_sum;
        self.record_projection_sum += other.record_projection_sum;
        self.leaf_projection_sum += other.leaf_projection_sum;
        self.projection_check_valid &= other.projection_check_valid;
    }

    /// Evaluates exact cross-range conservation between `RecordGroup` and
    /// `LeafEntry`, invoking `emit` for any aggregate mismatch.
    pub(crate) fn check(&self, mut emit: impl FnMut(VerifyIssueKind)) {
        if self.record_count != self.leaf_count
            || self.record_membership_sum != self.leaf_membership_sum
        {
            emit(VerifyIssueKind::Membership);
        } else if self.projection_check_valid
            && self.record_projection_sum != self.leaf_projection_sum
        {
            emit(VerifyIssueKind::RecordProjectionMismatch);
        }
    }
}

/// `O(1)`-RAM streaming Record–Location–Leaf conservation ledger.
pub(super) struct RecordLedger {
    rabitq_len: usize,
    current: Option<CurrentGroup>,
    groups_finalized: bool,
    conservation: RecordConservation,
}

impl RecordLedger {
    /// Creates the streaming conservation ledger bound to `manifest`'s
    /// dimension.
    pub(super) fn new(manifest: &IndexManifest) -> Result<Self> {
        let rabitq_len = rabitq::encoded_len(manifest.config().dimension())
            .map_err(|_| Error::new(ErrorKind::Corruption))?;
        Ok(Self {
            rabitq_len,
            current: None,
            groups_finalized: false,
            conservation: RecordConservation::default(),
        })
    }

    /// Notes one decoded `VectorRecord` and computes its canonical Tree Key
    /// hash and non-Tree-Key field projection fingerprint.
    pub(super) fn note_record(&mut self, cx: &mut Context<'_>, id: &Bytes, record: &VectorRecord) {
        let projection = project_record(cx, id, record);
        let group = self.open_group(cx, id);
        group.has_record = true;
        group.projection = projection;
    }

    /// Notes one decoded `RecordLocation`.
    pub(super) fn note_location(
        &mut self,
        cx: &mut Context<'_>,
        id: &Bytes,
        location: RecordLocation,
    ) {
        let group = self.open_group(cx, id);
        group.location = Some(location.into_parts());
    }

    /// Notes one decoded `OpaquePayload`.
    pub(super) fn note_payload(&mut self, cx: &mut Context<'_>, id: &Bytes) {
        let group = self.open_group(cx, id);
        group.has_payload = true;
    }

    /// Flushes the final pending Record Group when `RecordGroup` ends.
    /// Idempotent across the key-order trigger and end-of-scan fallback.
    pub(super) fn finalize_groups(&mut self, cx: &mut Context<'_>) {
        if self.groups_finalized {
            return;
        }
        self.groups_finalized = true;
        self.flush_current(cx);
    }

    /// Folds one decoded `LeafEntry` into the leaf-side membership and
    /// projection sums. `tree_key_hash` is the holding tree's `TreeManifest`
    /// Tree Key hash (`[0; 32]` for an orphan tree), which the projection sum
    /// binds to each record's projected Tree Key. Structural framing and
    /// `rabitq::validate` were already checked by `ValueCodec::decode`.
    pub(super) fn observe_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key_hash: [u8; 32],
        tree_id: TreeId,
        partition: PartitionKey,
        id: &Bytes,
        raw_value: &Bytes,
    ) {
        let Ok(fields) = LeafEntry::encoded_fields_slice(raw_value, self.rabitq_len) else {
            cx.issue_with_hash(
                VerifyIssueKind::InvalidEncoding,
                tree_key_hash,
                Some(partition),
                Some(id.clone()),
            );
            return;
        };
        let fields_fp = entry_fingerprint(fields);
        self.conservation.leaf_count = self.conservation.leaf_count.saturating_add(1);
        self.conservation.leaf_membership_sum += membership_hash(tree_id, partition, id);
        self.conservation.leaf_projection_sum +=
            projection_hash(tree_id, partition, id, fields_fp, tree_key_hash);
    }

    /// Consumes this ledger and returns its commutative conservation
    /// accumulators for distributed shard reduction.
    pub(super) fn into_conservation(self) -> RecordConservation {
        self.conservation
    }

    /// Verifies exact cross-range conservation between `RecordGroup` and
    /// `LeafEntry` once the complete index scan finishes without truncation.
    pub(super) fn finish(self, cx: &mut Context<'_>) {
        if cx.truncated() {
            return;
        }
        self.conservation
            .check(|kind| cx.issue(kind, None, None, None));
    }

    /// Ensures `self.current` tracks `id`, flushing the previous adjacent group
    /// when the Record ID advances.
    fn open_group(&mut self, cx: &mut Context<'_>, id: &Bytes) -> &mut CurrentGroup {
        if self.current.as_ref().is_some_and(|group| group.id != *id) {
            self.flush_current(cx);
        }
        self.current
            .get_or_insert_with(|| CurrentGroup::new(id.clone()))
    }

    /// Validates group-internal membership and folds a healthy group into the
    /// record-side conservation sums.
    fn flush_current(&mut self, cx: &mut Context<'_>) {
        let Some(group) = self.current.take() else {
            return;
        };
        if cx.truncated() {
            return;
        }
        if !group.has_record {
            if let Some((_, leaf)) = group.location {
                cx.issue(
                    VerifyIssueKind::Membership,
                    None,
                    Some(leaf),
                    Some(group.id.clone()),
                );
            }
            if group.has_payload {
                cx.issue(VerifyIssueKind::Membership, None, None, Some(group.id));
            }
            return;
        }
        let Some((loc_tree_id, loc_leaf)) = group.location else {
            cx.issue(VerifyIssueKind::Membership, None, None, Some(group.id));
            return;
        };
        self.conservation.record_count = self.conservation.record_count.saturating_add(1);
        self.conservation.record_membership_sum +=
            membership_hash(loc_tree_id, loc_leaf, &group.id);
        match group.projection {
            Some((rec_tree_key_hash, fields_fp)) => {
                self.conservation.record_projection_sum += projection_hash(
                    loc_tree_id,
                    loc_leaf,
                    &group.id,
                    fields_fp,
                    rec_tree_key_hash,
                );
            }
            None => {
                self.conservation.projection_check_valid = false;
            }
        }
    }
}

/// Projects the canonical Tree Key hash and non-Tree-Key leaf field
/// fingerprint of one decoded `VectorRecord`.
fn project_record(
    cx: &mut Context<'_>,
    id: &Bytes,
    record: &VectorRecord,
) -> Option<([u8; 32], [u8; 16])> {
    let projected = || -> Result<(TreeKey, Vec<u8>)> {
        let tree_key = source::project_tree_key(cx.manifest, record.fields())?;
        let leaf_fields = cx.manifest.project_leaf_fields(record.fields())?;
        let canonical_fields = cx.codec.encode_leaf_fields(&leaf_fields)?;
        Ok((tree_key, canonical_fields))
    }();
    let (tree_key, canonical_fields) = match projected {
        Ok(pair) => pair,
        Err(_) => {
            cx.issue(
                VerifyIssueKind::RecordProjectionMismatch,
                None,
                None,
                Some(id.clone()),
            );
            return None;
        }
    };
    let bytes = canonical_fields.len() as u64;
    cx.charge_memory(bytes);
    if cx.truncated() {
        return None;
    }
    let fields_fp = entry_fingerprint(&canonical_fields);
    cx.release_memory(bytes);
    Some((tree_key_hash(&tree_key), fields_fp))
}

/// The canonical Leaf Entry non-Tree-Key field fingerprint compared across the
/// Record–Location–Leaf conservation sums.
fn entry_fingerprint(canonical: &[u8]) -> [u8; 16] {
    xxh3_128_with_seed(canonical, ENTRY_FINGERPRINT_DOMAIN).to_le_bytes()
}

/// Hashes one `(tree_id, leaf, record_id)` membership element.
fn membership_hash(tree_id: TreeId, partition: PartitionKey, id: &[u8]) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifyMembership, |e| {
        e.u64(tree_id.get()).u64(partition.get()).bytes(id);
    })
}

/// Hashes one `(tree_id, leaf, record_id, fields_fp, tree_key_hash)`
/// projection element.
fn projection_hash(
    tree_id: TreeId,
    partition: PartitionKey,
    id: &[u8],
    fields_fp: [u8; 16],
    tree_key_hash: [u8; 32],
) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifyProjection, |e| {
        e.u64(tree_id.get())
            .u64(partition.get())
            .bytes(id)
            .fixed(&fields_fp)
            .fixed(&tree_key_hash);
    })
}
