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
//! - `membership` hashes `(tree_id, leaf_partition, record_id)` to prove
//!   exact 1-to-1 `(Record, Location, LeafEntry)` membership without buffering
//!   per-record state.
//! - `projection` hashes `(tree_id, leaf_partition, record_id,
//!   leaf_fields_fingerprint, tree_key_hash)` to prove exact non-Tree-Key field
//!   projection equality and distinguish projection drift from membership
//!   defects. The record side hashes the record's projected Tree Key; the leaf
//!   side hashes the `TreeReverse` (`0x04`) Tree Key of the tree holding the
//!   entry (`[0; 32]` for an orphan tree with no `TreeReverse`), whose 1-to-1
//!   bijection with `TreeManifest` is proven by `VerifyTreeBinding`, so the
//!   sums also prove that every record's projected Tree Key names the tree
//!   holding its `LeafEntry`.
//!
//! Full bit-exact RaBitQ verification against each leaf's `LeafCenter` is
//! performed per leaf by scoped `Index::verify_partition`.

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{PartitionKey, Result, TreeId, VerifyIssueKind};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::LogicalKey;
use crate::storage::values::RecordLocation;
use crate::storage::values::wire::{Decoder, Encoder};

use super::{ConservationPair, Context};

/// Domain-separates the Leaf Entry projection fingerprint.
const ENTRY_FINGERPRINT_DOMAIN: u64 = 0x4b54_414e_4e01_b1a2;

/// Streaming accumulator for the single Record ID currently being scanned in
/// `RecordGroup`.
struct CurrentGroup {
    id: Bytes,
    has_record: bool,
    /// Projected `(tree_key_hash, canonical_leaf_fields_fingerprint)` derived
    /// from the validated `VectorRecord`; `None` if no record arrived or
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
    /// Record-side (`lhs`) <-> Leaf-side (`rhs`) `(count, membership_sum)`.
    pub(crate) membership: ConservationPair,
    pub(crate) record_projection_sum: MultisetDigest,
    pub(crate) leaf_projection_sum: MultisetDigest,
    /// Disabled only if a stored `VectorRecord` failed re-projection (already
    /// reported as `RecordProjectionMismatch`), avoiding duplicate cascades.
    pub(crate) projection_check_valid: bool,
}

impl Default for RecordConservation {
    fn default() -> Self {
        Self {
            membership: ConservationPair::default(),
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
        self.membership.merge(&other.membership);
        self.record_projection_sum += other.record_projection_sum;
        self.leaf_projection_sum += other.leaf_projection_sum;
        self.projection_check_valid &= other.projection_check_valid;
    }

    /// Evaluates exact cross-range conservation between `RecordGroup` and
    /// `LeafEntry`, invoking `emit` for any aggregate mismatch.
    pub(crate) fn check(&self, mut emit: impl FnMut(VerifyIssueKind)) {
        if !self.membership.matches() {
            emit(VerifyIssueKind::Membership);
        } else if self.projection_check_valid
            && self.record_projection_sum != self.leaf_projection_sum
        {
            emit(VerifyIssueKind::RecordProjectionMismatch);
        }
    }

    /// Encodes the canonical `KTANNVF` record-conservation wire fields.
    pub(crate) fn encode(&self, w: &mut Encoder) {
        w.u64(self.membership.lhs.count);
        w.u64(self.membership.rhs.count);
        w.bytes(&self.membership.lhs.sum.to_be_bytes());
        w.bytes(&self.membership.rhs.sum.to_be_bytes());
        w.bytes(&self.record_projection_sum.to_be_bytes());
        w.bytes(&self.leaf_projection_sum.to_be_bytes());
        w.bool(self.projection_check_valid);
    }

    /// Decodes the canonical `KTANNVF` record-conservation wire fields.
    pub(crate) fn decode(r: &mut Decoder<&[u8]>) -> Result<Self> {
        let record_count = r.u64()?;
        let leaf_count = r.u64()?;
        let record_membership_sum = MultisetDigest::from_be_bytes(r.array()?);
        let leaf_membership_sum = MultisetDigest::from_be_bytes(r.array()?);
        let record_projection_sum = MultisetDigest::from_be_bytes(r.array()?);
        let leaf_projection_sum = MultisetDigest::from_be_bytes(r.array()?);
        let projection_check_valid = r.bool()?;
        Ok(Self {
            membership: ConservationPair {
                lhs: super::DigestCount {
                    count: record_count,
                    sum: record_membership_sum,
                },
                rhs: super::DigestCount {
                    count: leaf_count,
                    sum: leaf_membership_sum,
                },
            },
            record_projection_sum,
            leaf_projection_sum,
            projection_check_valid,
        })
    }
}

/// `O(1)`-RAM streaming Record–Location–Leaf conservation ledger.
pub(super) struct RecordLedger {
    current: Option<CurrentGroup>,
    groups_finalized: bool,
    conservation: RecordConservation,
    /// Reusable scratch encoder for canonical non-Tree-Key leaf field bytes.
    leaf_fields_scratch: Encoder,
    /// Reusable scratch buffer for canonical encoded Tree Key bytes.
    tree_key_scratch: Vec<u8>,
}

impl Default for RecordLedger {
    fn default() -> Self {
        Self {
            current: None,
            groups_finalized: false,
            conservation: RecordConservation::default(),
            leaf_fields_scratch: Encoder::raw(),
            tree_key_scratch: Vec::new(),
        }
    }
}

impl RecordLedger {
    /// Validates one `VectorRecord` in place without allocating its vector or
    /// field slice, counts it, and records its canonical Tree Key hash and
    /// non-Tree-Key field projection fingerprint.
    ///
    /// Returns `Err` on key-scope or wire-encoding corruption so the caller can
    /// report `InvalidEncoding`.
    pub(super) fn validate_and_note_record(
        &mut self,
        cx: &mut Context<'_>,
        key: &LogicalKey,
        id: &Bytes,
        raw_value: &[u8],
    ) -> Result<()> {
        let projected = cx.codec.validate_and_project_vector_record(
            key,
            raw_value,
            &mut self.leaf_fields_scratch,
            &mut self.tree_key_scratch,
        )?;
        cx.count_vector_record();

        let projection = match projected {
            Ok(tk_hash) => {
                let bytes = self.leaf_fields_scratch.len() as u64;
                cx.charge_memory(bytes);
                if cx.truncated() {
                    None
                } else {
                    let fields_fp = entry_fingerprint(self.leaf_fields_scratch.as_bytes());
                    cx.release_memory(bytes);
                    Some((tk_hash, fields_fp))
                }
            }
            Err(()) => {
                cx.issue(
                    VerifyIssueKind::RecordProjectionMismatch,
                    None,
                    None,
                    Some(id.clone()),
                );
                None
            }
        };

        let group = self.open_group(cx, id);
        group.has_record = true;
        group.projection = projection;
        Ok(())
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

    /// Notes one validated `OpaquePayload`.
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

    /// Folds one validated `LeafEntry` into the leaf-side membership and
    /// projection sums. `tree_key_hash` is the holding tree's `TreeReverse`
    /// (`0x04`) Tree Key hash (`[0; 32]` for an orphan tree with no
    /// `TreeReverse`), whose bijection with `TreeManifest` is proven by
    /// `VerifyTreeBinding`; the projection sum binds it to each record's
    /// projected Tree Key. Structural framing, fields, and `rabitq::validate`
    /// were already checked by `ValueCodec::validate_leaf_entry_fields`.
    pub(super) fn observe_leaf_entry(
        &mut self,
        tree_key_hash: [u8; 32],
        tree_id: TreeId,
        partition: PartitionKey,
        id: &Bytes,
        fields_bytes: &[u8],
    ) {
        let fields_fp = entry_fingerprint(fields_bytes);
        self.conservation
            .membership
            .rhs
            .add(membership_hash(tree_id, partition, id));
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
        self.conservation
            .membership
            .lhs
            .add(membership_hash(loc_tree_id, loc_leaf, &group.id));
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
