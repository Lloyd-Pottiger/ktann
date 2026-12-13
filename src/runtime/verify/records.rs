//! `O(1)`-RAM streaming Record Group validation and Record–Location–Leaf
//! multiset conservation.
//!
//! Within `RecordGroup`, `Record`, `Location`, and `Payload` keys for a given
//! Record ID are strictly adjacent in key order, so group-internal invariants
//! (exact `Record` + `Location` pairing and no orphan `Payload`) are validated
//! in `O(1)` memory by tracking only the active Record ID.
//!
//! Cross-range conservation between `RecordGroup` and `LeafEntry` uses three
//! commutative 128-bit wrapping sums (`u128` wrapping add of domain-separated
//! `xxh3_128` digests) plus exact entry counts:
//! - `membership_sum` hashes `(tree_id, leaf_partition, record_id)` to prove
//!   exact 1-to-1 `(Record, Location, LeafEntry)` membership without buffering
//!   per-record state.
//! - `projection_sum` hashes `(tree_id, leaf_partition, record_id,
//!   leaf_fields_fingerprint)` to prove exact non-Tree-Key field projection
//!   equality and distinguish projection drift from membership defects.
//! - `tree_binding_sum` hashes `(tree_key, tree_id)`: the record side folds
//!   each record's `(projected_tree_key, location.tree_id)`, while the leaf
//!   side folds each tree's `(tree_reverse.tree_key, tree_id)` weighted by its
//!   observed `LeafEntry` count, proving in `O(1)` RAM that every record's
//!   projected `TreeKey` matches the `TreeId` holding its `LeafEntry`.
//!
//! Full bit-exact RaBitQ verification against each leaf's `LeafCenter` is
//! performed per leaf by scoped `Index::verify_partition`.

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId, VerifyIssueKind};
use crate::search::rabitq;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, LeafEntry, RecordLocation, VectorRecord, source};

use super::{Context, entry_fingerprint};

/// Domain-separates the `(tree_id, leaf, record_id)` membership element hash.
const MEMBERSHIP_SUM_DOMAIN: u64 = 0x4b54_414e_4e01_b1a3;
/// Domain-separates the `(tree_id, leaf, record_id, fields_fp)` projection hash.
const PROJECTION_SUM_DOMAIN: u64 = 0x4b54_414e_4e01_b1a4;
/// Domain-separates the `(tree_key, tree_id)` record-to-tree binding hash.
const TREE_BINDING_SUM_DOMAIN: u64 = 0x4b54_414e_4e01_b1a5;

/// Streaming accumulator for the single Record ID currently being scanned in
/// `RecordGroup`.
struct CurrentGroup {
    id: Bytes,
    has_record: bool,
    /// Projected `(TreeKey, canonical_leaf_fields_fingerprint)` derived from
    /// the decoded `VectorRecord`; `None` if no record arrived or projection
    /// failed (already reported).
    projection: Option<(TreeKey, [u8; 16])>,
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

/// `O(1)`-RAM streaming Record–Location–Leaf conservation ledger.
pub(super) struct RecordLedger {
    rabitq_len: usize,
    current: Option<CurrentGroup>,
    groups_finalized: bool,
    record_count: u64,
    leaf_count: u64,
    record_membership_sum: u128,
    leaf_membership_sum: u128,
    record_projection_sum: u128,
    leaf_projection_sum: u128,
    record_tree_binding_sum: u128,
    leaf_tree_binding_sum: u128,
    /// Disabled only if a stored `VectorRecord` failed re-projection (already
    /// reported as `RecordProjectionMismatch`), avoiding duplicate cascades.
    projection_check_valid: bool,
    /// Disabled only if a tree with observed leaf entries lacked a valid
    /// `TreeReverse` (already reported as `Reachability`), avoiding cascades.
    tree_binding_check_valid: bool,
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
            record_count: 0,
            leaf_count: 0,
            record_membership_sum: 0,
            leaf_membership_sum: 0,
            record_projection_sum: 0,
            leaf_projection_sum: 0,
            record_tree_binding_sum: 0,
            leaf_tree_binding_sum: 0,
            projection_check_valid: true,
            tree_binding_check_valid: true,
        })
    }

    /// Notes one decoded `VectorRecord` and computes its canonical Tree Key
    /// and non-Tree-Key field projection fingerprint.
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
    /// projection sums, returning `true` when the entry was folded.
    /// Structural framing and `rabitq::validate` were already checked by
    /// `ValueCodec::decode`.
    pub(super) fn observe_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: Option<&TreeKey>,
        tree_id: TreeId,
        partition: PartitionKey,
        id: &Bytes,
        raw_value: &Bytes,
    ) -> bool {
        let Ok(fields) = LeafEntry::encoded_fields_slice(raw_value, self.rabitq_len) else {
            cx.issue(
                VerifyIssueKind::InvalidEncoding,
                tree_key,
                Some(partition),
                Some(id.clone()),
            );
            return false;
        };
        let fields_fp = entry_fingerprint(fields);
        self.leaf_count = self.leaf_count.saturating_add(1);
        self.leaf_membership_sum = self
            .leaf_membership_sum
            .wrapping_add(membership_hash(tree_id, partition, id));
        self.leaf_projection_sum = self
            .leaf_projection_sum
            .wrapping_add(projection_hash(tree_id, partition, id, fields_fp));
        true
    }

    /// Folds the leaf-side `(tree_key, tree_id)` binding contribution for one
    /// closed tree with `leaf_entries` observed valid leaf entries.
    pub(super) fn note_tree_leaf_binding(
        &mut self,
        tree_key: &TreeKey,
        tree_id: TreeId,
        leaf_entries: u64,
    ) {
        if leaf_entries == 0 {
            return;
        }
        let digest = tree_binding_hash(tree_key.as_bytes(), tree_id);
        self.leaf_tree_binding_sum = self
            .leaf_tree_binding_sum
            .wrapping_add(u128::from(leaf_entries).wrapping_mul(digest));
    }

    /// Disables the cross-tree binding sum after a missing/corrupt
    /// `TreeReverse` prevented resolving a tree's canonical `TreeKey`.
    pub(super) fn invalidate_tree_binding(&mut self) {
        self.tree_binding_check_valid = false;
    }

    /// Verifies exact cross-range conservation between `RecordGroup` and
    /// `LeafEntry` once the complete index scan finishes without truncation.
    pub(super) fn finish(self, cx: &mut Context<'_>) {
        if cx.truncated() {
            return;
        }
        if self.record_count != self.leaf_count
            || self.record_membership_sum != self.leaf_membership_sum
        {
            cx.issue(VerifyIssueKind::Membership, None, None, None);
        } else if self.projection_check_valid
            && (self.record_projection_sum != self.leaf_projection_sum
                || (self.tree_binding_check_valid
                    && self.record_tree_binding_sum != self.leaf_tree_binding_sum))
        {
            cx.issue(VerifyIssueKind::RecordProjectionMismatch, None, None, None);
        }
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
        self.record_count = self.record_count.saturating_add(1);
        self.record_membership_sum = self.record_membership_sum.wrapping_add(membership_hash(
            loc_tree_id,
            loc_leaf,
            &group.id,
        ));
        match group.projection {
            Some((rec_tree_key, fields_fp)) => {
                self.record_projection_sum = self
                    .record_projection_sum
                    .wrapping_add(projection_hash(loc_tree_id, loc_leaf, &group.id, fields_fp));
                self.record_tree_binding_sum = self
                    .record_tree_binding_sum
                    .wrapping_add(tree_binding_hash(rec_tree_key.as_bytes(), loc_tree_id));
            }
            None => {
                self.projection_check_valid = false;
            }
        }
    }
}

/// Projects the canonical Tree Key and non-Tree-Key leaf field fingerprint of
/// one decoded `VectorRecord`.
fn project_record(
    cx: &mut Context<'_>,
    id: &Bytes,
    record: &VectorRecord,
) -> Option<(TreeKey, [u8; 16])> {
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
    Some((tree_key, fields_fp))
}

/// Computes the 128-bit domain-separated element digest for
/// `(tree_id, partition, id)` membership conservation.
fn membership_hash(tree_id: TreeId, partition: PartitionKey, id: &[u8]) -> u128 {
    let mut hasher = Xxh3::with_seed(MEMBERSHIP_SUM_DOMAIN);
    hasher.update(&tree_id.get().to_be_bytes());
    hasher.update(&partition.get().to_be_bytes());
    hasher.update(&(id.len() as u64).to_le_bytes());
    hasher.update(id);
    hasher.digest128()
}

/// Computes the 128-bit domain-separated element digest for
/// `(tree_id, partition, id, fields_fp)` projection conservation.
fn projection_hash(
    tree_id: TreeId,
    partition: PartitionKey,
    id: &[u8],
    fields_fp: [u8; 16],
) -> u128 {
    let mut hasher = Xxh3::with_seed(PROJECTION_SUM_DOMAIN);
    hasher.update(&tree_id.get().to_be_bytes());
    hasher.update(&partition.get().to_be_bytes());
    hasher.update(&(id.len() as u64).to_le_bytes());
    hasher.update(id);
    hasher.update(&fields_fp);
    hasher.digest128()
}

/// Computes the 128-bit domain-separated digest binding one canonical
/// `TreeKey` to one numeric `TreeId`.
fn tree_binding_hash(tree_key: &[u8], tree_id: TreeId) -> u128 {
    let mut hasher = Xxh3::with_seed(TREE_BINDING_SUM_DOMAIN);
    hasher.update(&(tree_key.len() as u64).to_le_bytes());
    hasher.update(tree_key);
    hasher.update(&tree_id.get().to_be_bytes());
    hasher.digest128()
}
