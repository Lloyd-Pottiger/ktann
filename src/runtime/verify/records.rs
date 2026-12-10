//! Record Group membership and Leaf Entry projection agreement.
//!
//! Record Groups sort before every partition body in the index-owned key
//! order, so the audit first accumulates one [`RecordFacts`] entry per
//! Record ID — the record's canonical Leaf Entry fingerprint and the
//! authoritative location — then joins each scanned Leaf Entry against it in
//! constant state per entry. Matched facts are dropped immediately, which
//! both frees memory and turns a second entry for the same Record ID into a
//! dangling-membership finding. Entries left over after the scan name Leaf
//! Entries that do not exist.
//!
//! Group-internal findings (a Location or Opaque Payload without a Vector
//! Record, a Vector Record without a Location) finalize when the
//! record-group key range ends; the groups they name are dropped from the
//! join so one root cause does not cascade.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, VerifyIssueKind};
use crate::search::numeric::VectorKernel;
use crate::search::rabitq::{self, LeafCenter};
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, LeafEntry, RecordLocation, VectorRecord, source};

use super::{Context, entry_fingerprint};

/// The projection a Leaf Entry must match: fingerprints of its canonical
/// non-Tree-Key field bytes and of its Tree Key, plus `||x||^2` of the
/// preprocessed vector, which every center-relative code reproduces as
/// `||ĉ||^2 + 2 <ĉ, r> + ||r||^2`.
#[derive(Clone, Copy)]
struct ExpectedEntry {
    fields: [u8; 16],
    tree_key: [u8; 16],
    norm_sq: f64,
    /// The first `SAMPLED_SIGNS` preprocessed components, whose residual signs
    /// against the leaf's center the code must reproduce exactly.
    sampled: [f32; SAMPLED_SIGNS],
}

/// Leading routing components retained per record to check code sign bits.
const SAMPLED_SIGNS: usize = 8;

/// A record's canonical field bytes, Tree Key fingerprint, `||x||^2`, and
/// sampled routing components, before fingerprinting the fields.
type Projection = (Vec<u8>, [u8; 16], f64, [f32; SAMPLED_SIGNS]);

/// The per-record join facts retained for the Leaf Entry cross-check.
struct RecordFacts {
    /// The expected projection derived from the Vector Record; `None` when
    /// the record cannot be re-projected (already reported).
    expected: Option<ExpectedEntry>,
    location: Option<(TreeKey, PartitionKey)>,
    has_record: bool,
    has_payload: bool,
    /// The bytes this entry charges the memory limit.
    charged: u64,
}

impl RecordFacts {
    /// The resident estimate of one map entry holding no location.
    fn base_bytes(id: &Bytes) -> u64 {
        size_of::<(Bytes, RecordFacts)>() as u64 + id.len() as u64
    }
}

/// The bounded Record–Location–Leaf join state of one audit.
pub(super) struct RecordLedger {
    kernel: Arc<VectorKernel>,
    facts: BTreeMap<Bytes, RecordFacts>,
    /// Whether the record-group key range has been finalized already.
    groups_finalized: bool,
}

impl RecordLedger {
    /// Creates the ledger, reusing the Manifest's cached quantization kernel. A
    /// Manifest whose config cannot build its kernel is `Corruption`.
    pub(super) fn new(manifest: &IndexManifest) -> Result<Self> {
        let kernel = manifest
            .vector_kernel_arc()
            .map_err(|_| Error::new(ErrorKind::Corruption))?;
        Ok(Self {
            kernel,
            facts: BTreeMap::new(),
            groups_finalized: false,
        })
    }

    /// Returns the mutable facts of one Record ID, inserting and charging an
    /// empty entry on first sight; `None` when the memory limit stopped the
    /// audit. The Record ID clone is a reference-count bump only.
    fn facts_of<'a>(&'a mut self, cx: &mut Context<'_>, id: &Bytes) -> Option<&'a mut RecordFacts> {
        match self.facts.entry(id.clone()) {
            Entry::Occupied(entry) => Some(entry.into_mut()),
            Entry::Vacant(entry) => {
                let charged = RecordFacts::base_bytes(id);
                cx.charge_memory(charged);
                if cx.truncated() {
                    return None;
                }
                Some(entry.insert(RecordFacts {
                    expected: None,
                    location: None,
                    has_record: false,
                    has_payload: false,
                    charged,
                }))
            }
        }
    }

    /// Notes one decoded Vector Record and its expected Leaf Entry
    /// fingerprint.
    pub(super) fn note_record(&mut self, cx: &mut Context<'_>, id: &Bytes, record: &VectorRecord) {
        let expected = self.expected_entry(cx, id, record);
        if let Some(facts) = self.facts_of(cx, id) {
            facts.has_record = true;
            facts.expected = expected;
        }
    }

    /// Notes one decoded Record Location.
    pub(super) fn note_location(
        &mut self,
        cx: &mut Context<'_>,
        id: &Bytes,
        location: RecordLocation,
    ) {
        let (tree_key, leaf) = location.into_parts();
        let Some(facts) = self.facts_of(cx, id) else {
            return;
        };
        if facts.location.is_none() {
            let delta = tree_key.as_bytes().len() as u64;
            cx.charge_memory(delta);
            if cx.truncated() {
                return;
            }
            facts.charged = facts.charged.saturating_add(delta);
        }
        facts.location = Some((tree_key, leaf));
    }

    /// Notes one decoded Opaque Payload.
    pub(super) fn note_payload(&mut self, cx: &mut Context<'_>, id: &Bytes) {
        if let Some(facts) = self.facts_of(cx, id) {
            facts.has_payload = true;
        }
    }

    /// The projection the mutation path would have written for this record,
    /// recomputed from the stored body. Keep the projection formula in sync
    /// with `PreparedRecord::new` (`src/maintenance/mutation.rs`).
    fn expected_entry(
        &self,
        cx: &mut Context<'_>,
        id: &Bytes,
        record: &VectorRecord,
    ) -> Option<ExpectedEntry> {
        let expected = || -> Result<Projection> {
            let tree_key = source::project_tree_key(cx.manifest, record.fields())?;
            let leaf_fields = cx.manifest.project_leaf_fields(record.fields())?;
            let routing = self.kernel.preprocess(record.vector())?;
            let norm_sq = routing.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let mut sampled = [0.0_f32; SAMPLED_SIGNS];
            for (slot, &value) in sampled.iter_mut().zip(routing.iter()) {
                *slot = value;
            }
            let fields = cx.codec.encode_leaf_fields(&leaf_fields)?;
            Ok((
                fields,
                entry_fingerprint(tree_key.as_bytes()),
                norm_sq,
                sampled,
            ))
        }();
        let (canonical, tree_key_fingerprint, norm_sq, sampled) = match expected {
            Ok(pair) => pair,
            // A stored record that cannot be re-projected could never have
            // committed through the mutation path; no Leaf Entry can agree
            // with it.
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
        // The single bounded scratch buffer counts toward the limit too.
        let bytes = canonical.len() as u64;
        cx.charge_memory(bytes);
        if cx.truncated() {
            return None;
        }
        let fingerprint = entry_fingerprint(&canonical);
        cx.release_memory(bytes);
        Some(ExpectedEntry {
            fields: fingerprint,
            tree_key: tree_key_fingerprint,
            norm_sq,
            sampled,
        })
    }

    /// Reports group-internal membership findings once the record-group key
    /// range ends, and drops every group that cannot join cleanly so one
    /// root cause does not cascade into the Leaf Entry cross-check.
    /// Idempotent: the key-order trigger and the end-of-scan fallback race.
    pub(super) fn finalize_groups(&mut self, cx: &mut Context<'_>) {
        if self.groups_finalized {
            return;
        }
        self.groups_finalized = true;
        self.facts.retain(|id, facts| {
            if cx.truncated() {
                return true;
            }
            if !facts.has_record {
                if let Some((tree_key, leaf)) = &facts.location {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(*leaf),
                        Some(id.clone()),
                    );
                }
                if facts.has_payload {
                    cx.issue(VerifyIssueKind::Membership, None, None, Some(id.clone()));
                }
            } else if facts.location.is_none() {
                cx.issue(VerifyIssueKind::Membership, None, None, Some(id.clone()));
            }
            let healthy = facts.has_record && facts.location.is_some();
            if !healthy {
                cx.release_memory(facts.charged);
            }
            healthy
        });
    }

    /// Joins one scanned Leaf Entry against the retained record facts.
    pub(super) fn join_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        id: &Bytes,
        raw_value: &Bytes,
        center: Option<&LeafCenter>,
    ) {
        let Some(facts) = self.facts.get(id) else {
            // No Vector Record names this entry (a partial group was already
            // reported when the record range finalized).
            cx.issue(
                VerifyIssueKind::Membership,
                Some(tree_key),
                Some(partition),
                Some(id.clone()),
            );
            return;
        };
        let named = facts
            .location
            .as_ref()
            .is_some_and(|(key, leaf)| key == tree_key && *leaf == partition);
        if !named {
            // The Record Location names another position for this Record ID.
            cx.issue(
                VerifyIssueKind::Membership,
                Some(tree_key),
                Some(partition),
                Some(id.clone()),
            );
            return;
        }
        if facts.expected.is_some_and(|expected| {
            !entry_matches(cx.manifest, raw_value, center, expected)
                || entry_fingerprint(tree_key.as_bytes()) != expected.tree_key
        }) {
            cx.issue(
                VerifyIssueKind::RecordProjectionMismatch,
                Some(tree_key),
                Some(partition),
                Some(id.clone()),
            );
        }
        // Matched: drop the join state, freeing memory and turning any
        // second entry for this Record ID into a dangling finding.
        if let Some(facts) = self.facts.remove(id) {
            cx.release_memory(facts.charged);
        }
    }

    /// Reports every retained facts entry: a Vector Record and its Record
    /// Location whose Leaf Entry never appeared in the scan.
    pub(super) fn finish(self, cx: &mut Context<'_>) {
        for (id, facts) in self.facts {
            if cx.truncated() {
                break;
            }
            if let Some((tree_key, leaf)) = &facts.location {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree_key),
                    Some(*leaf),
                    Some(id),
                );
            }
        }
    }
}

/// Whether a stored Leaf Entry matches its record's projection: identical
/// canonical field bytes, sign bits that reproduce the record's leading
/// residual signs against the leaf's center, and (for screenable codes) an
/// implied `||x||^2` that agrees with the record's within `f32` factor
/// rounding. A missing leaf center fails here and is also reported by the
/// partition's `LeafCenter` check.
fn entry_matches(
    manifest: &IndexManifest,
    raw_value: &[u8],
    center: Option<&LeafCenter>,
    expected: ExpectedEntry,
) -> bool {
    let dimension = manifest.config().dimension();
    let Ok(code_len) = rabitq::encoded_len(dimension) else {
        return false;
    };
    let Ok(fields) = LeafEntry::encoded_fields_slice(raw_value, code_len) else {
        return false;
    };
    let Some(center) = center else {
        return false;
    };
    let code = &raw_value[raw_value.len() - code_len..];
    let mut bits = Vec::new();
    let Ok(factors) = rabitq::decode_into(code, dimension, &mut bits) else {
        return false;
    };
    let view = center.view();
    let signs_match = expected
        .sampled
        .iter()
        .take(dimension)
        .enumerate()
        .all(|(i, &value)| {
            let nonnegative = !(f64::from(value) - view.component(i)).is_sign_negative();
            (bits[i / 64] >> (i % 64) & 1 == 1) == nonnegative
        });
    let norm_matches = factors.error_unit.is_infinite() || {
        let center_residual = f64::from(factors.center_residual);
        let residual_norm = f64::from(factors.residual_norm);
        let implied = center.norm_sq() + 2.0 * center_residual + residual_norm * residual_norm;
        let scale = expected
            .norm_sq
            .max(center.norm_sq())
            .max(f64::MIN_POSITIVE);
        (implied - expected.norm_sq).abs() <= 1e-5 * scale
    };
    entry_fingerprint(fields) == expected.fields && signs_match && norm_matches
}
