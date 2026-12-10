//! Tree Manifest, topology, exact-count, transition-reference, transient
//! Centroid, and Synopsis checks.
//!
//! Partition bodies sort by Tree Key, Partition Key, then subkind — Header,
//! Synopsis, Centroid (transient `ReceivingSplit` only), Leaf Entries, Child
//! Entries — so the ordered scan accumulates at most one partition and one
//! tree at a time. Closing a partition checks its authoritative Header,
//! transient `Centroid` presence (`iff state == ReceivingSplit`), `DrainHeader`
//! binding, exact entry count, and — for a leaf — the conservative Synopsis
//! recomputed streaming from its Leaf Entries. Closing a tree checks the
//! allocator high-water mark, the unique incoming Child Entry of every
//! non-root partition (a root being split owns its two targets without edges),
//! transient `Centroid` agreement with parent `ChildEntry.model()`, legal
//! transition references, and root-down reachability.
//!
//! The invariants mirror the writer contract: only leaves carry a Synopsis
//! (an internal root's obsolete Synopsis is deleted at promotion), only
//! `ReceivingSplit` targets carry `LogicalKey::Centroid`, and every
//! `DrainingSplit` target is published and must exist.

use std::cmp::Ordering;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use crate::api::{PartitionKey, VerifyIssueKind, typed_order};
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildEntry, DrainHeader, FieldSynopsis, IndexManifest, LeafEntry,
    PartitionCentroid, PartitionHeader, PartitionState, PartitionSynopsis, PartitionTransition,
    TreeManifest, child_entry_digest_from_raw,
};

use super::Context;
use super::records::RecordLedger;

/// Domain seed for transient `ReceivingSplit` centroid consistency fingerprints.
const CENTROID_FINGERPRINT_SEED: u64 = 0x4b54_414e_4e01_6704;

/// One decoded Leaf Entry with its key context.
pub(super) struct LeafEntryItem<'a> {
    pub(super) tree_key: &'a TreeKey,
    pub(super) partition: PartitionKey,
    pub(super) id: &'a Bytes,
    pub(super) entry: &'a LeafEntry,
    /// The canonical scanned bytes, fingerprinted for the projection check.
    pub(super) raw_value: &'a Bytes,
}

/// The accumulated bodies of the partition currently being scanned.
struct PartitionFacts {
    partition: PartitionKey,
    header: Option<PartitionHeader>,
    /// Transient `LogicalKey::Centroid` fingerprint, valid iff `ReceivingSplit`.
    centroid_fingerprint: Option<[u8; 16]>,
    /// The decoded `LeafCenter`, present iff the partition is a leaf.
    center: Option<LeafCenter>,
    /// The stored Synopsis, retained for the leaf conservatism check.
    synopsis: Option<PartitionSynopsis>,
    /// The split-drain sidecar Header, valid iff level-1 `ReceivingSplit`.
    drain_header: Option<DrainHeader>,
    /// The split-drain sidecar Synopsis, valid iff level-1 `ReceivingSplit`.
    drain_synopsis: Option<PartitionSynopsis>,
    /// The conservative lower bound expanded per scanned Leaf Entry.
    recomputed: PartitionSynopsis,
    leaf_entries: u64,
    child_entries: u64,
    /// Commutative homomorphic wrapping sum over scanned `ChildEntry` payloads.
    child_digest_sum: u128,
    /// Streaming `ChildDelta` epoch-window tracker (zero heap allocation).
    child_delta_count: u64,
    child_delta_first: Option<u64>,
    child_delta_last: Option<u64>,
    child_delta_noncontiguous: bool,
    /// The bytes this accumulator charges the memory limit.
    charged: u64,
}

impl PartitionFacts {
    fn new(partition: PartitionKey, manifest: &IndexManifest, synopsis_estimate: u64) -> Self {
        Self {
            partition,
            header: None,
            centroid_fingerprint: None,
            center: None,
            synopsis: None,
            drain_header: None,
            drain_synopsis: None,
            recomputed: PartitionSynopsis::empty(manifest),
            leaf_entries: 0,
            child_entries: 0,
            child_digest_sum: 0,
            child_delta_count: 0,
            child_delta_first: None,
            child_delta_last: None,
            child_delta_noncontiguous: false,
            charged: (size_of::<PartitionFacts>() as u64).saturating_add(synopsis_estimate),
        }
    }
}

/// The topology facts one closed partition retains for the tree-level
/// checks.
#[derive(Clone, Copy)]
struct PartitionSummary {
    /// The level from the Header; `None` when the Header is missing.
    level: Option<u32>,
    /// The persisted inline transition; `None` when the Header is missing.
    transition: Option<PartitionTransition>,
    /// The transient `LogicalKey::Centroid` fingerprint when present.
    centroid_fingerprint: Option<[u8; 16]>,
}

/// The accumulated topology of the tree currently being scanned.
struct TreeWalk {
    tree_key: TreeKey,
    manifest: Option<TreeManifest>,
    /// One summary per partition holding any body, in Partition Key order.
    partitions: BTreeMap<PartitionKey, PartitionSummary>,
    /// The recorded Child Entry edges as `(parent, child, centroid_fingerprint)`.
    edges: Vec<(PartitionKey, PartitionKey, [u8; 16])>,
    current: Option<PartitionFacts>,
    /// The resident estimate of one in-memory Partition Synopsis.
    synopsis_estimate: u64,
    /// The bytes this walk charges the memory limit.
    charged: u64,
}

/// The ledger of Tree Manifests plus the one tree currently accumulating.
pub(super) struct TopologyLedger {
    /// Tree Manifests not yet claimed by a scanned partition, in Tree Key
    /// order; partition bodies sort after the whole directory.
    trees: BTreeMap<TreeKey, TreeManifest>,
    walk: Option<TreeWalk>,
    /// The resident estimate of one in-memory Partition Synopsis, computed
    /// once from the fixed Manifest.
    synopsis_estimate: u64,
}

impl TopologyLedger {
    pub(super) fn new(manifest: &IndexManifest) -> Self {
        Self {
            trees: BTreeMap::new(),
            walk: None,
            synopsis_estimate: synopsis_estimate(manifest),
        }
    }

    /// Notes one decoded Tree Manifest directory entry.
    pub(super) fn note_tree_manifest(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        manifest: TreeManifest,
    ) {
        cx.charge_memory(tree_manifest_bytes(tree_key));
        if cx.truncated() {
            return;
        }
        self.trees.insert(tree_key.clone(), manifest);
    }

    /// Notes one decoded partition Header.
    pub(super) fn absorb_header(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        header: PartitionHeader,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.header = Some(header);
        }
    }

    /// Notes one decoded partition Synopsis.
    pub(super) fn absorb_synopsis(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        synopsis: PartitionSynopsis,
    ) {
        self.open_partition(cx, tree_key, partition);
        let estimate = self.synopsis_estimate;
        cx.charge_memory(estimate);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.charged = facts.charged.saturating_add(estimate);
            facts.synopsis = Some(synopsis);
        }
    }

    /// Notes one decoded split-drain sidecar Header.
    pub(super) fn absorb_drain_header(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        drain_header: DrainHeader,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.drain_header = Some(drain_header);
        }
    }

    /// Notes one decoded split-drain sidecar Synopsis.
    pub(super) fn absorb_drain_synopsis(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        drain_synopsis: PartitionSynopsis,
    ) {
        self.open_partition(cx, tree_key, partition);
        let estimate = self.synopsis_estimate;
        cx.charge_memory(estimate);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.charged = facts.charged.saturating_add(estimate);
            facts.drain_synopsis = Some(drain_synopsis);
        }
    }

    /// Notes one decoded transient partition centroid and records its canonical
    /// fingerprint so `close_partition` and `check_tree` can enforce
    /// `ReceivingSplit`-only existence and parent `ChildEntry` agreement.
    pub(super) fn absorb_centroid(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        centroid: &PartitionCentroid,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.centroid_fingerprint = Some(centroid_fingerprint(centroid));
        }
    }

    /// Notes one decoded `LeafCenter`, which must precede the leaf's entries.
    pub(super) fn absorb_leaf_center(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        center: LeafCenter,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.center = Some(center);
        }
    }

    /// Notes one decoded Leaf Entry: counts it, expands the recomputed
    /// Synopsis lower bound, and joins it against the record ledger.
    pub(super) fn absorb_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        records: &mut RecordLedger,
        item: LeafEntryItem<'_>,
    ) {
        let (tree_key, partition, id) = (item.tree_key, item.partition, item.id);
        self.open_partition(cx, tree_key, partition);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.leaf_entries = facts.leaf_entries.saturating_add(1);
            if facts.header.is_some_and(|header| header.level() != 1) {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree_key),
                    Some(partition),
                    Some(id.clone()),
                );
            } else if cx.manifest.has_synopsis()
                && facts
                    .recomputed
                    .expand(cx.manifest, item.entry.fields())
                    .is_err()
            {
                // A decoded entry re-validates against the schema; reaching
                // this arm means the decoded state disagreed with itself.
                cx.issue(
                    VerifyIssueKind::InvalidEncoding,
                    Some(tree_key),
                    Some(partition),
                    Some(id.clone()),
                );
            }
        }
        let center = self.current_facts().and_then(|facts| facts.center.as_ref());
        records.join_leaf_entry(cx, tree_key, partition, id, item.raw_value, center);
    }

    /// Notes one decoded Child Entry: counts it, folds its homomorphic digest,
    /// and records its edge and centroid fingerprint.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        child: PartitionKey,
        entry: &ChildEntry,
        raw_value: &[u8],
    ) {
        self.open_partition(cx, tree_key, partition);
        if cx.truncated() {
            return;
        }
        let Some(walk) = self.walk.as_mut() else {
            return;
        };
        let Some(facts) = walk.current.as_mut() else {
            return;
        };
        facts.child_entries = facts.child_entries.saturating_add(1);
        facts.child_digest_sum = facts
            .child_digest_sum
            .wrapping_add(child_entry_digest_from_raw(child, raw_value));
        if facts.header.is_some_and(|header| header.level() == 1) || child == partition {
            // A leaf holds a Child Entry, or a partition parents itself.
            cx.issue(
                VerifyIssueKind::Membership,
                Some(tree_key),
                Some(partition),
                None,
            );
            return;
        }
        cx.charge_memory(edge_bytes());
        if cx.truncated() {
            return;
        }
        walk.edges
            .push((partition, child, centroid_fingerprint(entry.model())));
        walk.charged = walk.charged.saturating_add(edge_bytes());
    }

    /// Notes one decoded `ChildDelta` epoch under `partition`.
    pub(super) fn absorb_child_delta(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        epoch: u64,
    ) {
        self.open_partition(cx, tree_key, partition);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            if let Some(prev) = facts.child_delta_last
                && prev.checked_add(1) != Some(epoch)
            {
                facts.child_delta_noncontiguous = true;
            }
            if facts.child_delta_first.is_none() {
                facts.child_delta_first = Some(epoch);
            }
            facts.child_delta_last = Some(epoch);
            facts.child_delta_count = facts.child_delta_count.saturating_add(1);
        }
    }

    /// Closes the open tree and reports every unclaimed Tree Manifest: its
    /// tree has no scanned partition bodies, so its root is missing.
    pub(super) fn finish(&mut self, cx: &mut Context<'_>) {
        self.close_walk(cx);
        for (tree_key, _) in std::mem::take(&mut self.trees) {
            if cx.truncated() {
                break;
            }
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(&tree_key),
                Some(PartitionKey::ROOT),
                None,
            );
            cx.release_memory(tree_manifest_bytes(&tree_key));
        }
    }

    /// Ensures the walk accumulates `partition` of `tree_key`, closing the
    /// previous partition or tree at its key-order boundary.
    fn open_partition(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
    ) {
        if self
            .walk
            .as_ref()
            .is_none_or(|walk| walk.tree_key != *tree_key)
        {
            self.close_walk(cx);
            let manifest = self.trees.remove(tree_key);
            if manifest.is_some() {
                cx.release_memory(tree_manifest_bytes(tree_key));
            }
            let estimate = self.synopsis_estimate;
            self.walk = Some(TreeWalk::new(tree_key.clone(), manifest, estimate, cx));
        }
        if let Some(walk) = self.walk.as_mut() {
            walk.open_partition(cx, partition);
        }
    }

    /// The bodies of the partition currently accumulating.
    fn current_facts(&mut self) -> Option<&mut PartitionFacts> {
        self.walk.as_mut().and_then(|walk| walk.current.as_mut())
    }

    fn close_walk(&mut self, cx: &mut Context<'_>) {
        if let Some(walk) = self.walk.take() {
            walk.finish(cx);
        }
    }
}

impl TreeWalk {
    fn new(
        tree_key: TreeKey,
        manifest: Option<TreeManifest>,
        synopsis_estimate: u64,
        cx: &mut Context<'_>,
    ) -> Self {
        let charged = size_of::<TreeWalk>() as u64 + tree_key.as_bytes().len() as u64;
        cx.charge_memory(charged);
        Self {
            tree_key,
            manifest,
            partitions: BTreeMap::new(),
            edges: Vec::new(),
            current: None,
            synopsis_estimate,
            charged,
        }
    }

    /// Ensures a facts accumulator exists for `partition`, closing the
    /// previous one at its key-order boundary.
    fn open_partition(&mut self, cx: &mut Context<'_>, partition: PartitionKey) {
        if self
            .current
            .as_ref()
            .is_some_and(|current| current.partition == partition)
        {
            return;
        }
        self.close_partition(cx);
        let facts = PartitionFacts::new(partition, cx.manifest, self.synopsis_estimate);
        cx.charge_memory(facts.charged);
        if cx.truncated() {
            return;
        }
        self.current = Some(facts);
    }

    /// Closes the open partition: checks its authoritative Header, transient
    /// `Centroid` rule (`iff ReceivingSplit`), exact entry count, and Synopsis
    /// rules, then retains its summary for the tree-level checks.
    fn close_partition(&mut self, cx: &mut Context<'_>) {
        let Some(facts) = self.current.take() else {
            return;
        };
        let partition = facts.partition;
        // Every partition with any body keys must carry its authoritative Header.
        if facts.header.is_none() {
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(&self.tree_key),
                Some(partition),
                None,
            );
        }
        if let Some(header) = facts.header {
            cx.note_actionable_partition(partition, header);
            if header.validate_for_partition(partition).is_err() {
                cx.issue(
                    VerifyIssueKind::InvalidEncoding,
                    Some(&self.tree_key),
                    Some(partition),
                    None,
                );
            }
            // `LeafCenter` exists if and only if the partition is a leaf.
            if facts.center.is_some() != (header.level() == 1) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(&self.tree_key),
                    Some(partition),
                    None,
                );
            }
            // Transient `LogicalKey::Centroid` exists if and only if the
            // partition is `ReceivingSplit`.
            let expects_centroid = header.state() == PartitionState::ReceivingSplit;
            if facts.centroid_fingerprint.is_some() != expects_centroid {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(&self.tree_key),
                    Some(partition),
                    None,
                );
            }
            let has_synopsis = cx.manifest.has_synopsis();
            let expects_drain_sidecar = header.has_drain_sidecar();
            let expects_drain_synopsis = expects_drain_sidecar && has_synopsis;
            if facts.drain_header.is_some() != expects_drain_sidecar {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(&self.tree_key),
                    Some(partition),
                    None,
                );
            }
            if facts.drain_synopsis.is_some() != expects_drain_synopsis {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(&self.tree_key),
                    Some(partition),
                    None,
                );
            }

            if header.level() == 1 {
                if expects_drain_sidecar {
                    if let Some(drain_header) = facts.drain_header {
                        cx.note_drain_entries(
                            header.level(),
                            header.entry_count(),
                            drain_header.entry_count(),
                        );
                        let source_matches = matches!(
                            header.transition(),
                            PartitionTransition::ReceivingSplit { source }
                                if drain_header.source() == source
                        );
                        if !source_matches {
                            cx.issue(
                                VerifyIssueKind::Reachability,
                                Some(&self.tree_key),
                                Some(partition),
                                None,
                            );
                        } else {
                            match header.with_drain(drain_header) {
                                Ok(effective)
                                    if facts.leaf_entries == u64::from(effective.entry_count()) => {
                                }
                                _ => cx.issue(
                                    VerifyIssueKind::CountMismatch,
                                    Some(&self.tree_key),
                                    Some(partition),
                                    None,
                                ),
                            }
                        }
                    }
                } else if facts.leaf_entries != u64::from(header.entry_count()) {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }

                if has_synopsis {
                    match (
                        &facts.synopsis,
                        expects_drain_synopsis,
                        &facts.drain_synopsis,
                    ) {
                        // A leaf requires its primary Synopsis when non-Tree-Key fields exist.
                        (None, _, _) => {
                            cx.issue(
                                VerifyIssueKind::Reachability,
                                Some(&self.tree_key),
                                Some(partition),
                                None,
                            );
                        }
                        (Some(stored), true, Some(drain)) => {
                            let mut combined = stored.clone();
                            if combined.merge(cx.manifest, drain).is_err()
                                || !conservative(&combined, &facts.recomputed, cx.manifest)
                            {
                                cx.issue(
                                    VerifyIssueKind::SynopsisNotConservative,
                                    Some(&self.tree_key),
                                    Some(partition),
                                    None,
                                );
                            }
                        }
                        // Missing DrainSynopsis was already reported above.
                        (Some(_), true, None) => {}
                        (Some(stored), false, _) => {
                            if !conservative(stored, &facts.recomputed, cx.manifest) {
                                cx.issue(
                                    VerifyIssueKind::SynopsisNotConservative,
                                    Some(&self.tree_key),
                                    Some(partition),
                                    None,
                                );
                            }
                        }
                    }
                } else if facts.synopsis.is_some() {
                    // Stray Synopsis on an index with zero non-Tree-Key fields.
                    cx.issue(
                        VerifyIssueKind::Reachability,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
                if facts.child_delta_count > 0 {
                    // Leaves never carry `ChildDelta` keys.
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
            } else {
                let expected = u64::from(header.entry_count());
                if facts.child_entries != expected {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
                if facts.child_digest_sum.to_be_bytes() != header.child_digest() {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
                let ce = header.cache_epoch();
                let deltas_valid = if ce == 0 {
                    facts.child_delta_count == 0
                } else if facts.child_delta_count == 0 {
                    // Bulk-built internal partitions start at `cache_epoch = 1`
                    // with zero `ChildDelta`s; every subsequent epoch writes one.
                    ce == 1
                } else {
                    let min_epoch = ce.saturating_sub(CHILD_DELTA_WINDOW).saturating_add(1);
                    !facts.child_delta_noncontiguous
                        && facts
                            .child_delta_first
                            .is_some_and(|first| first >= min_epoch)
                        && facts.child_delta_last == Some(ce)
                };
                if !deltas_valid {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
                if facts.synopsis.is_some() {
                    // An internal partition holds a Synopsis.
                    cx.issue(
                        VerifyIssueKind::Reachability,
                        Some(&self.tree_key),
                        Some(partition),
                        None,
                    );
                }
            }
        }
        cx.release_memory(facts.charged);
        let charged = summary_bytes();
        cx.charge_memory(charged);
        if cx.truncated() {
            return;
        }
        self.charged = self.charged.saturating_add(charged);
        self.partitions.insert(
            partition,
            PartitionSummary {
                level: facts.header.map(|header| header.level()),
                transition: facts.header.map(|header| header.transition()),
                centroid_fingerprint: facts.centroid_fingerprint,
            },
        );
    }

    /// Closes the last partition, charges the transient tree-check state,
    /// runs every tree-level check, and releases the walk's resident state.
    fn finish(mut self, cx: &mut Context<'_>) {
        self.close_partition(cx);
        let transients = (self.partitions.len() as u64)
            .saturating_add(self.edges.len() as u64)
            .saturating_mul(size_of::<(PartitionKey, PartitionKey)>() as u64);
        cx.charge_memory(transients);
        self.charged = self.charged.saturating_add(transients);
        if !cx.truncated() {
            self.check_tree(cx);
        }
        cx.release_memory(self.charged);
    }

    /// Runs the tree-level checks: allocator high-water mark, root
    /// existence, unique incoming references, legal transition references, and
    /// root-down reachability.
    fn check_tree(&self, cx: &mut Context<'_>) {
        let tree_key = &self.tree_key;
        let Some(manifest) = self.manifest else {
            // Partitions of a tree with no Tree Manifest.
            for partition in self.partitions.keys() {
                if cx.truncated() {
                    return;
                }
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(tree_key),
                    Some(*partition),
                    None,
                );
            }
            return;
        };
        let root = manifest.root();
        let high_water = manifest.partition_key_high_water();
        for partition in self.partitions.keys() {
            if cx.truncated() {
                return;
            }
            if *partition > high_water {
                cx.issue(
                    VerifyIssueKind::CountMismatch,
                    Some(tree_key),
                    Some(*partition),
                    None,
                );
            }
        }
        if !self.partitions.contains_key(&root) {
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(tree_key),
                Some(root),
                None,
            );
        }

        // Every edge: the target must exist, the parent must sit exactly one
        // level above, no child may have two incoming references, and any
        // transient `ReceivingSplit` Centroid on the child must match the
        // parent's `ChildEntry.model()`.
        let mut children: BTreeMap<PartitionKey, Vec<PartitionKey>> = BTreeMap::new();
        let mut incoming: BTreeMap<PartitionKey, PartitionKey> = BTreeMap::new();
        for (parent, child, expected_centroid) in &self.edges {
            if cx.truncated() {
                return;
            }
            children.entry(*parent).or_default().push(*child);
            if !self.partitions.contains_key(child) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(tree_key),
                    Some(*parent),
                    None,
                );
            }
            if let (Some(parent_summary), Some(child_summary)) =
                (self.partitions.get(parent), self.partitions.get(child))
            {
                if let (Some(parent_level), Some(child_level)) =
                    (parent_summary.level, child_summary.level)
                    && parent_level != child_level.saturating_add(1)
                {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(*parent),
                        None,
                    );
                }
                if let Some(actual_centroid) = child_summary.centroid_fingerprint
                    && actual_centroid != *expected_centroid
                {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(*parent),
                        None,
                    );
                }
            }
            match incoming.entry(*child) {
                Entry::Occupied(_) => {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(*child),
                        None,
                    );
                }
                Entry::Vacant(slot) => {
                    slot.insert(*parent);
                }
            }
        }

        // Unique incoming reference: every non-root partition has exactly
        // one, except the two targets of a root split in flight, which the
        // root Header's inline transition owns without edges.
        let root_targets = self
            .partitions
            .get(&root)
            .and_then(|summary| summary.transition)
            .and_then(split_targets);
        for partition in self.partitions.keys() {
            if cx.truncated() {
                return;
            }
            let edgeless = *partition == root
                || root_targets
                    .is_some_and(|(left, right)| left == *partition || right == *partition);
            if edgeless == incoming.contains_key(partition) {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree_key),
                    Some(*partition),
                    None,
                );
            }
        }

        // Legal inline transition references.
        for (partition, summary) in &self.partitions {
            if cx.truncated() {
                return;
            }
            match summary.transition {
                Some(PartitionTransition::ReceivingSplit { source }) => {
                    let names_back = self
                        .partitions
                        .get(&source)
                        .and_then(|summary| summary.transition)
                        .and_then(split_targets)
                        .is_some_and(|(left, right)| left == *partition || right == *partition);
                    if !names_back {
                        cx.issue(
                            VerifyIssueKind::Reachability,
                            Some(tree_key),
                            Some(*partition),
                            None,
                        );
                    }
                }
                Some(PartitionTransition::DrainingSplit { left, right }) => {
                    for target in [left, right] {
                        if cx.truncated() {
                            return;
                        }
                        if target > high_water {
                            cx.issue(
                                VerifyIssueKind::CountMismatch,
                                Some(tree_key),
                                Some(*partition),
                                None,
                            );
                        }
                        if target == root {
                            cx.issue(
                                VerifyIssueKind::Reachability,
                                Some(tree_key),
                                Some(*partition),
                                None,
                            );
                            continue;
                        }
                        match self.partitions.get(&target) {
                            Some(target_summary) => {
                                let names_back = matches!(
                                    target_summary.transition,
                                    Some(PartitionTransition::ReceivingSplit { source })
                                        if source == *partition
                                );
                                if !names_back {
                                    cx.issue(
                                        VerifyIssueKind::Reachability,
                                        Some(tree_key),
                                        Some(*partition),
                                        None,
                                    );
                                }
                                if let (Some(target_level), Some(source_level)) =
                                    (target_summary.level, summary.level)
                                    && target_level != source_level
                                {
                                    cx.issue(
                                        VerifyIssueKind::Reachability,
                                        Some(tree_key),
                                        Some(*partition),
                                        None,
                                    );
                                }
                            }
                            None => {
                                cx.issue(
                                    VerifyIssueKind::Reachability,
                                    Some(tree_key),
                                    Some(*partition),
                                    None,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Root-down reachability over Child Entry edges plus the drain links
        // of a split in flight.
        let mut visited = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(partition) = stack.pop() {
            if !visited.insert(partition) {
                continue;
            }
            if let Some(children) = children.get(&partition) {
                stack.extend(children);
            }
            if let Some(transition) = self
                .partitions
                .get(&partition)
                .and_then(|summary| summary.transition)
                && let Some((left, right)) = split_targets(transition)
            {
                if self.partitions.contains_key(&left) {
                    stack.push(left);
                }
                if self.partitions.contains_key(&right) {
                    stack.push(right);
                }
            }
        }
        for partition in self.partitions.keys() {
            if cx.truncated() {
                return;
            }
            if !visited.contains(partition) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(tree_key),
                    Some(*partition),
                    None,
                );
            }
        }
    }
}

/// The split targets named by one transition, when it is a split in flight.
fn split_targets(transition: PartitionTransition) -> Option<(PartitionKey, PartitionKey)> {
    match transition {
        PartitionTransition::DrainingSplit { left, right } => Some((left, right)),
        _ => None,
    }
}

/// Canonical `f32` coordinates (normalizing `-0.0` to `+0.0`) paired with the
/// exact dispersion bits for transient `ReceivingSplit` centroid verification.
fn centroid_fingerprint(model: &PartitionCentroid) -> [u8; 16] {
    let mut hash = Xxh3::with_seed(CENTROID_FINGERPRINT_SEED);
    hash.update(&model.dispersion().to_bits().to_le_bytes());
    for &component in model.components() {
        let bits = if component == 0.0 {
            0.0_f32.to_bits()
        } else {
            component.to_bits()
        };
        hash.update(&bits.to_le_bytes());
    }
    hash.digest128().to_le_bytes()
}

/// Whether the stored leaf Synopsis covers the synopsis rebuilt from the
/// scanned Leaf Entries: stored NULL flag, extrema, and Bloom bits must be
/// a superset, because synopses only ever expand.
fn conservative(
    stored: &PartitionSynopsis,
    recomputed: &PartitionSynopsis,
    manifest: &IndexManifest,
) -> bool {
    if stored.validate_bloom_consistency(manifest).is_err() || !recomputed.has_shape_for(manifest) {
        return false;
    }
    for (stored, recomputed) in stored.fields().iter().zip(recomputed.fields()) {
        if recomputed.has_null() && !stored.has_null() {
            return false;
        }
        if let Some(minimum) = recomputed.minimum() {
            let covered = stored.minimum().is_some_and(|stored_minimum| {
                typed_order(&stored_minimum, &minimum)
                    .is_some_and(|order| order != Ordering::Greater)
            });
            if !covered {
                return false;
            }
        }
        if let Some(maximum) = recomputed.maximum() {
            let covered = stored.maximum().is_some_and(|stored_maximum| {
                typed_order(&stored_maximum, &maximum).is_some_and(|order| order != Ordering::Less)
            });
            if !covered {
                return false;
            }
        }
        if let (Some(stored_bloom), Some(recomputed_bloom)) = (stored.bloom(), recomputed.bloom())
            && (stored_bloom.len() != recomputed_bloom.len()
                || stored_bloom
                    .iter()
                    .zip(recomputed_bloom.iter())
                    .any(|(stored, recomputed)| *recomputed & !*stored != 0))
        {
            return false;
        }
    }
    true
}

/// The resident estimate of one in-memory Partition Synopsis: zero when the
/// index has no non-Tree-Key fields, otherwise the fixed struct, one field
/// struct per non-Tree-Key field, and the exact Bloom bytes.
fn synopsis_estimate(manifest: &IndexManifest) -> u64 {
    if !manifest.has_synopsis() {
        return 0;
    }
    let fields = manifest.synopsis_field_indices().len() as u64;
    let bloom: u64 = manifest
        .synopsis_field_indices()
        .iter()
        .map(|&schema_idx| {
            manifest.bloom_parameters()[schema_idx].map_or(0, |parameters| {
                u64::from(parameters.bit_count()).div_ceil(8) + 1
            })
        })
        .sum();
    (size_of::<PartitionSynopsis>() as u64)
        .saturating_add(fields.saturating_mul(size_of::<FieldSynopsis>() as u64))
        .saturating_add(bloom)
}

/// The resident estimate of one Tree Manifest map entry.
fn tree_manifest_bytes(tree_key: &TreeKey) -> u64 {
    tree_key.as_bytes().len() as u64 + size_of::<TreeManifest>() as u64
}

/// The resident estimate of one retained partition summary map entry.
fn summary_bytes() -> u64 {
    2 * size_of::<(PartitionKey, PartitionSummary)>() as u64
}

/// The resident estimate of one recorded Child Entry edge.
fn edge_bytes() -> u64 {
    size_of::<(PartitionKey, PartitionKey, [u8; 16])>() as u64
}
