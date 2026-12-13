//! Tree Manifest, reverse binding, topology, exact-count, and
//! transition-reference checks.
//!
//! Partition bodies sort by `TreeId`, `PartitionKey`, then subkind —
//! `TreeReverse` (`pk = 0`, sorting strictly before every partition), then for
//! each `pk >= 1` Header, `LeafCenter` (leaves only), Leaf Entries, Child
//! Entries, and `ChildDelta`s — with the separate `LeafCounter` family merged
//! in ahead of each partition, so the ordered scan accumulates at most one
//! partition and one tree at a time. Closing a partition checks its
//! authoritative Header, Leaf Counter presence (`iff level == 1`), `LeafCenter`
//! presence (`iff level == 1`), and exact entry count. Closing a tree checks
//! `TreeReverse` presence, the index-wide `KeyAllocator` high-water mark, the
//! unique incoming Child Entry of every non-root partition (unconditional
//! Invariant 3), root agreement with `TreeManifest.root`, legal transition
//! references, and root-down reachability. Finalization checks unclaimed
//! `TreeManifest` entries and `O(1)`-RAM 128-bit bijection conservation
//! between `TreeManifest` (`0x03`) and `TreeReverse` (`0x04/[tree_id]/0`).

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use crate::api::{PartitionKey, TreeId, VerifyIssueKind};
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, LeafCounter, PartitionTransition, StoredHeader, TreeManifest,
    child_entry_digest_from_raw,
};

use super::Context;
use super::records::RecordLedger;

/// Domain-separates the `(tree_key, tree_id)` directory bijection sum.
const TREE_DIRECTORY_SUM_DOMAIN: u64 = 0x4b54_414e_4e01_b1a6;

/// One decoded Leaf Entry with its key context.
pub(super) struct LeafEntryItem<'a> {
    pub(super) tree_id: TreeId,
    pub(super) partition: PartitionKey,
    pub(super) id: &'a Bytes,
    /// The canonical scanned bytes, fingerprinted for the projection check.
    pub(super) raw_value: &'a Bytes,
}

/// The accumulated bodies of the partition currently being scanned.
pub(super) struct PartitionFacts {
    partition: PartitionKey,
    header: Option<StoredHeader>,
    /// The Leaf Counter, valid iff the partition is a leaf.
    counter: Option<LeafCounter>,
    /// The decoded `LeafCenter`, present iff the partition is a leaf.
    center: Option<LeafCenter>,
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
    pub(super) fn new(partition: PartitionKey) -> Self {
        Self {
            partition,
            header: None,
            counter: None,
            center: None,
            leaf_entries: 0,
            child_entries: 0,
            child_digest_sum: 0,
            child_delta_count: 0,
            child_delta_first: None,
            child_delta_last: None,
            child_delta_noncontiguous: false,
            charged: size_of::<PartitionFacts>() as u64,
        }
    }

    pub(super) const fn charged(&self) -> u64 {
        self.charged
    }

    pub(super) fn absorb_header(&mut self, header: StoredHeader) {
        self.header = Some(header);
    }

    pub(super) fn absorb_leaf_counter(&mut self, counter: LeafCounter) {
        self.counter = Some(counter);
    }

    pub(super) fn absorb_leaf_center(&mut self, center: LeafCenter) {
        self.center = Some(center);
    }

    pub(super) fn absorb_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: Option<&TreeKey>,
        id: &Bytes,
    ) {
        self.leaf_entries = self.leaf_entries.saturating_add(1);
        if self.header.is_some_and(|header| header.level() != 1) {
            cx.issue(
                VerifyIssueKind::Membership,
                tree_key,
                Some(self.partition),
                Some(id.clone()),
            );
        }
    }

    /// Absorbs one `ChildEntry`, returning `true` if the edge is structurally
    /// valid for tree-level topology checks.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: Option<&TreeKey>,
        child: PartitionKey,
        raw_value: &[u8],
    ) -> bool {
        self.child_entries = self.child_entries.saturating_add(1);
        self.child_digest_sum = self
            .child_digest_sum
            .wrapping_add(child_entry_digest_from_raw(child, raw_value));
        if self.header.is_some_and(|header| header.level() == 1) || child == self.partition {
            // A leaf holds a Child Entry, or a partition parents itself.
            cx.issue(
                VerifyIssueKind::Membership,
                tree_key,
                Some(self.partition),
                None,
            );
            return false;
        }
        true
    }

    pub(super) fn absorb_child_delta(&mut self, epoch: u64) {
        if let Some(prev) = self.child_delta_last
            && prev.checked_add(1) != Some(epoch)
        {
            self.child_delta_noncontiguous = true;
        }
        if self.child_delta_first.is_none() {
            self.child_delta_first = Some(epoch);
        }
        self.child_delta_last = Some(epoch);
        self.child_delta_count = self.child_delta_count.saturating_add(1);
    }

    /// Validates partition-local invariants (authoritative Header, Leaf Counter
    /// and `LeafCenter` presence iff leaf, exact entry counts, `child_digest`,
    /// and `ChildDelta` window contiguity), releases its memory charge, and
    /// returns the retained summary plus any decoded `LeafCenter`.
    pub(super) fn finish_and_validate(
        self,
        cx: &mut Context<'_>,
        tree_key: Option<&TreeKey>,
    ) -> (PartitionSummary, Option<LeafCenter>) {
        let partition = self.partition;
        // Every partition with any body keys must carry its authoritative Header.
        if self.header.is_none() {
            cx.issue(
                VerifyIssueKind::Reachability,
                tree_key,
                Some(partition),
                None,
            );
        }
        // A leaf's view needs its Leaf Counter, and an internal partition has
        // none; either mismatch leaves no exact view to check.
        let header = self
            .header
            .and_then(|stored| match stored.with_counter(self.counter) {
                Ok(header) => Some(header),
                Err(_) => {
                    cx.issue(
                        VerifyIssueKind::Reachability,
                        tree_key,
                        Some(partition),
                        None,
                    );
                    None
                }
            });
        if self.header.is_none() && self.counter.is_some() {
            cx.issue(
                VerifyIssueKind::Reachability,
                tree_key,
                Some(partition),
                None,
            );
        }
        if let Some(header) = header {
            cx.note_actionable_partition(header);
            if header.validate_for_partition(partition).is_err() {
                cx.issue(
                    VerifyIssueKind::InvalidEncoding,
                    tree_key,
                    Some(partition),
                    None,
                );
            }
            // `LeafCenter` exists if and only if the partition is a leaf.
            if self.center.is_some() != (header.level() == 1) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    tree_key,
                    Some(partition),
                    None,
                );
            }
            if header.level() == 1 {
                if self.leaf_entries != u64::from(header.entry_count()) {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        tree_key,
                        Some(partition),
                        None,
                    );
                }

                if self.child_delta_count > 0 {
                    // Leaves never carry `ChildDelta` keys.
                    cx.issue(VerifyIssueKind::Membership, tree_key, Some(partition), None);
                }
            } else {
                let expected = u64::from(header.entry_count());
                if self.child_entries != expected {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        tree_key,
                        Some(partition),
                        None,
                    );
                }
                if self.child_digest_sum.to_be_bytes() != header.child_digest() {
                    cx.issue(VerifyIssueKind::Membership, tree_key, Some(partition), None);
                }
                let ce = header.cache_epoch();
                let deltas_valid = if ce == 0 {
                    self.child_delta_count == 0
                } else if self.child_delta_count == 0 {
                    // Bulk-built internal partitions start at `cache_epoch = 1`
                    // with zero `ChildDelta`s; every subsequent epoch writes one.
                    ce == 1
                } else {
                    let min_epoch = ce.saturating_sub(CHILD_DELTA_WINDOW).saturating_add(1);
                    !self.child_delta_noncontiguous
                        && self
                            .child_delta_first
                            .is_some_and(|first| first >= min_epoch)
                        && self.child_delta_last == Some(ce)
                };
                if !deltas_valid {
                    cx.issue(VerifyIssueKind::Membership, tree_key, Some(partition), None);
                }
            }
        }
        cx.release_memory(self.charged);
        let summary = PartitionSummary {
            level: self.header.map(|header| header.level()),
            is_root: self.header.map(|header| header.is_root()),
            transition: self.header.map(|header| header.transition()),
        };
        (summary, self.center)
    }
}

/// The topology facts one closed partition retains for the tree-level
/// checks.
#[derive(Clone, Copy)]
pub(super) struct PartitionSummary {
    /// The level from the Header; `None` when the Header is missing.
    level: Option<u32>,
    /// Whether `header.is_root()` (`parent_hint == None`); `None` when Header is missing.
    is_root: Option<bool>,
    /// The persisted inline transition; `None` when the Header is missing.
    transition: Option<PartitionTransition>,
}

/// The accumulated topology of the tree currently being scanned.
struct TreeWalk {
    tree_id: TreeId,
    /// Decoded `TreeReverse` Tree Key, arriving at `pk = 0` before any
    /// partition body of `tree_id`.
    tree_key: Option<TreeKey>,
    /// Root Partition Key claimed from `TreeManifest`, if a manifest named
    /// `tree_id`.
    manifest_root: Option<PartitionKey>,
    high_water: Option<u64>,
    /// Valid `LeafEntry` rows observed in `tree_id` and folded into
    /// `RecordLedger`, used to fold the leaf-side `(tree_key, tree_id)` binding
    /// sum once at tree close.
    observed_leaf_entries: u64,
    /// One summary per partition holding any body, in Partition Key order.
    partitions: BTreeMap<PartitionKey, PartitionSummary>,
    /// The recorded Child Entry edges as `(parent, child)`.
    edges: Vec<(PartitionKey, PartitionKey)>,
    current: Option<PartitionFacts>,
    /// The bytes this walk charges the memory limit.
    charged: u64,
}

/// The ledger of Tree Manifests plus the one tree currently accumulating.
pub(super) struct TopologyLedger {
    /// Unclaimed `TreeManifest` roots keyed by `TreeId`; entries are inserted
    /// while scanning `0x03` and removed as each `TreeId` begins in `0x04`.
    trees: BTreeMap<TreeId, PartitionKey>,
    /// Index-wide `KeyAllocator` high-water mark read in the snapshot.
    high_water: Option<u64>,
    /// Optional caller-supplied `TreeKey` for single-tree audits, used as
    /// issue-hash fallback when `TreeReverse` is missing or undecodable.
    scoped_tree_key: Option<TreeKey>,
    manifest_count: u64,
    reverse_count: u64,
    manifest_dir_sum: u128,
    reverse_dir_sum: u128,
    duplicate_tree_id: bool,
    walk: Option<TreeWalk>,
}

impl TopologyLedger {
    pub(super) fn new(high_water: Option<u64>, scoped_tree_key: Option<TreeKey>) -> Self {
        Self {
            trees: BTreeMap::new(),
            high_water,
            scoped_tree_key,
            manifest_count: 0,
            reverse_count: 0,
            manifest_dir_sum: 0,
            reverse_dir_sum: 0,
            duplicate_tree_id: false,
            walk: None,
        }
    }

    /// Resolves the best known `TreeKey` for `tree_id` to populate redacted
    /// issue hashes on decode errors.
    pub(super) fn tree_key_for(&self, tree_id: TreeId) -> Option<&TreeKey> {
        self.walk
            .as_ref()
            .filter(|walk| walk.tree_id == tree_id)
            .and_then(|walk| walk.tree_key.as_ref())
            .or(self.scoped_tree_key.as_ref())
    }

    /// Notes one decoded Tree Manifest directory entry.
    pub(super) fn note_tree_manifest(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        manifest: TreeManifest,
    ) {
        let tree_id = manifest.tree_id();
        if self.high_water.is_some_and(|hw| tree_id.get() > hw) {
            cx.issue(VerifyIssueKind::CountMismatch, Some(tree_key), None, None);
        }
        self.manifest_count = self.manifest_count.saturating_add(1);
        self.manifest_dir_sum = self
            .manifest_dir_sum
            .wrapping_add(tree_dir_hash(tree_key.as_bytes(), tree_id));
        match self.trees.entry(tree_id) {
            Entry::Occupied(_) => {
                self.duplicate_tree_id = true;
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree_key),
                    Some(manifest.root()),
                    None,
                );
            }
            Entry::Vacant(slot) => {
                cx.charge_memory(tree_manifest_entry_bytes());
                if cx.truncated() {
                    return;
                }
                slot.insert(manifest.root());
            }
        }
    }

    /// Notes one decoded `TreeReverse` entry (`0x04 / [tree_id] / [0u64]`).
    pub(super) fn absorb_tree_reverse(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        tree_key: TreeKey,
    ) {
        self.ensure_tree(cx, records, tree_id);
        if cx.truncated() {
            return;
        }
        self.reverse_count = self.reverse_count.saturating_add(1);
        self.reverse_dir_sum = self
            .reverse_dir_sum
            .wrapping_add(tree_dir_hash(tree_key.as_bytes(), tree_id));
        if let Some(walk) = self.walk.as_mut() {
            let bytes = tree_key.as_bytes().len() as u64;
            cx.charge_memory(bytes);
            if cx.truncated() {
                return;
            }
            walk.charged = walk.charged.saturating_add(bytes);
            walk.tree_key = Some(tree_key);
        }
    }

    /// Notes one decoded partition Header.
    pub(super) fn absorb_header(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
        header: StoredHeader,
    ) {
        self.open_partition(cx, records, tree_id, partition);
        if let Some(facts) = self.current_facts() {
            facts.absorb_header(header);
        }
    }

    /// Notes one decoded Leaf Counter.
    pub(super) fn absorb_leaf_counter(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
        counter: LeafCounter,
    ) {
        self.open_partition(cx, records, tree_id, partition);
        if let Some(facts) = self.current_facts() {
            facts.absorb_leaf_counter(counter);
        }
    }

    /// Notes one decoded `LeafCenter`, which must precede the leaf's entries.
    pub(super) fn absorb_leaf_center(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
        center: LeafCenter,
    ) {
        self.open_partition(cx, records, tree_id, partition);
        if let Some(facts) = self.current_facts() {
            facts.absorb_leaf_center(center);
        }
    }

    /// Notes one decoded Leaf Entry: counts it and, when a full-index record
    /// ledger is active, folds it into the streaming conservation sums.
    pub(super) fn absorb_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        mut records: Option<&mut RecordLedger>,
        item: LeafEntryItem<'_>,
    ) {
        let (tree_id, partition, id) = (item.tree_id, item.partition, item.id);
        self.open_partition(cx, records.as_deref_mut(), tree_id, partition);
        if cx.truncated() {
            return;
        }
        let fallback_tk = self.scoped_tree_key.as_ref();
        if let Some(walk) = self.walk.as_mut() {
            let issue_tk = walk.tree_key.as_ref().or(fallback_tk);
            if let Some(facts) = walk.current.as_mut() {
                facts.absorb_leaf_entry(cx, issue_tk, id);
            }
            if let Some(records) = records
                && records.observe_leaf_entry(cx, issue_tk, tree_id, partition, id, item.raw_value)
            {
                walk.observed_leaf_entries = walk.observed_leaf_entries.saturating_add(1);
            }
        }
    }

    /// Notes one decoded Child Entry: counts it, folds its homomorphic digest,
    /// and records its edge.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
        child: PartitionKey,
        raw_value: &[u8],
    ) {
        self.open_partition(cx, records, tree_id, partition);
        if cx.truncated() {
            return;
        }
        let fallback_tk = self.scoped_tree_key.as_ref();
        let Some(walk) = self.walk.as_mut() else {
            return;
        };
        let issue_tk = walk.tree_key.as_ref().or(fallback_tk);
        let Some(facts) = walk.current.as_mut() else {
            return;
        };
        if !facts.absorb_child_entry(cx, issue_tk, child, raw_value) {
            return;
        }
        cx.charge_memory(edge_bytes());
        if cx.truncated() {
            return;
        }
        walk.edges.push((partition, child));
        walk.charged = walk.charged.saturating_add(edge_bytes());
    }

    /// Notes one decoded `ChildDelta` epoch under `partition`.
    pub(super) fn absorb_child_delta(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
    ) {
        self.open_partition(cx, records, tree_id, partition);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.absorb_child_delta(epoch);
        }
    }

    /// Closes the open tree, reports every unclaimed Tree Manifest, and
    /// verifies `TreeManifest <-> TreeReverse` bijection conservation.
    pub(super) fn finish(&mut self, cx: &mut Context<'_>, records: Option<&mut RecordLedger>) {
        self.close_walk(cx, records);
        for (_tree_id, root) in std::mem::take(&mut self.trees) {
            if cx.truncated() {
                break;
            }
            cx.issue(
                VerifyIssueKind::Reachability,
                self.scoped_tree_key.as_ref(),
                Some(root),
                None,
            );
            cx.release_memory(tree_manifest_entry_bytes());
        }
        if !cx.truncated()
            && !self.duplicate_tree_id
            && self.manifest_count == self.reverse_count
            && self.manifest_dir_sum != self.reverse_dir_sum
        {
            cx.issue(
                VerifyIssueKind::Membership,
                self.scoped_tree_key.as_ref(),
                None,
                None,
            );
        }
    }

    /// Ensures the active walk targets `tree_id`, closing the previous tree at
    /// its key-order boundary.
    fn ensure_tree(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
    ) {
        if self
            .walk
            .as_ref()
            .is_some_and(|walk| walk.tree_id == tree_id)
        {
            return;
        }
        self.close_walk(cx, records);
        let manifest_root = self.trees.remove(&tree_id);
        if manifest_root.is_some() {
            cx.release_memory(tree_manifest_entry_bytes());
        }
        let high_water = self.high_water;
        self.walk = Some(TreeWalk::new(tree_id, manifest_root, high_water, cx));
    }

    /// Ensures the walk accumulates `partition` of `tree_id`, closing the
    /// previous partition or tree at its key-order boundary.
    fn open_partition(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        tree_id: TreeId,
        partition: PartitionKey,
    ) {
        self.ensure_tree(cx, records, tree_id);
        let fallback_tk = self.scoped_tree_key.as_ref();
        if let Some(walk) = self.walk.as_mut() {
            walk.open_partition(cx, partition, fallback_tk);
        }
    }

    /// The bodies of the partition currently accumulating.
    fn current_facts(&mut self) -> Option<&mut PartitionFacts> {
        self.walk.as_mut().and_then(|walk| walk.current.as_mut())
    }

    fn close_walk(&mut self, cx: &mut Context<'_>, records: Option<&mut RecordLedger>) {
        if let Some(walk) = self.walk.take() {
            walk.finish(cx, records, self.scoped_tree_key.as_ref());
        }
    }
}

impl TreeWalk {
    fn new(
        tree_id: TreeId,
        manifest_root: Option<PartitionKey>,
        high_water: Option<u64>,
        cx: &mut Context<'_>,
    ) -> Self {
        let charged = size_of::<TreeWalk>() as u64;
        cx.charge_memory(charged);
        Self {
            tree_id,
            tree_key: None,
            manifest_root,
            high_water,
            observed_leaf_entries: 0,
            partitions: BTreeMap::new(),
            edges: Vec::new(),
            current: None,
            charged,
        }
    }

    /// Ensures a facts accumulator exists for `partition`, closing the
    /// previous one at its key-order boundary.
    fn open_partition(
        &mut self,
        cx: &mut Context<'_>,
        partition: PartitionKey,
        fallback_tk: Option<&TreeKey>,
    ) {
        if self
            .current
            .as_ref()
            .is_some_and(|current| current.partition == partition)
        {
            return;
        }
        self.close_partition(cx, fallback_tk);
        let facts = PartitionFacts::new(partition);
        cx.charge_memory(facts.charged);
        if cx.truncated() {
            return;
        }
        self.current = Some(facts);
    }

    /// Closes the open partition: checks its authoritative Header, `LeafCenter`
    /// rule, and exact entry count, then retains its summary for the tree-level
    /// checks.
    fn close_partition(&mut self, cx: &mut Context<'_>, fallback_tk: Option<&TreeKey>) {
        let Some(facts) = self.current.take() else {
            return;
        };
        let partition = facts.partition;
        let issue_tk = self.tree_key.as_ref().or(fallback_tk);
        let (summary, _center) = facts.finish_and_validate(cx, issue_tk);
        let charged = summary_bytes();
        cx.charge_memory(charged);
        if cx.truncated() {
            return;
        }
        self.charged = self.charged.saturating_add(charged);
        self.partitions.insert(partition, summary);
    }

    /// Closes the last partition, folds the tree's leaf-side record binding
    /// into `records`, charges the transient tree-check state, runs every
    /// tree-level check, and releases the walk's resident state.
    fn finish(
        mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        fallback_tk: Option<&TreeKey>,
    ) {
        self.close_partition(cx, fallback_tk);
        if !cx.truncated()
            && let Some(records) = records
        {
            if let Some(tree_key) = self.tree_key.as_ref() {
                records.note_tree_leaf_binding(tree_key, self.tree_id, self.observed_leaf_entries);
            } else if self.observed_leaf_entries > 0 {
                records.invalidate_tree_binding();
            }
        }
        let transients = (self.partitions.len() as u64)
            .saturating_add(self.edges.len() as u64)
            .saturating_mul(size_of::<(PartitionKey, PartitionKey)>() as u64);
        cx.charge_memory(transients);
        self.charged = self.charged.saturating_add(transients);
        if !cx.truncated() {
            self.check_tree(cx, fallback_tk);
        }
        cx.release_memory(self.charged);
    }

    /// Runs the tree-level checks: `TreeReverse` presence, allocator
    /// high-water mark, root existence, unique incoming references, legal
    /// transition references, and root-down reachability.
    fn check_tree(&self, cx: &mut Context<'_>, fallback_tk: Option<&TreeKey>) {
        let issue_tk = self.tree_key.as_ref().or(fallback_tk);
        if self.tree_key.is_none() {
            cx.issue(
                VerifyIssueKind::Reachability,
                issue_tk,
                self.manifest_root,
                None,
            );
        }
        let Some(root) = self.manifest_root else {
            if self.high_water.is_some_and(|hw| self.tree_id.get() > hw) {
                cx.issue(VerifyIssueKind::CountMismatch, issue_tk, None, None);
            }
            if self.partitions.is_empty() {
                // An orphan `TreeReverse` with no Tree Manifest and no partitions.
                cx.issue(VerifyIssueKind::Reachability, issue_tk, None, None);
                return;
            }
            // Partitions of a tree with no Tree Manifest.
            for partition in self.partitions.keys() {
                if cx.truncated() {
                    return;
                }
                cx.issue(
                    VerifyIssueKind::Reachability,
                    issue_tk,
                    Some(*partition),
                    None,
                );
            }
            return;
        };
        if let Some(high_water) = self.high_water {
            if root.get() > high_water {
                cx.issue(VerifyIssueKind::CountMismatch, issue_tk, Some(root), None);
            }
            for partition in self.partitions.keys() {
                if cx.truncated() {
                    return;
                }
                if partition.get() > high_water {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        issue_tk,
                        Some(*partition),
                        None,
                    );
                }
            }
        }
        if !self.partitions.contains_key(&root) {
            cx.issue(VerifyIssueKind::Reachability, issue_tk, Some(root), None);
        }

        // Every edge: the target must exist, the parent must sit exactly one
        // level above, and no child may have two incoming references.
        let mut children: BTreeMap<PartitionKey, Vec<PartitionKey>> = BTreeMap::new();
        let mut incoming: BTreeMap<PartitionKey, PartitionKey> = BTreeMap::new();
        for (parent, child) in &self.edges {
            if cx.truncated() {
                return;
            }
            children.entry(*parent).or_default().push(*child);
            if !self.partitions.contains_key(child) {
                cx.issue(VerifyIssueKind::Reachability, issue_tk, Some(*parent), None);
            }
            if let (Some(parent_summary), Some(child_summary)) =
                (self.partitions.get(parent), self.partitions.get(child))
                && let (Some(parent_level), Some(child_level)) =
                    (parent_summary.level, child_summary.level)
                && parent_level != child_level.saturating_add(1)
            {
                cx.issue(VerifyIssueKind::Membership, issue_tk, Some(*parent), None);
            }
            match incoming.entry(*child) {
                Entry::Occupied(_) => {
                    cx.issue(VerifyIssueKind::Membership, issue_tk, Some(*child), None);
                }
                Entry::Vacant(slot) => {
                    slot.insert(*parent);
                }
            }
        }

        // Unconditional Invariant 3: every non-root partition has strictly one
        // incoming `ChildEntry`, the root has none, and `header.is_root()`
        // agrees with `partition == manifest.root()`.
        for (partition, summary) in &self.partitions {
            if cx.truncated() {
                return;
            }
            let is_root = *partition == root;
            if is_root == incoming.contains_key(partition) {
                cx.issue(
                    VerifyIssueKind::Membership,
                    issue_tk,
                    Some(*partition),
                    None,
                );
            }
            if summary.is_root.is_some_and(|flag| flag != is_root) {
                cx.issue(
                    VerifyIssueKind::Membership,
                    issue_tk,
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
                            issue_tk,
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
                        if self.high_water.is_some_and(|hw| target.get() > hw) {
                            cx.issue(
                                VerifyIssueKind::CountMismatch,
                                issue_tk,
                                Some(*partition),
                                None,
                            );
                        }
                        if target == root {
                            cx.issue(
                                VerifyIssueKind::Reachability,
                                issue_tk,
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
                                        issue_tk,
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
                                        issue_tk,
                                        Some(*partition),
                                        None,
                                    );
                                }
                            }
                            None => {
                                cx.issue(
                                    VerifyIssueKind::Reachability,
                                    issue_tk,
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

        // Root-down reachability purely over `ChildEntry` edges (Invariant 3).
        let mut visited = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(partition) = stack.pop() {
            if !visited.insert(partition) {
                continue;
            }
            if let Some(children) = children.get(&partition) {
                stack.extend(children);
            }
        }
        for partition in self.partitions.keys() {
            if cx.truncated() {
                return;
            }
            if !visited.contains(partition) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    issue_tk,
                    Some(*partition),
                    None,
                );
            }
        }
    }
}

/// Computes the 128-bit domain-separated digest for one `(tree_key, tree_id)`
/// pair in the `TreeManifest <-> TreeReverse` bijection sum.
fn tree_dir_hash(tree_key: &[u8], tree_id: TreeId) -> u128 {
    let mut hasher = Xxh3::with_seed(TREE_DIRECTORY_SUM_DOMAIN);
    hasher.update(&(tree_key.len() as u64).to_le_bytes());
    hasher.update(tree_key);
    hasher.update(&tree_id.get().to_be_bytes());
    hasher.digest128()
}

/// The split targets named by one transition, when it is a split in flight.
fn split_targets(transition: PartitionTransition) -> Option<(PartitionKey, PartitionKey)> {
    match transition {
        PartitionTransition::DrainingSplit { left, right } => Some((left, right)),
        _ => None,
    }
}

/// The resident estimate of one unclaimed `TreeManifest` map entry.
fn tree_manifest_entry_bytes() -> u64 {
    2 * size_of::<(TreeId, PartitionKey)>() as u64
}

/// The resident estimate of one retained partition summary map entry.
fn summary_bytes() -> u64 {
    2 * size_of::<(PartitionKey, PartitionSummary)>() as u64
}

/// The resident estimate of one recorded Child Entry edge.
fn edge_bytes() -> u64 {
    size_of::<(PartitionKey, PartitionKey)>() as u64
}
