//! Tree Manifest, topology, exact-count, and transition-reference checks.
//!
//! Partition bodies sort by Tree Key, Partition Key, then subkind — Header,
//! `LeafCenter` (leaves only), Leaf Entries, Child Entries, and `ChildDelta`s
//! — with the separate `LeafCounter` family merged in ahead of each partition,
//! so the ordered scan accumulates at most one partition and one tree at a
//! time. Closing a partition checks its authoritative Header, Leaf Counter
//! Counter presence (`iff level == 1`), `LeafCenter` presence (`iff level == 1`),
//! and exact entry count. Closing a tree checks the index-wide Partition Key
//! allocator high-water mark, the unique incoming Child Entry of every non-root
//! partition (unconditional Invariant 3), root agreement with
//! `TreeManifest.root`, legal transition references, and root-down reachability.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;

use crate::api::{PartitionKey, VerifyIssueKind};
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, LeafCounter, PartitionTransition, StoredHeader, TreeManifest,
    child_entry_digest_from_raw,
};

use super::Context;
use super::records::RecordLedger;

/// One decoded Leaf Entry with its key context.
pub(super) struct LeafEntryItem<'a> {
    pub(super) tree_key: &'a TreeKey,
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
        tree_key: &TreeKey,
        id: &Bytes,
    ) {
        self.leaf_entries = self.leaf_entries.saturating_add(1);
        if self.header.is_some_and(|header| header.level() != 1) {
            cx.issue(
                VerifyIssueKind::Membership,
                Some(tree_key),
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
        tree_key: &TreeKey,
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
                Some(tree_key),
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
        tree_key: &TreeKey,
    ) -> (PartitionSummary, Option<LeafCenter>) {
        let partition = self.partition;
        // Every partition with any body keys must carry its authoritative Header.
        if self.header.is_none() {
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(tree_key),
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
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                    None
                }
            });
        if self.header.is_none() && self.counter.is_some() {
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(tree_key),
                Some(partition),
                None,
            );
        }
        if let Some(header) = header {
            cx.note_actionable_partition(header);
            if header.validate_for_partition(partition).is_err() {
                cx.issue(
                    VerifyIssueKind::InvalidEncoding,
                    Some(tree_key),
                    Some(partition),
                    None,
                );
            }
            // `LeafCenter` exists if and only if the partition is a leaf.
            if self.center.is_some() != (header.level() == 1) {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    Some(tree_key),
                    Some(partition),
                    None,
                );
            }
            if header.level() == 1 {
                if self.leaf_entries != u64::from(header.entry_count()) {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                }

                if self.child_delta_count > 0 {
                    // Leaves never carry `ChildDelta` keys.
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                }
            } else {
                let expected = u64::from(header.entry_count());
                if self.child_entries != expected {
                    cx.issue(
                        VerifyIssueKind::CountMismatch,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
                }
                if self.child_digest_sum.to_be_bytes() != header.child_digest() {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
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
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree_key),
                        Some(partition),
                        None,
                    );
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
    tree_key: TreeKey,
    manifest: Option<TreeManifest>,
    high_water: Option<PartitionKey>,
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
    /// Tree Manifests not yet claimed by a scanned partition, in Tree Key
    /// order; partition bodies sort after the whole directory.
    trees: BTreeMap<TreeKey, TreeManifest>,
    /// Index-wide `PartitionKeyAllocator` high-water mark read in the snapshot.
    high_water: Option<PartitionKey>,
    walk: Option<TreeWalk>,
}

impl TopologyLedger {
    pub(super) fn new(high_water: Option<PartitionKey>) -> Self {
        Self {
            trees: BTreeMap::new(),
            high_water,
            walk: None,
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
        header: StoredHeader,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.absorb_header(header);
        }
    }

    /// Notes one decoded Leaf Counter.
    pub(super) fn absorb_leaf_counter(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        counter: LeafCounter,
    ) {
        self.open_partition(cx, tree_key, partition);
        if let Some(facts) = self.current_facts() {
            facts.absorb_leaf_counter(counter);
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
            facts.absorb_leaf_center(center);
        }
    }

    /// Notes one decoded Leaf Entry: counts it and, when a full-index record
    /// ledger is active, folds it into the streaming conservation sums.
    pub(super) fn absorb_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        item: LeafEntryItem<'_>,
    ) {
        let (tree_key, partition, id) = (item.tree_key, item.partition, item.id);
        self.open_partition(cx, tree_key, partition);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.absorb_leaf_entry(cx, tree_key, id);
        }
        if let Some(records) = records {
            records.observe_leaf_entry(cx, tree_key, partition, id, item.raw_value);
        }
    }

    /// Notes one decoded Child Entry: counts it, folds its homomorphic digest,
    /// and records its edge.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        child: PartitionKey,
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
        if !facts.absorb_child_entry(cx, tree_key, child, raw_value) {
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
        tree_key: &TreeKey,
        partition: PartitionKey,
        epoch: u64,
    ) {
        self.open_partition(cx, tree_key, partition);
        if cx.truncated() {
            return;
        }
        if let Some(facts) = self.current_facts() {
            facts.absorb_child_delta(epoch);
        }
    }

    /// Closes the open tree and reports every unclaimed Tree Manifest: its
    /// tree has no scanned partition bodies, so its root is missing.
    pub(super) fn finish(&mut self, cx: &mut Context<'_>) {
        self.close_walk(cx);
        for (tree_key, manifest) in std::mem::take(&mut self.trees) {
            if cx.truncated() {
                break;
            }
            cx.issue(
                VerifyIssueKind::Reachability,
                Some(&tree_key),
                Some(manifest.root()),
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
            let high_water = self.high_water;
            self.walk = Some(TreeWalk::new(tree_key.clone(), manifest, high_water, cx));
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
        high_water: Option<PartitionKey>,
        cx: &mut Context<'_>,
    ) -> Self {
        let charged = size_of::<TreeWalk>() as u64 + tree_key.as_bytes().len() as u64;
        cx.charge_memory(charged);
        Self {
            tree_key,
            manifest,
            high_water,
            partitions: BTreeMap::new(),
            edges: Vec::new(),
            current: None,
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
    fn close_partition(&mut self, cx: &mut Context<'_>) {
        let Some(facts) = self.current.take() else {
            return;
        };
        let partition = facts.partition;
        let (summary, _center) = facts.finish_and_validate(cx, &self.tree_key);
        let charged = summary_bytes();
        cx.charge_memory(charged);
        if cx.truncated() {
            return;
        }
        self.charged = self.charged.saturating_add(charged);
        self.partitions.insert(partition, summary);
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
        if let Some(high_water) = self.high_water {
            if root > high_water {
                cx.issue(
                    VerifyIssueKind::CountMismatch,
                    Some(tree_key),
                    Some(root),
                    None,
                );
            }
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
        // level above, and no child may have two incoming references.
        let mut children: BTreeMap<PartitionKey, Vec<PartitionKey>> = BTreeMap::new();
        let mut incoming: BTreeMap<PartitionKey, PartitionKey> = BTreeMap::new();
        for (parent, child) in &self.edges {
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
                && let (Some(parent_level), Some(child_level)) =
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
                    Some(tree_key),
                    Some(*partition),
                    None,
                );
            }
            if summary.is_root.is_some_and(|flag| flag != is_root) {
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
                        if self.high_water.is_some_and(|hw| target > hw) {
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
    size_of::<(PartitionKey, PartitionKey)>() as u64
}
