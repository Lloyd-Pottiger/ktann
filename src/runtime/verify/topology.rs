//! Strictly `O(1)`-RAM Tree Manifest, reverse binding, topology, exact-count,
//! and transition-reference verification.
//!
//! Instead of buffering per-tree `ManifestEntry` maps, per-partition
//! `PartitionSummary` maps, or `ChildEntry` edge lists in memory, this module
//! proves whole-forest topology and directory integrity with four commutative
//! [`MultisetDigest`] conservation equations plus exact counts:
//!
//! 1. **Directory bijection (`Domain::VerifyTreeBinding`)**: every
//!    `TreeManifest` (`0x03`) hashes `(tree_id, tree_key_hash)` and every
//!    `TreeReverse` (`0x04`) hashes `(tree_id, tree_key_hash)`. Because `0x03`
//!    keys are unique by `TreeKey` and `0x04` keys are unique by `TreeId`,
//!    equal counts and digests prove a 1-to-1 bijection with no duplicate
//!    `TreeId`s, missing reverses, orphan reverses, or mismatched values.
//! 2. **Root conservation (`Domain::VerifyTreeRoot`)**: every `TreeManifest`
//!    hashes `(tree_id, root)` and every `PartitionHeader` with
//!    `is_root() == true` (`parent_hint == None`) hashes `(tree_id, partition)`.
//! 3. **Tree-edge conservation (`Domain::VerifyEdge`)**: every non-root
//!    `PartitionHeader` hashes `(tree_id, partition, level)` and every
//!    `ChildEntry(parent, child)` hashes `(tree_id, child, parent.level - 1)`.
//!    Because every edge strictly decreases a finite positive integer `level`,
//!    the graph is necessarily acyclic; equal counts and digests therefore
//!    prove every non-root partition has in-degree 1, every root has in-degree
//!    0, every parent sits exactly one level above its child, and every
//!    partition is reachable from its tree's unique `TreeManifest.root`.
//! 4. **Split-transition pairing (`Domain::VerifySplitPair`)**: every
//!    `DrainingSplit { left, right }` emits two directed pairs
//!    `(tree_id, source, left, level)` and `(tree_id, source, right, level)`,
//!    while every `ReceivingSplit { source }` emits one directed pair
//!    `(tree_id, source, self, level)`. Equal counts and digests prove exact
//!    same-level 1-to-2 pairing and exclude root targets (since a root forbids
//!    non-`Ready` transitions).
//!
//! Partition bodies sort by `(TreeId, PartitionKey, subkind)` — `Header`,
//! `LeafCenter` (leaves only), `LeafEntry`, `ChildEntry`, `ChildDelta` — with
//! `LeafCounter` (`0x02`) and `TreeReverse` (`0x04`) merged in ahead of each
//! partition and tree, so only one [`PartitionFacts`] accumulator is ever live.

use bytes::Bytes;

use crate::api::{PartitionKey, TreeId, VerifyIssueKind};
use crate::search::rabitq::{CentroidFormat, LeafCenter};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{TreeKey, tree_key_hash};
use crate::storage::values::{
    CHILD_DELTA_WINDOW, LeafCounter, PartitionTransition, StoredHeader, TreeManifest,
    child_entry_digest_from_raw,
};

use super::Context;
use super::records::RecordLedger;

/// One decoded Leaf Entry with its key context.
pub(super) struct LeafEntryItem<'a> {
    pub(super) tree_id: TreeId,
    pub(super) partition: PartitionKey,
    pub(super) id: &'a Bytes,
    /// The canonical scanned bytes, fingerprinted for the projection check.
    pub(super) raw_value: &'a Bytes,
}

/// The validated summary returned when a single partition finishes streaming.
#[derive(Clone, Copy)]
pub(super) struct PartitionOutcome {
    header: Option<StoredHeader>,
    valid_for_partition: bool,
}

impl PartitionOutcome {
    /// Returns whether the partition's Header had `is_root() == true` (`None`
    /// if missing).
    pub(super) fn is_root(self) -> Option<bool> {
        self.header.map(StoredHeader::is_root)
    }
}

/// The accumulated bodies of the single partition currently being scanned.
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
    child_digest_sum: MultisetDigest,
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
            child_digest_sum: MultisetDigest::ZERO,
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
        tree_key_hash: [u8; 32],
        id: &Bytes,
    ) {
        self.leaf_entries = self.leaf_entries.saturating_add(1);
        if self.header.is_some_and(|header| header.level() != 1) {
            cx.issue_with_hash(
                VerifyIssueKind::Membership,
                tree_key_hash,
                Some(self.partition),
                Some(id.clone()),
            );
        }
    }

    /// Absorbs one `ChildEntry`, returning the child's required level
    /// (`parent.level - 1`) when the edge is structurally valid for tree-level
    /// edge conservation.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_key_hash: [u8; 32],
        child: PartitionKey,
        format: CentroidFormat,
        raw_value: &[u8],
    ) -> Option<u32> {
        self.child_entries = self.child_entries.saturating_add(1);
        self.child_digest_sum += child_entry_digest_from_raw(child, raw_value);
        if self.header.is_some_and(|header| header.level() == 1) || child == self.partition {
            // A leaf holds a Child Entry, or a partition parents itself.
            cx.issue_with_hash(
                VerifyIssueKind::Membership,
                tree_key_hash,
                Some(self.partition),
                None,
            );
            return None;
        }
        // `Header` (`0x00`) sorts before `ChildEntry` (`0x05`), so `None` here
        // means the Header is absent (reported when this partition closes).
        let header = self.header?;
        if format
            != CentroidFormat::for_child_level(cx.manifest.config().dimension(), header.level())
        {
            cx.issue_with_hash(
                VerifyIssueKind::InvalidEncoding,
                tree_key_hash,
                Some(self.partition),
                None,
            );
        }
        Some(header.level() - 1)
    }

    pub(super) fn absorb_child_delta(
        &mut self,
        cx: &mut Context<'_>,
        tree_key_hash: [u8; 32],
        epoch: u64,
        added_format: Option<CentroidFormat>,
    ) {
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
        if let Some(format) = added_format
            && let Some(header) = self.header
            && header.level() > 1
            && format
                != CentroidFormat::for_child_level(cx.manifest.config().dimension(), header.level())
        {
            cx.issue_with_hash(
                VerifyIssueKind::InvalidEncoding,
                tree_key_hash,
                Some(self.partition),
                None,
            );
        }
    }

    /// Validates partition-local invariants (authoritative Header, Leaf Counter
    /// and `LeafCenter` presence iff leaf, exact entry counts, `child_digest`,
    /// and `ChildDelta` window contiguity), releases its memory charge, and
    /// returns the partition's outcome plus any decoded `LeafCenter`.
    pub(super) fn finish_and_validate(
        self,
        cx: &mut Context<'_>,
        tree_key_hash: [u8; 32],
    ) -> (PartitionOutcome, Option<LeafCenter>) {
        let partition = self.partition;
        // Every partition with any body keys must carry its authoritative Header.
        if self.header.is_none() {
            cx.issue_with_hash(
                VerifyIssueKind::Reachability,
                tree_key_hash,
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
                    cx.issue_with_hash(
                        VerifyIssueKind::Reachability,
                        tree_key_hash,
                        Some(partition),
                        None,
                    );
                    None
                }
            });
        let mut valid_for_partition = false;
        if let Some(header) = header {
            cx.note_actionable_partition(header);
            if header.validate_for_partition(partition).is_err() {
                cx.issue_with_hash(
                    VerifyIssueKind::InvalidEncoding,
                    tree_key_hash,
                    Some(partition),
                    None,
                );
            } else {
                valid_for_partition = true;
            }
            // `LeafCenter` exists if and only if the partition is a leaf.
            if self.center.is_some() != (header.level() == 1) {
                cx.issue_with_hash(
                    VerifyIssueKind::Reachability,
                    tree_key_hash,
                    Some(partition),
                    None,
                );
            }
            if header.level() == 1 {
                if self.leaf_entries != u64::from(header.entry_count()) {
                    cx.issue_with_hash(
                        VerifyIssueKind::CountMismatch,
                        tree_key_hash,
                        Some(partition),
                        None,
                    );
                }

                if self.child_delta_count > 0 {
                    // Leaves never carry `ChildDelta` keys.
                    cx.issue_with_hash(
                        VerifyIssueKind::Membership,
                        tree_key_hash,
                        Some(partition),
                        None,
                    );
                }
            } else {
                let expected = u64::from(header.entry_count());
                if self.child_entries != expected {
                    cx.issue_with_hash(
                        VerifyIssueKind::CountMismatch,
                        tree_key_hash,
                        Some(partition),
                        None,
                    );
                }
                if self.child_digest_sum.to_be_bytes() != header.child_digest() {
                    cx.issue_with_hash(
                        VerifyIssueKind::Membership,
                        tree_key_hash,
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
                    cx.issue_with_hash(
                        VerifyIssueKind::Membership,
                        tree_key_hash,
                        Some(partition),
                        None,
                    );
                }
            }
        }
        cx.release_memory(self.charged);
        let outcome = PartitionOutcome {
            header: self.header,
            valid_for_partition,
        };
        (outcome, self.center)
    }
}

/// Commutative `O(1)`-RAM topology and directory conservation accumulators,
/// shared by single-process `Index::verify`, `Index::verify_tree`, and
/// distributed shard reduction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TopologyConservation {
    pub(crate) manifest_count: u64,
    pub(crate) manifest_binding_sum: MultisetDigest,
    pub(crate) reverse_count: u64,
    pub(crate) reverse_binding_sum: MultisetDigest,
    pub(crate) manifest_root_count: u64,
    pub(crate) manifest_root_sum: MultisetDigest,
    pub(crate) header_root_count: u64,
    pub(crate) header_root_sum: MultisetDigest,
    pub(crate) non_root_header_count: u64,
    pub(crate) non_root_header_sum: MultisetDigest,
    pub(crate) incoming_edge_count: u64,
    pub(crate) incoming_edge_sum: MultisetDigest,
    pub(crate) draining_pair_count: u64,
    pub(crate) draining_pair_sum: MultisetDigest,
    pub(crate) receiving_pair_count: u64,
    pub(crate) receiving_pair_sum: MultisetDigest,
    pub(crate) max_observed_id: u64,
}

impl TopologyConservation {
    /// Folds another disjoint shard's topology conservation accumulators into
    /// `self`.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.manifest_count = self.manifest_count.saturating_add(other.manifest_count);
        self.manifest_binding_sum += other.manifest_binding_sum;
        self.reverse_count = self.reverse_count.saturating_add(other.reverse_count);
        self.reverse_binding_sum += other.reverse_binding_sum;
        self.manifest_root_count = self
            .manifest_root_count
            .saturating_add(other.manifest_root_count);
        self.manifest_root_sum += other.manifest_root_sum;
        self.header_root_count = self
            .header_root_count
            .saturating_add(other.header_root_count);
        self.header_root_sum += other.header_root_sum;
        self.non_root_header_count = self
            .non_root_header_count
            .saturating_add(other.non_root_header_count);
        self.non_root_header_sum += other.non_root_header_sum;
        self.incoming_edge_count = self
            .incoming_edge_count
            .saturating_add(other.incoming_edge_count);
        self.incoming_edge_sum += other.incoming_edge_sum;
        self.draining_pair_count = self
            .draining_pair_count
            .saturating_add(other.draining_pair_count);
        self.draining_pair_sum += other.draining_pair_sum;
        self.receiving_pair_count = self
            .receiving_pair_count
            .saturating_add(other.receiving_pair_count);
        self.receiving_pair_sum += other.receiving_pair_sum;
        self.max_observed_id = self.max_observed_id.max(other.max_observed_id);
    }

    /// Evaluates the four global topology conservation equations, invoking
    /// `emit` for each violated invariant.
    ///
    /// When `check_tree_binding` is `false` (single-tree `verify_tree`), the
    /// caller already validated the single `TreeManifest`/`TreeReverse` pair
    /// directly. When `skip_root_flag_membership` is `true`, the caller already
    /// reported a per-partition root-flag mismatch directly.
    pub(crate) fn check(
        &self,
        check_tree_binding: bool,
        skip_root_flag_membership: bool,
        mut emit: impl FnMut(VerifyIssueKind),
    ) {
        if check_tree_binding {
            if self.manifest_count != self.reverse_count {
                emit(VerifyIssueKind::Reachability);
            } else if self.manifest_binding_sum != self.reverse_binding_sum {
                emit(VerifyIssueKind::Membership);
            }
        }

        let roots_match = self.manifest_root_count == self.header_root_count
            && self.manifest_root_sum == self.header_root_sum;
        let edges_match = self.non_root_header_count == self.incoming_edge_count
            && self.non_root_header_sum == self.incoming_edge_sum;

        let total_headers = self
            .header_root_count
            .saturating_add(self.non_root_header_count);
        let expected_headers = self
            .manifest_root_count
            .saturating_add(self.incoming_edge_count);
        let pure_root_flag_shift = !roots_match && total_headers == expected_headers;

        if !roots_match {
            if pure_root_flag_shift {
                if !skip_root_flag_membership {
                    emit(VerifyIssueKind::Membership);
                }
            } else {
                emit(VerifyIssueKind::Reachability);
            }
        }

        if !edges_match {
            if self.non_root_header_count > self.incoming_edge_count {
                // When a root Header had its `parent_hint` corrupted to non-zero,
                // `total_headers == expected_headers` already classified the
                // mismatch as `Membership` above; any other surplus of non-root
                // Headers proves unreachable orphan partition(s).
                if !pure_root_flag_shift {
                    emit(VerifyIssueKind::Reachability);
                }
            } else {
                // Duplicate incoming edges, level mismatches, incoming edges to
                // a root, or dangling child edges all surface as `Membership`.
                emit(VerifyIssueKind::Membership);
            }
        }

        if self.draining_pair_count != self.receiving_pair_count
            || self.draining_pair_sum != self.receiving_pair_sum
        {
            emit(VerifyIssueKind::Reachability);
        }
    }

    fn note_id(&mut self, id: u64) {
        self.max_observed_id = self.max_observed_id.max(id);
    }
}

/// Additional single-tree authority context used only by scoped `verify_tree`.
struct ScopedTree {
    tree_key_hash: [u8; 32],
    manifest_root: Option<PartitionKey>,
    saw_reverse: bool,
    reported_root_flag_mismatch: bool,
}

/// `O(1)`-RAM streaming directory and topology conservation ledger.
pub(super) struct TopologyLedger {
    conservation: TopologyConservation,
    /// Optional index-wide `KeyAllocator` high-water mark for inline checks in
    /// single-process `verify` / `verify_tree` (`None` during sharded audits,
    /// where `merge_verify_shards` checks `max_observed_id` globally).
    high_water: Option<u64>,
    /// Single-tree authority when running `verify_tree`.
    scoped: Option<ScopedTree>,
    /// Most recent `TreeReverse` delivered ahead of `Partition` keys by the
    /// merged `0x04` cursor (at most one active tree at a time).
    active_reverse: Option<(TreeId, [u8; 32])>,
    /// Tree currently open in `0x05` / `0x02` along with the redacted
    /// `TreeKey` hash captured when it opened, so advancing `active_reverse`
    /// to the next tree never zeroes the prior tree's closing hash.
    active_tree: Option<(TreeId, [u8; 32])>,
    /// Partition currently streaming in `0x05` / `0x02`.
    current: Option<PartitionFacts>,
}

impl TopologyLedger {
    /// Creates a streaming ledger for full-index or sharded verification.
    pub(super) fn new(high_water: Option<u64>) -> Self {
        Self {
            conservation: TopologyConservation::default(),
            high_water,
            scoped: None,
            active_reverse: None,
            active_tree: None,
            current: None,
        }
    }

    /// Creates a streaming ledger scoped to a single tree (`verify_tree`).
    pub(super) fn for_tree(
        high_water: Option<u64>,
        tree_key: &TreeKey,
        tree_id: TreeId,
        tree_manifest: Option<TreeManifest>,
    ) -> Self {
        let tk_hash = tree_key_hash(tree_key);
        Self {
            conservation: TopologyConservation::default(),
            high_water,
            scoped: Some(ScopedTree {
                tree_key_hash: tk_hash,
                manifest_root: tree_manifest.map(TreeManifest::root),
                saw_reverse: false,
                reported_root_flag_mismatch: false,
            }),
            active_reverse: Some((tree_id, tk_hash)),
            active_tree: None,
            current: None,
        }
    }

    /// Resolves the best known redacted `TreeKey` hash for `tree_id` to
    /// populate issue hashes on decode errors across `0x04` and `0x05`.
    pub(super) fn tree_key_hash_for(&self, tree_id: TreeId) -> [u8; 32] {
        if let Some((active_tid, hash)) = self.active_tree
            && active_tid == tree_id
        {
            return hash;
        }
        if let Some((rev_tid, hash)) = self.active_reverse
            && rev_tid == tree_id
        {
            return hash;
        }
        self.scoped
            .as_ref()
            .map_or([0; 32], |scoped| scoped.tree_key_hash)
    }

    /// Records a read-only `TreeReverse` lookup (`Partitions` shard mode),
    /// binding `tree_id` to its redacted `tree_key_hash` without mutating
    /// `0x04` conservation counts or reporting `0x04` issues.
    pub(super) fn set_lookup_reverse(&mut self, tree_id: TreeId, tree_key: &TreeKey) {
        self.active_reverse = Some((tree_id, tree_key_hash(tree_key)));
    }

    /// Notes one decoded `TreeManifest` directory entry (`0x03`).
    pub(super) fn note_tree_manifest(
        &mut self,
        cx: &mut Context<'_>,
        tree_key: &TreeKey,
        manifest: TreeManifest,
    ) {
        let tree_id = manifest.tree_id();
        let root = manifest.root();
        self.conservation.note_id(tree_id.get());
        self.conservation.note_id(root.get());
        super::check_manifest_high_water(cx, self.high_water, tree_key, manifest);
        let tk_hash = tree_key_hash(tree_key);
        self.conservation.manifest_count = self.conservation.manifest_count.saturating_add(1);
        self.conservation.manifest_binding_sum += tree_binding_hash(tree_id, tk_hash);
        self.conservation.manifest_root_count =
            self.conservation.manifest_root_count.saturating_add(1);
        self.conservation.manifest_root_sum += tree_root_hash(tree_id, root);
    }

    /// Notes one decoded `TreeReverse` entry (`0x04 / [tree_id]`).
    pub(super) fn absorb_tree_reverse(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        tree_key: &TreeKey,
    ) {
        let tk_hash = tree_key_hash(tree_key);
        self.conservation.note_id(tree_id.get());
        if self.high_water.is_some_and(|hw| tree_id.get() > hw) {
            cx.issue_with_hash(VerifyIssueKind::CountMismatch, tk_hash, None, None);
        }
        self.conservation.reverse_count = self.conservation.reverse_count.saturating_add(1);
        self.conservation.reverse_binding_sum += tree_binding_hash(tree_id, tk_hash);
        if let Some(scoped) = self.scoped.as_mut() {
            scoped.saw_reverse = true;
            if tk_hash != scoped.tree_key_hash {
                cx.issue_with_hash(VerifyIssueKind::Membership, tk_hash, None, None);
            }
            if scoped.manifest_root.is_none() {
                cx.issue_with_hash(VerifyIssueKind::Reachability, tk_hash, None, None);
            }
        } else {
            self.active_reverse = Some((tree_id, tk_hash));
        }
    }

    /// Notes one decoded partition Header.
    pub(super) fn absorb_header(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        partition: PartitionKey,
        header: StoredHeader,
    ) {
        self.open_partition(cx, tree_id, partition);
        if let Some(facts) = self.current.as_mut() {
            facts.absorb_header(header);
        }
    }

    /// Notes one decoded Leaf Counter.
    pub(super) fn absorb_leaf_counter(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        partition: PartitionKey,
        counter: LeafCounter,
    ) {
        self.open_partition(cx, tree_id, partition);
        if let Some(facts) = self.current.as_mut() {
            facts.absorb_leaf_counter(counter);
        }
    }

    /// Notes one decoded `LeafCenter`, which must precede the leaf's entries.
    pub(super) fn absorb_leaf_center(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        partition: PartitionKey,
        center: LeafCenter,
    ) {
        self.open_partition(cx, tree_id, partition);
        if let Some(facts) = self.current.as_mut() {
            facts.absorb_leaf_center(center);
        }
    }

    /// Notes one decoded Leaf Entry: counts it and, when a record ledger is
    /// active, folds it into the streaming conservation sums under the holding
    /// tree's redacted `TreeKey` hash.
    pub(super) fn absorb_leaf_entry(
        &mut self,
        cx: &mut Context<'_>,
        records: Option<&mut RecordLedger>,
        item: LeafEntryItem<'_>,
    ) {
        let (tree_id, partition, id) = (item.tree_id, item.partition, item.id);
        self.open_partition(cx, tree_id, partition);
        if cx.truncated() {
            return;
        }
        let hash = self.tree_key_hash_for(tree_id);
        if let Some(facts) = self.current.as_mut() {
            facts.absorb_leaf_entry(cx, hash, id);
        }
        if let Some(records) = records {
            records.observe_leaf_entry(cx, hash, tree_id, partition, id, item.raw_value);
        }
    }

    /// Notes one decoded Child Entry: validates its partition-local digest and
    /// level-specific centroid format, and folds its incoming edge into the
    /// streaming edge conservation sum.
    pub(super) fn absorb_child_entry(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        partition: PartitionKey,
        child: PartitionKey,
        format: CentroidFormat,
        raw_value: &[u8],
    ) {
        self.open_partition(cx, tree_id, partition);
        if cx.truncated() {
            return;
        }
        self.conservation.note_id(child.get());
        let hash = self.tree_key_hash_for(tree_id);
        let Some(facts) = self.current.as_mut() else {
            return;
        };
        if let Some(child_level) = facts.absorb_child_entry(cx, hash, child, format, raw_value) {
            self.conservation.incoming_edge_count =
                self.conservation.incoming_edge_count.saturating_add(1);
            self.conservation.incoming_edge_sum += edge_hash(tree_id, child, child_level);
        }
    }

    /// Notes one decoded `ChildDelta` epoch and optional inline centroid format
    /// under `partition`.
    pub(super) fn absorb_child_delta(
        &mut self,
        cx: &mut Context<'_>,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
        added_format: Option<CentroidFormat>,
    ) {
        self.open_partition(cx, tree_id, partition);
        if cx.truncated() {
            return;
        }
        let hash = self.tree_key_hash_for(tree_id);
        if let Some(facts) = self.current.as_mut() {
            facts.absorb_child_delta(cx, hash, epoch, added_format);
        }
    }

    /// Closes the last active partition without running global conservation
    /// checks, returning the commutative accumulators for distributed shard
    /// reduction.
    pub(super) fn finish_shard(mut self, cx: &mut Context<'_>) -> TopologyConservation {
        self.close_partition(cx);
        self.conservation
    }

    /// Closes the last active partition and evaluates all tree/forest-wide
    /// conservation equations for a complete single-process audit.
    pub(super) fn finish(mut self, cx: &mut Context<'_>) {
        self.close_partition(cx);
        if cx.truncated() {
            return;
        }
        let (check_binding, skip_root_flag_membership, issue_hash) = match self.scoped {
            Some(ref scoped) => {
                if let Some(root) = scoped.manifest_root
                    && !scoped.saw_reverse
                {
                    cx.issue_with_hash(
                        VerifyIssueKind::Reachability,
                        scoped.tree_key_hash,
                        Some(root),
                        None,
                    );
                }
                (
                    false,
                    scoped.reported_root_flag_mismatch,
                    scoped.tree_key_hash,
                )
            }
            None => (true, false, [0; 32]),
        };
        if cx.truncated() {
            return;
        }
        self.conservation
            .check(check_binding, skip_root_flag_membership, |kind| {
                cx.issue_with_hash(kind, issue_hash, None, None);
            });
    }

    /// Ensures the active partition accumulator targets `(tree_id, partition)`,
    /// closing the previous partition at its key-order boundary.
    fn open_partition(&mut self, cx: &mut Context<'_>, tree_id: TreeId, partition: PartitionKey) {
        if self
            .active_tree
            .is_some_and(|(active_tid, _)| active_tid == tree_id)
            && self
                .current
                .as_ref()
                .is_some_and(|current| current.partition == partition)
        {
            return;
        }
        self.close_partition(cx);
        let new_tree = self
            .active_tree
            .is_none_or(|(active_tid, _)| active_tid != tree_id);
        let hash = if new_tree {
            let captured = self
                .active_reverse
                .filter(|&(rev_tid, _)| rev_tid == tree_id)
                .map(|(_, hash)| hash)
                .or_else(|| self.scoped.as_ref().map(|scoped| scoped.tree_key_hash))
                .unwrap_or([0; 32]);
            self.active_tree = Some((tree_id, captured));
            captured
        } else {
            self.active_tree.map_or([0; 32], |(_, captured)| captured)
        };
        self.conservation.note_id(tree_id.get());
        self.conservation.note_id(partition.get());

        if let Some(hw) = self.high_water {
            if new_tree
                && tree_id.get() > hw
                && self.active_reverse.is_none_or(|(tid, _)| tid != tree_id)
            {
                cx.issue_with_hash(VerifyIssueKind::CountMismatch, hash, None, None);
            }
            if partition.get() > hw {
                cx.issue_with_hash(VerifyIssueKind::CountMismatch, hash, Some(partition), None);
            }
        }
        let facts = PartitionFacts::new(partition);
        cx.charge_memory(facts.charged);
        if cx.truncated() {
            return;
        }
        self.current = Some(facts);
    }

    /// Validates and closes the active partition, folding its Header and inline
    /// transition into the `O(1)` conservation accumulators.
    fn close_partition(&mut self, cx: &mut Context<'_>) {
        let (Some((tree_id, hash)), Some(facts)) = (self.active_tree, self.current.take()) else {
            return;
        };
        let partition = facts.partition;
        let (outcome, _center) = facts.finish_and_validate(cx, hash);
        let Some(header) = outcome.header else {
            return;
        };

        if let Some(scoped) = self.scoped.as_mut()
            && let Some(root) = scoped.manifest_root
            && header.is_root() != (partition == root)
        {
            scoped.reported_root_flag_mismatch = true;
            cx.issue_with_hash(VerifyIssueKind::Membership, hash, Some(partition), None);
        }

        if header.is_root() {
            self.conservation.header_root_count =
                self.conservation.header_root_count.saturating_add(1);
            self.conservation.header_root_sum += tree_root_hash(tree_id, partition);
        } else {
            self.conservation.non_root_header_count =
                self.conservation.non_root_header_count.saturating_add(1);
            self.conservation.non_root_header_sum += edge_hash(tree_id, partition, header.level());
        }

        if outcome.valid_for_partition {
            match header.transition() {
                PartitionTransition::Ready => {}
                PartitionTransition::DrainingSplit { left, right } => {
                    self.conservation.note_id(left.get());
                    self.conservation.note_id(right.get());
                    if let Some(hw) = self.high_water {
                        for target in [left, right] {
                            if target.get() > hw {
                                cx.issue_with_hash(
                                    VerifyIssueKind::CountMismatch,
                                    hash,
                                    Some(partition),
                                    None,
                                );
                            }
                        }
                    }
                    self.conservation.draining_pair_count =
                        self.conservation.draining_pair_count.saturating_add(2);
                    self.conservation.draining_pair_sum +=
                        split_pair_hash(tree_id, partition, left, header.level());
                    self.conservation.draining_pair_sum +=
                        split_pair_hash(tree_id, partition, right, header.level());
                }
                PartitionTransition::ReceivingSplit { source } => {
                    self.conservation.note_id(source.get());
                    if self.high_water.is_some_and(|hw| source.get() > hw) {
                        cx.issue_with_hash(
                            VerifyIssueKind::CountMismatch,
                            hash,
                            Some(partition),
                            None,
                        );
                    }
                    self.conservation.receiving_pair_count =
                        self.conservation.receiving_pair_count.saturating_add(1);
                    self.conservation.receiving_pair_sum +=
                        split_pair_hash(tree_id, source, partition, header.level());
                }
            }
        }
    }
}

/// Hashes one `(tree_id, tree_key_hash)` directory binding element.
fn tree_binding_hash(tree_id: TreeId, tree_key_hash: [u8; 32]) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifyTreeBinding, |e| {
        e.u64(tree_id.get()).fixed(&tree_key_hash);
    })
}

/// Hashes one `(tree_id, root_partition)` tree root element.
fn tree_root_hash(tree_id: TreeId, root: PartitionKey) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifyTreeRoot, |e| {
        e.u64(tree_id.get()).u64(root.get());
    })
}

/// Hashes one `(tree_id, partition, level)` non-root partition / incoming edge
/// element.
fn edge_hash(tree_id: TreeId, partition: PartitionKey, level: u32) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifyEdge, |e| {
        e.u64(tree_id.get())
            .u64(partition.get())
            .u64(u64::from(level));
    })
}

/// Hashes one directed split pair `(tree_id, source, target, level)`.
fn split_pair_hash(
    tree_id: TreeId,
    source: PartitionKey,
    target: PartitionKey,
    level: u32,
) -> MultisetDigest {
    MultisetDigest::element(Domain::VerifySplitPair, |e| {
        e.u64(tree_id.get())
            .u64(source.get())
            .u64(target.get())
            .u64(u64::from(level));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tid(v: u64) -> TreeId {
        TreeId::new(v).expect("tid")
    }

    fn pk(v: u64) -> PartitionKey {
        PartitionKey::new(v).expect("pk")
    }

    fn check(cons: &TopologyConservation) -> Vec<VerifyIssueKind> {
        let mut out = Vec::new();
        cons.check(true, false, |kind| out.push(kind));
        out
    }

    #[test]
    fn split_pair_conservation_catches_level_mismatch_and_unpaired_targets() {
        // Balanced level-2 DrainingSplit(10 -> {11, 12}) matches two level-2
        // ReceivingSplit(source=10) targets even across separate shards.
        let shard_a = TopologyConservation {
            draining_pair_count: 2,
            draining_pair_sum: split_pair_hash(tid(1), pk(10), pk(11), 2)
                + split_pair_hash(tid(1), pk(10), pk(12), 2),
            ..TopologyConservation::default()
        };
        let shard_b = TopologyConservation {
            receiving_pair_count: 1,
            receiving_pair_sum: split_pair_hash(tid(1), pk(10), pk(11), 2),
            ..TopologyConservation::default()
        };
        let shard_c = TopologyConservation {
            receiving_pair_count: 1,
            receiving_pair_sum: split_pair_hash(tid(1), pk(10), pk(12), 2),
            ..TopologyConservation::default()
        };

        let mut merged = shard_a;
        merged.merge(&shard_b);
        merged.merge(&shard_c);
        assert!(check(&merged).is_empty());

        // Flipping one target's level from 2 to 1 keeps counts equal (2 == 2)
        // but breaks the split-pair digest -> Reachability.
        let mut bad_level = shard_a;
        bad_level.merge(&shard_b);
        bad_level.receiving_pair_count += 1;
        bad_level.receiving_pair_sum += split_pair_hash(tid(1), pk(10), pk(12), 1);
        assert_eq!(check(&bad_level), vec![VerifyIssueKind::Reachability]);
    }

    #[test]
    fn directory_and_edge_conservation_classify_every_defect_kind() {
        let h1 = [1_u8; 32];
        let h2 = [2_u8; 32];

        // Healthy 2-level tree split across two shards: root pk(2) -> leaf pk(1).
        let mut meta = TopologyConservation {
            manifest_count: 1,
            manifest_binding_sum: tree_binding_hash(tid(1), h1),
            reverse_count: 1,
            reverse_binding_sum: tree_binding_hash(tid(1), h1),
            manifest_root_count: 1,
            manifest_root_sum: tree_root_hash(tid(1), pk(2)),
            ..TopologyConservation::default()
        };
        let parts = TopologyConservation {
            header_root_count: 1,
            header_root_sum: tree_root_hash(tid(1), pk(2)),
            non_root_header_count: 1,
            non_root_header_sum: edge_hash(tid(1), pk(1), 1),
            incoming_edge_count: 1,
            incoming_edge_sum: edge_hash(tid(1), pk(1), 1),
            ..TopologyConservation::default()
        };
        meta.merge(&parts);
        assert!(check(&meta).is_empty());

        // Mismatched TreeReverse value -> Membership.
        let mut bad_rev = meta;
        bad_rev.reverse_binding_sum = tree_binding_hash(tid(1), h2);
        assert_eq!(check(&bad_rev), vec![VerifyIssueKind::Membership]);

        // Missing TreeReverse -> Reachability.
        let mut missing_rev = meta;
        missing_rev.reverse_count = 0;
        missing_rev.reverse_binding_sum = MultisetDigest::ZERO;
        assert_eq!(check(&missing_rev), vec![VerifyIssueKind::Reachability]);

        // Level mismatch (parent thinks child is level 2, child is level 1) -> Membership.
        let mut bad_edge = meta;
        bad_edge.incoming_edge_sum = edge_hash(tid(1), pk(1), 2);
        assert_eq!(check(&bad_edge), vec![VerifyIssueKind::Membership]);

        // Orphan non-root partition -> Reachability.
        let mut orphan = meta;
        orphan.non_root_header_count += 1;
        orphan.non_root_header_sum += edge_hash(tid(1), pk(9), 1);
        assert_eq!(check(&orphan), vec![VerifyIssueKind::Reachability]);
    }
}
