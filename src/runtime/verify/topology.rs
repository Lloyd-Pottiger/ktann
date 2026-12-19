//! Strictly `O(1)`-RAM Tree Manifest, reverse binding, topology, exact-count,
//! and transition-reference verification.
//!
//! Whole-forest topology and directory integrity are proven in `O(1)` memory
//! with four commutative [`MultisetDigest`] conservation equations plus exact
//! counts (no per-tree, per-partition, or edge maps):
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

use crate::api::{PartitionKey, Result, TreeId, VerifyIssueKind};
use crate::search::rabitq::{CentroidFormat, LeafCenter};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{TreeKey, tree_key_hash};
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{
    CHILD_DELTA_WINDOW, LeafCounter, PartitionTransition, StoredHeader, TreeManifest,
    child_entry_digest_from_raw,
};

use super::records::RecordLedger;
use super::{ConservationPair, Context};

/// One validated Leaf Entry with its key context.
pub(super) struct LeafEntryItem<'a> {
    pub(super) tree_id: TreeId,
    pub(super) partition: PartitionKey,
    pub(super) id: &'a Bytes,
    /// Pre-validated canonical non-Tree-Key field bytes, fingerprinted for the
    /// projection conservation sum.
    pub(super) fields_bytes: &'a [u8],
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

/// Scope governing which global topology conservation equations
/// [`TopologyConservation::check`] evaluates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ConservationScope {
    /// Full-index or distributed shard reduction: evaluate all four equations.
    FullForest,
    /// Scoped `verify_tree`: the single `TreeManifest`/`TreeReverse` pair was
    /// already checked directly, and root-flag mismatch may already have been
    /// reported per partition.
    SingleTree { skip_root_flag_membership: bool },
}

/// Commutative `O(1)`-RAM topology and directory conservation accumulators,
/// shared by single-process `Index::verify`, `Index::verify_tree`, and
/// distributed shard reduction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TopologyConservation {
    /// `TreeManifest` (`lhs`) <-> `TreeReverse` (`rhs`) directory bijection.
    pub(crate) tree_binding: ConservationPair,
    /// `TreeManifest.root` (`lhs`) <-> `PartitionHeader(is_root)` (`rhs`).
    pub(crate) tree_root: ConservationPair,
    /// Non-root `PartitionHeader` (`lhs`) <-> incoming `ChildEntry` (`rhs`).
    pub(crate) edges: ConservationPair,
    /// `DrainingSplit` targets (`lhs`) <-> `ReceivingSplit` sources (`rhs`).
    pub(crate) split_pairs: ConservationPair,
    pub(crate) max_observed_id: u64,
}

impl TopologyConservation {
    /// Folds another disjoint shard's topology conservation accumulators into
    /// `self`.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.tree_binding.merge(&other.tree_binding);
        self.tree_root.merge(&other.tree_root);
        self.edges.merge(&other.edges);
        self.split_pairs.merge(&other.split_pairs);
        self.max_observed_id = self.max_observed_id.max(other.max_observed_id);
    }

    /// Evaluates the global topology conservation equations applicable to
    /// `scope`, invoking `emit` for each violated invariant.
    pub(crate) fn check(&self, scope: ConservationScope, mut emit: impl FnMut(VerifyIssueKind)) {
        let skip_root_flag_membership = match scope {
            ConservationScope::FullForest => {
                if self.tree_binding.lhs.count != self.tree_binding.rhs.count {
                    emit(VerifyIssueKind::Reachability);
                } else if self.tree_binding.lhs.sum != self.tree_binding.rhs.sum {
                    emit(VerifyIssueKind::Membership);
                }
                false
            }
            ConservationScope::SingleTree {
                skip_root_flag_membership,
            } => skip_root_flag_membership,
        };

        let roots_match = self.tree_root.matches();
        let edges_match = self.edges.matches();

        let total_headers = self
            .tree_root
            .rhs
            .count
            .saturating_add(self.edges.lhs.count);
        let expected_headers = self
            .tree_root
            .lhs
            .count
            .saturating_add(self.edges.rhs.count);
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
            if self.edges.lhs.count > self.edges.rhs.count {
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

        if !self.split_pairs.matches() {
            emit(VerifyIssueKind::Reachability);
        }
    }

    /// Encodes the canonical `KTANNVF` topology-conservation wire fields.
    pub(crate) fn encode(&self, w: &mut Encoder) {
        self.tree_binding.encode(w);
        self.tree_root.encode(w);
        self.edges.encode(w);
        self.split_pairs.encode(w);
        w.u64(self.max_observed_id);
    }

    /// Decodes the canonical `KTANNVF` topology-conservation wire fields.
    pub(crate) fn decode(r: &mut Decoder<&[u8]>) -> Result<Self> {
        Ok(Self {
            tree_binding: ConservationPair::decode(r)?,
            tree_root: ConservationPair::decode(r)?,
            edges: ConservationPair::decode(r)?,
            split_pairs: ConservationPair::decode(r)?,
            max_observed_id: r.u64()?,
        })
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
    /// Index-wide `KeyAllocator` high-water mark observed from `0x07` during
    /// full/`Metadata` scans or pre-loaded for `verify_tree`, evaluated once
    /// against `max_observed_id` on completion.
    key_allocator_high_water: Option<u64>,
    /// Whether `KeyAllocator` (`0x07`) was visited (valid or corrupt) or
    /// pre-checked by `verify_tree`.
    saw_key_allocator: bool,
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
    pub(super) fn new() -> Self {
        Self {
            conservation: TopologyConservation::default(),
            key_allocator_high_water: None,
            saw_key_allocator: false,
            scoped: None,
            active_reverse: None,
            active_tree: None,
            current: None,
        }
    }

    /// Creates a streaming ledger scoped to a single tree (`verify_tree`).
    pub(super) fn for_tree(
        key_allocator_high_water: Option<u64>,
        tree_key: &TreeKey,
        tree_id: TreeId,
        tree_manifest: Option<TreeManifest>,
    ) -> Self {
        let tk_hash = tree_key_hash(tree_key);
        Self {
            conservation: TopologyConservation::default(),
            key_allocator_high_water,
            saw_key_allocator: true,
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

    /// Records that the index-scoped `KeyAllocator` (`0x07`) key was visited
    /// (whether its value decoded cleanly or failed with `InvalidEncoding`),
    /// preventing a duplicate `Reachability` issue on finish.
    pub(super) fn note_key_allocator_present(&mut self) {
        self.saw_key_allocator = true;
    }

    /// Records the decoded `KeyAllocator` (`0x07`) high-water mark.
    pub(super) fn note_key_allocator(&mut self, high_water: u64) {
        self.saw_key_allocator = true;
        self.key_allocator_high_water = Some(high_water);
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
    pub(super) fn note_tree_manifest(&mut self, tree_key: &TreeKey, manifest: TreeManifest) {
        let tree_id = manifest.tree_id();
        let root = manifest.root();
        self.conservation.note_id(tree_id.get());
        self.conservation.note_id(root.get());
        let tk_hash = tree_key_hash(tree_key);
        self.conservation
            .tree_binding
            .lhs
            .add(tree_binding_hash(tree_id, tk_hash));
        self.conservation
            .tree_root
            .lhs
            .add(tree_root_hash(tree_id, root));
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
        self.conservation
            .tree_binding
            .rhs
            .add(tree_binding_hash(tree_id, tk_hash));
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
            records.observe_leaf_entry(hash, tree_id, partition, id, item.fields_bytes);
        }
    }

    /// Notes one validated Child Entry: validates its partition-local digest and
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
            self.conservation
                .edges
                .rhs
                .add(edge_hash(tree_id, child, child_level));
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
    /// checks, returning the commutative accumulators for a `Partitions` shard.
    pub(super) fn finish_shard(mut self, cx: &mut Context<'_>) -> TopologyConservation {
        self.close_partition(cx);
        self.conservation
    }

    /// Closes a completed `Metadata` shard, reporting a missing `KeyAllocator`
    /// (`0x07`) if absent and returning the conservation accumulators plus the
    /// observed `KeyAllocator` high-water mark for global reduction.
    pub(super) fn finish_metadata_shard(
        mut self,
        cx: &mut Context<'_>,
    ) -> (TopologyConservation, Option<u64>) {
        self.close_partition(cx);
        if !cx.truncated() && !self.saw_key_allocator {
            cx.issue(VerifyIssueKind::Reachability, None, None, None);
        }
        (self.conservation, self.key_allocator_high_water)
    }

    /// Closes the last active partition and evaluates all tree/forest-wide
    /// conservation equations and `KeyAllocator` high-water bounds for a
    /// complete single-process audit.
    pub(super) fn finish(mut self, cx: &mut Context<'_>) {
        self.close_partition(cx);
        if cx.truncated() {
            return;
        }
        let (scope, issue_hash) = match self.scoped {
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
                    ConservationScope::SingleTree {
                        skip_root_flag_membership: scoped.reported_root_flag_mismatch,
                    },
                    scoped.tree_key_hash,
                )
            }
            None => {
                if !self.saw_key_allocator {
                    cx.issue(VerifyIssueKind::Reachability, None, None, None);
                }
                (ConservationScope::FullForest, [0; 32])
            }
        };
        if cx.truncated() {
            return;
        }
        if let Some(hw) = self.key_allocator_high_water
            && self.conservation.max_observed_id > hw
        {
            cx.issue_with_hash(VerifyIssueKind::CountMismatch, issue_hash, None, None);
        }
        if cx.truncated() {
            return;
        }
        self.conservation.check(scope, |kind| {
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
        if new_tree {
            let captured = self
                .active_reverse
                .filter(|&(rev_tid, _)| rev_tid == tree_id)
                .map(|(_, hash)| hash)
                .or_else(|| self.scoped.as_ref().map(|scoped| scoped.tree_key_hash))
                .unwrap_or([0; 32]);
            self.active_tree = Some((tree_id, captured));
        }
        self.conservation.note_id(tree_id.get());
        self.conservation.note_id(partition.get());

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
            self.conservation
                .tree_root
                .rhs
                .add(tree_root_hash(tree_id, partition));
        } else {
            self.conservation
                .edges
                .lhs
                .add(edge_hash(tree_id, partition, header.level()));
        }

        if outcome.valid_for_partition {
            match header.transition() {
                PartitionTransition::Ready => {}
                PartitionTransition::DrainingSplit { left, right } => {
                    self.conservation.note_id(left.get());
                    self.conservation.note_id(right.get());
                    self.conservation.split_pairs.lhs.add(split_pair_hash(
                        tree_id,
                        partition,
                        left,
                        header.level(),
                    ));
                    self.conservation.split_pairs.lhs.add(split_pair_hash(
                        tree_id,
                        partition,
                        right,
                        header.level(),
                    ));
                }
                PartitionTransition::ReceivingSplit { source } => {
                    self.conservation.note_id(source.get());
                    self.conservation.split_pairs.rhs.add(split_pair_hash(
                        tree_id,
                        source,
                        partition,
                        header.level(),
                    ));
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
        cons.check(ConservationScope::FullForest, |kind| out.push(kind));
        out
    }

    #[test]
    fn split_pair_conservation_catches_level_mismatch_and_unpaired_targets() {
        // Balanced level-2 DrainingSplit(10 -> {11, 12}) matches two level-2
        // ReceivingSplit(source=10) targets even across separate shards.
        let mut shard_a = TopologyConservation::default();
        shard_a
            .split_pairs
            .lhs
            .add(split_pair_hash(tid(1), pk(10), pk(11), 2));
        shard_a
            .split_pairs
            .lhs
            .add(split_pair_hash(tid(1), pk(10), pk(12), 2));
        let mut shard_b = TopologyConservation::default();
        shard_b
            .split_pairs
            .rhs
            .add(split_pair_hash(tid(1), pk(10), pk(11), 2));
        let mut shard_c = TopologyConservation::default();
        shard_c
            .split_pairs
            .rhs
            .add(split_pair_hash(tid(1), pk(10), pk(12), 2));

        let mut merged = shard_a;
        merged.merge(&shard_b);
        merged.merge(&shard_c);
        assert!(check(&merged).is_empty());

        // Flipping one target's level from 2 to 1 keeps counts equal (2 == 2)
        // but breaks the split-pair digest -> Reachability.
        let mut bad_level = shard_a;
        bad_level.merge(&shard_b);
        bad_level
            .split_pairs
            .rhs
            .add(split_pair_hash(tid(1), pk(10), pk(12), 1));
        assert_eq!(check(&bad_level), vec![VerifyIssueKind::Reachability]);
    }

    #[test]
    fn directory_and_edge_conservation_classify_every_defect_kind() {
        let h1 = [1_u8; 32];
        let h2 = [2_u8; 32];

        // Healthy 2-level tree split across two shards: root pk(2) -> leaf pk(1).
        let mut meta = TopologyConservation::default();
        meta.tree_binding.lhs.add(tree_binding_hash(tid(1), h1));
        meta.tree_binding.rhs.add(tree_binding_hash(tid(1), h1));
        meta.tree_root.lhs.add(tree_root_hash(tid(1), pk(2)));

        let mut parts = TopologyConservation::default();
        parts.tree_root.rhs.add(tree_root_hash(tid(1), pk(2)));
        parts.edges.lhs.add(edge_hash(tid(1), pk(1), 1));
        parts.edges.rhs.add(edge_hash(tid(1), pk(1), 1));

        meta.merge(&parts);
        assert!(check(&meta).is_empty());

        // Mismatched TreeReverse value -> Membership.
        let mut bad_rev = meta;
        bad_rev.tree_binding.rhs.sum = tree_binding_hash(tid(1), h2);
        assert_eq!(check(&bad_rev), vec![VerifyIssueKind::Membership]);

        // Missing TreeReverse -> Reachability.
        let mut missing_rev = meta;
        missing_rev.tree_binding.rhs = super::super::DigestCount::default();
        assert_eq!(check(&missing_rev), vec![VerifyIssueKind::Reachability]);

        // Level mismatch (parent thinks child is level 2, child is level 1) -> Membership.
        let mut bad_edge = meta;
        bad_edge.edges.rhs.sum = edge_hash(tid(1), pk(1), 2);
        assert_eq!(check(&bad_edge), vec![VerifyIssueKind::Membership]);

        // Orphan non-root partition -> Reachability.
        let mut orphan = meta;
        orphan.edges.lhs.add(edge_hash(tid(1), pk(9), 1));
        assert_eq!(check(&orphan), vec![VerifyIssueKind::Reachability]);
    }
}
