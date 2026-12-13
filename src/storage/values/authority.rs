//! Persistent Tree Manifest and Partition authority values.

use std::fmt;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, PartitionKey, Result};
use crate::search::rabitq::{self, CentroidCode, CodeRef};

use super::ValueKind;
use super::corrupt;
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

/// The maximum encoded length of any level-1 (leaf) Partition Header
/// (`DrainingSplit` carries two 8-byte target Partition Keys:
/// `1 tag + 4 level + 8 parent_hint + 1 state + 16 targets`).
pub(super) const MAX_LEAF_PARTITION_HEADER_ENCODED_LEN: usize = 1 + 4 + 8 + 1 + 16;

/// The maximum encoded length of any internal Partition Header: the leaf
/// maximum plus `4 count + 8 epoch + 8 child_edits + 8 graph_epoch +
/// 8 graph_edits + 16 child_digest`.
pub(super) const MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN: usize =
    MAX_LEAF_PARTITION_HEADER_ENCODED_LEN + 4 + 8 + 8 + 8 + 8 + 16;

/// The exact encoded length of every Leaf Counter
/// (`1 tag + 8 entry_count LE + 8 cache_epoch LE`).
pub(super) const LEAF_COUNTER_ENCODED_LEN: usize = 1 + 8 + 8;

/// The encoded length of an empty `ChildDelta` (`1 tag + 4 added_len +
/// 4 removed_len`).
pub(super) const EMPTY_CHILD_DELTA_ENCODED_LEN: usize = 1 + 4 + 4;

/// The encoded length each listed child adds to a `ChildDelta`.
pub(super) const CHILD_DELTA_CHILD_ENCODED_LEN: usize = 8;

/// Rolling window of retained key-only `ChildDelta` epochs per internal partition.
///
/// Every internal membership commit writes `ChildDelta(new_cache_epoch)` and
/// stages an exact point delete for `new_cache_epoch.checked_sub(CHILD_DELTA_WINDOW)`
/// when `> 0` in the same `MutationBuilder`.
pub const CHILD_DELTA_WINDOW: u64 = 256;

/// Domain seed for per-child homomorphic `child_digest` hashes.
const CHILD_DIGEST_SEED: u64 = 0x4b54_414e_4e01_6364;

/// Domain tag for per-child homomorphic `child_digest` hashes.
const CHILD_DIGEST_DOMAIN: &[u8] = b"ktann/internal/child-digest/v2\0";

/// Computes the domain-separated 128-bit hash of one `ChildEntry` (`child`
/// big-endian bytes, the canonical centroid code bytes, and canonical
/// big-endian `f64` dispersion bits) for commutative homomorphic `u128`
/// wrapping-sum composition in [`PartitionHeader::child_digest`].
#[must_use]
pub(crate) fn child_code_digest_u128(
    child: PartitionKey,
    code: CodeRef<'_>,
    dispersion: f64,
) -> u128 {
    let mut hasher = Xxh3::with_seed(CHILD_DIGEST_SEED);
    hasher.update(CHILD_DIGEST_DOMAIN);
    hasher.update(&child.get().to_be_bytes());
    code.for_each_wire_chunk(|chunk| hasher.update(chunk));
    let disp_bits = if dispersion == 0.0 {
        0_u64
    } else {
        dispersion.to_bits()
    };
    hasher.update(&disp_bits.to_be_bytes());
    hasher.digest128()
}

/// Computes the homomorphic `child_digest` contribution of one child's
/// routing model (its Partition Key, centroid code bytes, and dispersion).
#[must_use]
pub fn child_entry_digest_u128(child: PartitionKey, model: &PartitionCentroid) -> u128 {
    child_code_digest_u128(child, model.code().code_ref(), model.dispersion())
}

/// Computes the homomorphic `child_digest` of a set of Child Entries: the
/// wrapping sum of each child's [`child_entry_digest_u128`].
#[must_use]
pub(crate) fn child_entries_digest_u128<'a>(
    children: impl IntoIterator<Item = (PartitionKey, &'a PartitionCentroid)>,
) -> u128 {
    children.into_iter().fold(0, |digest, (child, model)| {
        digest.wrapping_add(child_entry_digest_u128(child, model))
    })
}

/// Computes [`child_code_digest_u128`] directly from a child Partition Key
/// and validated canonical `ChildEntry` wire payload
/// (`[TAG_CHILD_ENTRY][centroid code][dispersion f64 BE]`).
#[must_use]
pub(crate) fn child_entry_digest_from_raw(child: PartitionKey, raw_child_entry: &[u8]) -> u128 {
    debug_assert!(raw_child_entry.len() > 8);
    let mut hasher = Xxh3::with_seed(CHILD_DIGEST_SEED);
    hasher.update(CHILD_DIGEST_DOMAIN);
    hasher.update(&child.get().to_be_bytes());
    hasher.update(&raw_child_entry[1..]);
    hasher.digest128()
}

/// The directory entry and active root Partition Key for one Tree Key.
///
/// Updated only on root splits, persisting the tree's current root Partition
/// Key on wire (8 bytes).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeManifest {
    root: PartitionKey,
}

impl TreeManifest {
    /// Creates a Tree Manifest pointing to `root`.
    #[must_use]
    pub const fn new(root: PartitionKey) -> Self {
        Self { root }
    }

    /// Returns the tree's current authoritative root Partition Key.
    #[must_use]
    pub const fn root(self) -> PartitionKey {
        self.root
    }

    /// Decodes a canonical framed `TreeManifest` value directly from raw KV bytes.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::TreeManifest, bytes)?;
        let manifest = decode_tree_manifest(&mut decoder)?;
        decoder.finish()?;
        Ok(manifest)
    }
}

/// The index-scoped monotonic Partition Key allocator high-water mark.
///
/// Persisted once per Logical Index at `0x01 / index_id / 0x06` (`u64 BE`,
/// 9 bytes framed). Every allocated Partition Key is strictly `<= high_water`
/// and never reused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionKeyAllocator {
    high_water: PartitionKey,
}

impl PartitionKeyAllocator {
    /// Creates an index-scoped Partition Key allocator at `high_water`.
    #[must_use]
    pub const fn new(high_water: PartitionKey) -> Self {
        Self { high_water }
    }

    /// Returns the greatest Partition Key reserved across the Logical Index.
    #[must_use]
    pub const fn high_water(self) -> PartitionKey {
        self.high_water
    }
}

/// The lifecycle state discriminator of a [`PartitionHeader`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PartitionState {
    /// The partition accepts its ordinary operations.
    Ready,
    /// A published split target is receiving entries.
    ReceivingSplit,
    /// The source is draining into two published targets.
    DrainingSplit,
    /// The source is draining into reselected Ready targets.
    Merging,
}

impl PartitionState {
    /// Whether a leaf in this state accepts foreground writes and structural
    /// move-ins.
    ///
    /// A `DrainingSplit` or `Merging` source accepts move-outs only: its
    /// entries are leaving, and its exact zero count is the completion proof
    /// that no insert may race.
    pub(crate) const fn accepts_writes(self) -> bool {
        matches!(self, Self::Ready | Self::ReceivingSplit)
    }
}

/// The complete authority view of one partition: structure plus exact
/// membership count and cache epoch.
///
/// Structure — `level`, advisory `parent_hint` (`None` = root), and inline
/// [`PartitionTransition`] — persists in the partition's `Header`
/// ([`StoredHeader`]), written only by Structure Maintenance. An internal
/// partition's `Header` also carries its `entry_count`, `cache_epoch`,
/// `child_edits`, `graph_epoch`, `graph_edits`, and 16-byte homomorphic
/// `child_digest`. A leaf's `entry_count` and `cache_epoch` instead persist in
/// its separate [`LeafCounter`], which concurrent membership changes update
/// with commutative adds; a leaf view is the combination of both values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionHeader {
    level: u32,
    entry_count: u32,
    cache_epoch: u64,
    parent_hint: Option<PartitionKey>,
    transition: PartitionTransition,
    child_edits: u64,
    graph_epoch: u64,
    graph_edits: u64,
    child_digest: [u8; 16],
}

impl PartitionHeader {
    /// Creates a structurally valid Partition Header with zeroed graph metadata
    /// and zeroed `child_digest` (initializing `child_edits` to `entry_count`
    /// for internal partitions and `0` for leaves).
    pub fn new(
        level: u32,
        entry_count: u32,
        cache_epoch: u64,
        parent_hint: Option<PartitionKey>,
        transition: PartitionTransition,
    ) -> Result<Self> {
        if level == 0 {
            return Err(Error::invalid_argument());
        }
        validate_transition(transition)?;
        Ok(Self {
            level,
            entry_count,
            cache_epoch,
            parent_hint,
            transition,
            child_edits: if level > 1 { u64::from(entry_count) } else { 0 },
            graph_epoch: 0,
            graph_edits: 0,
            child_digest: [0; 16],
        })
    }

    /// Creates a structurally valid internal (`level > 1`) Partition Header
    /// with explicit membership-edit, graph-epoch, and homomorphic digest
    /// authority fields.
    #[expect(
        clippy::too_many_arguments,
        reason = "typed internal PartitionHeader authority constructor with explicit persisted fields"
    )]
    pub fn new_internal(
        level: u32,
        entry_count: u32,
        cache_epoch: u64,
        parent_hint: Option<PartitionKey>,
        transition: PartitionTransition,
        child_edits: u64,
        graph_epoch: u64,
        graph_edits: u64,
        child_digest: [u8; 16],
    ) -> Result<Self> {
        validate_transition(transition)?;
        if level <= 1
            || child_edits < u64::from(entry_count)
            || graph_epoch > cache_epoch
            || graph_edits > child_edits
            || (graph_epoch == 0 && graph_edits != 0)
            || (graph_epoch > 0
                && (graph_edits == 0 || (graph_epoch == cache_epoch && graph_edits != child_edits)))
            || (entry_count == 0 && child_digest != [0; 16])
        {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            level,
            entry_count,
            cache_epoch,
            parent_hint,
            transition,
            child_edits,
            graph_epoch,
            graph_edits,
            child_digest,
        })
    }

    /// Returns the tree level; leaves are level one.
    #[must_use]
    pub const fn level(self) -> u32 {
        self.level
    }

    /// Returns the exact number of entries.
    #[must_use]
    pub const fn entry_count(self) -> u32 {
        self.entry_count
    }

    /// Returns the persistent cache-validation epoch.
    #[must_use]
    pub const fn cache_epoch(self) -> u64 {
        self.cache_epoch
    }

    /// Returns whether this partition is the tree's active root (`parent_hint == None`).
    #[must_use]
    pub const fn is_root(self) -> bool {
        self.parent_hint.is_none()
    }

    /// Returns the advisory parent Partition Key (`None` for the tree root,
    /// `Some(hint)` for every non-root partition; may be stale after parent
    /// splits or merges and is always validated against the parent's `ChildEntry`).
    #[must_use]
    pub const fn parent_hint(self) -> Option<PartitionKey> {
        self.parent_hint
    }

    /// Returns the inline durable lifecycle transition.
    #[must_use]
    pub const fn transition(self) -> PartitionTransition {
        self.transition
    }

    /// Returns the lifecycle state discriminator.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        self.transition.state()
    }

    /// Returns the cumulative internal `ChildEntry` add/remove edit counter
    /// (`0` for level-1 leaves).
    #[must_use]
    pub const fn child_edits(self) -> u64 {
        self.child_edits
    }

    /// Returns the persisted local-graph epoch (`0` = no persisted graph;
    /// monotonic `<= cache_epoch`, always `0` for level-1 leaves).
    #[must_use]
    pub const fn graph_epoch(self) -> u64 {
        self.graph_epoch
    }

    /// Returns the `child_edits` snapshot count at which the persisted graph
    /// was built (`0` when `graph_epoch == 0`).
    #[must_use]
    pub const fn graph_edits(self) -> u64 {
        self.graph_edits
    }

    /// Returns the 16-byte commutative homomorphic digest over all live
    /// `ChildEntry` values (`[0; 16]` for empty internals and level-1 leaves).
    #[must_use]
    pub const fn child_digest(self) -> [u8; 16] {
        self.child_digest
    }

    /// Returns this Header with only its inline transition replaced,
    /// preserving `parent_hint` and all internal edit, graph, and digest
    /// authority fields.
    pub fn with_transition(mut self, transition: PartitionTransition) -> Result<Self> {
        validate_transition(transition)?;
        self.transition = transition;
        Ok(self)
    }

    /// Returns this Header with both its advisory `parent_hint` and inline
    /// transition replaced, preserving `level` and all internal edit, graph,
    /// and digest authority fields.
    pub(crate) fn with_parent_hint_and_transition(
        mut self,
        parent_hint: Option<PartitionKey>,
        transition: PartitionTransition,
    ) -> Result<Self> {
        validate_transition(transition)?;
        if parent_hint.is_none() && transition != PartitionTransition::Ready {
            return Err(Error::invalid_argument());
        }
        self.parent_hint = parent_hint;
        self.transition = transition;
        Ok(self)
    }

    /// Validates key-vs-header identity and self-transition invariants for
    /// `partition`: a partition never points `parent_hint` to itself, a root
    /// (`parent_hint == None`) is always `Ready`, and no transition references
    /// `partition` itself.
    pub(crate) fn validate_for_partition(self, partition: PartitionKey) -> Result<()> {
        if self.parent_hint == Some(partition) {
            return Err(corrupt());
        }
        if self.parent_hint.is_none() {
            return if self.transition == PartitionTransition::Ready {
                Ok(())
            } else {
                Err(corrupt())
            };
        }
        match self.transition {
            PartitionTransition::Ready | PartitionTransition::Merging => {}
            PartitionTransition::ReceivingSplit { source } => {
                if source == partition {
                    return Err(corrupt());
                }
            }
            PartitionTransition::DrainingSplit { left, right } => {
                if left == partition || right == partition {
                    return Err(corrupt());
                }
            }
        }
        Ok(())
    }

    /// Re-runs the [`Self::new_internal`] structural validation on this
    /// internal Header, mapping any violation to Corruption because derived
    /// authority must never leave the valid state space.
    fn revalidated_internal(self) -> Result<Self> {
        Self::new_internal(
            self.level,
            self.entry_count,
            self.cache_epoch,
            self.parent_hint,
            self.transition,
            self.child_edits,
            self.graph_epoch,
            self.graph_edits,
            self.child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Applies one atomic internal membership commit: adjusts `entry_count`,
    /// increments `cache_epoch` by exactly `+1`, increments `child_edits` by
    /// `added_count + removed_count`, and homomorphically updates `child_digest`
    /// while preserving `parent_hint`, `transition`, `graph_epoch`, and `graph_edits`.
    pub(crate) fn apply_internal_membership_commit(
        self,
        added_count: u32,
        removed_count: u32,
        digest_added: u128,
        digest_removed: u128,
    ) -> Result<Self> {
        if self.level <= 1 || (added_count == 0 && removed_count == 0) {
            return Err(corrupt());
        }
        let entry_count = self
            .entry_count
            .checked_sub(removed_count)
            .and_then(|remaining| remaining.checked_add(added_count))
            .ok_or_else(corrupt)?;
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        let edit_delta = u64::from(added_count)
            .checked_add(u64::from(removed_count))
            .ok_or_else(corrupt)?;
        let child_edits = self
            .child_edits
            .checked_add(edit_delta)
            .ok_or_else(corrupt)?;
        let child_digest = u128::from_be_bytes(self.child_digest)
            .wrapping_add(digest_added)
            .wrapping_sub(digest_removed)
            .to_be_bytes();
        Self {
            entry_count,
            cache_epoch,
            child_edits,
            child_digest,
            ..self
        }
        .revalidated_internal()
    }

    /// Publishes an asynchronously built graph snapshot without bumping
    /// `cache_epoch` or altering membership state.
    pub(crate) fn with_graph_published(self, graph_epoch: u64, graph_edits: u64) -> Result<Self> {
        if self.level <= 1 || graph_epoch <= self.graph_epoch {
            return Err(corrupt());
        }
        Self {
            graph_epoch,
            graph_edits,
            ..self
        }
        .revalidated_internal()
    }

    /// Clears persisted graph metadata when dropping a below-threshold graph
    /// without bumping `cache_epoch`.
    pub(crate) fn with_graph_dropped(self) -> Result<Self> {
        if self.level <= 1 || self.graph_epoch == 0 {
            return Err(corrupt());
        }
        Self {
            graph_epoch: 0,
            graph_edits: 0,
            ..self
        }
        .revalidated_internal()
    }

    /// Splits this view into its persisted `Header` value and, for a leaf,
    /// its Leaf Counter.
    #[must_use]
    pub fn into_stored(self) -> (StoredHeader, Option<LeafCounter>) {
        if self.level == 1 {
            (
                StoredHeader::Leaf(LeafHeader {
                    parent_hint: self.parent_hint,
                    transition: self.transition,
                }),
                Some(LeafCounter::new(
                    u64::from(self.entry_count),
                    self.cache_epoch,
                )),
            )
        } else {
            (StoredHeader::Internal(self), None)
        }
    }

    /// Returns this leaf view's structural `Header` value.
    pub(crate) fn leaf_header(self) -> Result<LeafHeader> {
        match self.into_stored() {
            (StoredHeader::Leaf(header), _) => Ok(header),
            (StoredHeader::Internal(_), _) => Err(corrupt()),
        }
    }

    /// Returns this leaf view after its `LeafCounter` absorbs `delta`; a
    /// non-leaf view or a count driven negative is Corruption.
    pub(crate) fn with_leaf_delta(self, delta: LeafCounterDelta) -> Result<Self> {
        let counter =
            LeafCounter::new(u64::from(self.entry_count), self.cache_epoch).apply(delta)?;
        self.leaf_header()?.with_counter(counter)
    }
}

/// The persisted `Header` value of one partition: a leaf's structure, or an
/// internal partition's complete authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoredHeader {
    /// A level-1 leaf's structure; its count and epoch live in its [`LeafCounter`].
    Leaf(LeafHeader),
    /// An internal (`level > 1`) partition's complete authority.
    Internal(PartitionHeader),
}

impl StoredHeader {
    /// Returns the tree level; leaves are level one.
    #[must_use]
    pub const fn level(self) -> u32 {
        match self {
            Self::Leaf(_) => 1,
            Self::Internal(header) => header.level,
        }
    }

    /// Returns the inline durable lifecycle transition.
    #[must_use]
    pub const fn transition(self) -> PartitionTransition {
        match self {
            Self::Leaf(header) => header.transition,
            Self::Internal(header) => header.transition,
        }
    }

    /// Returns the lifecycle state discriminator.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        self.transition().state()
    }

    /// Returns whether this partition is the tree's active root (`parent_hint == None`).
    #[must_use]
    pub const fn is_root(self) -> bool {
        self.parent_hint().is_none()
    }

    /// Returns the advisory parent Partition Key (`None` for the tree root).
    #[must_use]
    pub const fn parent_hint(self) -> Option<PartitionKey> {
        match self {
            Self::Leaf(header) => header.parent_hint,
            Self::Internal(header) => header.parent_hint,
        }
    }

    /// Combines this `Header` with the partition's Leaf Counter into the
    /// complete authority view.
    ///
    /// A leaf requires its counter and an internal partition has none; any
    /// other combination, or a leaf count beyond `u32`, is Corruption.
    pub fn with_counter(self, counter: Option<LeafCounter>) -> Result<PartitionHeader> {
        match (self, counter) {
            (Self::Leaf(header), Some(counter)) => header.with_counter(counter),
            (Self::Internal(header), None) => Ok(header),
            _ => Err(corrupt()),
        }
    }

    /// Validates key-vs-header identity for `partition`; see
    /// [`PartitionHeader::validate_for_partition`].
    pub(crate) fn validate_for_partition(self, partition: PartitionKey) -> Result<()> {
        match self {
            Self::Leaf(header) => header
                .with_counter(LeafCounter::new(0, 0))?
                .validate_for_partition(partition),
            Self::Internal(header) => header.validate_for_partition(partition),
        }
    }

    /// Decodes a canonical framed `Header` value directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::PartitionHeader, bytes)?;
        let header = decode_partition_header(&mut decoder)?;
        decoder.finish()?;
        Ok(header)
    }

    /// Decodes a canonical framed `Header` value and validates its
    /// key-vs-header invariants against `partition`.
    pub(crate) fn decode_raw_for_partition(
        partition: PartitionKey,
        bytes: bytes::Bytes,
    ) -> Result<Self> {
        let header = Self::decode_raw(bytes)?;
        header.validate_for_partition(partition)?;
        Ok(header)
    }
}

impl From<PartitionHeader> for StoredHeader {
    /// The persisted `Header` of `view`, dropping a leaf's count and epoch
    /// (which persist in its [`LeafCounter`]).
    fn from(view: PartitionHeader) -> Self {
        view.into_stored().0
    }
}

/// A level-1 leaf's persisted structure: advisory parent and inline transition.
///
/// Written only by Structure Maintenance, so a membership change protects it
/// to fence concurrent topology transitions without conflicting with other
/// membership changes to the same leaf.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LeafHeader {
    parent_hint: Option<PartitionKey>,
    transition: PartitionTransition,
}

impl LeafHeader {
    /// Creates a leaf structure value.
    pub fn new(parent_hint: Option<PartitionKey>, transition: PartitionTransition) -> Result<Self> {
        validate_transition(transition)?;
        Ok(Self {
            parent_hint,
            transition,
        })
    }

    /// Returns the inline durable lifecycle transition.
    #[must_use]
    pub const fn transition(self) -> PartitionTransition {
        self.transition
    }

    /// Combines this structure with its Leaf Counter into the complete view.
    pub fn with_counter(self, counter: LeafCounter) -> Result<PartitionHeader> {
        let entry_count = u32::try_from(counter.entry_count).map_err(|_| corrupt())?;
        PartitionHeader::new(
            1,
            entry_count,
            counter.cache_epoch,
            self.parent_hint,
            self.transition,
        )
        .map_err(|_| corrupt())
    }
}

/// A leaf's exact entry count and monotonic cache epoch, persisted in the
/// leaf's key in the dense `LeafCounter` family.
///
/// Membership changes update it only through commutative little-endian adds
/// ([`LeafCounterDelta`]), so concurrent writers to one leaf never conflict on
/// it; exact readers that must fence concurrent changes (drain completion,
/// atomic split or merge) protect it. Every membership change adds at least
/// one to the epoch, so an unchanged epoch proves unchanged membership.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LeafCounter {
    entry_count: u64,
    cache_epoch: u64,
}

impl LeafCounter {
    /// Creates a Leaf Counter.
    #[must_use]
    pub const fn new(entry_count: u64, cache_epoch: u64) -> Self {
        Self {
            entry_count,
            cache_epoch,
        }
    }

    /// Returns the exact number of entries.
    #[must_use]
    pub const fn entry_count(self) -> u64 {
        self.entry_count
    }

    /// Returns the cache-validation epoch.
    #[must_use]
    pub const fn cache_epoch(self) -> u64 {
        self.cache_epoch
    }

    /// Decodes a canonical framed Leaf Counter from raw KV bytes.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::LeafCounter, bytes)?;
        let counter = decode_leaf_counter(&mut decoder)?;
        decoder.finish()?;
        Ok(counter)
    }

    /// Returns the membership view of a leaf reached through its parent's
    /// Child Entry, built from this counter alone.
    ///
    /// Search reads only the counter for such leaves: a leaf's structure never
    /// affects its visit, so the structural `Header` read is skipped. The
    /// view's structure (no parent hint, `Ready`) carries no information and
    /// its readers consult only level, count, and epoch. A count beyond `u32`
    /// is Corruption.
    pub(crate) fn visit_view(self) -> Result<PartitionHeader> {
        LeafHeader::new(None, PartitionTransition::Ready)?.with_counter(self)
    }

    /// Returns this counter after `delta`, failing closed on count underflow
    /// or overflow.
    pub(crate) fn apply(self, delta: LeafCounterDelta) -> Result<Self> {
        let entry_count = self
            .entry_count
            .checked_add(delta.added)
            .and_then(|count| count.checked_sub(delta.removed))
            .ok_or_else(corrupt)?;
        let cache_epoch = self
            .cache_epoch
            .checked_add(delta.epoch)
            .ok_or_else(corrupt)?;
        Ok(Self::new(entry_count, cache_epoch))
    }
}

/// One commutative change to a [`LeafCounter`]: entries added and removed and
/// the epoch advance, applied as one little-endian add.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LeafCounterDelta {
    added: u64,
    removed: u64,
    epoch: u64,
}

impl LeafCounterDelta {
    /// The delta of `added` new and `removed` departed entries plus a
    /// replacement of `touched` entries in place, advancing the epoch by one
    /// per changed entry.
    #[must_use]
    pub const fn membership(added: u64, removed: u64, touched: u64) -> Self {
        Self {
            added,
            removed,
            epoch: added.saturating_add(removed).saturating_add(touched),
        }
    }

    /// Returns whether this delta changes the leaf's entry count.
    #[must_use]
    pub const fn changes_count(self) -> bool {
        self.added != self.removed
    }

    /// Returns whether this delta changes nothing.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.added == 0 && self.removed == 0 && self.epoch == 0
    }

    /// Accumulates `other` into this delta.
    pub(crate) fn merge(&mut self, other: Self) -> Result<()> {
        self.added = self.added.checked_add(other.added).ok_or_else(corrupt)?;
        self.removed = self
            .removed
            .checked_add(other.removed)
            .ok_or_else(corrupt)?;
        self.epoch = self.epoch.checked_add(other.epoch).ok_or_else(corrupt)?;
        Ok(())
    }

    /// Returns the little-endian add operand applying this delta to an encoded
    /// Leaf Counter: a zero tag byte, then `added - removed + epoch * 2^64` as
    /// one wrapping `u128`, so a decrement borrows nothing from the epoch
    /// whenever the stored count stays non-negative.
    #[must_use]
    pub(crate) fn operand(self) -> bytes::Bytes {
        let delta = (u128::from(self.epoch) << 64)
            .wrapping_add(u128::from(self.added))
            .wrapping_sub(u128::from(self.removed));
        let mut operand = Vec::with_capacity(LEAF_COUNTER_ENCODED_LEN);
        operand.push(0);
        operand.extend_from_slice(&delta.to_le_bytes());
        bytes::Bytes::from(operand)
    }
}

/// An immutable routing model: an absolute `i8` centroid code and the
/// training-time leaf dispersion.
///
/// Persisted as the transient split `Centroid` value and projected verbatim
/// into the parent's [`ChildEntry`](super::ChildEntry). A split target's
/// leaf encoding center is the same code.
#[derive(Clone, PartialEq)]
pub struct PartitionCentroid {
    code: CentroidCode,
    dispersion: f64,
}

impl PartitionCentroid {
    /// Quantizes a finite routing-space centroid into an uncorrected routing
    /// model, used for internal partitions and untrained fixtures.
    pub fn new(components: &[f32]) -> Result<Self> {
        Self::with_dispersion(components, 0.0)
    }

    /// Quantizes a finite routing-space centroid into a cosine leaf model
    /// with a training snapshot's dispersion. The statistic is immutable
    /// after partition creation, not a live membership aggregate.
    pub fn with_dispersion(components: &[f32], dispersion: f64) -> Result<Self> {
        Self::from_code(CentroidCode::quantize(components)?, dispersion)
    }

    /// Pairs an already-quantized code with a dispersion in `[0, 1]`.
    pub(crate) fn from_code(code: CentroidCode, dispersion: f64) -> Result<Self> {
        if !dispersion.is_finite() || !(0.0..=1.0).contains(&dispersion) {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            code,
            dispersion: if dispersion == 0.0 { 0.0 } else { dispersion },
        })
    }

    /// Cosine leaf dispersion at training time; zero for uncorrected routing models.
    #[must_use]
    pub const fn dispersion(&self) -> f64 {
        self.dispersion
    }

    /// Returns the centroid code.
    pub(crate) const fn code(&self) -> &CentroidCode {
        &self.code
    }

    /// Returns the centroid dimension.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.code.dimension()
    }

    /// Dequantized centroid components (`scale * code_i` as `f32`).
    #[must_use]
    pub fn components(&self) -> Box<[f32]> {
        self.code.dequantize()
    }
}

impl fmt::Debug for PartitionCentroid {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PartitionCentroid([REDACTED])")
    }
}

/// The durable topology state and references inlined into a [`PartitionHeader`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PartitionTransition {
    /// The partition accepts ordinary operations.
    Ready,
    /// A published target is receiving entries from one source.
    ReceivingSplit {
        /// The source partition.
        source: PartitionKey,
    },
    /// A source is draining into two published targets.
    DrainingSplit {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
    },
    /// A source is draining into targets reselected per batch.
    Merging,
}

impl PartitionTransition {
    /// Returns the state discriminator corresponding to this transition.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        match self {
            Self::Ready => PartitionState::Ready,
            Self::ReceivingSplit { .. } => PartitionState::ReceivingSplit,
            Self::DrainingSplit { .. } => PartitionState::DrainingSplit,
            Self::Merging => PartitionState::Merging,
        }
    }
}

/// Key-only internal partition membership delta persisted per `cache_epoch`.
///
/// Both `added` and `removed` are strictly ascending, pairwise disjoint, and
/// at least one list is non-empty.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChildDelta {
    added: Box<[PartitionKey]>,
    removed: Box<[PartitionKey]>,
}

impl ChildDelta {
    /// Validates and creates a canonical key-only `ChildDelta`.
    pub fn new(
        added: impl Into<Box<[PartitionKey]>>,
        removed: impl Into<Box<[PartitionKey]>>,
    ) -> Result<Self> {
        let added = added.into();
        let removed = removed.into();
        validate_child_delta_slices(&added, &removed)?;
        Ok(Self { added, removed })
    }

    /// Returns the strictly ascending child Partition Keys added in this commit.
    #[must_use]
    pub fn added(&self) -> &[PartitionKey] {
        &self.added
    }

    /// Returns the strictly ascending child Partition Keys removed in this commit.
    #[must_use]
    pub fn removed(&self) -> &[PartitionKey] {
        &self.removed
    }

    /// Decodes a canonical framed `ChildDelta` directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: &[u8]) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::ChildDelta, bytes)?;
        let delta = decode_child_delta(&mut decoder)?;
        decoder.finish()?;
        Ok(delta)
    }
}

fn validate_child_delta_slices(added: &[PartitionKey], removed: &[PartitionKey]) -> Result<()> {
    if added.is_empty() && removed.is_empty() {
        return Err(Error::invalid_argument());
    }
    let total_keys = added
        .len()
        .checked_add(removed.len())
        .ok_or_else(Error::invalid_argument)?;
    let encoded_len = 1_usize
        .checked_add(4 + 4)
        .and_then(|n| n.checked_add(total_keys.checked_mul(8)?))
        .ok_or_else(Error::invalid_argument)?;
    if encoded_len > super::MAX_VALUE_BYTES {
        return Err(Error::invalid_argument());
    }
    if added.windows(2).any(|w| w[0] >= w[1]) || removed.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::invalid_argument());
    }
    // Two-pointer disjointness check over strictly ascending slices.
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < added.len() && j < removed.len() {
        match added[i].cmp(&removed[j]) {
            std::cmp::Ordering::Equal => return Err(Error::invalid_argument()),
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    Ok(())
}

pub(super) fn encode_child_delta(encoder: &mut Encoder, delta: &ChildDelta) -> Result<()> {
    validate_child_delta_slices(&delta.added, &delta.removed)?;
    let added_len = u32::try_from(delta.added.len()).map_err(|_| Error::invalid_argument())?;
    let removed_len = u32::try_from(delta.removed.len()).map_err(|_| Error::invalid_argument())?;
    encoder.reserve(8 + (delta.added.len() + delta.removed.len()) * 8);
    encoder.u32(added_len);
    for &child in &delta.added {
        encoder.u64(child.get());
    }
    encoder.u32(removed_len);
    for &child in &delta.removed {
        encoder.u64(child.get());
    }
    Ok(())
}

pub(super) fn decode_child_delta<B: AsRef<[u8]>>(decoder: &mut Decoder<B>) -> Result<ChildDelta> {
    let added = decode_partition_key_list(decoder)?;
    let removed = decode_partition_key_list(decoder)?;
    ChildDelta::new(added, removed).map_err(|_| corrupt())
}

fn decode_partition_key_list<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
) -> Result<Box<[PartitionKey]>> {
    let count = usize::try_from(decoder.u32()?).map_err(|_| corrupt())?;
    let byte_len = count.checked_mul(8).ok_or_else(corrupt)?;
    let raw = decoder.take(byte_len)?;
    let mut keys = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<8>().0 {
        let key = PartitionKey::new(u64::from_be_bytes(*chunk)).map_err(|_| corrupt())?;
        keys.push(key);
    }
    Ok(keys.into_boxed_slice())
}

pub(super) fn encode_tree_manifest(encoder: &mut Encoder, manifest: TreeManifest) {
    encoder.u64(manifest.root.get());
}

pub(super) fn decode_tree_manifest(decoder: &mut Decoder) -> Result<TreeManifest> {
    let root = decoder.partition_key()?;
    Ok(TreeManifest::new(root))
}

pub(super) fn encode_partition_key_allocator(
    encoder: &mut Encoder,
    allocator: PartitionKeyAllocator,
) {
    encoder.u64(allocator.high_water.get());
}

pub(super) fn decode_partition_key_allocator(
    decoder: &mut Decoder,
) -> Result<PartitionKeyAllocator> {
    let high_water = decoder.partition_key()?;
    Ok(PartitionKeyAllocator::new(high_water))
}

pub(super) fn encode_partition_header(encoder: &mut Encoder, header: StoredHeader) -> Result<()> {
    let transition = header.transition();
    validate_transition(transition)?;
    if let StoredHeader::Internal(internal) = header
        && internal.level <= 1
    {
        return Err(Error::invalid_argument());
    }
    encoder.u32(header.level());
    encoder.u64(header.parent_hint().map_or(0, PartitionKey::get));
    encoder.u8(encode_state_kind(transition.state()));
    match transition {
        PartitionTransition::Ready | PartitionTransition::Merging => {}
        PartitionTransition::ReceivingSplit { source } => encoder.u64(source.get()),
        PartitionTransition::DrainingSplit { left, right } => {
            encoder.u64(left.get());
            encoder.u64(right.get());
        }
    }
    if let StoredHeader::Internal(header) = header {
        encoder.u32(header.entry_count);
        encoder.u64(header.cache_epoch);
        encoder.u64(header.child_edits);
        encoder.u64(header.graph_epoch);
        encoder.u64(header.graph_edits);
        encoder.bytes(&header.child_digest);
    }
    Ok(())
}

pub(super) fn decode_partition_header(decoder: &mut Decoder) -> Result<StoredHeader> {
    let level = decoder.u32()?;
    let raw_parent_hint = decoder.u64()?;
    let parent_hint = if raw_parent_hint == 0 {
        None
    } else {
        Some(PartitionKey::new(raw_parent_hint).map_err(|_| corrupt())?)
    };
    let kind = decode_state_kind(decoder.u8()?)?;
    let transition = match kind {
        PartitionState::Ready => PartitionTransition::Ready,
        PartitionState::ReceivingSplit => PartitionTransition::ReceivingSplit {
            source: decoder.partition_key()?,
        },
        PartitionState::DrainingSplit => PartitionTransition::DrainingSplit {
            left: decoder.partition_key()?,
            right: decoder.partition_key()?,
        },
        PartitionState::Merging => PartitionTransition::Merging,
    };
    validate_transition(transition).map_err(|_| corrupt())?;
    match level {
        0 => Err(corrupt()),
        1 => Ok(StoredHeader::Leaf(
            LeafHeader::new(parent_hint, transition).map_err(|_| corrupt())?,
        )),
        _ => {
            let entry_count = decoder.u32()?;
            let cache_epoch = decoder.u64()?;
            let child_edits = decoder.u64()?;
            let graph_epoch = decoder.u64()?;
            let graph_edits = decoder.u64()?;
            let child_digest = decoder.array::<16>()?;
            PartitionHeader::new_internal(
                level,
                entry_count,
                cache_epoch,
                parent_hint,
                transition,
                child_edits,
                graph_epoch,
                graph_edits,
                child_digest,
            )
            .map(StoredHeader::Internal)
            .map_err(|_| corrupt())
        }
    }
}

/// Encodes a Leaf Counter little-endian so commutative adds update it in place.
pub(super) fn encode_leaf_counter(encoder: &mut Encoder, counter: LeafCounter) {
    encoder.bytes(&counter.entry_count.to_le_bytes());
    encoder.bytes(&counter.cache_epoch.to_le_bytes());
}

pub(super) fn decode_leaf_counter(decoder: &mut Decoder) -> Result<LeafCounter> {
    let entry_count = u64::from_le_bytes(decoder.array::<8>()?);
    let cache_epoch = u64::from_le_bytes(decoder.array::<8>()?);
    Ok(LeafCounter::new(entry_count, cache_epoch))
}

pub(super) fn encode_partition_centroid(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    centroid: &PartitionCentroid,
) -> Result<()> {
    if centroid.dimension() != manifest.config().dimension() {
        return Err(Error::invalid_argument());
    }
    centroid
        .code
        .code_ref()
        .for_each_wire_chunk(|chunk| encoder.bytes(chunk));
    encoder.u64(centroid.dispersion().to_bits());
    Ok(())
}

pub(super) fn decode_partition_centroid(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<PartitionCentroid> {
    let dimension = manifest.config().dimension();
    let expected = rabitq::center_encoded_len(dimension).map_err(|_| corrupt())?;
    let code = CentroidCode::decode(decoder.take(expected)?, dimension).map_err(|_| corrupt())?;
    let dispersion = decoder.canonical_f64()?;
    PartitionCentroid::from_code(code, dispersion).map_err(|_| corrupt())
}

fn validate_transition(transition: PartitionTransition) -> Result<()> {
    match transition {
        PartitionTransition::DrainingSplit { left, right } if left == right => {
            Err(Error::invalid_argument())
        }
        _ => Ok(()),
    }
}

const fn encode_state_kind(kind: PartitionState) -> u8 {
    match kind {
        PartitionState::Ready => 0,
        PartitionState::ReceivingSplit => 1,
        PartitionState::DrainingSplit => 2,
        PartitionState::Merging => 3,
    }
}

fn decode_state_kind(tag: u8) -> Result<PartitionState> {
    match tag {
        0 => Ok(PartitionState::Ready),
        1 => Ok(PartitionState::ReceivingSplit),
        2 => Ok(PartitionState::DrainingSplit),
        3 => Ok(PartitionState::Merging),
        _ => Err(corrupt()),
    }
}
