//! Persistent Tree Manifest and Partition authority values.

use std::fmt;
use std::num::NonZeroU64;

use crate::api::{Error, PartitionKey, Result, TreeId};
use crate::search::rabitq::{self, CentroidCode, CentroidFormat, CodeRef};
use crate::storage::digest::{Domain, MultisetDigest};
use crate::storage::keys::{MAX_TREE_KEY_BYTES, TreeKey};

use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};
use super::{
    TAG_CHILD_DELTA, TAG_KEY_ALLOCATOR, TAG_LEAF_COUNTER, TAG_PARTITION_HEADER, TAG_TREE_MANIFEST,
    TAG_TREE_REVERSE,
};

/// The maximum encoded length of any level-1 (leaf) Partition Header
/// (`DrainingSplit` carries two 8-byte target Partition Keys:
/// `1 tag + 4 level + 8 parent_hint + 1 state + 16 targets`).
const MAX_LEAF_PARTITION_HEADER_ENCODED_LEN: usize = 1 + 4 + 8 + 1 + 16;

/// The maximum encoded length of any internal Partition Header: the leaf
/// maximum plus `4 count + 8 epoch + 16 child_digest`.
pub(super) const MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN: usize =
    MAX_LEAF_PARTITION_HEADER_ENCODED_LEN + 4 + 8 + 16;

/// The exact encoded length of every Leaf Counter
/// (`1 tag + 8 entry_count LE + 8 cache_epoch LE`).
pub(super) const LEAF_COUNTER_ENCODED_LEN: usize = 1 + 8 + 8;

/// The encoded length of an empty key-only `ChildDelta`
/// (`1 tag + 1 mode + 4 added_len + 4 removed_len`).
pub(super) const EMPTY_CHILD_DELTA_ENCODED_LEN: usize = 1 + 1 + 4 + 4;

/// The encoded length each listed child adds to a key-only `ChildDelta`.
pub(super) const CHILD_DELTA_CHILD_ENCODED_LEN: usize = 8;

/// Maximum encoded byte length of an inline-payload `ChildDelta` (`64 KiB`).
///
/// Membership commits whose inline `ChildDelta` exceeds this cap (or the
/// backend's `max_value_bytes`) fall back to key-only `ChildDelta` encoding.
pub(crate) const CHILD_DELTA_INLINE_MAX_BYTES: usize = 64 * 1024;

const CHILD_DELTA_MODE_KEY_ONLY: u8 = 0x00;
const CHILD_DELTA_MODE_INLINE_ADDED_I8: u8 = 0x01;
const CHILD_DELTA_MODE_INLINE_ADDED_U4: u8 = 0x02;

/// Rolling window of retained `ChildDelta` epochs per internal partition.
///
/// Every internal membership commit writes `ChildDelta(new_cache_epoch)` and
/// stages an exact point delete for `new_cache_epoch.checked_sub(CHILD_DELTA_WINDOW)`
/// when `> 0` in the same `MutationBuilder`.
pub const CHILD_DELTA_WINDOW: u64 = 1_024;

/// Hashes one `ChildEntry` (`child` Partition Key, canonical centroid code
/// bytes, and canonical dispersion) for the persistent homomorphic
/// [`PartitionHeader::child_digest`].
#[must_use]
pub(crate) fn child_code_digest(
    child: PartitionKey,
    code: CodeRef<'_>,
    dispersion: f64,
) -> MultisetDigest {
    MultisetDigest::element(Domain::ChildEntry, |e| {
        e.u64(child.get());
        code.for_each_wire_chunk(|chunk| {
            e.fixed(chunk);
        });
        e.f64(dispersion);
    })
}

/// Hashes one child's routing model (its Partition Key, centroid code bytes,
/// and dispersion) for `child_digest`.
#[must_use]
pub fn child_entry_digest(child: PartitionKey, model: &PartitionCentroid) -> MultisetDigest {
    child_code_digest(child, model.code().code_ref(), model.dispersion())
}

/// Computes the homomorphic `child_digest` of a set of Child Entries.
#[must_use]
pub(crate) fn child_entries_digest<'a>(
    children: impl IntoIterator<Item = (PartitionKey, &'a PartitionCentroid)>,
) -> MultisetDigest {
    children
        .into_iter()
        .map(|(child, model)| child_entry_digest(child, model))
        .sum()
}

/// Computes [`child_code_digest`] directly from a child Partition Key and
/// validated canonical `ChildEntry` wire payload
/// (`[TAG_CHILD_ENTRY][centroid code][dispersion f64 BE]`, whose canonical
/// dispersion bits never encode `-0.0`).
#[must_use]
pub(crate) fn child_entry_digest_from_raw(
    child: PartitionKey,
    raw_child_entry: &[u8],
) -> MultisetDigest {
    debug_assert!(raw_child_entry.len() > 8);
    MultisetDigest::element(Domain::ChildEntry, |e| {
        e.u64(child.get()).fixed(&raw_child_entry[1..]);
    })
}

/// The directory entry, immutable Tree ID, and active root Partition Key for
/// one Tree Key.
///
/// Installed atomically on tree creation or Bulk Build; `tree_id` is immutable
/// for the lifetime of the Logical Index, and `root` advances only on root
/// splits (17 bytes framed: `1 tag + 8 tree_id BE + 8 root BE`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeManifest {
    tree_id: TreeId,
    root: PartitionKey,
}

impl TreeManifest {
    /// Exact canonical framed byte length (`1` tag + `8` tree_id + `8` root).
    pub(crate) const ENCODED_LEN: usize = 1 + 8 + 8;

    /// Creates a Tree Manifest binding `tree_id` to authoritative `root`.
    #[must_use]
    pub const fn new(tree_id: TreeId, root: PartitionKey) -> Self {
        Self { tree_id, root }
    }

    /// Returns the tree's immutable numeric storage identity.
    #[must_use]
    pub const fn tree_id(self) -> TreeId {
        self.tree_id
    }

    /// Returns the tree's current authoritative root Partition Key.
    #[must_use]
    pub const fn root(self) -> PartitionKey {
        self.root
    }

    /// Encodes this Tree Manifest into its canonical 17-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_TREE_MANIFEST);
        encoder.u64(self.tree_id.get());
        encoder.u64(self.root.get());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `TreeManifest` value directly from raw KV
    /// bytes and validates that a zero-Tree-Key index carries `TreeId::INITIAL`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_TREE_MANIFEST, bytes.as_ref())?;
        let tree_id = decoder.tree_id()?;
        let root = decoder.partition_key()?;
        decoder.finish()?;
        if !manifest.allows_tree_id(tree_id) {
            return Err(Error::corruption());
        }
        Ok(Self::new(tree_id, root))
    }
}

/// The immutable reverse binding mapping one tree's numeric `TreeId` back to
/// its canonical `TreeKey`.
///
/// Sorts in its own index-scoped family directly after `TreeManifest` and
/// before `Partition` (see `docs/design/storage.md`), so maintenance root
/// splits, stale-parent discovery, and streaming verification resolve
/// `TreeId -> TreeKey` with one point read.
#[derive(Clone, Eq, PartialEq)]
pub struct TreeReverse {
    tree_key: TreeKey,
}

impl TreeReverse {
    /// Exact canonical framed byte length (`1` tag + `4` length + `tree_key` bytes).
    #[must_use]
    pub(crate) fn encoded_len(tree_key: &TreeKey) -> usize {
        1 + 4 + tree_key.as_bytes().len()
    }

    /// Creates an immutable reverse mapping for `tree_key`.
    #[must_use]
    pub const fn new(tree_key: TreeKey) -> Self {
        Self { tree_key }
    }

    /// Returns the canonical Tree Key bound to this tree.
    #[must_use]
    pub const fn tree_key(&self) -> &TreeKey {
        &self.tree_key
    }

    /// Consumes this record and returns its canonical Tree Key.
    #[must_use]
    pub fn into_tree_key(self) -> TreeKey {
        self.tree_key
    }

    /// Encodes this Tree Reverse binding into canonical framed wire bytes after
    /// validating its Tree Key against `manifest`.
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_TREE_REVERSE);
        let (types, type_count) = manifest.tree_key_types();
        self.tree_key
            .validate(&types[..type_count])
            .map_err(|_| Error::invalid_argument())?;
        encoder.sized_bytes(self.tree_key.as_bytes(), MAX_TREE_KEY_BYTES)?;
        encoder.finish()
    }

    /// Decodes a canonical framed `TreeReverse` binding for `manifest`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_TREE_REVERSE, bytes.as_ref())?;
        let slice = decoder.sized_slice(MAX_TREE_KEY_BYTES)?;
        // Copy out of the decoder buffer so cached `TreeKey` bindings never pin
        // a larger backend batch or scan slab.
        let detached = bytes::Bytes::copy_from_slice(slice);
        decoder.finish()?;
        let (types, type_count) = manifest.tree_key_types();
        let tree_key = TreeKey::from_encoded(&types[..type_count], detached)?;
        Ok(Self::new(tree_key))
    }
}

impl fmt::Debug for TreeReverse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TreeReverse")
            .field("tree_key", &"[REDACTED]")
            .finish()
    }
}

/// The index-scoped monotonic allocator high-water mark shared by never-reused
/// `TreeId`s and `PartitionKey`s.
///
/// Persisted once per Logical Index in the `KeyAllocator` family (`u64 BE`,
/// 9 bytes framed; see `docs/design/storage.md`). Every allocated `TreeId` and
/// `PartitionKey` is strictly `<= high_water` and never reused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KeyAllocator {
    high_water: NonZeroU64,
}

impl KeyAllocator {
    /// The initial high-water mark (`1`), covering `TreeId::INITIAL` and
    /// `PartitionKey::INITIAL_ROOT`.
    pub(crate) const INITIAL: Self = Self {
        high_water: NonZeroU64::MIN,
    };

    /// Creates an index-scoped Key Allocator at nonzero `high_water`.
    pub fn new(high_water: u64) -> Result<Self> {
        NonZeroU64::new(high_water)
            .map(|high_water| Self { high_water })
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the greatest `TreeId` / `PartitionKey` reserved across the
    /// Logical Index.
    #[must_use]
    pub const fn high_water(self) -> u64 {
        self.high_water.get()
    }

    /// Encodes this Key Allocator into its canonical 9-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_KEY_ALLOCATOR);
        encoder.u64(self.high_water.get());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `KeyAllocator` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_KEY_ALLOCATOR, bytes.as_ref())?;
        let value = Self::new(decoder.u64()?).map_err(|_| Error::corruption())?;
        decoder.finish()?;
        Ok(value)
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
}

impl PartitionState {
    /// Whether a leaf in this state accepts foreground writes and structural
    /// move-ins.
    ///
    /// A `DrainingSplit` source accepts move-outs only: its entries are
    /// leaving, and its exact zero count is the completion proof that no
    /// insert may race.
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
/// partition's `Header` also carries its `entry_count`, `cache_epoch`, and
/// 16-byte homomorphic `child_digest`. A leaf's `entry_count` and
/// `cache_epoch` instead persist in its separate [`LeafCounter`], which
/// concurrent membership changes update with commutative adds; a leaf view is
/// the combination of both values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionHeader {
    level: u32,
    entry_count: u32,
    cache_epoch: u64,
    parent_hint: Option<PartitionKey>,
    transition: PartitionTransition,
    child_digest: [u8; 16],
}

impl PartitionHeader {
    /// Creates a structurally valid Partition Header with zeroed `child_digest`.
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
            child_digest: [0; 16],
        })
    }

    /// Creates a structurally valid internal (`level > 1`) Partition Header
    /// with explicit homomorphic digest authority.
    pub fn new_internal(
        level: u32,
        entry_count: u32,
        cache_epoch: u64,
        parent_hint: Option<PartitionKey>,
        transition: PartitionTransition,
        child_digest: [u8; 16],
    ) -> Result<Self> {
        validate_transition(transition)?;
        validate_root_transition(parent_hint, transition)?;
        if level <= 1 || (entry_count == 0 && child_digest != [0; 16]) {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            level,
            entry_count,
            cache_epoch,
            parent_hint,
            transition,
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

    /// Returns the 16-byte commutative homomorphic digest over all live
    /// `ChildEntry` values (`[0; 16]` for empty internals and level-1 leaves).
    #[must_use]
    pub const fn child_digest(self) -> [u8; 16] {
        self.child_digest
    }

    /// Returns this Header with only its inline transition replaced,
    /// preserving `parent_hint` and `child_digest`.
    pub fn with_transition(mut self, transition: PartitionTransition) -> Result<Self> {
        validate_transition(transition)?;
        validate_root_transition(self.parent_hint, transition)?;
        self.transition = transition;
        Ok(self)
    }

    /// Returns this Header with both its advisory `parent_hint` and inline
    /// transition replaced, preserving `level` and `child_digest`.
    pub(crate) fn with_parent_hint_and_transition(
        mut self,
        parent_hint: Option<PartitionKey>,
        transition: PartitionTransition,
    ) -> Result<Self> {
        validate_transition(transition)?;
        validate_root_transition(parent_hint, transition)?;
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
            return Err(Error::corruption());
        }
        if self.parent_hint.is_none() {
            return if self.transition == PartitionTransition::Ready {
                Ok(())
            } else {
                Err(Error::corruption())
            };
        }
        match self.transition {
            PartitionTransition::Ready => {}
            PartitionTransition::ReceivingSplit { source } => {
                if source == partition {
                    return Err(Error::corruption());
                }
            }
            PartitionTransition::DrainingSplit { left, right } => {
                if left == partition || right == partition {
                    return Err(Error::corruption());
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
            self.child_digest,
        )
        .map_err(|_| Error::corruption())
    }

    /// Applies one atomic internal membership commit: adjusts `entry_count`,
    /// increments `cache_epoch` by exactly `+1`, and homomorphically updates
    /// `child_digest` while preserving `parent_hint` and `transition`.
    pub(crate) fn apply_internal_membership_commit(
        self,
        added_count: u32,
        removed_count: u32,
        digest_added: MultisetDigest,
        digest_removed: MultisetDigest,
    ) -> Result<Self> {
        if self.level <= 1 || (added_count == 0 && removed_count == 0) {
            return Err(Error::corruption());
        }
        let entry_count = self
            .entry_count
            .checked_sub(removed_count)
            .and_then(|remaining| remaining.checked_add(added_count))
            .ok_or_else(Error::corruption)?;
        let cache_epoch = self
            .cache_epoch
            .checked_add(1)
            .ok_or_else(Error::corruption)?;
        let child_digest = (MultisetDigest::from_be_bytes(self.child_digest) + digest_added
            - digest_removed)
            .to_be_bytes();
        Self {
            entry_count,
            cache_epoch,
            child_digest,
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
    fn leaf_header(self) -> Result<LeafHeader> {
        match self.into_stored() {
            (StoredHeader::Leaf(header), _) => Ok(header),
            (StoredHeader::Internal(_), _) => Err(Error::corruption()),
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
            _ => Err(Error::corruption()),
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

    /// Encodes this stored header into canonical framed wire bytes.
    pub fn encode(self) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_PARTITION_HEADER);
        encode_partition_header(&mut encoder, self)?;
        encoder.finish()
    }

    /// Decodes a canonical framed `Header` value directly from raw KV bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_PARTITION_HEADER, bytes.as_ref())?;
        let header = decode_partition_header(&mut decoder)?;
        decoder.finish()?;
        Ok(header)
    }

    /// Decodes a canonical framed `Header` value and validates its
    /// key-vs-header invariants against `partition`.
    pub fn decode_for_partition(partition: PartitionKey, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let header = Self::decode(bytes)?;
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
        validate_root_transition(parent_hint, transition)?;
        Ok(Self {
            parent_hint,
            transition,
        })
    }

    /// Returns the inline durable lifecycle transition.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn transition(self) -> PartitionTransition {
        self.transition
    }

    /// Combines this structure with its Leaf Counter into the complete view.
    pub fn with_counter(self, counter: LeafCounter) -> Result<PartitionHeader> {
        let entry_count = u32::try_from(counter.entry_count).map_err(|_| Error::corruption())?;
        PartitionHeader::new(
            1,
            entry_count,
            counter.cache_epoch,
            self.parent_hint,
            self.transition,
        )
        .map_err(|_| Error::corruption())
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
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn cache_epoch(self) -> u64 {
        self.cache_epoch
    }

    /// Encodes this Leaf Counter into its canonical 17-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_LEAF_COUNTER);
        encoder.bytes(&self.entry_count.to_le_bytes());
        encoder.bytes(&self.cache_epoch.to_le_bytes());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed Leaf Counter from raw KV bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_LEAF_COUNTER, bytes.as_ref())?;
        let entry_count = u64::from_le_bytes(decoder.array::<8>()?);
        let cache_epoch = u64::from_le_bytes(decoder.array::<8>()?);
        decoder.finish()?;
        Ok(Self::new(entry_count, cache_epoch))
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
            .ok_or_else(Error::corruption)?;
        let cache_epoch = self
            .cache_epoch
            .checked_add(delta.epoch)
            .ok_or_else(Error::corruption)?;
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
        self.added = self
            .added
            .checked_add(other.added)
            .ok_or_else(Error::corruption)?;
        self.removed = self
            .removed
            .checked_add(other.removed)
            .ok_or_else(Error::corruption)?;
        self.epoch = self
            .epoch
            .checked_add(other.epoch)
            .ok_or_else(Error::corruption)?;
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

/// An immutable routing model: a canonical `i8` or `u4` centroid code and the
/// training-time leaf dispersion.
///
/// Persisted in the parent's [`ChildEntry`](super::ChildEntry). Level-2
/// internal partitions at `dimension > 256` store `U4` centroids; lower
/// dimensions and upper internal levels (`level >= 3`) store `I8` centroids.
/// A leaf's own immutable encoding center (`LeafCenter`) is always `I8`.
#[derive(Clone, PartialEq)]
pub struct PartitionCentroid {
    code: CentroidCode,
    dispersion: f64,
}

impl PartitionCentroid {
    /// Quantizes a finite routing-space centroid into an uncorrected `i8`
    /// routing model, used for upper internal partitions and untrained
    /// fixtures.
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(components: &[f32]) -> Result<Self> {
        Self::with_dispersion(components, 0.0)
    }

    /// Quantizes a finite routing-space centroid into an `i8` model with a
    /// training snapshot's dispersion. The statistic is immutable after
    /// partition creation, not a live membership aggregate.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_dispersion(components: &[f32], dispersion: f64) -> Result<Self> {
        Self::from_code(CentroidCode::quantize_i8(components)?, dispersion)
    }

    /// Quantizes a finite routing-space centroid into an uncorrected routing
    /// model using the canonical format for a `ChildEntry` under
    /// `parent_level`.
    #[cfg(test)]
    pub(crate) fn new_for_level(components: &[f32], parent_level: u32) -> Result<Self> {
        Self::with_dispersion_for_level(components, 0.0, parent_level)
    }

    /// Quantizes a finite routing-space centroid with a training snapshot's
    /// dispersion using the canonical format for a `ChildEntry` under
    /// `parent_level`.
    pub(crate) fn with_dispersion_for_level(
        components: &[f32],
        dispersion: f64,
        parent_level: u32,
    ) -> Result<Self> {
        Self::from_code(
            CentroidCode::quantize_for_parent_level(components, parent_level)?,
            dispersion,
        )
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

    /// Returns the centroid code's persistent format (`I8` or `U4`).
    pub(crate) const fn format(&self) -> CentroidFormat {
        self.code.format()
    }

    /// Returns the centroid dimension.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.code.dimension()
    }

    /// Dequantized centroid components (`scale * code_i` as `f32`).
    #[cfg(any(test, feature = "test-support"))]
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
}

impl PartitionTransition {
    /// Returns the state discriminator corresponding to this transition.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        match self {
            Self::Ready => PartitionState::Ready,
            Self::ReceivingSplit { .. } => PartitionState::ReceivingSplit,
            Self::DrainingSplit { .. } => PartitionState::DrainingSplit,
        }
    }
}

/// Owned fields of a decoded [`ChildDelta`], separating added keys, optional
/// inline routing projections, and removed keys.
pub(crate) struct ChildDeltaParts {
    pub(crate) added: Box<[PartitionKey]>,
    pub(crate) added_centroids: Option<Box<[PartitionCentroid]>>,
    pub(crate) removed: Box<[PartitionKey]>,
}

/// Internal partition membership delta persisted per `cache_epoch`.
///
/// Both `added` and `removed` are strictly ascending, pairwise disjoint, and
/// at least one list is non-empty. When `added_centroids` is `Some`, it is
/// non-empty, aligns 1-to-1 with `added`, and lets warm readers catch up in
/// one RTT without fetching added `ChildEntry` rows.
#[derive(Clone, PartialEq)]
pub struct ChildDelta {
    added: Box<[PartitionKey]>,
    added_centroids: Option<Box<[PartitionCentroid]>>,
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
        Ok(Self {
            added,
            added_centroids: None,
            removed,
        })
    }

    /// Validates and creates a canonical `ChildDelta` carrying inline routing
    /// projections for every added child.
    ///
    /// Rejects empty `added`, mixed centroid dimensions or formats, `U4`
    /// centroids at `dimension <= 256`, unsorted or overlapping keys, or
    /// payloads exceeding `MAX_VALUE_BYTES`.
    pub fn new_inline(
        added: impl IntoIterator<Item = (PartitionKey, PartitionCentroid)>,
        removed: impl Into<Box<[PartitionKey]>>,
    ) -> Result<Self> {
        let removed: Box<[PartitionKey]> = removed.into();
        let mut iter = added.into_iter();
        let Some((first_key, first_centroid)) = iter.next() else {
            return Err(Error::invalid_argument());
        };
        let dimension = first_centroid.dimension();
        let format = first_centroid.format();
        if !format.is_valid_for_dimension(dimension) {
            return Err(Error::invalid_argument());
        }
        let entry_len =
            inline_added_entry_len(dimension, format).ok_or_else(Error::invalid_argument)?;
        let base_len = Self::inline_encoded_len(0, removed.len(), dimension, format)
            .ok_or_else(Error::invalid_argument)?;
        let max_added = super::MAX_VALUE_BYTES
            .checked_sub(base_len)
            .map_or(0, |rem| rem / entry_len);
        if max_added == 0 {
            return Err(Error::invalid_argument());
        }

        let (lower, _) = iter.size_hint();
        // Bound pre-allocation by both the wire limit and a small constant so
        // an untrusted `size_hint` can never panic or OOM.
        let initial_cap = lower.saturating_add(1).min(max_added).min(1_024);
        let mut keys = Vec::with_capacity(initial_cap);
        let mut centroids = Vec::with_capacity(initial_cap);
        keys.push(first_key);
        centroids.push(first_centroid);
        for (key, centroid) in iter {
            if centroid.dimension() != dimension
                || centroid.format() != format
                || keys.len() >= max_added
            {
                return Err(Error::invalid_argument());
            }
            keys.push(key);
            centroids.push(centroid);
        }
        Self::from_validated_inline(
            keys.into_boxed_slice(),
            centroids.into_boxed_slice(),
            removed,
        )
    }

    fn from_validated_inline(
        added: Box<[PartitionKey]>,
        added_centroids: Box<[PartitionCentroid]>,
        removed: Box<[PartitionKey]>,
    ) -> Result<Self> {
        debug_assert!(!added.is_empty() && added.len() == added_centroids.len());
        validate_child_delta_slices(&added, &removed)?;
        Ok(Self {
            added,
            added_centroids: Some(added_centroids),
            removed,
        })
    }

    /// Computes the exact framed encoded length of an inline-added `ChildDelta`
    /// for `added_len` added children, `removed_len` removed children,
    /// `dimension`, and `format`.
    #[must_use]
    pub(crate) fn inline_encoded_len(
        added_len: usize,
        removed_len: usize,
        dimension: usize,
        format: CentroidFormat,
    ) -> Option<usize> {
        let added_entry_len = inline_added_entry_len(dimension, format)?;
        EMPTY_CHILD_DELTA_ENCODED_LEN
            .checked_add(added_len.checked_mul(added_entry_len)?)?
            .checked_add(removed_len.checked_mul(CHILD_DELTA_CHILD_ENCODED_LEN)?)
    }

    /// Builds a canonical `ChildDelta` from `(child, centroid)` additions and
    /// `removed` keys, inlining the added projections when non-empty and
    /// fitting within `min(max_inline_bytes, MAX_VALUE_BYTES)`, else falling
    /// back to key-only.
    pub(crate) fn from_entries_with_cap(
        added: &[(PartitionKey, &PartitionCentroid)],
        removed: Vec<PartitionKey>,
        dimension: usize,
        max_inline_bytes: usize,
    ) -> Result<Self> {
        let mut sorted: Vec<_> = added.to_vec();
        sorted.sort_unstable_by_key(|(child, _)| *child);
        let inline_cap = max_inline_bytes.min(super::MAX_VALUE_BYTES);
        if let Some((_, first)) = sorted.first() {
            let format = first.format();
            if !format.is_valid_for_dimension(dimension)
                || sorted
                    .iter()
                    .any(|(_, c)| c.dimension() != dimension || c.format() != format)
            {
                return Err(Error::invalid_argument());
            }
            if Self::inline_encoded_len(sorted.len(), removed.len(), dimension, format)
                .is_some_and(|len| len <= inline_cap)
            {
                return Self::new_inline(
                    sorted.into_iter().map(|(child, c)| (child, c.clone())),
                    removed,
                );
            }
        }
        let keys: Vec<PartitionKey> = sorted.into_iter().map(|(child, _)| child).collect();
        Self::new(keys, removed)
    }

    /// Returns the strictly ascending child Partition Keys added in this commit.
    #[must_use]
    pub fn added(&self) -> &[PartitionKey] {
        &self.added
    }

    /// Returns the inline routing projections aligned with [`Self::added`], or
    /// `None` for a key-only delta.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn added_centroids(&self) -> Option<&[PartitionCentroid]> {
        self.added_centroids.as_deref()
    }

    /// Returns the uniform [`CentroidFormat`] carried by inline added
    /// projections, or `None` for a key-only delta.
    pub(crate) fn added_format(&self) -> Option<CentroidFormat> {
        self.added_centroids
            .as_deref()
            .and_then(|centroids| centroids.first())
            .map(PartitionCentroid::format)
    }

    /// Returns whether this delta carries inline routing projections for its
    /// added children.
    #[must_use]
    pub const fn is_inline(&self) -> bool {
        self.added_centroids.is_some()
    }

    /// Returns the strictly ascending child Partition Keys removed in this commit.
    #[must_use]
    pub fn removed(&self) -> &[PartitionKey] {
        &self.removed
    }

    /// Consumes the delta into its owned [`ChildDeltaParts`].
    pub(crate) fn into_parts(self) -> ChildDeltaParts {
        ChildDeltaParts {
            added: self.added,
            added_centroids: self.added_centroids,
            removed: self.removed,
        }
    }

    /// Encodes this Child Delta into canonical framed wire bytes for `manifest`.
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_CHILD_DELTA);
        encode_child_delta(&mut encoder, manifest, self)?;
        encoder.finish()
    }

    /// Decodes a canonical framed `ChildDelta` directly from raw KV bytes.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_CHILD_DELTA, bytes.as_ref())?;
        let delta = decode_child_delta(&mut decoder, manifest)?;
        decoder.finish()?;
        Ok(delta)
    }
}

impl fmt::Debug for ChildDelta {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChildDelta")
            .field("added", &self.added)
            .field("inline", &self.is_inline())
            .field("removed", &self.removed)
            .finish()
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
    let encoded_len = total_keys
        .checked_mul(CHILD_DELTA_CHILD_ENCODED_LEN)
        .and_then(|n| EMPTY_CHILD_DELTA_ENCODED_LEN.checked_add(n))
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

pub(super) fn encode_child_delta(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    delta: &ChildDelta,
) -> Result<()> {
    let added_len = u32::try_from(delta.added.len()).map_err(|_| Error::invalid_argument())?;
    let removed_len = u32::try_from(delta.removed.len()).map_err(|_| Error::invalid_argument())?;
    match &delta.added_centroids {
        None => {
            encoder.reserve(1 + 8 + (delta.added.len() + delta.removed.len()) * 8);
            encoder.u8(CHILD_DELTA_MODE_KEY_ONLY);
            encoder.u32(added_len);
            for &child in &delta.added {
                encoder.u64(child.get());
            }
        }
        Some(centroids) => {
            debug_assert!(!delta.added.is_empty() && centroids.len() == delta.added.len());
            let format = centroids[0].format();
            let dimension = manifest.config().dimension();
            if !format.is_valid_for_dimension(dimension) {
                return Err(Error::invalid_argument());
            }
            let encoded_len = ChildDelta::inline_encoded_len(
                delta.added.len(),
                delta.removed.len(),
                dimension,
                format,
            )
            .ok_or_else(Error::invalid_argument)?;
            let mode = match format {
                CentroidFormat::I8 => CHILD_DELTA_MODE_INLINE_ADDED_I8,
                CentroidFormat::U4 => CHILD_DELTA_MODE_INLINE_ADDED_U4,
            };
            encoder.reserve(encoded_len.saturating_sub(1));
            encoder.u8(mode);
            encoder.u32(added_len);
            for (&child, centroid) in delta.added.iter().zip(centroids.iter()) {
                if centroid.format() != format {
                    return Err(Error::invalid_argument());
                }
                encoder.u64(child.get());
                encode_partition_centroid(encoder, manifest, centroid)?;
            }
        }
    }
    encoder.u32(removed_len);
    for &child in &delta.removed {
        encoder.u64(child.get());
    }
    Ok(())
}

fn inline_added_entry_len(dimension: usize, format: CentroidFormat) -> Option<usize> {
    rabitq::centroid_encoded_len(dimension, format)
        .ok()?
        .checked_add(8)?
        .checked_add(CHILD_DELTA_CHILD_ENCODED_LEN)
}

pub(super) fn decode_child_delta<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    manifest: &IndexManifest,
) -> Result<ChildDelta> {
    match decoder.u8()? {
        CHILD_DELTA_MODE_KEY_ONLY => {
            let added = decode_partition_key_list(decoder)?;
            let removed = decode_partition_key_list(decoder)?;
            ChildDelta::new(added, removed).map_err(|_| Error::corruption())
        }
        CHILD_DELTA_MODE_INLINE_ADDED_I8 => {
            decode_inline_child_delta(decoder, manifest, CentroidFormat::I8)
        }
        CHILD_DELTA_MODE_INLINE_ADDED_U4 => {
            decode_inline_child_delta(decoder, manifest, CentroidFormat::U4)
        }
        _ => Err(Error::corruption()),
    }
}

fn decode_inline_child_delta<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    manifest: &IndexManifest,
    format: CentroidFormat,
) -> Result<ChildDelta> {
    let dimension = manifest.config().dimension();
    if !format.is_valid_for_dimension(dimension) {
        return Err(Error::corruption());
    }
    let entry_len = inline_added_entry_len(dimension, format).ok_or_else(Error::corruption)?;
    let count = decoder.count(entry_len)?;
    if count == 0 {
        return Err(Error::corruption());
    }
    let mut keys = Vec::with_capacity(count);
    let mut centroids = Vec::with_capacity(count);
    for _ in 0..count {
        keys.push(decoder.partition_key()?);
        centroids.push(decode_partition_centroid_format(decoder, manifest, format)?);
    }
    let removed = decode_partition_key_list(decoder)?;
    ChildDelta::from_validated_inline(
        keys.into_boxed_slice(),
        centroids.into_boxed_slice(),
        removed,
    )
    .map_err(|_| Error::corruption())
}

fn decode_partition_key_list<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
) -> Result<Box<[PartitionKey]>> {
    let count = decoder.count(CHILD_DELTA_CHILD_ENCODED_LEN)?;
    let raw = decoder.take(count * CHILD_DELTA_CHILD_ENCODED_LEN)?;
    let mut keys = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<8>().0 {
        let key = PartitionKey::new(u64::from_be_bytes(*chunk)).map_err(|_| Error::corruption())?;
        keys.push(key);
    }
    Ok(keys.into_boxed_slice())
}

fn encode_partition_header(encoder: &mut Encoder, header: StoredHeader) -> Result<()> {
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
        PartitionTransition::Ready => {}
        PartitionTransition::ReceivingSplit { source } => encoder.u64(source.get()),
        PartitionTransition::DrainingSplit { left, right } => {
            encoder.u64(left.get());
            encoder.u64(right.get());
        }
    }
    if let StoredHeader::Internal(header) = header {
        encoder.u32(header.entry_count);
        encoder.u64(header.cache_epoch);
        encoder.bytes(&header.child_digest);
    }
    Ok(())
}

fn decode_partition_header<B: AsRef<[u8]>>(decoder: &mut Decoder<B>) -> Result<StoredHeader> {
    let level = decoder.u32()?;
    let raw_parent_hint = decoder.u64()?;
    let parent_hint = if raw_parent_hint == 0 {
        None
    } else {
        Some(PartitionKey::new(raw_parent_hint).map_err(|_| Error::corruption())?)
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
    };
    validate_transition(transition).map_err(|_| Error::corruption())?;
    validate_root_transition(parent_hint, transition).map_err(|_| Error::corruption())?;
    match level {
        0 => Err(Error::corruption()),
        1 => Ok(StoredHeader::Leaf(
            LeafHeader::new(parent_hint, transition).map_err(|_| Error::corruption())?,
        )),
        _ => {
            let entry_count = decoder.u32()?;
            let cache_epoch = decoder.u64()?;
            let child_digest = decoder.array::<16>()?;
            PartitionHeader::new_internal(
                level,
                entry_count,
                cache_epoch,
                parent_hint,
                transition,
                child_digest,
            )
            .map(StoredHeader::Internal)
            .map_err(|_| Error::corruption())
        }
    }
}

pub(super) fn encode_partition_centroid(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    centroid: &PartitionCentroid,
) -> Result<()> {
    let dimension = manifest.config().dimension();
    if centroid.dimension() != dimension || !centroid.format().is_valid_for_dimension(dimension) {
        return Err(Error::invalid_argument());
    }
    centroid
        .code
        .code_ref()
        .for_each_wire_chunk(|chunk| encoder.bytes(chunk));
    encoder.u64(centroid.dispersion().to_bits());
    Ok(())
}

/// Infers a `ChildEntry`'s persistent [`CentroidFormat`] from its remaining
/// unframed byte length (`D > ceil(D / 2)` for every `D >= 257`; `D <= 256`
/// accepts `I8` only), failing closed as `Corruption` on any other length.
pub(super) fn infer_centroid_format(
    dimension: usize,
    remaining_bytes: usize,
) -> Result<CentroidFormat> {
    let i8_len = rabitq::centroid_encoded_len(dimension, CentroidFormat::I8)
        .map_err(|_| Error::corruption())?
        .checked_add(8)
        .ok_or_else(Error::corruption)?;
    if remaining_bytes == i8_len {
        return Ok(CentroidFormat::I8);
    }
    if CentroidFormat::U4.is_valid_for_dimension(dimension) {
        let u4_len = rabitq::centroid_encoded_len(dimension, CentroidFormat::U4)
            .map_err(|_| Error::corruption())?
            .checked_add(8)
            .ok_or_else(Error::corruption)?;
        if remaining_bytes == u4_len {
            return Ok(CentroidFormat::U4);
        }
    }
    Err(Error::corruption())
}

/// Decodes one `PartitionCentroid` occupying the remainder of a framed
/// `ChildEntry` buffer, selecting `I8` vs `U4` unambiguously via
/// [`infer_centroid_format`].
pub(super) fn decode_partition_centroid<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    manifest: &IndexManifest,
) -> Result<PartitionCentroid> {
    let format = infer_centroid_format(manifest.config().dimension(), decoder.remaining())?;
    decode_partition_centroid_format(decoder, manifest, format)
}

/// Decodes one `PartitionCentroid` under an explicit [`CentroidFormat`],
/// rejecting `U4` at `dimension <= 256` and any noncanonical bytes as
/// `Corruption`.
pub(super) fn decode_partition_centroid_format<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    manifest: &IndexManifest,
    format: CentroidFormat,
) -> Result<PartitionCentroid> {
    let dimension = manifest.config().dimension();
    if !format.is_valid_for_dimension(dimension) {
        return Err(Error::corruption());
    }
    let expected =
        rabitq::centroid_encoded_len(dimension, format).map_err(|_| Error::corruption())?;
    let code = CentroidCode::decode_format(decoder.take(expected)?, dimension, format)
        .map_err(|_| Error::corruption())?;
    let dispersion = decoder.canonical_f64()?;
    PartitionCentroid::from_code(code, dispersion).map_err(|_| Error::corruption())
}

fn validate_transition(transition: PartitionTransition) -> Result<()> {
    match transition {
        PartitionTransition::DrainingSplit { left, right } if left == right => {
            Err(Error::invalid_argument())
        }
        _ => Ok(()),
    }
}

fn validate_root_transition(
    parent_hint: Option<PartitionKey>,
    transition: PartitionTransition,
) -> Result<()> {
    if parent_hint.is_none() && transition != PartitionTransition::Ready {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

const fn encode_state_kind(kind: PartitionState) -> u8 {
    match kind {
        PartitionState::Ready => 0,
        PartitionState::ReceivingSplit => 1,
        PartitionState::DrainingSplit => 2,
    }
}

fn decode_state_kind(tag: u8) -> Result<PartitionState> {
    match tag {
        0 => Ok(PartitionState::Ready),
        1 => Ok(PartitionState::ReceivingSplit),
        2 => Ok(PartitionState::DrainingSplit),
        _ => Err(Error::corruption()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ErrorKind;

    fn pk(raw: u64) -> PartitionKey {
        PartitionKey::new(raw).expect("nonzero partition key")
    }

    #[test]
    fn root_must_be_ready_in_constructors_and_decode() {
        let non_ready = [
            PartitionTransition::ReceivingSplit { source: pk(2) },
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        ];
        let ready_root_leaf =
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).unwrap();
        let ready_root_internal =
            PartitionHeader::new_internal(2, 1, 1, None, PartitionTransition::Ready, [1; 16])
                .unwrap();

        for transition in non_ready {
            assert_eq!(
                LeafHeader::new(None, transition).unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                PartitionHeader::new_internal(2, 1, 1, None, transition, [1; 16])
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                ready_root_leaf
                    .with_transition(transition)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                ready_root_internal
                    .with_transition(transition)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );

            // Corrupt wire bytes encoding `parent_hint == 0` with a non-Ready
            // transition must fail closed in `StoredHeader::decode` as well as
            // `decode_for_partition`.
            for level in [1, 2] {
                let raw_header = StoredHeader::from(
                    PartitionHeader::new(level, 0, 0, None, transition).unwrap(),
                )
                .encode()
                .unwrap();
                assert_eq!(
                    StoredHeader::decode(&raw_header).unwrap_err().kind(),
                    ErrorKind::Corruption
                );
            }
        }
    }
}
