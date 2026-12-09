//! Persistent Tree Manifest and Partition authority values.

use std::fmt;
use std::sync::Arc;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{Error, PartitionKey, Result};

use super::ValueKind;
use super::corrupt;
use super::data::{decode_vector, encode_vector};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

/// The maximum encoded length of any level-1 (leaf) Partition Header
/// (`DrainingSplit` carries two 8-byte target Partition Keys:
/// `1 tag + 4 level + 4 count + 8 epoch + 8 parent_hint + 1 state + 16 targets`).
pub(super) const MAX_LEAF_PARTITION_HEADER_ENCODED_LEN: usize = 1 + 4 + 4 + 8 + 8 + 1 + 16;

/// The maximum encoded length of any internal (`level > 1`) Partition Header
/// (common leaf header ceiling plus `8 child_edits + 8 graph_epoch + 8 graph_edits + 16 child_digest`).
pub(super) const MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN: usize =
    MAX_LEAF_PARTITION_HEADER_ENCODED_LEN + 8 + 8 + 8 + 16;

/// Rolling window of retained key-only `ChildDelta` epochs per internal partition.
///
/// Every internal membership commit writes `ChildDelta(new_cache_epoch)` and
/// stages an exact point delete for `new_cache_epoch.checked_sub(CHILD_DELTA_WINDOW)`
/// when `> 0` in the same `MutationBuilder`.
pub const CHILD_DELTA_WINDOW: u64 = 256;

/// Domain seed for per-child homomorphic `child_digest` hashes.
const CHILD_DIGEST_SEED: u64 = 0x4b54_414e_4e01_6364;

/// Domain tag for per-child homomorphic `child_digest` hashes.
const CHILD_DIGEST_DOMAIN: &[u8] = b"ktann/internal/child-digest/v1\0";

/// Computes the domain-separated 128-bit hash of one `ChildEntry` (`child`
/// big-endian bytes, canonical little-endian `f32` centroid components, and
/// canonical big-endian `f64` dispersion bits) for commutative homomorphic
/// `u128` wrapping-sum composition in [`PartitionHeader::child_digest`].
#[must_use]
pub fn child_entry_digest_u128(child: PartitionKey, centroid: &[f32], dispersion: f64) -> u128 {
    let mut hasher = Xxh3::with_seed(CHILD_DIGEST_SEED);
    hasher.update(CHILD_DIGEST_DOMAIN);
    hasher.update(&child.get().to_be_bytes());
    let mut buf = [0_u8; 256];
    let mut offset = 0_usize;
    for &component in centroid {
        let bits = if component == 0.0 {
            0_u32
        } else {
            component.to_bits()
        };
        buf[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
        offset += 4;
        if offset == buf.len() {
            hasher.update(&buf);
            offset = 0;
        }
    }
    if offset > 0 {
        hasher.update(&buf[..offset]);
    }
    let disp_bits = if dispersion == 0.0 {
        0_u64
    } else {
        dispersion.to_bits()
    };
    hasher.update(&disp_bits.to_be_bytes());
    hasher.digest128()
}

/// Computes [`child_entry_digest_u128`] directly from a child Partition Key
/// and validated canonical `ChildEntry` wire payload
/// (`[TAG_CHILD_ENTRY][centroid f32 LE][dispersion f64 BE]`).
#[must_use]
pub(crate) fn child_entry_digest_from_raw(child: PartitionKey, raw_child_entry: &[u8]) -> u128 {
    debug_assert!(raw_child_entry.len() > 8);
    let mut hasher = Xxh3::with_seed(CHILD_DIGEST_SEED);
    hasher.update(CHILD_DIGEST_DOMAIN);
    hasher.update(&child.get().to_be_bytes());
    hasher.update(&raw_child_entry[1..]);
    hasher.digest128()
}

/// Computes the canonical 16-byte homomorphic `child_digest` over a sequence of
/// `(child, centroid, dispersion)` entries.
#[must_use]
pub fn compute_child_digest<'a>(
    entries: impl IntoIterator<Item = (PartitionKey, &'a [f32], f64)>,
) -> [u8; 16] {
    let sum = entries
        .into_iter()
        .fold(0_u128, |acc, (child, centroid, dispersion)| {
            acc.wrapping_add(child_entry_digest_u128(child, centroid, dispersion))
        });
    sum.to_be_bytes()
}

/// The exact encoded length of every Drain Header
/// (`1 tag + 8 source + 4 entry_count + 8 cache_epoch`).
pub(super) const DRAIN_HEADER_ENCODED_LEN: usize = 1 + 8 + 4 + 8;

/// The directory and Partition Key allocator state for one Tree Key.
///
/// Every tree's root is fixed at `PartitionKey(1)`, so only the monotonically
/// advancing `partition_key_high_water` is persisted on wire (8 bytes).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeManifest {
    partition_key_high_water: PartitionKey,
}

impl TreeManifest {
    /// Creates a Tree Manifest with the given Partition Key high-water mark.
    ///
    /// Because `PartitionKey` is strictly positive (`>= 1`), every value
    /// covers the stable root `PartitionKey(1)`.
    #[must_use]
    pub const fn new(partition_key_high_water: PartitionKey) -> Self {
        Self {
            partition_key_high_water,
        }
    }

    /// Returns the stable root Partition Key (`PartitionKey(1)`).
    #[must_use]
    pub const fn root(self) -> PartitionKey {
        PartitionKey::ROOT
    }

    /// Returns the greatest Partition Key reserved for the tree.
    #[must_use]
    pub const fn partition_key_high_water(self) -> PartitionKey {
        self.partition_key_high_water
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

/// Single-key operational and topology-state authority for one partition.
///
/// Common wire fields for all partitions: `level`, `entry_count`, `cache_epoch`,
/// advisory `parent_hint` (`0` = root, `>= 1` = advisory parent `PartitionKey`),
/// and inline [`PartitionTransition`] (`state_tag` plus state-specific keys).
/// Internal partitions (`level > 1`) extend the wire layout with `child_edits`,
/// `graph_epoch`, `graph_edits`, and the 16-byte homomorphic `child_digest`.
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

    /// Validates key-vs-header identity and self-transition invariants for
    /// `partition`: `parent_hint` is `None` iff `partition == PartitionKey::ROOT`,
    /// a partition never points `parent_hint` to itself, the root is never
    /// `ReceivingSplit` or `Merging`, and no transition references `partition`
    /// itself.
    pub(crate) fn validate_for_partition(self, partition: PartitionKey) -> Result<()> {
        if (partition == PartitionKey::ROOT) != self.parent_hint.is_none() {
            return Err(corrupt());
        }
        if self.parent_hint == Some(partition) {
            return Err(corrupt());
        }
        match self.transition {
            PartitionTransition::Ready => {}
            PartitionTransition::ReceivingSplit { source } => {
                if partition == PartitionKey::ROOT || source == partition {
                    return Err(corrupt());
                }
            }
            PartitionTransition::DrainingSplit { left, right } => {
                if left == partition || right == partition {
                    return Err(corrupt());
                }
            }
            PartitionTransition::Merging => {
                if partition == PartitionKey::ROOT {
                    return Err(corrupt());
                }
            }
        }
        Ok(())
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
        Self::new_internal(
            self.level,
            entry_count,
            cache_epoch,
            self.parent_hint,
            self.transition,
            child_edits,
            self.graph_epoch,
            self.graph_edits,
            child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Publishes an asynchronously built graph snapshot without bumping
    /// `cache_epoch` or altering membership state.
    pub(crate) fn with_graph_published(self, graph_epoch: u64, graph_edits: u64) -> Result<Self> {
        if self.level <= 1 || graph_epoch <= self.graph_epoch {
            return Err(corrupt());
        }
        Self::new_internal(
            self.level,
            self.entry_count,
            self.cache_epoch,
            self.parent_hint,
            self.transition,
            self.child_edits,
            graph_epoch,
            graph_edits,
            self.child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Clears persisted graph metadata when dropping a below-threshold graph
    /// without bumping `cache_epoch`.
    pub(crate) fn with_graph_dropped(self) -> Result<Self> {
        if self.level <= 1 || self.graph_epoch == 0 {
            return Err(corrupt());
        }
        Self::new_internal(
            self.level,
            self.entry_count,
            self.cache_epoch,
            self.parent_hint,
            self.transition,
            self.child_edits,
            0,
            0,
            self.child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Promotes a drained root (`entry_count == 0`, `parent_hint == None`) in
    /// place by one level with its two newly installed target Child Entries and
    /// their homomorphic digest.
    pub(crate) fn promote_root_to_internal(self, child_digest: [u8; 16]) -> Result<Self> {
        if self.entry_count != 0 || self.parent_hint.is_some() {
            return Err(corrupt());
        }
        let level = self.level.checked_add(1).ok_or_else(corrupt)?;
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Self::new_internal(
            level,
            2,
            cache_epoch,
            None,
            PartitionTransition::Ready,
            2,
            0,
            0,
            child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Promotes a `Ready` level-1 leaf root (`parent_hint == None`) in place to
    /// a `Ready` level-2 internal root with its two newly installed target Child
    /// Entries and their homomorphic digest during a 1-transaction atomic leaf split.
    pub(crate) fn promote_root_leaf_to_internal(self, child_digest: [u8; 16]) -> Result<Self> {
        if self.level != 1
            || !matches!(self.transition, PartitionTransition::Ready)
            || self.parent_hint.is_some()
        {
            return Err(corrupt());
        }
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Self::new_internal(
            2,
            2,
            cache_epoch,
            None,
            PartitionTransition::Ready,
            2,
            0,
            0,
            child_digest,
        )
        .map_err(|_| corrupt())
    }

    /// Whether this partition owns `DrainHeader` and `DrainSynopsis` sidecars.
    ///
    /// Sidecars exist if and only if a partition is a level-1 `ReceivingSplit`
    /// leaf target (ADR 0014).
    #[must_use]
    pub(crate) const fn has_drain_sidecar(self) -> bool {
        self.level == 1 && matches!(self.transition, PartitionTransition::ReceivingSplit { .. })
    }

    /// Decodes a canonical framed `PartitionHeader` directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::PartitionHeader, bytes)?;
        let header = decode_partition_header(&mut decoder)?;
        decoder.finish()?;
        Ok(header)
    }

    /// Decodes a canonical framed `PartitionHeader` and validates its key-vs-header
    /// invariants against `partition`.
    pub(crate) fn decode_raw_for_partition(
        partition: PartitionKey,
        bytes: bytes::Bytes,
    ) -> Result<Self> {
        let header = Self::decode_raw(bytes)?;
        header.validate_for_partition(partition)?;
        Ok(header)
    }

    /// Combines this primary Header with its `DrainHeader` sidecar for
    /// read-time entry counts, cache validation, and verification, validating
    /// that `drain.source()` agrees with this target's `ReceivingSplit` source.
    pub fn with_drain(self, drain: DrainHeader) -> Result<Self> {
        let PartitionTransition::ReceivingSplit { source } = self.transition else {
            return Err(corrupt());
        };
        if self.level != 1 || drain.source != source {
            return Err(corrupt());
        }
        let entry_count = self
            .entry_count
            .checked_add(drain.entry_count)
            .ok_or_else(corrupt)?;
        let cache_epoch = self
            .cache_epoch
            .checked_add(drain.cache_epoch)
            .ok_or_else(corrupt)?;
        Self::new(
            self.level,
            entry_count,
            cache_epoch,
            self.parent_hint,
            self.transition,
        )
        .map_err(|_| corrupt())
    }

    /// Folds `drain` into this primary Header and promotes the leaf to `Ready`.
    ///
    /// Advances `cache_epoch` by one past the combined epoch so the promoted
    /// `Ready` leaf strictly supersedes any pre-finalize Partition Cache entry.
    pub(crate) fn fold_drain_to_ready(self, drain: DrainHeader) -> Result<Self> {
        let effective = self.with_drain(drain)?;
        let cache_epoch = effective.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Self::new(
            effective.level,
            effective.entry_count,
            cache_epoch,
            effective.parent_hint,
            PartitionTransition::Ready,
        )
        .map_err(|_| corrupt())
    }
}

/// Split-drain sidecar source binding, count, and cache epoch for a level-1
/// `ReceivingSplit` leaf.
///
/// Exists if and only if the partition is a level-1 `ReceivingSplit` target.
/// Isolates split-drain entry counts and cache epochs from the primary
/// [`PartitionHeader`] updated by concurrent foreground writes, binds the
/// sidecar directly to `source` so leaf split drain never reads target
/// `PartitionHeader`, and folds back into the primary Header when the split
/// completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrainHeader {
    source: PartitionKey,
    entry_count: u32,
    cache_epoch: u64,
}

impl DrainHeader {
    /// Creates a Drain Header bound to `source` with the given count and cache epoch.
    #[must_use]
    pub const fn new(source: PartitionKey, entry_count: u32, cache_epoch: u64) -> Self {
        Self {
            source,
            entry_count,
            cache_epoch,
        }
    }

    /// Creates an empty Drain Header bound to `source` for a newly exposed split target.
    #[must_use]
    pub const fn empty(source: PartitionKey) -> Self {
        Self {
            source,
            entry_count: 0,
            cache_epoch: 0,
        }
    }

    /// Returns the split source partition bound to this drain sidecar.
    #[must_use]
    pub const fn source(self) -> PartitionKey {
        self.source
    }

    /// Returns the exact count of entries tracked by this drain sidecar.
    #[must_use]
    pub const fn entry_count(self) -> u32 {
        self.entry_count
    }

    /// Returns the persistent cache-validation epoch of this drain sidecar.
    #[must_use]
    pub const fn cache_epoch(self) -> u64 {
        self.cache_epoch
    }

    /// Decodes a canonical framed `DrainHeader` directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::DrainHeader, bytes)?;
        let header = decode_drain_header(&mut decoder)?;
        decoder.finish()?;
        Ok(header)
    }

    /// Returns this Drain Header with its exact count increased by one and
    /// cache epoch bumped, failing closed on overflow.
    pub(crate) fn added_entry(self) -> Result<Self> {
        let entry_count = self.entry_count.checked_add(1).ok_or_else(corrupt)?;
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Ok(Self::new(self.source, entry_count, cache_epoch))
    }

    /// Returns this Drain Header with its exact count decreased by one and
    /// cache epoch bumped, failing closed on underflow or epoch overflow.
    pub(crate) fn removed_entry(self) -> Result<Self> {
        let entry_count = self.entry_count.checked_sub(1).ok_or_else(corrupt)?;
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Ok(Self::new(self.source, entry_count, cache_epoch))
    }
}

/// An immutable routing model: full-f32 centroid and training-time leaf dispersion.
#[derive(Clone, PartialEq)]
pub struct PartitionCentroid {
    components: Arc<[f32]>,
    dispersion: f64,
}

impl PartitionCentroid {
    /// Creates an uncorrected routing model, used for internal partitions and untrained fixtures.
    #[must_use]
    pub fn new(components: impl Into<Arc<[f32]>>) -> Self {
        Self {
            components: components.into(),
            dispersion: 0.0,
        }
    }

    /// Creates a cosine leaf model from a training snapshot's centroid and dispersion.
    /// The statistic is immutable after partition creation, not a live membership aggregate.
    pub fn with_dispersion(components: impl Into<Arc<[f32]>>, dispersion: f64) -> Result<Self> {
        if !dispersion.is_finite() || !(0.0..=1.0).contains(&dispersion) {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            components: components.into(),
            dispersion: if dispersion == 0.0 { 0.0 } else { dispersion },
        })
    }

    /// Cosine leaf dispersion at training time; zero for uncorrected routing models.
    #[must_use]
    pub const fn dispersion(&self) -> f64 {
        self.dispersion
    }

    /// Returns the centroid components.
    #[must_use]
    pub fn components(&self) -> &[f32] {
        &self.components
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
    encoder.u64(manifest.partition_key_high_water.get());
}

pub(super) fn decode_tree_manifest(decoder: &mut Decoder) -> Result<TreeManifest> {
    let high_water = decoder.partition_key()?;
    Ok(TreeManifest::new(high_water))
}

pub(super) fn encode_partition_header(
    encoder: &mut Encoder,
    header: PartitionHeader,
) -> Result<()> {
    validate_transition(header.transition)?;
    encoder.u32(header.level);
    encoder.u32(header.entry_count);
    encoder.u64(header.cache_epoch);
    encoder.u64(header.parent_hint.map_or(0, PartitionKey::get));
    encoder.u8(encode_state_kind(header.transition.state()));
    match header.transition {
        PartitionTransition::Ready | PartitionTransition::Merging => {}
        PartitionTransition::ReceivingSplit { source } => encoder.u64(source.get()),
        PartitionTransition::DrainingSplit { left, right } => {
            encoder.u64(left.get());
            encoder.u64(right.get());
        }
    }
    if header.level > 1 {
        encoder.u64(header.child_edits);
        encoder.u64(header.graph_epoch);
        encoder.u64(header.graph_edits);
        encoder.bytes(&header.child_digest);
    }
    Ok(())
}

pub(super) fn decode_partition_header(decoder: &mut Decoder) -> Result<PartitionHeader> {
    let level = decoder.u32()?;
    let entry_count = decoder.u32()?;
    let cache_epoch = decoder.u64()?;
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
    if level == 0 {
        return Err(corrupt());
    }
    if level == 1 {
        return PartitionHeader::new(1, entry_count, cache_epoch, parent_hint, transition)
            .map_err(|_| corrupt());
    }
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
    .map_err(|_| corrupt())
}

pub(super) fn encode_drain_header(encoder: &mut Encoder, header: DrainHeader) {
    encoder.u64(header.source.get());
    encoder.u32(header.entry_count);
    encoder.u64(header.cache_epoch);
}

pub(super) fn decode_drain_header(decoder: &mut Decoder) -> Result<DrainHeader> {
    let source = decoder.partition_key()?;
    let entry_count = decoder.u32()?;
    let cache_epoch = decoder.u64()?;
    Ok(DrainHeader::new(source, entry_count, cache_epoch))
}

pub(super) fn encode_partition_centroid(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    centroid: &PartitionCentroid,
) -> Result<()> {
    encode_vector(
        encoder,
        manifest.config().dimension(),
        centroid.components(),
    )?;
    encoder.u64(centroid.dispersion().to_bits());
    Ok(())
}

pub(super) fn decode_partition_centroid(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<PartitionCentroid> {
    let components = decode_vector(decoder, manifest.config().dimension())?;
    let bits = decoder.u64()?;
    if bits == (-0.0_f64).to_bits() {
        return Err(corrupt());
    }
    PartitionCentroid::with_dispersion(components, f64::from_bits(bits)).map_err(|_| corrupt())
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
