//! Persistent Tree Manifest and Partition authority values.

use std::fmt;
use std::sync::Arc;

use crate::api::{Error, PartitionKey, Result};

use super::ValueKind;
use super::corrupt;
use super::data::{decode_vector, encode_vector};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

/// The exact encoded length of every Partition Header.
pub(super) const PARTITION_HEADER_ENCODED_LEN: usize = 1 + 4 + 4 + 8 + 1;

/// The exact encoded length of every Drain Header.
pub(super) const DRAIN_HEADER_ENCODED_LEN: usize = 1 + 4 + 8;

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

/// The state discriminator duplicated in a Partition Header for traversal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PartitionState {
    /// The partition accepts its ordinary operations.
    Ready,
    /// Split target identities have been reserved.
    Splitting,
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
        matches!(self, Self::Ready | Self::Splitting | Self::ReceivingSplit)
    }
}

/// Small mutable operational metadata for one partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionHeader {
    level: u32,
    entry_count: u32,
    cache_epoch: u64,
    state: PartitionState,
}

impl PartitionHeader {
    /// Creates a structurally valid Partition Header.
    pub fn new(
        level: u32,
        entry_count: u32,
        cache_epoch: u64,
        state: PartitionState,
    ) -> Result<Self> {
        if level == 0 {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            level,
            entry_count,
            cache_epoch,
            state,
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

    /// Returns the traversal state discriminator.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        self.state
    }

    /// Whether this partition owns `DrainHeader` and `DrainSynopsis` sidecars.
    ///
    /// Sidecars exist if and only if a partition is a level-1 `ReceivingSplit`
    /// leaf target (ADR 0014).
    #[must_use]
    pub(crate) const fn has_drain_sidecar(self) -> bool {
        self.level == 1 && matches!(self.state, PartitionState::ReceivingSplit)
    }

    /// Decodes a canonical framed `PartitionHeader` directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: bytes::Bytes) -> Result<Self> {
        let mut decoder = Decoder::framed(ValueKind::PartitionHeader, bytes)?;
        let header = decode_partition_header(&mut decoder)?;
        decoder.finish()?;
        Ok(header)
    }

    /// Combines this primary Header with its `DrainHeader` sidecar for
    /// read-time entry counts, cache validation, and verification.
    pub(crate) fn with_drain(self, drain: DrainHeader) -> Result<Self> {
        if !self.has_drain_sidecar() {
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
        Self::new(self.level, entry_count, cache_epoch, self.state).map_err(|_| corrupt())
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
            PartitionState::Ready,
        )
        .map_err(|_| corrupt())
    }
}

/// Split-drain sidecar count and cache epoch for a level-1 `ReceivingSplit` leaf.
///
/// Exists if and only if the partition is a level-1 `ReceivingSplit` target.
/// Isolates split-drain entry counts and cache epochs from the primary
/// [`PartitionHeader`] updated by concurrent foreground writes, and folds back
/// into the primary Header when the split completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrainHeader {
    entry_count: u32,
    cache_epoch: u64,
}

impl DrainHeader {
    /// Creates a Drain Header with the given count and cache epoch.
    #[must_use]
    pub const fn new(entry_count: u32, cache_epoch: u64) -> Self {
        Self {
            entry_count,
            cache_epoch,
        }
    }

    /// Creates an empty Drain Header for a newly exposed split target.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            entry_count: 0,
            cache_epoch: 0,
        }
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
        Ok(Self::new(entry_count, cache_epoch))
    }

    /// Returns this Drain Header with its exact count decreased by one and
    /// cache epoch bumped, failing closed on underflow or epoch overflow.
    pub(crate) fn removed_entry(self) -> Result<Self> {
        let entry_count = self.entry_count.checked_sub(1).ok_or_else(corrupt)?;
        let cache_epoch = self.cache_epoch.checked_add(1).ok_or_else(corrupt)?;
        Ok(Self::new(entry_count, cache_epoch))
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

/// The durable topology state and references for one partition.
///
/// State-start timestamps use Unix-epoch milliseconds. Zero denotes unavailable
/// wall time; these timestamps support recovery age checks and diagnostic metrics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PartitionTransition {
    /// The partition accepts ordinary operations.
    Ready {
        /// Milliseconds since the Unix epoch when this state began.
        started_at_unix_millis: u64,
    },
    /// A source has reserved two target identities.
    Splitting {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
        /// Milliseconds since the Unix epoch when this state began.
        started_at_unix_millis: u64,
    },
    /// A published target is receiving entries from one source.
    ReceivingSplit {
        /// The source partition.
        source: PartitionKey,
        /// Milliseconds since the Unix epoch when this state began.
        started_at_unix_millis: u64,
    },
    /// A source is draining into two published targets.
    DrainingSplit {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
        /// Milliseconds since the Unix epoch when this state began.
        started_at_unix_millis: u64,
    },
    /// A source is draining into targets reselected per batch.
    Merging {
        /// Milliseconds since the Unix epoch when this state began.
        started_at_unix_millis: u64,
    },
}

impl PartitionTransition {
    /// Returns the Header discriminator corresponding to this state.
    #[must_use]
    pub const fn state(self) -> PartitionState {
        match self {
            Self::Ready { .. } => PartitionState::Ready,
            Self::Splitting { .. } => PartitionState::Splitting,
            Self::ReceivingSplit { .. } => PartitionState::ReceivingSplit,
            Self::DrainingSplit { .. } => PartitionState::DrainingSplit,
            Self::Merging { .. } => PartitionState::Merging,
        }
    }

    /// Returns milliseconds since the Unix epoch when this state began, or zero
    /// when the wall-clock timestamp is unavailable.
    #[must_use]
    pub const fn started_at_unix_millis(self) -> u64 {
        match self {
            Self::Ready {
                started_at_unix_millis,
            }
            | Self::Splitting {
                started_at_unix_millis,
                ..
            }
            | Self::ReceivingSplit {
                started_at_unix_millis,
                ..
            }
            | Self::DrainingSplit {
                started_at_unix_millis,
                ..
            }
            | Self::Merging {
                started_at_unix_millis,
            } => started_at_unix_millis,
        }
    }
}

pub(super) fn encode_tree_manifest(encoder: &mut Encoder, manifest: TreeManifest) {
    encoder.u64(manifest.partition_key_high_water.get());
}

pub(super) fn decode_tree_manifest(decoder: &mut Decoder) -> Result<TreeManifest> {
    let high_water = decoder.partition_key()?;
    Ok(TreeManifest::new(high_water))
}

pub(super) fn encode_partition_header(encoder: &mut Encoder, header: PartitionHeader) {
    encoder.u32(header.level);
    encoder.u32(header.entry_count);
    encoder.u64(header.cache_epoch);
    encoder.u8(encode_state_kind(header.state));
}

pub(super) fn decode_partition_header(decoder: &mut Decoder) -> Result<PartitionHeader> {
    let level = decoder.u32()?;
    let entry_count = decoder.u32()?;
    let cache_epoch = decoder.u64()?;
    let state = decode_state_kind(decoder.u8()?)?;
    PartitionHeader::new(level, entry_count, cache_epoch, state).map_err(|_| corrupt())
}

pub(super) fn encode_drain_header(encoder: &mut Encoder, header: DrainHeader) {
    encoder.u32(header.entry_count);
    encoder.u64(header.cache_epoch);
}

pub(super) fn decode_drain_header(decoder: &mut Decoder) -> Result<DrainHeader> {
    let entry_count = decoder.u32()?;
    let cache_epoch = decoder.u64()?;
    Ok(DrainHeader::new(entry_count, cache_epoch))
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

pub(super) fn encode_partition_state(
    encoder: &mut Encoder,
    transition: PartitionTransition,
) -> Result<()> {
    validate_transition(transition)?;
    encoder.u8(encode_state_kind(transition.state()));
    encoder.u64(transition.started_at_unix_millis());
    match transition {
        PartitionTransition::Ready { .. } | PartitionTransition::Merging { .. } => {}
        PartitionTransition::Splitting { left, right, .. }
        | PartitionTransition::DrainingSplit { left, right, .. } => {
            encoder.u64(left.get());
            encoder.u64(right.get());
        }
        PartitionTransition::ReceivingSplit { source, .. } => encoder.u64(source.get()),
    }
    Ok(())
}

/// Decodes partition lifecycle state, rejecting unknown tags and invalid referenced Partition Keys.
pub(super) fn decode_partition_state(decoder: &mut Decoder) -> Result<PartitionTransition> {
    let kind = decode_state_kind(decoder.u8()?)?;
    let started_at_unix_millis = decoder.u64()?;
    let transition = match kind {
        PartitionState::Ready => PartitionTransition::Ready {
            started_at_unix_millis,
        },
        PartitionState::Splitting => PartitionTransition::Splitting {
            left: decoder.partition_key()?,
            right: decoder.partition_key()?,
            started_at_unix_millis,
        },
        PartitionState::ReceivingSplit => PartitionTransition::ReceivingSplit {
            source: decoder.partition_key()?,
            started_at_unix_millis,
        },
        PartitionState::DrainingSplit => PartitionTransition::DrainingSplit {
            left: decoder.partition_key()?,
            right: decoder.partition_key()?,
            started_at_unix_millis,
        },
        PartitionState::Merging => PartitionTransition::Merging {
            started_at_unix_millis,
        },
    };
    validate_transition(transition).map_err(|_| corrupt())?;
    Ok(transition)
}

fn validate_transition(transition: PartitionTransition) -> Result<()> {
    match transition {
        PartitionTransition::Splitting { left, right, .. }
        | PartitionTransition::DrainingSplit { left, right, .. }
            if left == right =>
        {
            Err(Error::invalid_argument())
        }
        _ => Ok(()),
    }
}

const fn encode_state_kind(kind: PartitionState) -> u8 {
    match kind {
        PartitionState::Ready => 0,
        PartitionState::Splitting => 1,
        PartitionState::ReceivingSplit => 2,
        PartitionState::DrainingSplit => 3,
        PartitionState::Merging => 4,
    }
}

fn decode_state_kind(tag: u8) -> Result<PartitionState> {
    match tag {
        0 => Ok(PartitionState::Ready),
        1 => Ok(PartitionState::Splitting),
        2 => Ok(PartitionState::ReceivingSplit),
        3 => Ok(PartitionState::DrainingSplit),
        4 => Ok(PartitionState::Merging),
        _ => Err(corrupt()),
    }
}
