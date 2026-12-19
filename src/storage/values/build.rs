//! Index-scoped Bulk Build claimed epoch, bound Shard Map digest, and unit attempt counters.

use std::fmt;
use std::num::NonZeroU64;

use crate::api::{Error, ErrorKind, Result};

use super::wire::{Decoder, Encoder};
use super::{TAG_BUILD_STATE, TAG_UNIT_ATTEMPT};

/// Authoritative index-scoped state of one `Building` Logical Index.
///
/// Tracks the monotonic claimed epoch (`0` while unclaimed, `>= 1` once claimed under
/// `get_for_update`), the Shard Map generation `map_epoch` (`0` while unclaimed,
/// `1 <= map_epoch <= epoch` once claimed; preserved across same-map re-claims and bumped
/// to `epoch` when switching to a different Shard Map), and the bound Shard Map digest,
/// unit count, and authoritative total record count (`total_items`). Deleted atomically
/// when the Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    /// `0` when freshly reserved (unclaimed); `>= 1` once a driver claims an epoch.
    pub(crate) epoch: u64,
    /// `0` when freshly reserved (unclaimed); generation of the active Shard Map
    /// (`1 <= map_epoch <= epoch`), preserved across same-map re-claims so receipts from
    /// earlier claims of the same map stay valid while switching maps bumps `map_epoch`
    /// and prevents `M -> M' -> M` ABA reuse.
    pub(crate) map_epoch: u64,
    /// SHA-256 of the Shard Map the epoch is bound to; `[0; 32]` while reserved.
    pub(crate) shard_map: [u8; 32],
    /// Number of Build Units in the bound Shard Map (`0` when unclaimed or empty, `>= 2` when non-empty).
    pub(crate) units: u32,
    /// Authoritative total Vector Records bound by `shard_map` (`0` while unclaimed or empty).
    pub(crate) total_items: u64,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub const fn reserved() -> Self {
        Self {
            epoch: 0,
            map_epoch: 0,
            shard_map: [0; 32],
            units: 0,
            total_items: 0,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.epoch == 0 {
            if self.map_epoch != 0
                || self.shard_map != [0; 32]
                || self.units != 0
                || self.total_items != 0
            {
                return Err(Error::invalid_argument());
            }
        } else if self.map_epoch == 0
            || self.map_epoch > self.epoch
            || self.shard_map == [0; 32]
            || (self.total_items == 0 && self.units != 0)
            || (self.total_items > 0 && self.units < 2)
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Encodes this Bulk Build state into its canonical framed wire bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_BUILD_STATE);
        encode(&mut encoder, self)?;
        encoder.finish()
    }

    /// Decodes a canonical framed `BuildState` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_BUILD_STATE, bytes.as_ref())?;
        let value = decode(&mut decoder)?;
        decoder.finish()?;
        Ok(value)
    }
}

impl fmt::Debug for BuildState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildState")
            .field("epoch", &self.epoch)
            .field("map_epoch", &self.map_epoch)
            .field("units", &self.units)
            .field("total_items", &self.total_items)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(encoder: &mut Encoder, state: &BuildState) -> Result<()> {
    state.validate()?;
    encoder.u64(state.epoch);
    encoder.u64(state.map_epoch);
    encoder.bytes(&state.shard_map);
    encoder.u32(state.units);
    encoder.u64(state.total_items);
    Ok(())
}

pub(super) fn decode<B: AsRef<[u8]>>(decoder: &mut Decoder<B>) -> Result<BuildState> {
    let epoch = decoder.u64()?;
    let map_epoch = decoder.u64()?;
    let shard_map = decoder.array()?;
    let units = decoder.u32()?;
    let total_items = decoder.u64()?;
    let value = BuildState {
        epoch,
        map_epoch,
        shard_map,
        units,
        total_items,
    };
    value.validate().map_err(|_| Error::corruption())?;
    Ok(value)
}

/// Authoritative current attempt counter of one Build Unit (see
/// `docs/design/storage.md`).
///
/// Starts absent (`None`), advances monotonically from `1` whenever an attempt begins
/// writing for that unit within a `map_epoch`, fences older concurrent attempts of the
/// same unit, and is cleared atomically on map change or index publication.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct UnitAttempt(NonZeroU64);

impl UnitAttempt {
    /// First monotonic attempt of a Build Unit (`1`).
    pub const FIRST: Self = Self(NonZeroU64::MIN);

    /// Creates a validated nonzero attempt counter (`>= 1`).
    pub fn new(attempt: u64) -> Result<Self> {
        NonZeroU64::new(attempt)
            .map(Self)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the next monotonic attempt counter, or `IdExhausted` on overflow.
    pub fn next(self) -> Result<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or_else(|| Error::new(ErrorKind::IdExhausted))
    }

    /// Returns the monotonic attempt counter (`>= 1`).
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// Encodes this attempt counter into its canonical 9-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_UNIT_ATTEMPT);
        encoder.u64(self.get());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `UnitAttempt` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_UNIT_ATTEMPT, bytes.as_ref())?;
        let attempt = NonZeroU64::new(decoder.u64()?)
            .map(Self)
            .ok_or_else(Error::corruption)?;
        decoder.finish()?;
        Ok(attempt)
    }
}
