//! Index-scoped Bulk Build request identity, claimed epoch, and bound Shard Map digest.

use std::fmt;
use std::num::NonZeroU64;

use crate::api::{Error, Result};

use super::corrupt;
use super::wire::{Decoder, Encoder};

/// Immutable reservation identity of one `Building` Logical Index.
///
/// Carries the caller-chosen idempotency token (`request_id`) and exact expected
/// record count (`expected_items`). Config and rotation parameters belong to the
/// Index Manifest; this request identity is embedded in [`BuildState`] and
/// deleted atomically on publication.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct BuildRequest {
    request_id: [u8; 32],
    expected_items: u64,
}

impl BuildRequest {
    /// Creates an immutable Bulk Build request identity.
    #[must_use]
    pub const fn new(request_id: [u8; 32], expected_items: u64) -> Self {
        Self {
            request_id,
            expected_items,
        }
    }

    /// Caller-supplied opaque idempotency identity for `start_bulk_build`.
    #[must_use]
    pub const fn request_id(&self) -> [u8; 32] {
        self.request_id
    }

    /// Exact number of Vector Records that must be published.
    #[must_use]
    pub const fn expected_items(&self) -> u64 {
        self.expected_items
    }
}

impl fmt::Debug for BuildRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildRequest")
            .field("expected_items", &self.expected_items)
            .finish_non_exhaustive()
    }
}

/// Authoritative index-scoped state of one `Building` Logical Index (`0x06`).
///
/// Combines the immutable [`BuildRequest`] with the monotonic claimed epoch (`0` while
/// unclaimed, `>= 1` once claimed under `get_for_update`), the Shard Map generation
/// `map_epoch` (`0` while unclaimed, `1 <= map_epoch <= epoch` once claimed; preserved
/// across same-map re-claims and bumped to `epoch` when switching to a different Shard
/// Map), and the bound Shard Map digest and unit count. Deleted atomically when the
/// Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) request: BuildRequest,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a driver claims an epoch.
    pub(crate) epoch: u64,
    /// `0` when freshly reserved (unclaimed); generation of the active Shard Map
    /// (`1 <= map_epoch <= epoch`), preserved across same-map re-claims so receipts from
    /// earlier claims of the same map stay valid while switching maps bumps `map_epoch`
    /// and prevents `M -> M' -> M` ABA reuse.
    pub(crate) map_epoch: u64,
    /// SHA-256 of the Shard Map the epoch is bound to; `[0; 32]` while reserved.
    pub(crate) shard_map: [u8; 32],
    /// Number of Build Units in the bound Shard Map.
    pub(crate) units: u32,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub const fn reserved(request: BuildRequest) -> Self {
        Self {
            request,
            epoch: 0,
            map_epoch: 0,
            shard_map: [0; 32],
            units: 0,
        }
    }

    /// Immutable request identity embedded in this build state.
    #[must_use]
    pub const fn request(&self) -> BuildRequest {
        self.request
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.epoch == 0 {
            if self.map_epoch != 0 || self.shard_map != [0; 32] || self.units != 0 {
                return Err(Error::invalid_argument());
            }
        } else if self.map_epoch == 0 || self.map_epoch > self.epoch || self.shard_map == [0; 32] {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

impl fmt::Debug for BuildState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildState")
            .field("expected_items", &self.request.expected_items)
            .field("epoch", &self.epoch)
            .field("map_epoch", &self.map_epoch)
            .field("units", &self.units)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(encoder: &mut Encoder, state: &BuildState) -> Result<()> {
    state.validate()?;
    encoder.bytes(&state.request.request_id);
    encoder.u64(state.request.expected_items);
    encoder.u64(state.epoch);
    encoder.u64(state.map_epoch);
    encoder.bytes(&state.shard_map);
    encoder.u32(state.units);
    Ok(())
}

pub(super) fn decode(decoder: &mut Decoder) -> Result<BuildState> {
    let request_id = decoder.array()?;
    let expected_items = decoder.u64()?;
    let epoch = decoder.u64()?;
    let map_epoch = decoder.u64()?;
    let shard_map = decoder.array()?;
    let units = decoder.u32()?;
    let value = BuildState {
        request: BuildRequest::new(request_id, expected_items),
        epoch,
        map_epoch,
        shard_map,
        units,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}

/// Authoritative current attempt counter of one Build Unit (`0x09` / tag `0x19`).
///
/// Starts absent (`None`), advances monotonically from `1` whenever an attempt begins
/// writing for that unit within a `map_epoch`, fences older concurrent attempts of the
/// same unit, and is cleared atomically on map change or index publication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitAttempt(NonZeroU64);

impl UnitAttempt {
    /// Creates a validated nonzero attempt counter (`>= 1`).
    pub fn new(attempt: u64) -> Result<Self> {
        NonZeroU64::new(attempt)
            .map(Self)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the monotonic attempt counter (`>= 1`).
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

pub(super) fn encode_unit_attempt(encoder: &mut Encoder, attempt: UnitAttempt) {
    encoder.u64(attempt.get());
}

pub(super) fn decode_unit_attempt(decoder: &mut Decoder) -> Result<UnitAttempt> {
    NonZeroU64::new(decoder.u64()?)
        .map(UnitAttempt)
        .ok_or_else(corrupt)
}
