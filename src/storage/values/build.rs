//! Index-scoped Bulk Build request identity, claimed epoch, and bound Shard Map digest.

use std::fmt;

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

/// Authoritative index-scoped state of one `Building` Logical Index (`0x05`).
///
/// Combines the immutable [`BuildRequest`] with the monotonic claimed epoch (`0` while
/// unclaimed, `>= 1` once claimed under `get_for_update`), the claimed Build Plan digest,
/// and the Shard Map digest and unit count bound after Wave 0. Deleted atomically when the
/// Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) request: BuildRequest,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a driver claims an epoch.
    pub(crate) epoch: u64,
    /// SHA-256 of the Build Plan the epoch is bound to; `[0; 32]` while reserved.
    pub(crate) plan: [u8; 32],
    /// SHA-256 of the Shard Map bound after Wave 0; `[0; 32]` until bound.
    pub(crate) shard_map: [u8; 32],
    /// `IngestBucket` units while ingesting, then every Build Unit of the bound Shard Map.
    pub(crate) units: u32,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub const fn reserved(request: BuildRequest) -> Self {
        Self {
            request,
            epoch: 0,
            plan: [0; 32],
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
            if self.plan != [0; 32] || self.shard_map != [0; 32] || self.units != 0 {
                return Err(Error::invalid_argument());
            }
        } else if self.plan == [0; 32] {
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
            .field("units", &self.units)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(encoder: &mut Encoder, state: &BuildState) -> Result<()> {
    state.validate()?;
    encoder.bytes(&state.request.request_id);
    encoder.u64(state.request.expected_items);
    encoder.u64(state.epoch);
    encoder.bytes(&state.plan);
    encoder.bytes(&state.shard_map);
    encoder.u32(state.units);
    Ok(())
}

pub(super) fn decode(decoder: &mut Decoder) -> Result<BuildState> {
    let request_id = decoder.array()?;
    let expected_items = decoder.u64()?;
    let epoch = decoder.u64()?;
    let plan = decoder.array()?;
    let shard_map = decoder.array()?;
    let units = decoder.u32()?;
    let value = BuildState {
        request: BuildRequest::new(request_id, expected_items),
        epoch,
        plan,
        shard_map,
        units,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
