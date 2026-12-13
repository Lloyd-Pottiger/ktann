//! Unified index-scoped Bulk Build request identity, claimed epoch, and bound Unit Plan.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::api::{BulkBuildOptions, Error, Result};
use crate::bulk::{INPUT_MANIFEST_BYTES, InputManifest};

use super::corrupt;
use super::wire::{Decoder, Encoder};

const MAX_SOURCE_PATH_BYTES: usize = 4096;

/// The immutable request identity that owns a reserved `Building` Logical Index.
///
/// Config and rotation parameters belong to the Index Manifest. This
/// descriptor is embedded in [`BuildState`] so ordinary serving reads do not
/// load source locators or construction options, and is deleted atomically on
/// publication.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildDescriptor {
    source: PathBuf,
    input: InputManifest,
    options: BulkBuildOptions,
}

impl BuildDescriptor {
    /// Creates a bounded request descriptor with an absolute UTF-8 source path.
    pub fn new(source: PathBuf, input: InputManifest, options: BulkBuildOptions) -> Result<Self> {
        if !source.is_absolute()
            || source
                .to_str()
                .is_none_or(|path| path.len() > MAX_SOURCE_PATH_BYTES || path.contains('\0'))
        {
            return Err(Error::invalid_argument());
        }
        options.validate()?;
        Ok(Self {
            source,
            input,
            options,
        })
    }

    /// Requested intra-shard leaf refinement rounds (`0..=5`), before serving emission.
    #[must_use]
    pub const fn refinement_rounds(&self) -> u8 {
        self.options.refinement_rounds
    }

    /// Absolute source snapshot directory; its contents must match `input`.
    #[must_use]
    pub fn source(&self) -> &Path {
        &self.source
    }

    /// Expected immutable source identity.
    #[must_use]
    pub const fn input(&self) -> &InputManifest {
        &self.input
    }

    /// Deterministic construction and refinement semantics.
    #[must_use]
    pub const fn options(&self) -> BulkBuildOptions {
        self.options
    }
}

impl fmt::Debug for BuildDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BuildDescriptor([REDACTED])")
    }
}

/// Authoritative index-scoped state of one `Building` Logical Index (`0x05`).
///
/// Combines the immutable [`BuildDescriptor`] with the monotonic claimed epoch (`0` while
/// unclaimed, `>= 1` once claimed under `get_for_update`) and the bound Unit Plan digest and
/// unit count. Deleted atomically when the Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) descriptor: BuildDescriptor,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a driver claims an epoch.
    pub(crate) epoch: u64,
    /// SHA-256 of the Unit Plan the epoch is bound to; `[0; 32]` while reserved.
    pub(crate) unit_plan: [u8; 32],
    /// Number of Build Units in the bound Unit Plan.
    pub(crate) units: u32,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub fn reserved(descriptor: BuildDescriptor) -> Self {
        Self {
            descriptor,
            epoch: 0,
            unit_plan: [0; 32],
            units: 0,
        }
    }

    /// Immutable request descriptor embedded in this build state.
    #[must_use]
    pub const fn descriptor(&self) -> &BuildDescriptor {
        &self.descriptor
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.epoch == 0 {
            if self.unit_plan != [0; 32] || self.units != 0 {
                return Err(Error::invalid_argument());
            }
        } else if self.unit_plan == [0; 32] {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

impl fmt::Debug for BuildState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildState")
            .field("epoch", &self.epoch)
            .field("units", &self.units)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(encoder: &mut Encoder, state: &BuildState) -> Result<()> {
    state.validate()?;
    let desc = &state.descriptor;
    encoder.sized_bytes(
        desc.source.to_str().expect("validated UTF-8").as_bytes(),
        MAX_SOURCE_PATH_BYTES,
    )?;
    encoder.sized_bytes(&desc.input.encode(), INPUT_MANIFEST_BYTES)?;
    encoder.u64(desc.options.sample_items as u64);
    encoder.u8(desc.options.refinement_rounds);

    encoder.u64(state.epoch);
    encoder.bytes(&state.unit_plan);
    encoder.u32(state.units);
    Ok(())
}

pub(super) fn decode(decoder: &mut Decoder) -> Result<BuildState> {
    let path = decoder.sized_bytes(MAX_SOURCE_PATH_BYTES)?;
    let source = PathBuf::from(std::str::from_utf8(&path).map_err(|_| corrupt())?);
    let input = InputManifest::decode(&decoder.sized_bytes(INPUT_MANIFEST_BYTES)?)?;
    let sample_items = usize::try_from(decoder.u64()?).map_err(|_| corrupt())?;
    let refinement_rounds = decoder.u8()?;
    let descriptor = BuildDescriptor::new(
        source,
        input,
        BulkBuildOptions {
            sample_items,
            refinement_rounds,
        },
    )
    .map_err(|_| corrupt())?;

    let epoch = decoder.u64()?;
    let unit_plan = decoder.array()?;
    let units = decoder.u32()?;
    let value = BuildState {
        descriptor,
        epoch,
        unit_plan,
        units,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
