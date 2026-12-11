//! Unified index-scoped Bulk Build request identity, claimed epoch, writer fence, and bound Unit Plan.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::api::{BulkBuildOptions, Error, ErrorKind, Result};
use crate::bulk::{INPUT_MANIFEST_BYTES, InputManifest};

use super::corrupt;
use super::wire::{Decoder, Encoder};

const MAX_SOURCE_PATH_BYTES: usize = 4096;

/// The immutable request identity that owns a reserved `Building` Logical Index.
///
/// Config, rotation, and Bloom parameters belong to the Index Manifest. This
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

    /// Requested Stage 3 intra-shard refinement rounds (`0..=5`), before serving emission.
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
/// Combines the immutable [`BuildDescriptor`] with the claimed epoch (`0` while unclaimed
/// `Preparing`), its writer fence token, the bound Unit Plan digest and unit count, and a
/// terminal failure. Deleted atomically when the Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) descriptor: BuildDescriptor,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a driver claims an epoch.
    pub(crate) epoch: u64,
    /// Non-zero once `epoch >= 1` authorizes the epoch's writers; `[0; 32]` while reserved.
    pub(crate) writer_token: [u8; 32],
    /// SHA-256 of the Unit Plan the epoch is bound to; `[0; 32]` while reserved.
    pub(crate) unit_plan: [u8; 32],
    /// Number of Build Units in the bound Unit Plan.
    pub(crate) units: u32,
    pub(crate) failure: Option<ErrorKind>,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub fn reserved(descriptor: BuildDescriptor) -> Self {
        Self {
            descriptor,
            epoch: 0,
            writer_token: [0; 32],
            unit_plan: [0; 32],
            units: 0,
            failure: None,
        }
    }

    /// Immutable request descriptor embedded in this build state.
    #[must_use]
    pub const fn descriptor(&self) -> &BuildDescriptor {
        &self.descriptor
    }

    /// Returns whether a Build Unit error with `kind` follows from the build identity (its
    /// input, configuration, and plan) rather than from one worker, and so is recorded as the
    /// build's terminal failure.
    ///
    /// Duplicate Record IDs, corrupt or unsupported input, and exhausted identifiers fail
    /// every attempt alike. Resource limits (`LimitExceeded`, `TransactionTooLarge`) depend on
    /// one worker's options and `Other` on its environment, so they stay retryable: a
    /// driver either fixes the worker or aborts.
    #[must_use]
    pub(crate) fn is_build_failure(kind: ErrorKind) -> bool {
        matches!(
            kind,
            ErrorKind::RecordAlreadyExists
                | ErrorKind::Corruption
                | ErrorKind::UnsupportedFormat
                | ErrorKind::IdExhausted
        )
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let reserved = self.writer_token == [0; 32]
            && self.unit_plan == [0; 32]
            && self.units == 0
            && self.failure.is_none();
        if (self.epoch == 0) != reserved || (self.epoch != 0 && self.writer_token == [0; 32]) {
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
            .field("failure", &self.failure)
            .finish_non_exhaustive()
    }
}

const FAILURE_KINDS: [(u8, ErrorKind); 8] = [
    (1, ErrorKind::Corruption),
    (2, ErrorKind::InvalidArgument),
    (3, ErrorKind::LimitExceeded),
    (4, ErrorKind::Other),
    (5, ErrorKind::UnsupportedFormat),
    (6, ErrorKind::IdExhausted),
    (7, ErrorKind::RecordAlreadyExists),
    (8, ErrorKind::TransactionTooLarge),
];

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
    encoder.bytes(&state.writer_token);
    encoder.bytes(&state.unit_plan);
    encoder.u32(state.units);
    let fail_tag = match state.failure {
        None => 0,
        Some(kind) => FAILURE_KINDS
            .iter()
            .find_map(|&(t, k)| (k == kind).then_some(t))
            .ok_or_else(Error::invalid_argument)?,
    };
    encoder.u8(fail_tag);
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
    let writer_token = decoder.array()?;
    let unit_plan = decoder.array()?;
    let units = decoder.u32()?;
    let failure = match decoder.u8()? {
        0 => None,
        tag => Some(
            FAILURE_KINDS
                .iter()
                .find_map(|&(t, k)| (t == tag).then_some(k))
                .ok_or_else(corrupt)?,
        ),
    };
    let value = BuildState {
        descriptor,
        epoch,
        writer_token,
        unit_plan,
        units,
        failure,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
