//! Unified index-scoped Bulk Build request identity, phase, writer fence, and sealed inventory.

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

/// High-level persisted phase of one Bulk Build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildPhase {
    /// Reserved and not yet claimed by a worker (`epoch == 0`).
    Preparing,
    /// A worker owns `epoch` and is constructing and emitting serving KV entries.
    Loading,
    /// All serving KV entries are written and their inventory is sealed.
    Loaded,
}

impl BuildPhase {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Preparing => 0,
            Self::Loading => 1,
            Self::Loaded => 2,
        }
    }

    fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Preparing),
            1 => Ok(Self::Loading),
            2 => Ok(Self::Loaded),
            _ => Err(corrupt()),
        }
    }
}

/// Authoritative index-scoped state of one `Building` Logical Index (`0x05`).
///
/// Combines the immutable [`BuildDescriptor`] with mutable execution phase,
/// attempt epoch (`0` when freshly reserved, `>= 1` once claimed), writer
/// fence token, terminal failure, and sealed topology counts. Deleted atomically
/// when the Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) descriptor: BuildDescriptor,
    pub(crate) phase: BuildPhase,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a worker claims an attempt.
    pub(crate) epoch: u64,
    /// Non-zero once `epoch >= 1` authorizes one writer; `[0; 32]` while reserved.
    pub(crate) writer_token: [u8; 32],
    pub(crate) failure: Option<ErrorKind>,
    pub(crate) total_records: u64,
    pub(crate) total_entries: u64,
    pub(crate) trees: u64,
    pub(crate) partitions: u64,
}

impl BuildState {
    /// Creates the initial reserved (unclaimed) state for a newly reserved `Building` index.
    #[must_use]
    pub fn reserved(descriptor: BuildDescriptor) -> Self {
        let total_records = descriptor.input().items();
        Self {
            descriptor,
            phase: BuildPhase::Preparing,
            epoch: 0,
            writer_token: [0; 32],
            failure: None,
            total_records,
            total_entries: 0,
            trees: 0,
            partitions: 0,
        }
    }

    /// Immutable request descriptor embedded in this build state.
    #[must_use]
    pub const fn descriptor(&self) -> &BuildDescriptor {
        &self.descriptor
    }

    /// Returns whether `kind` is a terminal persisted bulk-build failure category.
    #[must_use]
    pub(crate) fn is_terminal_failure(kind: ErrorKind) -> bool {
        FAILURE_KINDS.iter().any(|&(_, k)| k == kind)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.epoch == 0 {
            if self.phase != BuildPhase::Preparing
                || self.writer_token != [0; 32]
                || self.failure.is_some()
                || self.total_records != self.descriptor.input().items()
                || self.total_entries != 0
                || self.trees != 0
                || self.partitions != 0
            {
                return Err(Error::invalid_argument());
            }
            return Ok(());
        }
        if self.phase == BuildPhase::Preparing || self.writer_token == [0; 32] {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }
}

impl fmt::Debug for BuildState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildState")
            .field("phase", &self.phase)
            .field("epoch", &self.epoch)
            .field("failure", &self.failure)
            .field("total_entries", &self.total_entries)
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

    encoder.u8(state.phase.to_u8());
    encoder.u64(state.epoch);
    encoder.bytes(&state.writer_token);
    let fail_tag = match state.failure {
        None => 0,
        Some(kind) => FAILURE_KINDS
            .iter()
            .find_map(|&(t, k)| (k == kind).then_some(t))
            .ok_or_else(Error::invalid_argument)?,
    };
    encoder.u8(fail_tag);
    encoder.u64(state.total_records);
    encoder.u64(state.total_entries);
    encoder.u64(state.trees);
    encoder.u64(state.partitions);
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

    let phase = BuildPhase::from_u8(decoder.u8()?)?;
    let epoch = decoder.u64()?;
    let writer_token = decoder.array()?;
    let failure = match decoder.u8()? {
        0 => None,
        tag => Some(
            FAILURE_KINDS
                .iter()
                .find_map(|&(t, k)| (t == tag).then_some(k))
                .ok_or_else(corrupt)?,
        ),
    };
    let total_records = decoder.u64()?;
    let total_entries = decoder.u64()?;
    let trees = decoder.u64()?;
    let partitions = decoder.u64()?;
    let value = BuildState {
        descriptor,
        phase,
        epoch,
        writer_token,
        failure,
        total_records,
        total_entries,
        trees,
        partitions,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
