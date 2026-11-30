//! Unified index-scoped Bulk Build request identity, phase, writer fence, and sealed digests.

use std::fmt;
use std::path::{Path, PathBuf};

use bytes::Bytes;

use crate::api::{BulkBuildOptions, Error, ErrorKind, Result};
use crate::bulk::{INPUT_MANIFEST_BYTES, InputManifest, LtHash};

use super::corrupt;
use super::wire::{Decoder, Encoder};

const MAX_SOURCE_PATH_BYTES: usize = 4096;
pub(crate) const MAX_SPLIT_KEYS: usize = 255;
const MAX_SPLIT_KEY_BYTES: usize = 16 * 1024;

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

    /// Requested bounded refinement rounds, before serving emission.
    #[must_use]
    pub const fn refinement_rounds(&self) -> Option<u8> {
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
    /// Reserved or preparing plan and intermediate shard units.
    Preparing,
    /// Serving KV entries are being emitted into the hidden index.
    Loading,
    /// All serving KV entries and expected multiset digests are sealed.
    Loaded,
    /// Writers are revoked and parallel slice validation is in progress.
    Validating,
}

impl BuildPhase {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Preparing => 0,
            Self::Loading => 1,
            Self::Loaded => 2,
            Self::Validating => 3,
        }
    }

    fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Preparing),
            1 => Ok(Self::Loading),
            2 => Ok(Self::Loaded),
            3 => Ok(Self::Validating),
            _ => Err(corrupt()),
        }
    }
}

/// Authoritative index-scoped state of one `Building` Logical Index (`0x05`).
///
/// Combines the immutable [`BuildDescriptor`] with mutable execution phase,
/// attempt epoch (`0` when freshly reserved, `>= 1` once claimed), writer
/// fence token, terminal failure, topology counts, and sealed validation
/// inventory. Deleted atomically when the Index Manifest transitions to `Active`.
#[derive(Clone, Eq, PartialEq)]
pub struct BuildState {
    pub(crate) descriptor: BuildDescriptor,
    pub(crate) phase: BuildPhase,
    /// `0` when freshly reserved (unclaimed); `>= 1` once a worker claims an attempt.
    pub(crate) epoch: u64,
    /// Non-zero while writers for `epoch >= 1` are authorized; `[0; 32]` when reserved or frozen.
    pub(crate) writer_token: [u8; 32],
    pub(crate) failure: Option<ErrorKind>,
    pub(crate) total_records: u64,
    pub(crate) loaded_entries: u64,
    pub(crate) total_entries: u64,
    pub(crate) trees: u64,
    pub(crate) partitions: u64,
    pub(crate) expected_kv_lthash: LtHash,
    pub(crate) validation_split_keys: Vec<Bytes>,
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
            loaded_entries: 0,
            total_entries: 0,
            trees: 0,
            partitions: 0,
            expected_kv_lthash: LtHash::ZERO,
            validation_split_keys: Vec::new(),
        }
    }

    /// Immutable request descriptor embedded in this build state.
    #[must_use]
    pub const fn descriptor(&self) -> &BuildDescriptor {
        &self.descriptor
    }

    /// Disjoint keyspace slices (`validation_split_keys.len() + 1`) used during validation.
    #[must_use]
    pub(crate) const fn validation_slices(&self) -> u32 {
        (self.validation_split_keys.len() as u32) + 1
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.epoch == 0 {
            if self.phase != BuildPhase::Preparing
                || self.writer_token != [0; 32]
                || self.failure.is_some()
                || self.total_records != self.descriptor.input().items()
                || self.loaded_entries != 0
                || self.total_entries != 0
                || self.trees != 0
                || self.partitions != 0
                || self.expected_kv_lthash != LtHash::ZERO
                || !self.validation_split_keys.is_empty()
            {
                return Err(Error::invalid_argument());
            }
            return Ok(());
        }
        if (self.phase == BuildPhase::Validating) != (self.writer_token == [0; 32])
            || self.loaded_entries > self.total_entries
            || (matches!(self.phase, BuildPhase::Loaded | BuildPhase::Validating)
                && self.loaded_entries != self.total_entries)
            || self.validation_split_keys.len() > MAX_SPLIT_KEYS
            || self
                .validation_split_keys
                .iter()
                .any(|k| k.is_empty() || k.len() > MAX_SPLIT_KEY_BYTES)
            || self.validation_split_keys.windows(2).any(|w| w[0] >= w[1])
        {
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
            .field("loaded_entries", &self.loaded_entries)
            .field("total_entries", &self.total_entries)
            .finish_non_exhaustive()
    }
}

pub(super) fn encode(encoder: &mut Encoder, state: &BuildState) -> Result<()> {
    state.validate()?;
    encoder.sized_bytes(
        state
            .descriptor
            .source
            .to_str()
            .expect("validated UTF-8")
            .as_bytes(),
        MAX_SOURCE_PATH_BYTES,
    )?;
    encoder.sized_bytes(&state.descriptor.input.encode(), INPUT_MANIFEST_BYTES)?;
    encoder.u64(state.descriptor.options.sample_items as u64);
    encoder.u8(state
        .descriptor
        .options
        .refinement_rounds
        .map_or(0, |rounds| rounds + 1));

    encoder.u8(state.phase.to_u8());
    encoder.u64(state.epoch);
    encoder.bytes(&state.writer_token);
    encoder.u8(match state.failure {
        None => 0,
        Some(ErrorKind::Corruption) => 1,
        Some(ErrorKind::InvalidArgument) => 2,
        Some(ErrorKind::LimitExceeded) => 3,
        Some(ErrorKind::Other) => 4,
        Some(ErrorKind::UnsupportedFormat) => 5,
        Some(ErrorKind::IdExhausted) => 6,
        Some(ErrorKind::RecordAlreadyExists) => 7,
        Some(ErrorKind::TransactionTooLarge) => 8,
        _ => return Err(Error::invalid_argument()),
    });
    encoder.u64(state.total_records);
    encoder.u64(state.loaded_entries);
    encoder.u64(state.total_entries);
    encoder.u64(state.trees);
    encoder.u64(state.partitions);
    encoder.bytes(&state.expected_kv_lthash.encode());
    encoder.u16(state.validation_split_keys.len() as u16);
    for key in &state.validation_split_keys {
        encoder.sized_bytes(key, MAX_SPLIT_KEY_BYTES)?;
    }
    Ok(())
}

pub(super) fn decode(decoder: &mut Decoder) -> Result<BuildState> {
    let path = decoder.sized_bytes(MAX_SOURCE_PATH_BYTES)?;
    let source = PathBuf::from(std::str::from_utf8(&path).map_err(|_| corrupt())?);
    let input = InputManifest::decode(&decoder.sized_bytes(INPUT_MANIFEST_BYTES)?)?;
    let sample_items = usize::try_from(decoder.u64()?).map_err(|_| corrupt())?;
    let refinement_rounds = match decoder.u8()? {
        0 => None,
        tag @ 1..=6 => Some(tag - 1),
        _ => return Err(corrupt()),
    };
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
        1 => Some(ErrorKind::Corruption),
        2 => Some(ErrorKind::InvalidArgument),
        3 => Some(ErrorKind::LimitExceeded),
        4 => Some(ErrorKind::Other),
        5 => Some(ErrorKind::UnsupportedFormat),
        6 => Some(ErrorKind::IdExhausted),
        7 => Some(ErrorKind::RecordAlreadyExists),
        8 => Some(ErrorKind::TransactionTooLarge),
        _ => return Err(corrupt()),
    };
    let total_records = decoder.u64()?;
    let loaded_entries = decoder.u64()?;
    let total_entries = decoder.u64()?;
    let trees = decoder.u64()?;
    let partitions = decoder.u64()?;
    let lthash_bytes: [u8; 64] = decoder.array()?;
    let expected_kv_lthash = LtHash::decode(&lthash_bytes);
    let split_count = usize::from(decoder.u16()?);
    if split_count > MAX_SPLIT_KEYS {
        return Err(corrupt());
    }
    let mut validation_split_keys = Vec::with_capacity(split_count);
    for _ in 0..split_count {
        validation_split_keys.push(decoder.sized_bytes(MAX_SPLIT_KEY_BYTES)?);
    }
    let value = BuildState {
        descriptor,
        phase,
        epoch,
        writer_token,
        failure,
        total_records,
        loaded_entries,
        total_entries,
        trees,
        partitions,
        expected_kv_lthash,
        validation_split_keys,
    };
    value.validate().map_err(|_| corrupt())?;
    Ok(value)
}
