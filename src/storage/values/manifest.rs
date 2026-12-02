//! Persistent namespace and Index Manifest values.

use std::num::NonZeroU8;

use crate::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, MAX_FIELDS,
    Metric, Result, SynopsisConfig,
};

use crate::storage::FORMAT_VERSION;

use super::wire::{Decoder, Encoder};
use super::{MAX_SYNOPSIS_BYTES, ROTATION_SEED_BYTES, corrupt};

/// The lifecycle state persisted in an Index Manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum IndexLifecycle {
    /// Bulk Build owns the Logical Index; ordinary operations are rejected.
    Building,
    /// The Logical Index accepts ordinary operations.
    Active,
    /// The Logical Index is being deleted.
    Dropping,
}

/// Exact format parameters derived for one persisted multi-probe Bloom synopsis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BloomParameters {
    bit_count: u32,
    hash_count: u8,
}

impl BloomParameters {
    /// Creates bounded, nonzero Bloom parameters.
    pub fn new(bit_count: u32, hash_count: u8) -> Result<Self> {
        let parameters = Self {
            bit_count,
            hash_count,
        };
        if bit_count == 0 || hash_count == 0 || parameters.byte_count() > MAX_SYNOPSIS_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(parameters)
    }

    /// Derives the canonical Format v2 multi-probe Bloom shape for a synopsis configuration.
    pub fn derive(config: &SynopsisConfig) -> Result<Option<Self>> {
        config
            .bloom_shape()?
            .map(|(bit_count, hash_count)| Self::new(bit_count, hash_count))
            .transpose()
    }

    /// Returns the exact number of persisted bits.
    #[must_use]
    pub const fn bit_count(self) -> u32 {
        self.bit_count
    }

    /// Returns the exact number of enhanced double-hash probes.
    #[must_use]
    pub const fn hash_count(self) -> u8 {
        self.hash_count
    }

    pub(super) fn byte_count(self) -> usize {
        usize::try_from(self.bit_count)
            .expect("u32 fits usize on supported targets")
            .div_ceil(8)
    }
}

/// The authoritative persistent metadata for one Logical Index.
///
/// Derived Bloom parameters and non-Tree-Key synopsis mappings are computed
/// deterministically from `config` on construction and decode rather than
/// persisted redundantly on wire.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexManifest {
    lifecycle: IndexLifecycle,
    logical_index_id: LogicalIndexId,
    config: IndexConfig,
    rotation_seed: [u8; ROTATION_SEED_BYTES],
    bloom_parameters: Box<[Option<BloomParameters>]>,
    synopsis_fields: Box<[usize]>,
    maximum_synopsis_encoded_len: u32,
}

impl IndexManifest {
    /// Creates an Index Manifest in the supported persistent format, deriving
    /// exact Bloom parameters and non-Tree-Key synopsis mappings from `config`.
    pub fn new(
        lifecycle: IndexLifecycle,
        logical_index_id: LogicalIndexId,
        config: IndexConfig,
        rotation_seed: [u8; ROTATION_SEED_BYTES],
    ) -> Result<Self> {
        config.validate()?;
        let bloom_parameters = config
            .fields()
            .iter()
            .map(|field| BloomParameters::derive(field.synopsis()))
            .collect::<Result<Vec<_>>>()?
            .into_boxed_slice();
        let synopsis_fields = (0..config.fields().len())
            .filter(|&index| !config.is_tree_key_field(index))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let maximum_synopsis_encoded_len = config.maximum_synopsis_encoded_len()?;
        if maximum_synopsis_encoded_len > MAX_SYNOPSIS_BYTES {
            return Err(Error::invalid_argument());
        }
        let maximum_synopsis_encoded_len =
            u32::try_from(maximum_synopsis_encoded_len).map_err(|_| Error::invalid_argument())?;
        Ok(Self {
            lifecycle,
            logical_index_id,
            config,
            rotation_seed,
            bloom_parameters,
            synopsis_fields,
            maximum_synopsis_encoded_len,
        })
    }

    /// Returns the persistent format version.
    #[must_use]
    pub const fn format_version(&self) -> u16 {
        FORMAT_VERSION
    }

    /// Returns the persistent lifecycle state.
    #[must_use]
    pub const fn lifecycle(&self) -> IndexLifecycle {
        self.lifecycle
    }

    /// Derives a Manifest with a different lifecycle state.
    ///
    /// All immutable identity, configuration, and derived codec fields are
    /// retained exactly. Callers use this only for lifecycle transitions.
    #[must_use]
    pub fn with_lifecycle(&self, lifecycle: IndexLifecycle) -> Self {
        let mut manifest = self.clone();
        manifest.lifecycle = lifecycle;
        manifest
    }

    /// Returns the owned Logical Index ID.
    #[must_use]
    pub const fn logical_index_id(&self) -> LogicalIndexId {
        self.logical_index_id
    }

    /// Returns the immutable Logical Index configuration.
    #[must_use]
    pub const fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Returns the persistent rotation seed.
    #[must_use]
    pub const fn rotation_seed(&self) -> &[u8; ROTATION_SEED_BYTES] {
        &self.rotation_seed
    }

    /// Returns exact Bloom parameters aligned with the full field schema
    /// (`None` for `MinMax` and Tree Key fields).
    #[must_use]
    pub fn bloom_parameters(&self) -> &[Option<BloomParameters>] {
        &self.bloom_parameters
    }

    /// Returns whether leaves in this Logical Index persist `Synopsis` and
    /// `DrainSynopsis` KV rows (true iff at least one non-Tree-Key field exists).
    #[must_use]
    pub fn has_synopsis(&self) -> bool {
        !self.synopsis_fields.is_empty()
    }

    /// Returns the ascending schema positions tracked inside `PartitionSynopsis`
    /// (non-Tree-Key fields only).
    pub(crate) fn synopsis_field_indices(&self) -> &[usize] {
        &self.synopsis_fields
    }

    /// Returns the 1-based position inside `PartitionSynopsis::fields()` for
    /// each schema field (`None` for Tree Key fields).
    pub(crate) fn synopsis_ordinals(&self) -> [Option<NonZeroU8>; MAX_FIELDS] {
        // MAX_FIELDS == 16, so `ordinal + 1` is strictly within `1..=16`.
        const { assert!(MAX_FIELDS < u8::MAX as usize) };
        let mut ordinals = [None; MAX_FIELDS];
        for (ordinal, &field_index) in self.synopsis_fields.iter().enumerate() {
            if let Some(slot) = ordinals.get_mut(field_index) {
                *slot = NonZeroU8::new(ordinal as u8 + 1);
            }
        }
        ordinals
    }

    /// Returns the exact maximum encoded Synopsis length for this Manifest
    /// (`0` when [`Self::has_synopsis`] is false).
    pub(crate) const fn maximum_synopsis_encoded_len(&self) -> usize {
        self.maximum_synopsis_encoded_len as usize
    }

    /// Returns Tree Key field types in their declared order.
    pub(crate) fn tree_key_types(&self) -> ([DataType; MAX_FIELDS], usize) {
        let mut types = [DataType::Bool; MAX_FIELDS];
        let field_ids = self.config.tree_key_fields();
        for (target, field_id) in types.iter_mut().zip(field_ids) {
            *target = self.config.fields()[usize::from(field_id.0)].data_type();
        }
        (types, field_ids.len())
    }

    /// Reports whether two Manifests describe the same immutable index.
    pub(crate) fn has_same_immutable_identity(&self, other: &Self) -> bool {
        self.logical_index_id == other.logical_index_id
            && self.config == other.config
            && self.rotation_seed == other.rotation_seed
            && self.bloom_parameters == other.bloom_parameters
    }
}

/// A namespace allocator high-water mark; zero means no ID has been issued.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexIdAllocator {
    high_water: u64,
}

impl IndexIdAllocator {
    /// Creates an allocator value.
    #[must_use]
    pub const fn new(high_water: u64) -> Self {
        Self { high_water }
    }

    /// Returns the greatest Logical Index ID ever reserved.
    #[must_use]
    pub const fn high_water(self) -> u64 {
        self.high_water
    }
}

/// An Index Name directory mapping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexNameEntry {
    logical_index_id: LogicalIndexId,
}

impl IndexNameEntry {
    /// Creates a directory mapping.
    #[must_use]
    pub const fn new(logical_index_id: LogicalIndexId) -> Self {
        Self { logical_index_id }
    }

    /// Returns the mapped Logical Index ID.
    #[must_use]
    pub const fn logical_index_id(self) -> LogicalIndexId {
        self.logical_index_id
    }
}

pub(super) fn encode_index_id_allocator(encoder: &mut Encoder, value: IndexIdAllocator) {
    encoder.u64(value.high_water);
}

pub(super) fn decode_index_id_allocator(decoder: &mut Decoder) -> Result<IndexIdAllocator> {
    Ok(IndexIdAllocator::new(decoder.u64()?))
}

pub(super) fn encode_index_name_entry(encoder: &mut Encoder, value: IndexNameEntry) {
    encoder.u64(value.logical_index_id.get());
}

pub(super) fn decode_index_name_entry(decoder: &mut Decoder) -> Result<IndexNameEntry> {
    Ok(IndexNameEntry::new(decoder.logical_index_id()?))
}

/// Serializes the index configuration in canonical field order without
/// redundant derived Bloom parameters.
pub(super) fn encode_index_manifest(encoder: &mut Encoder, manifest: &IndexManifest) -> Result<()> {
    encoder.u16(FORMAT_VERSION);
    encoder.u8(match manifest.lifecycle {
        IndexLifecycle::Building => 2,
        IndexLifecycle::Active => 0,
        IndexLifecycle::Dropping => 1,
    });
    encoder.u64(manifest.logical_index_id.get());
    let config = manifest.config();
    encoder.u32(u32::try_from(config.dimension()).map_err(|_| Error::invalid_argument())?);
    encoder.u8(encode_metric(config.metric()));
    encoder.u16(u16::try_from(config.fields().len()).map_err(|_| Error::invalid_argument())?);
    for field in config.fields() {
        encoder.sized_u8_bytes(field.name().as_bytes())?;
        encoder.u8(encode_data_type(field.data_type()));
        encoder.bool(field.is_nullable());
        match field.synopsis() {
            SynopsisConfig::MinMax => encoder.u8(0),
            SynopsisConfig::MinMaxBloom {
                expected_distinct,
                false_positive_rate,
            } => {
                encoder.u8(1);
                encoder.u32(expected_distinct.get());
                encoder.f64(*false_positive_rate)?;
            }
        }
    }
    encoder
        .u16(u16::try_from(config.tree_key_fields().len()).map_err(|_| Error::invalid_argument())?);
    for field in config.tree_key_fields() {
        encoder.u16(field.0);
    }
    encoder.u32(config.min_leaf_partition_entries());
    encoder.u32(config.max_leaf_partition_entries());
    encoder.u32(config.min_internal_partition_entries());
    encoder.u32(config.max_internal_partition_entries());
    match config.local_graph() {
        None => encoder.u8(0),
        Some(graph) => {
            encoder.u8(1);
            encoder.u32(graph.m());
            encoder.u32(graph.ef_construction());
            encoder.bytes(&graph.seed());
        }
    }
    encoder.bytes(&manifest.rotation_seed);
    Ok(())
}

/// Reconstructs and validates the persisted configuration, identity, and
/// deterministically derived Bloom parameters.
pub(super) fn decode_index_manifest(decoder: &mut Decoder) -> Result<IndexManifest> {
    let format_version = decoder.u16()?;
    if format_version != FORMAT_VERSION {
        return Err(Error::new(ErrorKind::UnsupportedFormat));
    }
    let lifecycle = match decoder.u8()? {
        0 => IndexLifecycle::Active,
        1 => IndexLifecycle::Dropping,
        2 => IndexLifecycle::Building,
        _ => return Err(corrupt()),
    };
    let logical_index_id = decoder.logical_index_id()?;
    let dimension = usize::try_from(decoder.u32()?).map_err(|_| corrupt())?;
    let metric = decode_metric(decoder.u8()?)?;
    let field_count = usize::from(decoder.u16()?);
    if field_count > MAX_FIELDS {
        return Err(corrupt());
    }
    let mut fields = Vec::with_capacity(field_count);
    for _ in 0..field_count {
        let name_bytes = decoder.sized_u8_bytes()?;
        let name = std::str::from_utf8(&name_bytes).map_err(|_| corrupt())?;
        let data_type = decode_data_type(decoder.u8()?)?;
        let nullable = decoder.bool()?;
        let synopsis_tag = decoder.u8()?;
        let synopsis = match synopsis_tag {
            0 => SynopsisConfig::MinMax,
            1 => {
                let expected_distinct =
                    std::num::NonZeroU32::new(decoder.u32()?).ok_or_else(corrupt)?;
                let false_positive_rate = decoder.canonical_f64()?;
                SynopsisConfig::MinMaxBloom {
                    expected_distinct,
                    false_positive_rate,
                }
            }
            _ => return Err(corrupt()),
        };
        let mut field = FieldSchema::new(name, data_type).map_err(|_| corrupt())?;
        if nullable {
            field = field.nullable();
        }
        field = field.with_synopsis(synopsis).map_err(|_| corrupt())?;
        fields.push(field);
    }
    let tree_key_count = usize::from(decoder.u16()?);
    if tree_key_count > field_count {
        return Err(corrupt());
    }
    let mut tree_key_fields = Vec::with_capacity(tree_key_count);
    for _ in 0..tree_key_count {
        tree_key_fields.push(FieldId(decoder.u16()?));
    }
    let minimum = decoder.u32()?;
    let maximum = decoder.u32()?;
    let internal_minimum = decoder.u32()?;
    let internal_maximum = decoder.u32()?;
    let graph = match decoder.u8()? {
        0 => None,
        1 => Some(
            crate::api::LocalGraphConfig::new(
                decoder.u32()?,
                decoder.u32()?,
                decoder.array::<32>()?,
            )
            .map_err(|_| corrupt())?,
        ),
        _ => return Err(corrupt()),
    };
    let rotation_seed = decoder.array::<ROTATION_SEED_BYTES>()?;
    // Attach tree_key_fields before fields so schema synopsis validation skips
    // Tree Key fields even if a caller constructed them in either order.
    let config = IndexConfig::new(dimension, metric)
        .and_then(|config| config.with_tree_key_fields(tree_key_fields))
        .and_then(|config| config.with_fields(fields))
        .and_then(|config| config.with_leaf_partition_entries(minimum, maximum))
        .and_then(|config| {
            config.with_internal_partition_entries(internal_minimum, internal_maximum)
        })
        .map_err(|_| corrupt())?;
    let config = match graph {
        Some(graph) => config.with_local_graph(graph),
        None => config.without_local_graph(),
    };
    IndexManifest::new(lifecycle, logical_index_id, config, rotation_seed).map_err(|_| corrupt())
}

const fn encode_metric(metric: Metric) -> u8 {
    match metric {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::InnerProduct => 2,
    }
}

fn decode_metric(tag: u8) -> Result<Metric> {
    match tag {
        0 => Ok(Metric::L2),
        1 => Ok(Metric::Cosine),
        2 => Ok(Metric::InnerProduct),
        _ => Err(corrupt()),
    }
}

const fn encode_data_type(data_type: DataType) -> u8 {
    match data_type {
        DataType::Bool => 0,
        DataType::I64 => 1,
        DataType::F64 => 2,
        DataType::String => 3,
    }
}

fn decode_data_type(tag: u8) -> Result<DataType> {
    match tag {
        0 => Ok(DataType::Bool),
        1 => Ok(DataType::I64),
        2 => Ok(DataType::F64),
        3 => Ok(DataType::String),
        _ => Err(corrupt()),
    }
}
