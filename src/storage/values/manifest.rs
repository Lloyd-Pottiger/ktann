//! Persistent namespace and Index Manifest values.

use std::fmt;
use std::num::NonZeroU8;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use crate::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, MAX_FIELDS,
    Metric, PartitionKey, Result, SynopsisConfig,
};
use crate::search::numeric::VectorKernel;

use crate::storage::FORMAT_VERSION;
use crate::storage::keys::{self, TreeKey};

use super::wire::{Decoder, Encoder};
use super::{MAX_SYNOPSIS_BYTES, ROTATION_SEED_BYTES, ValueKind, corrupt};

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

    /// Derives the canonical multi-probe Bloom shape for a synopsis configuration.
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

/// Lazy cached [`VectorKernel`] shared across clones of one [`IndexManifest`].
///
/// Equality ignores initialization state because the kernel is a pure
/// deterministic function of `(dimension, metric, rotation_seed)`.
#[derive(Default)]
struct CachedKernel(OnceLock<Arc<VectorKernel>>);

impl PartialEq for CachedKernel {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for CachedKernel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(if self.0.get().is_some() {
            "CachedKernel(initialized)"
        } else {
            "CachedKernel(uninitialized)"
        })
    }
}

/// Deterministically derived per-index metadata shared behind an [`Arc`] so
/// cloning an [`IndexManifest`] (for example across lifecycle transitions) is
/// O(1) and keeps the manifest struct compact.
#[derive(Debug, PartialEq)]
struct DerivedManifest {
    bloom_parameters: Box<[Option<BloomParameters>]>,
    leaf_fields: Box<[usize]>,
    leaf_field_schemas: Box<[FieldSchema]>,
    leaf_field_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    synopsis_fields: Box<[usize]>,
    synopsis_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    tree_key_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    maximum_synopsis_encoded_len: u32,
    expected_active_manifest_bytes: Bytes,
    manifest_key: Bytes,
    zero_tree_root_header_keys: Option<[Bytes; 2]>,
    kernel: CachedKernel,
}

/// The authoritative persistent metadata for one Logical Index.
///
/// Derived Bloom parameters, synopsis mappings, Tree Key ordinals, and the
/// canonical Active manifest wire bytes are computed deterministically from
/// `config` on construction and decode rather than persisted redundantly.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexManifest {
    lifecycle: IndexLifecycle,
    logical_index_id: LogicalIndexId,
    config: IndexConfig,
    rotation_seed: [u8; ROTATION_SEED_BYTES],
    derived: Arc<DerivedManifest>,
}

impl IndexManifest {
    /// Creates an Index Manifest in the supported persistent format, deriving
    /// exact Bloom parameters, synopsis mappings, Tree Key ordinals, and
    /// canonical Active manifest wire bytes from `config`.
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
            .filter(|&index| config.is_synopsis_field(index))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        // MAX_FIELDS == 16, so `ordinal + 1` is strictly within `1..=16`.
        const { assert!(MAX_FIELDS < u8::MAX as usize) };
        let mut synopsis_ordinals = [None; MAX_FIELDS];
        for (ordinal, &field_index) in synopsis_fields.iter().enumerate() {
            if let Some(slot) = synopsis_ordinals.get_mut(field_index) {
                *slot = NonZeroU8::new(ordinal as u8 + 1);
            }
        }
        let mut tree_key_ordinals = [None; MAX_FIELDS];
        for (ordinal, field_id) in config.tree_key_fields().iter().enumerate() {
            if let Some(slot) = tree_key_ordinals.get_mut(usize::from(field_id.0)) {
                *slot = NonZeroU8::new(ordinal as u8 + 1);
            }
        }
        let leaf_fields = (0..config.fields().len())
            .filter(|&index| tree_key_ordinals[index].is_none())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let leaf_field_schemas = leaf_fields
            .iter()
            .map(|&index| config.fields()[index].clone())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut leaf_field_ordinals = [None; MAX_FIELDS];
        for (ordinal, &field_index) in leaf_fields.iter().enumerate() {
            if let Some(slot) = leaf_field_ordinals.get_mut(field_index) {
                *slot = NonZeroU8::new(ordinal as u8 + 1);
            }
        }
        let maximum_synopsis_encoded_len = config.maximum_synopsis_encoded_len()?;
        if maximum_synopsis_encoded_len > MAX_SYNOPSIS_BYTES {
            return Err(Error::invalid_argument());
        }
        let maximum_synopsis_encoded_len =
            u32::try_from(maximum_synopsis_encoded_len).map_err(|_| Error::invalid_argument())?;
        let mut active_encoder = Encoder::new(ValueKind::IndexManifest);
        encode_index_manifest_parts(
            &mut active_encoder,
            IndexLifecycle::Active,
            logical_index_id,
            &config,
            &rotation_seed,
        )?;
        let expected_active_manifest_bytes = Bytes::from(active_encoder.finish()?);
        let manifest_key = Bytes::from(keys::manifest_key(logical_index_id));
        let zero_tree_root_header_keys = if config.tree_key_fields().is_empty() {
            let empty_tree_key = TreeKey::encode(&[], &[])?;
            Some([
                Bytes::from(keys::header_key(
                    logical_index_id,
                    &empty_tree_key,
                    PartitionKey::ROOT,
                )),
                Bytes::from(keys::leaf_counter_key(
                    logical_index_id,
                    &empty_tree_key,
                    PartitionKey::ROOT,
                )),
            ])
        } else {
            None
        };
        let derived = Arc::new(DerivedManifest {
            bloom_parameters,
            leaf_fields,
            leaf_field_schemas,
            leaf_field_ordinals,
            synopsis_fields,
            synopsis_ordinals,
            tree_key_ordinals,
            maximum_synopsis_encoded_len,
            expected_active_manifest_bytes,
            manifest_key,
            zero_tree_root_header_keys,
            kernel: CachedKernel::default(),
        });
        Ok(Self {
            lifecycle,
            logical_index_id,
            config,
            rotation_seed,
            derived,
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

    fn vector_kernel_slot(&self) -> Result<&Arc<VectorKernel>> {
        if let Some(kernel) = self.derived.kernel.0.get() {
            return Ok(kernel);
        }
        let built = Arc::new(VectorKernel::new(
            self.config.dimension(),
            self.config.metric(),
            self.rotation_seed,
        )?);
        Ok(self.derived.kernel.0.get_or_init(|| built))
    }

    /// Returns the lazily initialized, shared [`VectorKernel`] for this
    /// Logical Index, avoiding repeated ChaCha8 and FWHT schedule setup across
    /// foreground mutations, searches, and maintenance steps.
    pub(crate) fn vector_kernel(&self) -> Result<&VectorKernel> {
        Ok(self.vector_kernel_slot()?.as_ref())
    }

    /// Returns a cheap [`Arc`] clone of this index's cached [`VectorKernel`]
    /// for offloaded blocking tasks (`spawn_blocking`).
    pub(crate) fn vector_kernel_arc(&self) -> Result<Arc<VectorKernel>> {
        Ok(Arc::clone(self.vector_kernel_slot()?))
    }

    /// Returns exact Bloom parameters aligned with the full field schema
    /// (`None` for `SynopsisConfig::None`, `MinMax`, and Tree Key fields).
    #[must_use]
    pub fn bloom_parameters(&self) -> &[Option<BloomParameters>] {
        &self.derived.bloom_parameters
    }

    /// Returns whether leaves in this Logical Index persist `Synopsis` KV rows
    /// (true iff at least one non-Tree-Key field enables a synopsis).
    #[must_use]
    pub fn has_synopsis(&self) -> bool {
        !self.derived.synopsis_fields.is_empty()
    }

    /// Returns the ascending schema positions of all non-Tree-Key fields stored
    /// in persisted `LeafEntry` rows and cached `LeafBody` columns (including
    /// fields configured with `SynopsisConfig::None`).
    pub(crate) fn leaf_field_indices(&self) -> &[usize] {
        &self.derived.leaf_fields
    }

    /// Returns the schemas of all non-Tree-Key fields in ascending schema order,
    /// aligned one-to-one with persisted `LeafEntry` fields and `LeafColumns`.
    pub(crate) fn leaf_field_schemas(&self) -> &[FieldSchema] {
        &self.derived.leaf_field_schemas
    }

    /// Returns the 1-based dense leaf-column ordinal for each schema field
    /// (`None` for Tree Key fields; `Some` for every non-Tree-Key field,
    /// including `SynopsisConfig::None` fields).
    pub(crate) fn leaf_field_ordinals(&self) -> [Option<NonZeroU8>; MAX_FIELDS] {
        self.derived.leaf_field_ordinals
    }

    /// Projects all non-Tree-Key field values from a full schema-ordered
    /// `VectorRecord` field slice in ascending schema order.
    pub(crate) fn project_leaf_fields(
        &self,
        record_fields: &[crate::api::Value],
    ) -> Result<Box<[crate::api::Value]>> {
        if record_fields.len() != self.config.fields().len() {
            return Err(Error::invalid_argument());
        }
        if self.derived.leaf_fields.is_empty() {
            return Ok(Box::default());
        }
        let mut projected = Vec::with_capacity(self.derived.leaf_fields.len());
        for &schema_idx in &self.derived.leaf_fields {
            projected.push(record_fields[schema_idx].clone());
        }
        Ok(projected.into_boxed_slice())
    }

    /// Returns the ascending schema positions tracked inside `PartitionSynopsis`
    /// (non-Tree-Key fields with `MinMax` or `MinMaxBloom` configured).
    pub(crate) fn synopsis_field_indices(&self) -> &[usize] {
        &self.derived.synopsis_fields
    }

    /// Returns the 1-based position inside `PartitionSynopsis::fields()` for
    /// each schema field (`None` for Tree Key fields and `SynopsisConfig::None` fields).
    pub(crate) fn synopsis_ordinals(&self) -> [Option<NonZeroU8>; MAX_FIELDS] {
        self.derived.synopsis_ordinals
    }

    /// Returns the 1-based Tree Key ordinal for each schema field position
    /// (`None` for non-Tree-Key fields), stored inline without heap allocation.
    pub(crate) fn tree_key_ordinals(&self) -> [Option<NonZeroU8>; MAX_FIELDS] {
        self.derived.tree_key_ordinals
    }

    /// Returns the precomputed canonical wire bytes of this index's `Active`
    /// `IndexManifest` value for zero-allocation read-path snapshot `memcmp`.
    pub(crate) fn expected_active_manifest_bytes(&self) -> &[u8] {
        &self.derived.expected_active_manifest_bytes
    }

    /// Returns the precomputed canonical Manifest key bytes for zero-allocation
    /// read-path snapshot opens.
    pub(crate) fn manifest_key(&self) -> Bytes {
        self.derived.manifest_key.clone()
    }

    /// Returns the precomputed canonical root `Header` and `LeafCounter` key
    /// bytes for a zero-Tree-Key index (`None` when the index declares Tree
    /// Key fields).
    pub(crate) fn zero_tree_root_header_keys(&self) -> Option<[Bytes; 2]> {
        self.derived.zero_tree_root_header_keys.clone()
    }

    /// Returns the exact maximum encoded Synopsis length for this Manifest
    /// (`0` when [`Self::has_synopsis`] is false).
    pub(crate) fn maximum_synopsis_encoded_len(&self) -> usize {
        self.derived.maximum_synopsis_encoded_len as usize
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
            && self.bloom_parameters() == other.bloom_parameters()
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
    encode_index_manifest_parts(
        encoder,
        manifest.lifecycle,
        manifest.logical_index_id,
        manifest.config(),
        manifest.rotation_seed(),
    )
}

fn encode_index_manifest_parts(
    encoder: &mut Encoder,
    lifecycle: IndexLifecycle,
    logical_index_id: LogicalIndexId,
    config: &IndexConfig,
    rotation_seed: &[u8; ROTATION_SEED_BYTES],
) -> Result<()> {
    encoder.u16(FORMAT_VERSION);
    encoder.u8(match lifecycle {
        IndexLifecycle::Building => 2,
        IndexLifecycle::Active => 0,
        IndexLifecycle::Dropping => 1,
    });
    encoder.u64(logical_index_id.get());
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
            SynopsisConfig::None => encoder.u8(2),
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
    encoder.bytes(rotation_seed);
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
            2 => SynopsisConfig::None,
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

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU8, NonZeroU32};

    use super::*;
    use crate::storage::keys::LogicalKey;
    use crate::storage::values::{PersistentValue, ValueCodec};

    #[test]
    fn expected_active_manifest_bytes_and_ordinals_survive_lifecycle_and_roundtrip() {
        let config = IndexConfig::new(4, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("unindexed", DataType::String)
                    .expect("field")
                    .with_synopsis(SynopsisConfig::None)
                    .expect("synopsis"),
                FieldSchema::new("tenant", DataType::I64).expect("field"),
                FieldSchema::new("score", DataType::F64)
                    .expect("field")
                    .nullable()
                    .with_synopsis(SynopsisConfig::MinMaxBloom {
                        expected_distinct: NonZeroU32::new(16).expect("nonzero"),
                        false_positive_rate: 0.1,
                    })
                    .expect("synopsis"),
                FieldSchema::new("region", DataType::String).expect("field"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(3), FieldId(1)])
            .expect("tree keys");
        let id = LogicalIndexId::new(9).expect("id");
        let seed = [0xAB_u8; ROTATION_SEED_BYTES];

        let active = IndexManifest::new(IndexLifecycle::Active, id, config.clone(), seed)
            .expect("active manifest");
        let building = active.with_lifecycle(IndexLifecycle::Building);
        let dropping = IndexManifest::new(IndexLifecycle::Dropping, id, config, seed)
            .expect("dropping manifest");

        let encoded_active = ValueCodec::bootstrap()
            .encode(&PersistentValue::IndexManifest(Box::new(active.clone())))
            .expect("encode active");
        assert_eq!(active.expected_active_manifest_bytes(), encoded_active);
        assert_eq!(building.expected_active_manifest_bytes(), encoded_active);
        assert_eq!(dropping.expected_active_manifest_bytes(), encoded_active);
        assert_eq!(active.manifest_key().as_ref(), keys::manifest_key(id));
        assert_eq!(active.zero_tree_root_header_keys(), None);

        let zero_tree = IndexManifest::new(
            IndexLifecycle::Active,
            id,
            IndexConfig::new(4, Metric::L2).expect("zero-tree config"),
            seed,
        )
        .expect("zero-tree manifest");
        let empty_tree = TreeKey::encode(&[], &[]).expect("empty tree key");
        assert_eq!(zero_tree.manifest_key().as_ref(), keys::manifest_key(id));
        let [header_key, counter_key] = zero_tree
            .zero_tree_root_header_keys()
            .expect("zero-tree root header keys");
        assert_eq!(
            header_key.as_ref(),
            keys::header_key(id, &empty_tree, PartitionKey::ROOT)
        );
        assert_eq!(
            counter_key.as_ref(),
            keys::leaf_counter_key(id, &empty_tree, PartitionKey::ROOT)
        );

        let decoded = match ValueCodec::bootstrap()
            .decode(&LogicalKey::Manifest(id), Bytes::from(encoded_active))
            .expect("decode active")
        {
            PersistentValue::IndexManifest(m) => *m,
            other => panic!("expected IndexManifest, got {other:?}"),
        };
        assert_eq!(decoded, active);

        // Tree Key ordinals: FieldId(3) -> 1, FieldId(1) -> 2, others -> None.
        let mut expected_tk = [None; MAX_FIELDS];
        expected_tk[3] = NonZeroU8::new(1);
        expected_tk[1] = NonZeroU8::new(2);
        assert_eq!(decoded.tree_key_ordinals(), expected_tk);

        // Both `unindexed` (FieldId(0), SynopsisConfig::None) and `score`
        // (FieldId(2), MinMaxBloom) are non-Tree-Key leaf fields.
        assert_eq!(decoded.leaf_field_indices(), &[0, 2]);
        assert_eq!(decoded.leaf_field_schemas().len(), 2);
        let mut expected_leaf = [None; MAX_FIELDS];
        expected_leaf[0] = NonZeroU8::new(1);
        expected_leaf[2] = NonZeroU8::new(2);
        assert_eq!(decoded.leaf_field_ordinals(), expected_leaf);

        // Only `score` (FieldId(2)) is synopsis-tracked; `unindexed` opted out via None.
        assert!(decoded.has_synopsis());
        assert_eq!(decoded.synopsis_field_indices(), &[2]);
        let mut expected_syn = [None; MAX_FIELDS];
        expected_syn[2] = NonZeroU8::new(1);
        assert_eq!(decoded.synopsis_ordinals(), expected_syn);
    }

    #[test]
    fn all_none_synopsis_fields_disable_partition_synopses() {
        let config = IndexConfig::new(2, Metric::Cosine)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("tenant", DataType::I64).expect("field"),
                FieldSchema::new("note", DataType::String)
                    .expect("field")
                    .nullable()
                    .with_synopsis(SynopsisConfig::None)
                    .expect("synopsis"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree keys");
        let id = LogicalIndexId::new(3).expect("id");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, id, config, [0; ROTATION_SEED_BYTES])
                .expect("manifest");
        assert!(!manifest.has_synopsis());
        assert!(manifest.synopsis_field_indices().is_empty());
        assert_eq!(manifest.leaf_field_indices(), &[1]);
        assert_eq!(manifest.maximum_synopsis_encoded_len(), 0);

        let bytes = ValueCodec::bootstrap()
            .encode(&PersistentValue::IndexManifest(Box::new(manifest.clone())))
            .expect("encode");
        let decoded = ValueCodec::bootstrap()
            .decode(&LogicalKey::Manifest(id), Bytes::from(bytes))
            .expect("decode");
        assert_eq!(decoded, PersistentValue::IndexManifest(Box::new(manifest)));
    }

    #[test]
    fn vector_kernel_is_lazily_cached_shared_across_clones_and_invisible_to_eq() {
        let config = IndexConfig::new(8, Metric::Cosine).expect("config");
        let id = LogicalIndexId::new(11).expect("id");
        let seed = [0x5A_u8; ROTATION_SEED_BYTES];
        let fresh =
            IndexManifest::new(IndexLifecycle::Active, id, config.clone(), seed).expect("manifest");
        let uninitialized =
            IndexManifest::new(IndexLifecycle::Active, id, config, seed).expect("manifest");
        let cloned = fresh.clone();

        let first_ptr = std::ptr::from_ref(fresh.vector_kernel().expect("kernel"));
        let second_ptr = std::ptr::from_ref(fresh.vector_kernel().expect("cached kernel"));
        let clone_ptr = std::ptr::from_ref(cloned.vector_kernel().expect("cloned kernel"));
        let arc_ptr = Arc::as_ptr(&fresh.vector_kernel_arc().expect("arc kernel"));
        assert_eq!(first_ptr, second_ptr);
        assert_eq!(first_ptr, clone_ptr);
        assert_eq!(first_ptr, arc_ptr);
        assert_eq!(fresh, uninitialized);
        assert_eq!(
            fresh
                .with_lifecycle(IndexLifecycle::Dropping)
                .vector_kernel()
                .expect("lifecycle clone") as *const _,
            first_ptr
        );
    }
}
