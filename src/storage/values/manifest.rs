//! Persistent namespace and Index Manifest values.

use std::fmt;
use std::num::NonZeroU8;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use crate::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, MAX_FIELDS,
    Metric, Result, VectorPrecision,
};
use crate::search::numeric::VectorKernel;

use crate::storage::FORMAT_VERSION;
use crate::storage::keys;

use super::wire::{Decoder, Encoder};
use super::{
    ROTATION_SEED_BYTES, TAG_INDEX_ID_ALLOCATOR, TAG_INDEX_MANIFEST, TAG_INDEX_NAME_ENTRY,
};

/// The lifecycle state persisted in an Index Manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum IndexLifecycle {
    /// Bulk Build owns the Logical Index; ordinary operations are rejected.
    Building,
    /// The Logical Index accepts ordinary operations.
    Active,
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
    leaf_fields: Box<[usize]>,
    leaf_field_schemas: Box<[FieldSchema]>,
    leaf_field_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    tree_key_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    expected_active_manifest_bytes: Bytes,
    manifest_key: Bytes,
    kernel: CachedKernel,
}

/// The authoritative persistent metadata for one Logical Index.
///
/// Derived leaf-field mappings, Tree Key ordinals, and the canonical Active
/// manifest wire bytes are computed deterministically from `config` on
/// construction and decode rather than persisted redundantly.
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
    /// leaf-field mappings, Tree Key ordinals, and canonical Active manifest wire
    /// bytes from `config`.
    pub fn new(
        lifecycle: IndexLifecycle,
        logical_index_id: LogicalIndexId,
        config: IndexConfig,
        rotation_seed: [u8; ROTATION_SEED_BYTES],
    ) -> Result<Self> {
        config.validate()?;
        // MAX_FIELDS == 16, so `ordinal + 1` is strictly within `1..=16`.
        const { assert!(MAX_FIELDS < u8::MAX as usize) };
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
        let mut active_encoder = Encoder::new(TAG_INDEX_MANIFEST);
        encode_index_manifest_parts(
            &mut active_encoder,
            IndexLifecycle::Active,
            logical_index_id,
            &config,
            &rotation_seed,
        )?;
        let expected_active_manifest_bytes = Bytes::from(active_encoder.finish()?);
        let manifest_key = Bytes::from(keys::manifest_key(logical_index_id));
        let derived = Arc::new(DerivedManifest {
            leaf_fields,
            leaf_field_schemas,
            leaf_field_ordinals,
            tree_key_ordinals,
            expected_active_manifest_bytes,
            manifest_key,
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

    /// Returns the ascending schema positions of all non-Tree-Key fields stored
    /// in persisted `LeafEntry` rows and cached `LeafBody` columns.
    pub(crate) fn leaf_field_indices(&self) -> &[usize] {
        &self.derived.leaf_fields
    }

    /// Returns the schemas of all non-Tree-Key fields in ascending schema order,
    /// aligned one-to-one with persisted `LeafEntry` fields and `LeafColumns`.
    pub(crate) fn leaf_field_schemas(&self) -> &[FieldSchema] {
        &self.derived.leaf_field_schemas
    }

    /// Returns the 1-based dense leaf-column ordinal for each schema field
    /// (`None` for Tree Key fields; `Some` for every non-Tree-Key field).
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

    /// Reports whether this index declares no Tree Key fields (sole tree
    /// fixed at `TreeId::INITIAL`).
    #[must_use]
    pub(crate) fn is_zero_tree_key(&self) -> bool {
        self.config.tree_key_fields().is_empty()
    }

    /// Reports whether `tree_id` is legal for this index's Tree Key schema:
    /// zero-Tree-Key indexes allow only `TreeId::INITIAL`; keyed indexes allow
    /// any nonzero `TreeId`.
    #[must_use]
    pub(crate) fn allows_tree_id(&self, tree_id: crate::api::TreeId) -> bool {
        !self.is_zero_tree_key() || tree_id == crate::api::TreeId::INITIAL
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
    }

    /// Encodes this Manifest into its canonical framed wire bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_INDEX_MANIFEST);
        encode_index_manifest(&mut encoder, self)?;
        encoder.finish()
    }

    /// Decodes a canonical framed `IndexManifest` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_INDEX_MANIFEST, bytes.as_ref())?;
        let manifest = decode_index_manifest(&mut decoder)?;
        decoder.finish()?;
        Ok(manifest)
    }

    /// Decodes a canonical framed `IndexManifest` and rejects a Logical Index
    /// ID mismatch against `expected_id` as `Corruption`.
    pub fn decode_for_id(expected_id: LogicalIndexId, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let manifest = Self::decode(bytes)?;
        if manifest.logical_index_id != expected_id {
            return Err(Error::corruption());
        }
        Ok(manifest)
    }

    /// Decodes a canonical framed `IndexManifest` and rejects any immutable
    /// identity mismatch against `expected` as `Corruption`.
    pub fn decode_matching(expected: &Self, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let manifest = Self::decode(bytes)?;
        if !expected.has_same_immutable_identity(&manifest) {
            return Err(Error::corruption());
        }
        Ok(manifest)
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

    /// Encodes this allocator into its canonical 9-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_INDEX_ID_ALLOCATOR);
        encoder.u64(self.high_water);
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `IndexIdAllocator` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_INDEX_ID_ALLOCATOR, bytes.as_ref())?;
        let value = Self::new(decoder.u64()?);
        decoder.finish()?;
        Ok(value)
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

    /// Encodes this name mapping into its canonical 9-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_INDEX_NAME_ENTRY);
        encoder.u64(self.logical_index_id.get());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `IndexNameEntry` from raw wire bytes.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_INDEX_NAME_ENTRY, bytes.as_ref())?;
        let value = Self::new(decoder.logical_index_id()?);
        decoder.finish()?;
        Ok(value)
    }
}

/// Serializes the index configuration in canonical field order.
pub(crate) fn encode_index_manifest(encoder: &mut Encoder, manifest: &IndexManifest) -> Result<()> {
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
        IndexLifecycle::Active => 0,
        IndexLifecycle::Building => 1,
    });
    encoder.u64(logical_index_id.get());
    encoder.u32(u32::try_from(config.dimension()).map_err(|_| Error::invalid_argument())?);
    encoder.u8(encode_metric(config.metric()));
    encoder.u8(encode_vector_precision(config.vector_precision()));
    encoder.u16(u16::try_from(config.fields().len()).map_err(|_| Error::invalid_argument())?);
    for field in config.fields() {
        encoder.sized_u8_bytes(field.name().as_bytes())?;
        encoder.u8(encode_data_type(field.data_type()));
        encoder.bool(field.is_nullable());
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
    encoder.bytes(rotation_seed);
    Ok(())
}

/// Reconstructs and validates the persisted configuration and identity.
pub(crate) fn decode_index_manifest<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
) -> Result<IndexManifest> {
    let format_version = decoder.u16()?;
    if format_version != FORMAT_VERSION {
        return Err(Error::new(ErrorKind::UnsupportedFormat));
    }
    let lifecycle = match decoder.u8()? {
        0 => IndexLifecycle::Active,
        1 => IndexLifecycle::Building,
        _ => return Err(Error::corruption()),
    };
    let logical_index_id = decoder.logical_index_id()?;
    let dimension = usize::try_from(decoder.u32()?).map_err(|_| Error::corruption())?;
    let metric = decode_metric(decoder.u8()?)?;
    let vector_precision = decode_vector_precision(decoder.u8()?)?;
    let field_count = usize::from(decoder.u16()?);
    if field_count > MAX_FIELDS {
        return Err(Error::corruption());
    }
    let mut fields = Vec::with_capacity(field_count);
    for _ in 0..field_count {
        let name = std::str::from_utf8(decoder.sized_u8_bytes()?)
            .map_err(|_| Error::corruption())?
            .to_owned();
        let data_type = decode_data_type(decoder.u8()?)?;
        let nullable = decoder.bool()?;
        let mut field = FieldSchema::new(name, data_type).map_err(|_| Error::corruption())?;
        if nullable {
            field = field.nullable();
        }
        fields.push(field);
    }
    let tree_key_count = usize::from(decoder.u16()?);
    if tree_key_count > field_count {
        return Err(Error::corruption());
    }
    let mut tree_key_fields = Vec::with_capacity(tree_key_count);
    for _ in 0..tree_key_count {
        tree_key_fields.push(FieldId(decoder.u16()?));
    }
    let minimum = decoder.u32()?;
    let maximum = decoder.u32()?;
    let internal_minimum = decoder.u32()?;
    let internal_maximum = decoder.u32()?;
    let rotation_seed = decoder.array::<ROTATION_SEED_BYTES>()?;
    let config = IndexConfig::new(dimension, metric)
        .map(|config| config.with_vector_precision(vector_precision))
        .and_then(|config| config.with_tree_key_fields(tree_key_fields))
        .and_then(|config| config.with_fields(fields))
        .and_then(|config| config.with_leaf_partition_entries(minimum, maximum))
        .and_then(|config| {
            config.with_internal_partition_entries(internal_minimum, internal_maximum)
        })
        .map_err(|_| Error::corruption())?;
    IndexManifest::new(lifecycle, logical_index_id, config, rotation_seed)
        .map_err(|_| Error::corruption())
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
        _ => Err(Error::corruption()),
    }
}

const fn encode_vector_precision(precision: VectorPrecision) -> u8 {
    match precision {
        VectorPrecision::F32 => 0,
        VectorPrecision::F16 => 1,
    }
}

fn decode_vector_precision(tag: u8) -> Result<VectorPrecision> {
    match tag {
        0 => Ok(VectorPrecision::F32),
        1 => Ok(VectorPrecision::F16),
        _ => Err(Error::corruption()),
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
        _ => Err(Error::corruption()),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU8;

    use super::*;

    #[test]
    fn expected_active_manifest_bytes_and_ordinals_survive_lifecycle_and_roundtrip() {
        let config = IndexConfig::new(4, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("unindexed", DataType::String).expect("field"),
                FieldSchema::new("tenant", DataType::I64).expect("field"),
                FieldSchema::new("score", DataType::F64)
                    .expect("field")
                    .nullable(),
                FieldSchema::new("region", DataType::String).expect("field"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(3), FieldId(1)])
            .expect("tree keys");
        let id = LogicalIndexId::new(9).expect("id");
        let seed = [0xAB_u8; ROTATION_SEED_BYTES];

        let active =
            IndexManifest::new(IndexLifecycle::Active, id, config, seed).expect("active manifest");
        let building = active.with_lifecycle(IndexLifecycle::Building);

        let encoded_active = active.encode().expect("encode active");
        assert_eq!(active.expected_active_manifest_bytes(), encoded_active);
        assert_eq!(building.expected_active_manifest_bytes(), encoded_active);
        assert_eq!(active.manifest_key().as_ref(), keys::manifest_key(id));

        let zero_tree = IndexManifest::new(
            IndexLifecycle::Active,
            id,
            IndexConfig::new(4, Metric::L2).expect("zero-tree config"),
            seed,
        )
        .expect("zero-tree manifest");
        assert_eq!(zero_tree.manifest_key().as_ref(), keys::manifest_key(id));
        assert!(zero_tree.is_zero_tree_key());
        assert!(!active.is_zero_tree_key());

        let decoded = IndexManifest::decode_for_id(id, &encoded_active).expect("decode active");
        assert_eq!(decoded, active);

        // Tree Key ordinals: FieldId(3) -> 1, FieldId(1) -> 2, others -> None.
        let mut expected_tk = [None; MAX_FIELDS];
        expected_tk[3] = NonZeroU8::new(1);
        expected_tk[1] = NonZeroU8::new(2);
        assert_eq!(decoded.tree_key_ordinals(), expected_tk);

        // Both `unindexed` (FieldId(0)) and `score` (FieldId(2)) are non-Tree-Key leaf fields.
        assert_eq!(decoded.leaf_field_indices(), &[0, 2]);
        assert_eq!(decoded.leaf_field_schemas().len(), 2);
        let mut expected_leaf = [None; MAX_FIELDS];
        expected_leaf[0] = NonZeroU8::new(1);
        expected_leaf[2] = NonZeroU8::new(2);
        assert_eq!(decoded.leaf_field_ordinals(), expected_leaf);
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
                .with_lifecycle(IndexLifecycle::Building)
                .vector_kernel()
                .expect("lifecycle clone") as *const _,
            first_ptr
        );
    }
}
