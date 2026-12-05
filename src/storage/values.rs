//! Canonical codecs for persistent logical values.
//!
//! Every value starts with a one-byte type tag followed by its payload.
//! Integer and floating-point payloads use big-endian bytes; lengths use
//! fixed-width unsigned integers. Strings are unnormalized UTF-8. Finite
//! floating-point zero has exactly one representation: positive zero.
//!
//! The Index Manifest declares the persistent format version. An unsupported
//! Manifest format is [`ErrorKind::UnsupportedFormat`]. An unknown type tag,
//! discriminant, malformed length, noncanonical scalar, inconsistent identity,
//! or trailing byte is [`ErrorKind::Corruption`].
//!
//! [`ValueCodec::bootstrap`] handles namespace values, Index Manifests, and
//! schema-independent Bulk Build metadata.
//! [`ValueCodec::for_index`] binds all remaining codecs to the Manifest's exact
//! dimension, schema, Tree Key definition, and Bloom parameters. Adapters own
//! backend physical prefixes.
//!
//! # Value layout
//!
//! `u16`, `u32`, `u64`, `i64`, and `f64` below are fixed-width big-endian
//! values; `f32` vector components (`VectorComponent`) and RaBitQ headers are
//! little-endian. `bytes32` and `bytes64` are fixed 32- and 64-byte arrays.
//! `sizedN<T>` is an unsigned `N`-bit element count followed by that many `T`
//! values; bare `sized<T>` uses a `u32` count. Every row starts with `[tag: u8]`:
//!
//! ```text
//! 00 IndexIdAllocator   u64 high_water
//! 01 IndexNameEntry     u64 logical_index_id
//! 02 IndexManifest      u16 format, u8 lifecycle,
//!                       u64 id, u32 dimension, u8 metric,
//!                       sized16<FieldSchema>, sized16<u16 tree_field>,
//!                       u32 leaf_min, u32 leaf_max,
//!                       u32 internal_min, u32 internal_max,
//!                       optional LocalGraphConfig, bytes32 seed
//! 03 TreeManifest       u64 partition_key_high_water
//! 04 VectorRecord       sized16<u8 record_id>, [f32 LE; dim],
//!                       sized16<TypedValue>
//! 05 OpaquePayload      sized<u8>
//! 06 RecordLocation     sized<u8 tree_key>, u64 leaf
//! 07 PartitionHeader    u32 level, u32 count, u64 epoch, u8 state
//! 08 PartitionCentroid  [f32 LE; dim], f64 dispersion
//! 09 ChildEntry         u64 child, [f32 LE; dim], f64 dispersion
//! 0a LeafEntry          sized16<u8 record_id>, [TypedValue; leaf_fields],
//!                       [u8; 8 + dim] RaBitQ
//! 0b PartitionSynopsis  sized16<FieldSynopsis>   (non-Tree-Key fields only)
//! 0c PartitionState     u8 state, u64 started_at_unix_millis,
//!                       state-specific u64 keys
//! 0d BuildState         sized<u8 source>, sized<u8 input_manifest>,
//!                       u64 sample_items, u8 refinement_rounds,
//!                       u8 phase, u64 epoch, bytes32 writer_token,
//!                       u8 failure, u64 total_records,
//!                       u64 total_entries, u64 trees, u64 partitions,
//!                       u8 expected_kv_lthash_tag (0=None, 1=Some),
//!                       [bytes64 expected_kv_lthash],
//!                       sized16<sized<u8 split_key>>
//! 0f BuildWorkspace     sized<u8 root>, bytes32 token, u8 collaborative
//! 10 BuildUnit          u8 state (0=Leased, 1=Complete), u64 epoch,
//!                       bytes32 owner, u64 expires_ms [, u64 records,
//!                       u64 kv_count, u64 aux_count, bytes64 kv_lthash,
//!                       bytes64 aux_lthash, bytes64 aux2_lthash]
//! 12 GraphDescriptor    u32 nodes, u64 epoch, u64 bytes,
//!                       bytes16 binding, bytes16 checksum
//! 13 GraphChunk         sized<u8>
//! 14 DrainHeader        u32 count, u64 epoch
//! -- MaintenanceHint    (0-byte empty payload, no tag byte)
//! ```
//!
//! A zero `started_at_unix_millis` denotes unavailable wall time.
//! Vector lengths (`dim` little-endian `f32` components) and RaBitQ payload
//! lengths (`8 + dim` bytes) are fixed by `IndexManifest::dimension()` without
//! repeating a length prefix. A typed value uses tag `0=NULL`, `1=Bool`,
//! `2=I64`, `3=F64`, or `4=String`; Bool has one canonical byte and String is
//! `sized<u8>`. A Field Schema stores its `sized8<u8>` name, type, nullable
//! byte, synopsis tag, and configured Bloom input (`expected_distinct`,
//! `false_positive_rate`); exact Bloom bit/probe parameters are derived
//! deterministically from the configuration rather than persisted redundantly.
//! A Leaf Entry omits declared Tree Key fields and stores only non-Tree-Key
//! typed values in ascending schema order without a count prefix (0 field bytes
//! on pure-vector and Tree-Key-only indexes). A Field Synopsis stores canonical
//! NULL/non-NULL flags, optional typed extrema, and the schema-governed
//! fixed-size multi-probe Bloom byte string for synopsis-tracked non-Tree-Key
//! fields only; indexes with zero synopsis-tracked fields persist no `Synopsis`
//! or `DrainSynopsis` keys. The nested RaBitQ payload is an 8-byte
//! little-endian header followed by `dim` contiguous `i8` codes in
//! `[-127, 127]` (`-128` is rejected fail-closed).

use bytes::Bytes;

use crate::api::{Error, ErrorKind, MAX_ENCODED_SYNOPSIS_BYTES, Result};

use super::keys::{LogicalKey, TreeKey};

mod authority;
mod build;
mod data;
mod entry;
mod graph;
mod manifest;
mod record;
pub(crate) mod source;
mod synopsis;
mod unit;
mod wire;
pub use graph::{
    GRAPH_CHUNK_BYTES, GRAPH_MIN_NODES, GraphChunk, GraphDescriptor, MAX_GRAPH_NODES,
    MAX_GRAPH_VALUE_BYTES, graph_encoded_bound, requires_persisted_graph,
};
mod workspace;

#[doc(inline)]
pub use authority::{
    DrainHeader, PartitionCentroid, PartitionHeader, PartitionState, PartitionTransition,
    TreeManifest,
};
pub(crate) use build::MAX_SPLIT_KEYS;
#[doc(inline)]
pub use build::{BuildDescriptor, BuildPhase, BuildState};
#[doc(inline)]
pub use entry::{ChildEntry, LeafEntry};
#[doc(inline)]
pub use manifest::{
    BloomParameters, IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry,
};
#[doc(inline)]
pub use record::{OpaquePayload, RecordLocation, VectorRecord};
pub(crate) use synopsis::append_bloom_probes;
#[doc(inline)]
pub use synopsis::{FieldSynopsis, PartitionSynopsis};
pub use unit::BuildUnit;
pub use workspace::BuildWorkspace;

use wire::{Decoder, Encoder};

/// The maximum encoded Opaque Payload size.
pub const MAX_PAYLOAD_BYTES: usize = crate::api::MAX_PAYLOAD_BYTES;

/// The maximum encoded Partition Synopsis size.
pub const MAX_SYNOPSIS_BYTES: usize = MAX_ENCODED_SYNOPSIS_BYTES;

/// Maximum encoded value lengths involved in one leaf relocation batch.
pub(crate) struct LeafRelocationValueSizes {
    pub(crate) leaf_entry: usize,
    pub(crate) record_location: usize,
    pub(crate) partition_header: usize,
    pub(crate) drain_header: usize,
    pub(crate) partition_synopsis: usize,
}

/// Returns exact worst-case value lengths for the current Manifest and Tree Key.
pub(crate) fn leaf_relocation_value_sizes(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
) -> Result<LeafRelocationValueSizes> {
    Ok(LeafRelocationValueSizes {
        leaf_entry: entry::maximum_leaf_entry_encoded_len(manifest)?,
        record_location: record::record_location_encoded_len(tree_key),
        partition_header: authority::PARTITION_HEADER_ENCODED_LEN,
        drain_header: authority::DRAIN_HEADER_ENCODED_LEN,
        partition_synopsis: manifest.maximum_synopsis_encoded_len(),
    })
}

pub(crate) const MAX_VALUE_BYTES: usize = 1024 * 1024;
const ROTATION_SEED_BYTES: usize = 32;

const TAG_INDEX_ID_ALLOCATOR: u8 = 0x00;
const TAG_INDEX_NAME_ENTRY: u8 = 0x01;
const TAG_INDEX_MANIFEST: u8 = 0x02;
const TAG_TREE_MANIFEST: u8 = 0x03;
const TAG_VECTOR_RECORD: u8 = 0x04;
const TAG_OPAQUE_PAYLOAD: u8 = 0x05;
const TAG_RECORD_LOCATION: u8 = 0x06;
const TAG_PARTITION_HEADER: u8 = 0x07;
const TAG_PARTITION_CENTROID: u8 = 0x08;
const TAG_CHILD_ENTRY: u8 = 0x09;
const TAG_LEAF_ENTRY: u8 = 0x0a;
const TAG_PARTITION_SYNOPSIS: u8 = 0x0b;
const TAG_PARTITION_STATE: u8 = 0x0c;
const TAG_BUILD_STATE: u8 = 0x0d;
const TAG_BUILD_WORKSPACE: u8 = 0x0f;
const TAG_BUILD_UNIT: u8 = 0x10;
const TAG_GRAPH_DESCRIPTOR: u8 = 0x12;
const TAG_GRAPH_CHUNK: u8 = 0x13;
const TAG_DRAIN_HEADER: u8 = 0x14;

/// The persistent value family expected at a logical key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ValueKind {
    /// Local graph integrity metadata.
    GraphDescriptor,
    /// Local graph topology chunk.
    GraphChunk,
    /// Unified Bulk Build request identity, phase, fence, and sealed inventory.
    BuildState,
    /// Bulk Build workspace ownership metadata.
    BuildWorkspace,
    /// Per-unit Bulk Build lease and digest record.
    BuildUnit,
    /// The namespace Logical Index ID allocator.
    IndexIdAllocator,
    /// An Index Name to Logical Index ID mapping.
    IndexNameEntry,
    /// An Index Manifest.
    IndexManifest,
    /// A Tree Manifest.
    TreeManifest,
    /// A Vector Record body.
    VectorRecord,
    /// An Opaque Payload.
    OpaquePayload,
    /// A Record Location.
    RecordLocation,
    /// A Partition Header.
    PartitionHeader,
    /// A split-drain sidecar Header for a level-1 `ReceivingSplit` leaf.
    DrainHeader,
    /// A partition's immutable centroid.
    PartitionCentroid,
    /// A Child Entry envelope.
    ChildEntry,
    /// A Leaf Entry envelope.
    LeafEntry,
    /// A Partition Synopsis.
    PartitionSynopsis,
    /// A persistent Partition State.
    PartitionState,
    /// An empty persistent Structure Maintenance hint marker.
    MaintenanceHint,
}

impl ValueKind {
    const fn tag(self) -> Option<u8> {
        match self {
            Self::GraphDescriptor => Some(TAG_GRAPH_DESCRIPTOR),
            Self::GraphChunk => Some(TAG_GRAPH_CHUNK),
            Self::BuildState => Some(TAG_BUILD_STATE),
            Self::BuildWorkspace => Some(TAG_BUILD_WORKSPACE),
            Self::BuildUnit => Some(TAG_BUILD_UNIT),
            Self::IndexIdAllocator => Some(TAG_INDEX_ID_ALLOCATOR),
            Self::IndexNameEntry => Some(TAG_INDEX_NAME_ENTRY),
            Self::IndexManifest => Some(TAG_INDEX_MANIFEST),
            Self::TreeManifest => Some(TAG_TREE_MANIFEST),
            Self::VectorRecord => Some(TAG_VECTOR_RECORD),
            Self::OpaquePayload => Some(TAG_OPAQUE_PAYLOAD),
            Self::RecordLocation => Some(TAG_RECORD_LOCATION),
            Self::PartitionHeader => Some(TAG_PARTITION_HEADER),
            Self::DrainHeader => Some(TAG_DRAIN_HEADER),
            Self::PartitionCentroid => Some(TAG_PARTITION_CENTROID),
            Self::ChildEntry => Some(TAG_CHILD_ENTRY),
            Self::LeafEntry => Some(TAG_LEAF_ENTRY),
            Self::PartitionSynopsis => Some(TAG_PARTITION_SYNOPSIS),
            Self::PartitionState => Some(TAG_PARTITION_STATE),
            // Maintenance hints encode as a 0-byte empty payload with no tag byte.
            Self::MaintenanceHint => None,
        }
    }
}

/// A typed value in the Persistent Format.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PersistentValue {
    /// Local graph integrity metadata.
    GraphDescriptor(GraphDescriptor),
    /// Local graph topology chunk.
    GraphChunk(GraphChunk),
    /// Unified Bulk Build request identity, phase, fence, and sealed inventory.
    BuildState(Box<BuildState>),
    /// Bulk Build workspace ownership metadata.
    BuildWorkspace(BuildWorkspace),
    /// Per-unit Bulk Build lease and digest record.
    BuildUnit(Box<BuildUnit>),
    /// The namespace Logical Index ID allocator.
    IndexIdAllocator(IndexIdAllocator),
    /// An Index Name directory mapping.
    IndexNameEntry(IndexNameEntry),
    /// An Index Manifest.
    IndexManifest(Box<IndexManifest>),
    /// A Tree Manifest.
    TreeManifest(TreeManifest),
    /// A Vector Record body.
    VectorRecord(VectorRecord),
    /// An Opaque Payload.
    OpaquePayload(OpaquePayload),
    /// A Record Location.
    RecordLocation(RecordLocation),
    /// A Partition Header.
    PartitionHeader(PartitionHeader),
    /// A split-drain sidecar Header for a level-1 `ReceivingSplit` leaf.
    DrainHeader(DrainHeader),
    /// A partition centroid.
    PartitionCentroid(PartitionCentroid),
    /// A Child Entry envelope.
    ChildEntry(ChildEntry),
    /// A Leaf Entry envelope.
    LeafEntry(LeafEntry),
    /// A Partition Synopsis.
    PartitionSynopsis(PartitionSynopsis),
    /// A persistent Partition State.
    PartitionState(PartitionTransition),
    /// An empty persistent Structure Maintenance hint marker (0-byte wire value).
    MaintenanceHint,
}

impl PersistentValue {
    /// Returns this value's persistent family.
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::GraphDescriptor(_) => ValueKind::GraphDescriptor,
            Self::GraphChunk(_) => ValueKind::GraphChunk,
            Self::BuildState(_) => ValueKind::BuildState,
            Self::BuildWorkspace(_) => ValueKind::BuildWorkspace,
            Self::BuildUnit(_) => ValueKind::BuildUnit,
            Self::IndexIdAllocator(_) => ValueKind::IndexIdAllocator,
            Self::IndexNameEntry(_) => ValueKind::IndexNameEntry,
            Self::IndexManifest(_) => ValueKind::IndexManifest,
            Self::TreeManifest(_) => ValueKind::TreeManifest,
            Self::VectorRecord(_) => ValueKind::VectorRecord,
            Self::OpaquePayload(_) => ValueKind::OpaquePayload,
            Self::RecordLocation(_) => ValueKind::RecordLocation,
            Self::PartitionHeader(_) => ValueKind::PartitionHeader,
            Self::DrainHeader(_) => ValueKind::DrainHeader,
            Self::PartitionCentroid(_) => ValueKind::PartitionCentroid,
            Self::ChildEntry(_) => ValueKind::ChildEntry,
            Self::LeafEntry(_) => ValueKind::LeafEntry,
            Self::PartitionSynopsis(_) => ValueKind::PartitionSynopsis,
            Self::PartitionState(_) => ValueKind::PartitionState,
            Self::MaintenanceHint => ValueKind::MaintenanceHint,
        }
    }
}

// The typed logical transactions decode the value family a key implies, so a
// mismatched kind is unreachable in a correct backend but must stay
// fail-closed. These extractors are the single home of that check.
macro_rules! expect_variant {
    ($name:ident, $variant:ident, $ty:ty) => {
        /// Extracts the typed value from a typed read, failing closed on a
        /// wrong-kind value.
        pub(crate) fn $name(value: Option<PersistentValue>) -> Result<Option<$ty>> {
            match value {
                Some(PersistentValue::$variant(value)) => Ok(Some(value)),
                Some(_) => Err(corrupt()),
                None => Ok(None),
            }
        }
    };
}

expect_variant!(expect_tree_manifest, TreeManifest, TreeManifest);
expect_variant!(expect_record, VectorRecord, VectorRecord);
expect_variant!(expect_location, RecordLocation, RecordLocation);
expect_variant!(expect_header, PartitionHeader, PartitionHeader);
expect_variant!(expect_drain_header, DrainHeader, DrainHeader);
expect_variant!(expect_centroid, PartitionCentroid, PartitionCentroid);
expect_variant!(expect_leaf_entry, LeafEntry, LeafEntry);
expect_variant!(expect_child_entry, ChildEntry, ChildEntry);
expect_variant!(expect_synopsis, PartitionSynopsis, PartitionSynopsis);
expect_variant!(expect_state, PartitionState, PartitionTransition);

/// Extracts a borrowed Child Entry from a scanned typed value.
pub(crate) fn expect_child_entry_ref(value: &PersistentValue) -> Result<&ChildEntry> {
    match value {
        PersistentValue::ChildEntry(entry) => Ok(entry),
        _ => Err(corrupt()),
    }
}

/// A canonical value codec, optionally bound to one supported Index Manifest.
#[derive(Clone, Copy, Debug)]
pub struct ValueCodec<'a> {
    manifest: Option<&'a IndexManifest>,
}

impl ValueCodec<'static> {
    /// Creates the codec for namespace values, Index Manifests, and schema-independent
    /// Bulk Build metadata. Serving values require a Manifest-bound codec.
    #[must_use]
    pub const fn bootstrap() -> Self {
        Self { manifest: None }
    }
}

impl<'a> ValueCodec<'a> {
    /// Creates a codec bound to a supported Index Manifest.
    #[must_use]
    pub const fn for_index(manifest: &'a IndexManifest) -> Self {
        Self {
            manifest: Some(manifest),
        }
    }

    /// Encodes one typed value to deterministic canonical bytes.
    ///
    /// Index-owned values other than the Index Manifest require a codec made
    /// with [`ValueCodec::for_index`].
    pub fn encode(self, value: &PersistentValue) -> Result<Vec<u8>> {
        if matches!(value, PersistentValue::MaintenanceHint) {
            self.require_manifest()?;
            return Ok(Vec::new());
        }
        let mut encoder = Encoder::new(value.kind());
        match value {
            PersistentValue::GraphDescriptor(value) => {
                graph::encode_descriptor(&mut encoder, value)?
            }
            PersistentValue::GraphChunk(value) => graph::encode_chunk(&mut encoder, value)?,
            PersistentValue::BuildState(value) => build::encode(&mut encoder, value)?,
            PersistentValue::BuildWorkspace(value) => workspace::encode(&mut encoder, value)?,
            PersistentValue::BuildUnit(value) => unit::encode(&mut encoder, value)?,
            PersistentValue::IndexIdAllocator(value) => {
                manifest::encode_index_id_allocator(&mut encoder, *value);
            }
            PersistentValue::IndexNameEntry(value) => {
                manifest::encode_index_name_entry(&mut encoder, *value);
            }
            PersistentValue::IndexManifest(value) => {
                manifest::encode_index_manifest(&mut encoder, value)?;
            }
            PersistentValue::TreeManifest(value) => {
                self.require_manifest()?;
                authority::encode_tree_manifest(&mut encoder, *value);
            }
            PersistentValue::VectorRecord(value) => {
                record::encode_vector_record(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::OpaquePayload(value) => {
                self.require_manifest()?;
                record::encode_opaque_payload(&mut encoder, value)?;
            }
            PersistentValue::RecordLocation(value) => {
                record::encode_record_location(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::PartitionHeader(value) => {
                self.require_manifest()?;
                authority::encode_partition_header(&mut encoder, *value);
            }
            PersistentValue::DrainHeader(value) => {
                self.require_manifest()?;
                authority::encode_drain_header(&mut encoder, *value);
            }
            PersistentValue::PartitionCentroid(value) => {
                authority::encode_partition_centroid(
                    &mut encoder,
                    self.require_manifest()?,
                    value,
                )?;
            }
            PersistentValue::ChildEntry(value) => {
                entry::encode_child_entry(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::LeafEntry(value) => {
                entry::encode_leaf_entry(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::PartitionSynopsis(value) => {
                synopsis::encode_partition_synopsis(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::PartitionState(value) => {
                self.require_manifest()?;
                authority::encode_partition_state(&mut encoder, *value)?;
            }
            PersistentValue::MaintenanceHint => {
                unreachable!("MaintenanceHint returns early before constructing Encoder");
            }
        }
        encoder.finish()
    }

    /// Encodes a value after validating its typed key family and identity.
    pub(crate) fn encode_for_key(
        self,
        key: &LogicalKey,
        value: &PersistentValue,
    ) -> Result<Vec<u8>> {
        if value_kind_for_key(key) != value.kind()
            || validate_key_identity(key, value, self.manifest).is_err()
        {
            return Err(Error::invalid_argument());
        }
        self.encode(value)
    }

    /// Decodes owned backend bytes and rejects every noncanonical byte.
    ///
    /// Index-owned values other than the Index Manifest require a codec made
    /// with [`ValueCodec::for_index`]. Owned byte fields retain zero-copy slices
    /// of `bytes`.
    pub fn decode(self, key: &LogicalKey, bytes: Bytes) -> Result<PersistentValue> {
        let expected = value_kind_for_key(key);
        if expected == ValueKind::MaintenanceHint {
            self.require_manifest()?;
            if !bytes.is_empty() {
                return Err(corrupt());
            }
            let value = PersistentValue::MaintenanceHint;
            validate_key_identity(key, &value, self.manifest)?;
            return Ok(value);
        }
        if expected == ValueKind::PartitionSynopsis && bytes.len() > MAX_SYNOPSIS_BYTES {
            return Err(corrupt());
        }
        let mut decoder = Decoder::framed(expected, bytes)?;
        let value = match expected {
            ValueKind::BuildState => {
                PersistentValue::BuildState(Box::new(build::decode(&mut decoder)?))
            }
            ValueKind::BuildWorkspace => {
                PersistentValue::BuildWorkspace(workspace::decode(&mut decoder)?)
            }
            ValueKind::BuildUnit => {
                PersistentValue::BuildUnit(Box::new(unit::decode(&mut decoder)?))
            }
            ValueKind::GraphDescriptor => {
                PersistentValue::GraphDescriptor(graph::decode_descriptor(&mut decoder)?)
            }
            ValueKind::GraphChunk => {
                PersistentValue::GraphChunk(graph::decode_chunk(&mut decoder)?)
            }
            ValueKind::IndexIdAllocator => PersistentValue::IndexIdAllocator(
                manifest::decode_index_id_allocator(&mut decoder)?,
            ),
            ValueKind::IndexNameEntry => {
                PersistentValue::IndexNameEntry(manifest::decode_index_name_entry(&mut decoder)?)
            }
            ValueKind::IndexManifest => PersistentValue::IndexManifest(Box::new(
                manifest::decode_index_manifest(&mut decoder)?,
            )),
            ValueKind::TreeManifest => {
                self.require_manifest()?;
                PersistentValue::TreeManifest(authority::decode_tree_manifest(&mut decoder)?)
            }
            ValueKind::VectorRecord => PersistentValue::VectorRecord(record::decode_vector_record(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::OpaquePayload => {
                self.require_manifest()?;
                PersistentValue::OpaquePayload(record::decode_opaque_payload(&mut decoder)?)
            }
            ValueKind::RecordLocation => PersistentValue::RecordLocation(
                record::decode_record_location(&mut decoder, self.require_manifest()?)?,
            ),
            ValueKind::PartitionHeader => {
                self.require_manifest()?;
                PersistentValue::PartitionHeader(authority::decode_partition_header(&mut decoder)?)
            }
            ValueKind::DrainHeader => {
                self.require_manifest()?;
                PersistentValue::DrainHeader(authority::decode_drain_header(&mut decoder)?)
            }
            ValueKind::PartitionCentroid => PersistentValue::PartitionCentroid(
                authority::decode_partition_centroid(&mut decoder, self.require_manifest()?)?,
            ),
            ValueKind::ChildEntry => PersistentValue::ChildEntry(entry::decode_child_entry(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::LeafEntry => PersistentValue::LeafEntry(entry::decode_leaf_entry(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::PartitionSynopsis => PersistentValue::PartitionSynopsis(
                synopsis::decode_partition_synopsis(&mut decoder, self.require_manifest()?)?,
            ),
            ValueKind::PartitionState => {
                self.require_manifest()?;
                PersistentValue::PartitionState(authority::decode_partition_state(&mut decoder)?)
            }
            ValueKind::MaintenanceHint => {
                unreachable!("MaintenanceHint returns early before constructing Decoder");
            }
        };
        decoder.finish()?;
        validate_key_identity(key, &value, self.manifest)?;
        Ok(value)
    }

    /// Validates a canonical `VectorRecord` frame, embedded Record ID against
    /// `expected_id`, vector byte length, trailing filter fields, and exact
    /// byte exhaustion over a borrowed slice, then invokes `f` on the raw
    /// little-endian `f32` vector byte slice.
    pub(crate) fn decode_vector_record_with<R>(
        self,
        expected_id: &[u8],
        bytes: impl AsRef<[u8]>,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        use crate::api::{DataType, MAX_STRING_BYTES};

        let manifest = self.require_manifest()?;
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(ValueKind::VectorRecord, bytes)?;
        let id_len = usize::from(decoder.u16()?);
        if id_len == 0 || id_len > super::keys::MAX_RECORD_ID_BYTES {
            return Err(corrupt());
        }
        if decoder.take(id_len)? != expected_id {
            return Err(corrupt());
        }
        let byte_count = manifest
            .config()
            .dimension()
            .checked_mul(4)
            .ok_or_else(corrupt)?;
        let vec_start = decoder.position();
        let _ = decoder.take(byte_count)?;
        let vec_end = decoder.position();

        let schema = manifest.config().fields();
        if usize::from(decoder.u16()?) != schema.len() {
            return Err(corrupt());
        }
        for field in schema {
            match decoder.u8()? {
                0 if field.is_nullable() => {}
                1 if field.data_type() == DataType::Bool => {
                    let _ = decoder.bool()?;
                }
                2 if field.data_type() == DataType::I64 => {
                    let _ = decoder.i64()?;
                }
                3 if field.data_type() == DataType::F64 => {
                    let _ = decoder.canonical_f64()?;
                }
                4 if field.data_type() == DataType::String => {
                    let raw = decoder.sized_slice(MAX_STRING_BYTES)?;
                    std::str::from_utf8(raw).map_err(|_| corrupt())?;
                }
                _ => return Err(corrupt()),
            }
        }
        decoder.finish()?;
        f(&bytes[vec_start..vec_end])
    }

    /// Decodes a canonical `ChildEntry` from a borrowed slice by appending its
    /// validated centroid components directly into `centroids_out` without
    /// pre-zeroing, validating its frame, embedded child Partition Key against
    /// `expected_child`, canonical centroid components, canonical dispersion,
    /// and exact byte exhaustion. Leaves `centroids_out` unchanged on error.
    pub(crate) fn decode_child_entry_into(
        self,
        expected_child: crate::api::PartitionKey,
        bytes: impl AsRef<[u8]>,
        centroids_out: &mut Vec<f32>,
    ) -> Result<f64> {
        let manifest = self.require_manifest()?;
        let dim = manifest.config().dimension();
        let start = centroids_out.len();
        let mut decoder = Decoder::framed(ValueKind::ChildEntry, bytes.as_ref())?;
        let child = decoder.partition_key()?;
        if child != expected_child {
            return Err(corrupt());
        }
        decoder.canonical_f32s_extend(dim, centroids_out)?;
        let result = (|| {
            let bits = decoder.u64()?;
            if bits == (-0.0_f64).to_bits() {
                return Err(corrupt());
            }
            let dispersion = f64::from_bits(bits);
            if !dispersion.is_finite() || !(0.0..=1.0).contains(&dispersion) {
                return Err(corrupt());
            }
            decoder.finish()?;
            Ok(if dispersion == 0.0 { 0.0 } else { dispersion })
        })();
        if result.is_err() {
            centroids_out.truncate(start);
        }
        result
    }

    /// Decodes a canonical `LeafEntry` from a borrowed slice directly into
    /// columnar non-Tree-Key buffers (`columns_out`) and `codes_out` in a
    /// single fused pass, validating its frame, embedded Record ID against
    /// `expected_id`, non-Tree-Key typed fields, canonical contiguous `i8`
    /// RaBitQ payload, and exact byte exhaustion without allocating
    /// intermediate `LeafEntry`, `Value`, or `String` buffers.
    pub(crate) fn decode_leaf_entry_into(
        self,
        expected_id: &[u8],
        bytes: impl AsRef<[u8]>,
        row: usize,
        columns_out: &mut crate::search::cache::LeafColumnsBuilder,
        codes_out: &mut Vec<i8>,
    ) -> Result<crate::search::rabitq::CodeHeader> {
        use crate::api::{DataType, MAX_STRING_BYTES};

        let manifest = self.require_manifest()?;
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(ValueKind::LeafEntry, bytes)?;
        let id_len = usize::from(decoder.u16()?);
        if id_len == 0 || id_len > super::keys::MAX_RECORD_ID_BYTES {
            return Err(corrupt());
        }
        if decoder.take(id_len)? != expected_id {
            return Err(corrupt());
        }
        for (col_idx, field) in manifest.leaf_field_schemas().iter().enumerate() {
            match decoder.u8()? {
                0 if field.is_nullable() => columns_out.push_null(col_idx, row),
                1 if field.data_type() == DataType::Bool => {
                    columns_out.push_bool(col_idx, decoder.bool()?)?;
                }
                2 if field.data_type() == DataType::I64 => {
                    columns_out.push_i64(col_idx, decoder.i64()?)?;
                }
                3 if field.data_type() == DataType::F64 => {
                    columns_out.push_f64(col_idx, decoder.canonical_f64()?)?;
                }
                4 if field.data_type() == DataType::String => {
                    let raw = decoder.sized_slice(MAX_STRING_BYTES)?;
                    std::str::from_utf8(raw).map_err(|_| corrupt())?;
                    columns_out.push_str_bytes(col_idx, raw)?;
                }
                _ => return Err(corrupt()),
            }
        }
        let dimension = manifest.config().dimension();
        let expected_len =
            crate::search::rabitq::RaBitQ::encoded_len(dimension).map_err(|_| corrupt())?;
        if decoder.position().checked_add(expected_len) != Some(bytes.len()) {
            return Err(corrupt());
        }
        let payload = decoder.take(expected_len)?;
        let header = crate::search::rabitq::decode_into(payload, dimension, codes_out)?;
        decoder.finish()?;
        Ok(header)
    }

    fn require_manifest(self) -> Result<&'a IndexManifest> {
        self.manifest.ok_or_else(Error::invalid_argument)
    }
}

const fn value_kind_for_key(key: &LogicalKey) -> ValueKind {
    match key {
        LogicalKey::GraphDescriptor { .. } => ValueKind::GraphDescriptor,
        LogicalKey::GraphChunk { .. } => ValueKind::GraphChunk,
        LogicalKey::IndexIdAllocator => ValueKind::IndexIdAllocator,
        LogicalKey::IndexNameDirectory(_) => ValueKind::IndexNameEntry,
        LogicalKey::Manifest(_) => ValueKind::IndexManifest,
        LogicalKey::BuildState(_) => ValueKind::BuildState,
        LogicalKey::BuildWorkspace(_) => ValueKind::BuildWorkspace,
        LogicalKey::BuildUnit { .. } => ValueKind::BuildUnit,
        LogicalKey::Record { .. } => ValueKind::VectorRecord,
        LogicalKey::Location { .. } => ValueKind::RecordLocation,
        LogicalKey::Payload { .. } => ValueKind::OpaquePayload,
        LogicalKey::TreeManifest { .. } => ValueKind::TreeManifest,
        LogicalKey::Header { .. } => ValueKind::PartitionHeader,
        LogicalKey::Synopsis { .. } | LogicalKey::DrainSynopsis { .. } => {
            ValueKind::PartitionSynopsis
        }
        LogicalKey::DrainHeader { .. } => ValueKind::DrainHeader,
        LogicalKey::State { .. } => ValueKind::PartitionState,
        LogicalKey::Centroid { .. } => ValueKind::PartitionCentroid,
        LogicalKey::LeafEntry { .. } => ValueKind::LeafEntry,
        LogicalKey::ChildEntry { .. } => ValueKind::ChildEntry,
        LogicalKey::MaintenanceHint { .. } => ValueKind::MaintenanceHint,
    }
}

/// Rejects a decoded value whose embedded identity disagrees with the logical key that contains it.
fn validate_key_identity(
    key: &LogicalKey,
    value: &PersistentValue,
    manifest: Option<&IndexManifest>,
) -> Result<()> {
    if let (Some(expected), Some(actual)) = (manifest, key.index())
        && expected.logical_index_id() != actual
    {
        return Err(corrupt());
    }
    match (key, value) {
        (LogicalKey::Manifest(expected), PersistentValue::IndexManifest(actual))
            if *expected != actual.logical_index_id() =>
        {
            Err(corrupt())
        }
        (LogicalKey::Manifest(_), PersistentValue::IndexManifest(actual))
            if manifest.is_some_and(|expected| !expected.has_same_immutable_identity(actual)) =>
        {
            Err(corrupt())
        }
        (LogicalKey::Record { id, .. }, PersistentValue::VectorRecord(actual))
            if id != actual.record_id() =>
        {
            Err(corrupt())
        }
        (LogicalKey::LeafEntry { id, .. }, PersistentValue::LeafEntry(actual))
            if id != actual.record_id() =>
        {
            Err(corrupt())
        }
        (LogicalKey::ChildEntry { child, .. }, PersistentValue::ChildEntry(actual))
            if *child != actual.child() =>
        {
            Err(corrupt())
        }
        _ => Ok(()),
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod size_tests {
    use super::*;

    #[test]
    fn persistent_value_stays_compact_with_boxed_large_variants() {
        assert!(
            size_of::<PersistentValue>() <= 96,
            "PersistentValue grew to {} bytes",
            size_of::<PersistentValue>()
        );
    }

    #[test]
    fn raw_slice_decoders_accept_borrowed_slices_directly() {
        use crate::api::{DataType, FieldSchema, IndexConfig, Metric, Value};
        use crate::storage::test_support::{id, pk};

        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![
                FieldSchema::new("flag", DataType::Bool).unwrap(),
                FieldSchema::new("tag", DataType::String).unwrap(),
            ])
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [7; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);

        let record = VectorRecord::new(
            Bytes::from_static(b"rec-1"),
            [1.5_f32, -2.25_f32],
            [Value::Bool(true), Value::String("ok".to_owned())],
        );
        let encoded_rec = codec
            .encode(&PersistentValue::VectorRecord(record))
            .unwrap();
        let decoded_vec = codec
            .decode_vector_record_with(b"rec-1", encoded_rec.as_slice(), |raw| {
                Ok([
                    f32::from_le_bytes(raw[0..4].try_into().unwrap()),
                    f32::from_le_bytes(raw[4..8].try_into().unwrap()),
                ])
            })
            .unwrap();
        assert_eq!(decoded_vec, [1.5_f32, -2.25_f32]);

        let centroid = PartitionCentroid::with_dispersion([0.25_f32, 0.75_f32], 0.5).unwrap();
        let child = ChildEntry::from_centroid(pk(9), centroid);
        let encoded_child = codec.encode(&PersistentValue::ChildEntry(child)).unwrap();
        let mut centroid_out = Vec::with_capacity(2);
        let dispersion = codec
            .decode_child_entry_into(pk(9), encoded_child.as_slice(), &mut centroid_out)
            .unwrap();
        assert_eq!(centroid_out, [0.25_f32, 0.75_f32]);
        assert_eq!(dispersion, 0.5);

        let mut bad_child = encoded_child.clone();
        bad_child.push(0);
        let err = codec
            .decode_child_entry_into(pk(9), bad_child.as_slice(), &mut centroid_out)
            .unwrap_err();
        assert_eq!(err.kind(), crate::api::ErrorKind::Corruption);
        assert_eq!(centroid_out, [0.25_f32, 0.75_f32]);

        let code = crate::search::rabitq::RaBitQ::quantize(&[1.0_f32, 0.5_f32]).unwrap();
        let leaf = LeafEntry::new(
            Bytes::from_static(b"rec-1"),
            [Value::Bool(false), Value::String("leaf".to_owned())],
            code,
        );
        let encoded_leaf = codec.encode(&PersistentValue::LeafEntry(leaf)).unwrap();
        let mut columns =
            crate::search::cache::LeafColumnsBuilder::new(manifest.leaf_field_schemas(), 1);
        let mut codes = Vec::new();
        let header = codec
            .decode_leaf_entry_into(
                b"rec-1",
                encoded_leaf.as_slice(),
                0,
                &mut columns,
                &mut codes,
            )
            .unwrap();
        assert_eq!(codes.len(), 2);
        assert!(header.scale > 0.0);
    }
}
