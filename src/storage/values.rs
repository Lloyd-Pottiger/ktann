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
//! dimension, schema, and Tree Key definition. Adapters own backend physical
//! prefixes. See `docs/design/storage.md` section 6 for the authoritative value
//! wire layout and type tags.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, Result, Value};

use super::keys::LogicalKey;

mod authority;
mod build;
mod data;
mod entry;
mod manifest;
mod record;
pub(crate) mod source;
pub(crate) mod wire;
pub(crate) use authority::{
    CHILD_DELTA_INLINE_MAX_BYTES, ChildDeltaParts, child_code_digest, child_entries_digest,
    child_entry_digest_from_raw,
};
#[doc(inline)]
pub use authority::{
    CHILD_DELTA_WINDOW, ChildDelta, KeyAllocator, LeafCounter, LeafCounterDelta, LeafHeader,
    PartitionCentroid, PartitionHeader, PartitionState, PartitionTransition, StoredHeader,
    TreeManifest, TreeReverse, child_entry_digest,
};
#[doc(inline)]
pub use build::{BuildState, UnitAttempt};
pub(crate) use data::TypedScalarRef;
#[cfg(test)]
pub(crate) use data::canonical_f64;
#[doc(inline)]
pub use entry::{ChildEntry, LeafCenterValue, LeafEntry};
#[doc(inline)]
pub use manifest::{IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry};
pub(crate) use manifest::{decode_index_manifest, encode_index_manifest};
pub(crate) use record::OPAQUE_PAYLOAD_HEADER_LEN;
#[doc(inline)]
pub use record::{OpaquePayload, RecordLocation, VectorRecord};

use wire::{Decoder, Encoder};

/// The maximum encoded Opaque Payload size.
pub const MAX_PAYLOAD_BYTES: usize = crate::api::MAX_PAYLOAD_BYTES;

/// Exact encoded byte length of a `LeafCounter` value.
pub(crate) const LEAF_COUNTER_ENCODED_LEN: usize = authority::LEAF_COUNTER_ENCODED_LEN;

/// Maximum encoded byte length of any internal `PartitionHeader` value.
pub(crate) const MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN: usize =
    authority::MAX_INTERNAL_PARTITION_HEADER_ENCODED_LEN;

/// Encoded byte length of an empty `ChildDelta` value.
pub(crate) const EMPTY_CHILD_DELTA_ENCODED_LEN: usize = authority::EMPTY_CHILD_DELTA_ENCODED_LEN;

/// Encoded byte length each listed child adds to a `ChildDelta` value.
pub(crate) const CHILD_DELTA_CHILD_ENCODED_LEN: usize = authority::CHILD_DELTA_CHILD_ENCODED_LEN;

/// Exact encoded byte length of every `RecordLocation` value.
pub(crate) const RECORD_LOCATION_ENCODED_LEN: usize = record::RECORD_LOCATION_ENCODED_LEN;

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
const TAG_CHILD_ENTRY: u8 = 0x09;
const TAG_LEAF_ENTRY: u8 = 0x0a;
const TAG_LEAF_CENTER: u8 = 0x0c;
const TAG_BUILD_STATE: u8 = 0x0d;
// Unassigned type tags fail closed as `Corruption`.
const TAG_CHILD_DELTA: u8 = 0x15;
const TAG_LEAF_COUNTER: u8 = 0x16;
const TAG_KEY_ALLOCATOR: u8 = 0x17;
const TAG_TREE_REVERSE: u8 = 0x18;
const TAG_UNIT_ATTEMPT: u8 = 0x19;

/// The persistent value family expected at a logical key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ValueKind {
    /// Bulk Build claimed epoch, `map_epoch`, Shard Map binding, unit count, and `total_items`.
    BuildState,
    /// The namespace Logical Index ID allocator.
    IndexIdAllocator,
    /// An Index Name to Logical Index ID mapping.
    IndexNameEntry,
    /// An Index Manifest.
    IndexManifest,
    /// A Tree Manifest.
    TreeManifest,
    /// An immutable `TreeId -> TreeKey` reverse binding (`0x04 / [tree_id]`).
    TreeReverse,
    /// A Vector Record body.
    VectorRecord,
    /// An Opaque Payload.
    OpaquePayload,
    /// A Record Location.
    RecordLocation,
    /// A Partition Header.
    PartitionHeader,
    /// A leaf's commutative entry count and cache epoch.
    LeafCounter,
    /// The index-scoped monotonic `TreeId` / `PartitionKey` allocator high-water mark.
    KeyAllocator,
    /// A Child Entry envelope.
    ChildEntry,
    /// A committed internal membership delta for one cache epoch.
    ChildDelta,
    /// A Leaf Entry envelope.
    LeafEntry,
    /// A leaf's immutable encoding center.
    LeafCenter,
    /// An empty persistent Structure Maintenance hint marker.
    MaintenanceHint,
    /// The monotonic current attempt counter of one Bulk Build Unit.
    UnitAttempt,
}

impl ValueKind {
    const fn tag(self) -> Option<u8> {
        match self {
            Self::BuildState => Some(TAG_BUILD_STATE),
            Self::IndexIdAllocator => Some(TAG_INDEX_ID_ALLOCATOR),
            Self::IndexNameEntry => Some(TAG_INDEX_NAME_ENTRY),
            Self::IndexManifest => Some(TAG_INDEX_MANIFEST),
            Self::TreeManifest => Some(TAG_TREE_MANIFEST),
            Self::TreeReverse => Some(TAG_TREE_REVERSE),
            Self::VectorRecord => Some(TAG_VECTOR_RECORD),
            Self::OpaquePayload => Some(TAG_OPAQUE_PAYLOAD),
            Self::RecordLocation => Some(TAG_RECORD_LOCATION),
            Self::PartitionHeader => Some(TAG_PARTITION_HEADER),
            Self::LeafCounter => Some(TAG_LEAF_COUNTER),
            Self::KeyAllocator => Some(TAG_KEY_ALLOCATOR),
            Self::ChildEntry => Some(TAG_CHILD_ENTRY),
            Self::ChildDelta => Some(TAG_CHILD_DELTA),
            Self::LeafEntry => Some(TAG_LEAF_ENTRY),
            Self::LeafCenter => Some(TAG_LEAF_CENTER),
            // Maintenance hints encode as a 0-byte empty payload with no tag byte.
            Self::MaintenanceHint => None,
            Self::UnitAttempt => Some(TAG_UNIT_ATTEMPT),
        }
    }
}

/// A typed value in the Persistent Format.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PersistentValue {
    /// Bulk Build claimed epoch, `map_epoch`, Shard Map binding, unit count, and `total_items`.
    BuildState(Box<BuildState>),
    /// The namespace Logical Index ID allocator.
    IndexIdAllocator(IndexIdAllocator),
    /// An Index Name directory mapping.
    IndexNameEntry(IndexNameEntry),
    /// An Index Manifest.
    IndexManifest(Box<IndexManifest>),
    /// A Tree Manifest.
    TreeManifest(TreeManifest),
    /// An immutable `TreeId -> TreeKey` reverse binding.
    TreeReverse(TreeReverse),
    /// A Vector Record body.
    VectorRecord(VectorRecord),
    /// An Opaque Payload.
    OpaquePayload(OpaquePayload),
    /// A Record Location.
    RecordLocation(RecordLocation),
    /// A Partition Header.
    PartitionHeader(StoredHeader),
    /// A leaf's commutative entry count and cache epoch.
    LeafCounter(LeafCounter),
    /// The index-scoped monotonic `TreeId` / `PartitionKey` allocator high-water mark.
    KeyAllocator(KeyAllocator),
    /// A Child Entry envelope.
    ChildEntry(ChildEntry),
    /// A committed internal membership delta for one cache epoch.
    ChildDelta(ChildDelta),
    /// A Leaf Entry envelope.
    LeafEntry(LeafEntry),
    /// A leaf's immutable encoding center.
    LeafCenter(LeafCenterValue),
    /// An empty persistent Structure Maintenance hint marker (0-byte wire value).
    MaintenanceHint,
    /// The monotonic current attempt counter of one Bulk Build Unit.
    UnitAttempt(UnitAttempt),
}

impl PersistentValue {
    /// Returns this value's persistent family.
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::BuildState(_) => ValueKind::BuildState,
            Self::IndexIdAllocator(_) => ValueKind::IndexIdAllocator,
            Self::IndexNameEntry(_) => ValueKind::IndexNameEntry,
            Self::IndexManifest(_) => ValueKind::IndexManifest,
            Self::TreeManifest(_) => ValueKind::TreeManifest,
            Self::TreeReverse(_) => ValueKind::TreeReverse,
            Self::VectorRecord(_) => ValueKind::VectorRecord,
            Self::OpaquePayload(_) => ValueKind::OpaquePayload,
            Self::RecordLocation(_) => ValueKind::RecordLocation,
            Self::PartitionHeader(_) => ValueKind::PartitionHeader,
            Self::LeafCounter(_) => ValueKind::LeafCounter,
            Self::KeyAllocator(_) => ValueKind::KeyAllocator,
            Self::ChildEntry(_) => ValueKind::ChildEntry,
            Self::ChildDelta(_) => ValueKind::ChildDelta,
            Self::LeafEntry(_) => ValueKind::LeafEntry,
            Self::LeafCenter(_) => ValueKind::LeafCenter,
            Self::MaintenanceHint => ValueKind::MaintenanceHint,
            Self::UnitAttempt(_) => ValueKind::UnitAttempt,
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
expect_variant!(expect_tree_reverse, TreeReverse, TreeReverse);
expect_variant!(expect_key_allocator, KeyAllocator, KeyAllocator);
expect_variant!(expect_location, RecordLocation, RecordLocation);
expect_variant!(expect_stored_header, PartitionHeader, StoredHeader);
expect_variant!(expect_leaf_counter, LeafCounter, LeafCounter);
expect_variant!(expect_child_entry, ChildEntry, ChildEntry);
expect_variant!(expect_leaf_center, LeafCenter, LeafCenterValue);
expect_variant!(expect_unit_attempt, UnitAttempt, UnitAttempt);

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
            PersistentValue::BuildState(value) => build::encode(&mut encoder, value)?,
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
            PersistentValue::TreeReverse(value) => {
                authority::encode_tree_reverse(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::VectorRecord(value) => {
                record::encode_vector_record(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::OpaquePayload(value) => {
                self.require_manifest()?;
                record::encode_opaque_payload(&mut encoder, value)?;
            }
            PersistentValue::RecordLocation(value) => {
                self.require_manifest()?;
                record::encode_record_location(&mut encoder, *value);
            }
            PersistentValue::PartitionHeader(value) => {
                self.require_manifest()?;
                authority::encode_partition_header(&mut encoder, *value)?;
            }
            PersistentValue::LeafCounter(value) => {
                self.require_manifest()?;
                authority::encode_leaf_counter(&mut encoder, *value);
            }
            PersistentValue::KeyAllocator(value) => {
                authority::encode_key_allocator(&mut encoder, *value);
            }
            PersistentValue::ChildEntry(value) => {
                entry::encode_child_entry(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::ChildDelta(value) => {
                authority::encode_child_delta(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::LeafEntry(value) => {
                entry::encode_leaf_entry(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::LeafCenter(value) => {
                entry::encode_leaf_center(&mut encoder, self.require_manifest()?, value)?;
            }
            PersistentValue::MaintenanceHint => {
                unreachable!("MaintenanceHint returns early before constructing Encoder");
            }
            PersistentValue::UnitAttempt(value) => {
                build::encode_unit_attempt(&mut encoder, *value);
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

    /// Encodes a canonical `VectorRecord` directly from borrowed slices without
    /// allocating an intermediate owned [`VectorRecord`].
    pub(crate) fn encode_vector_record_parts(
        self,
        vector: &[f32],
        fields: &[Value],
    ) -> Result<Bytes> {
        let manifest = self.require_manifest()?;
        let mut encoder = Encoder::new(ValueKind::VectorRecord);
        record::encode_vector_record_parts(&mut encoder, manifest, vector, fields)?;
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Encodes a canonical `OpaquePayload` directly from a borrowed byte slice
    /// without wrapping an intermediate [`OpaquePayload`].
    pub(crate) fn encode_opaque_payload_bytes(self, payload: &[u8]) -> Result<Bytes> {
        self.require_manifest()?;
        let mut encoder = Encoder::new(ValueKind::OpaquePayload);
        record::encode_opaque_payload_bytes(&mut encoder, payload)?;
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Encodes a canonical `LeafEntry` directly from borrowed slices and
    /// already-validated RaBitQ bytes without allocating an intermediate
    /// [`LeafEntry`].
    pub(crate) fn encode_leaf_entry_parts(
        self,
        leaf_fields: &[Value],
        rabitq: &crate::search::rabitq::ValidatedRaBitQ,
    ) -> Result<Bytes> {
        let manifest = self.require_manifest()?;
        let mut encoder = Encoder::new(ValueKind::LeafEntry);
        entry::encode_leaf_entry_parts(&mut encoder, manifest, leaf_fields, rabitq)?;
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Encodes the canonical non-Tree-Key field bytes of a Leaf Entry, exactly
    /// as [`LeafEntry::encoded_fields_slice`] returns them from a stored entry.
    pub(crate) fn encode_leaf_fields(self, leaf_fields: &[Value]) -> Result<Vec<u8>> {
        let manifest = self.require_manifest()?;
        let mut encoder = Encoder::raw();
        entry::encode_fields_only(&mut encoder, manifest, leaf_fields)?;
        encoder.finish()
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
        let mut decoder = Decoder::framed(expected, bytes)?;
        let value = match expected {
            ValueKind::BuildState => {
                PersistentValue::BuildState(Box::new(build::decode(&mut decoder)?))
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
            ValueKind::TreeReverse => PersistentValue::TreeReverse(authority::decode_tree_reverse(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::VectorRecord => PersistentValue::VectorRecord(record::decode_vector_record(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::OpaquePayload => {
                self.require_manifest()?;
                PersistentValue::OpaquePayload(record::decode_opaque_payload(&mut decoder)?)
            }
            ValueKind::RecordLocation => {
                self.require_manifest()?;
                PersistentValue::RecordLocation(record::decode_record_location(&mut decoder)?)
            }
            ValueKind::PartitionHeader => {
                self.require_manifest()?;
                PersistentValue::PartitionHeader(authority::decode_partition_header(&mut decoder)?)
            }
            ValueKind::LeafCounter => {
                self.require_manifest()?;
                PersistentValue::LeafCounter(authority::decode_leaf_counter(&mut decoder)?)
            }
            ValueKind::KeyAllocator => {
                PersistentValue::KeyAllocator(authority::decode_key_allocator(&mut decoder)?)
            }
            ValueKind::ChildEntry => PersistentValue::ChildEntry(entry::decode_child_entry(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::ChildDelta => PersistentValue::ChildDelta(authority::decode_child_delta(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::LeafEntry => PersistentValue::LeafEntry(entry::decode_leaf_entry(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::LeafCenter => PersistentValue::LeafCenter(entry::decode_leaf_center(
                &mut decoder,
                self.require_manifest()?,
            )?),
            ValueKind::MaintenanceHint => {
                unreachable!("MaintenanceHint returns early before constructing Decoder");
            }
            ValueKind::UnitAttempt => {
                PersistentValue::UnitAttempt(build::decode_unit_attempt(&mut decoder)?)
            }
        };
        decoder.finish()?;
        validate_key_identity(key, &value, self.manifest)?;
        Ok(value)
    }

    /// Validates a canonical `LeafEntry` value frame, non-Tree-Key typed fields,
    /// canonical center-relative sign code, and exact byte exhaustion
    /// without allocating `Box<[Value]>`, `String`, or `ValidatedRaBitQ` buffers.
    pub(crate) fn validate_leaf_entry(self, bytes: impl AsRef<[u8]>) -> Result<()> {
        let manifest = self.require_manifest()?;
        let mut decoder = Decoder::framed(ValueKind::LeafEntry, bytes.as_ref())?;
        data::validate_fields(&mut decoder, manifest.leaf_field_schemas())?;
        let dimension = manifest.config().dimension();
        let expected_len = crate::search::rabitq::encoded_len(dimension).map_err(|_| corrupt())?;
        let rabitq = decoder.take(expected_len)?;
        crate::search::rabitq::validate(rabitq, dimension)?;
        decoder.finish()
    }

    /// Decodes a canonical `RecordLocation` directly from raw value bytes
    /// without constructing [`LogicalKey`] or [`PersistentValue`] wrappers.
    pub(crate) fn decode_record_location(self, bytes: Bytes) -> Result<RecordLocation> {
        let manifest = self.require_manifest()?;
        let mut decoder = Decoder::framed(ValueKind::RecordLocation, bytes)?;
        let location = record::decode_record_location(&mut decoder)?;
        decoder.finish()?;
        if !manifest.allows_tree_id(location.tree_id()) {
            return Err(corrupt());
        }
        Ok(location)
    }

    /// Validates a canonical `VectorRecord` frame, vector byte length, trailing
    /// filter fields, and exact byte exhaustion over a borrowed slice, then
    /// invokes `f` on the raw little-endian `f32` vector byte slice.
    pub(crate) fn decode_vector_record_with<R>(
        self,
        bytes: impl AsRef<[u8]>,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let manifest = self.require_manifest()?;
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(ValueKind::VectorRecord, bytes)?;
        let byte_count = manifest
            .config()
            .dimension()
            .checked_mul(4)
            .ok_or_else(corrupt)?;
        let vec_start = decoder.position();
        let _ = decoder.take(byte_count)?;
        let vec_end = decoder.position();
        data::validate_fields(&mut decoder, manifest.config().fields())?;
        decoder.finish()?;
        f(&bytes[vec_start..vec_end])
    }

    /// Decodes a canonical `I8` `ChildEntry` from a borrowed slice by appending
    /// its validated signed centroid codes directly into `codes_out`, validating
    /// its frame, canonical code, canonical dispersion, and exact byte
    /// exhaustion. Returns `(scale, code_norm_squared, dispersion)` and leaves
    /// `codes_out` unchanged on error.
    pub(crate) fn decode_child_entry_i8_into(
        self,
        bytes: impl AsRef<[u8]>,
        codes_out: &mut Vec<i8>,
    ) -> Result<(f32, u32, f64)> {
        self.decode_child_entry_code_into(
            bytes.as_ref(),
            crate::search::rabitq::CentroidFormat::I8,
            codes_out,
            crate::search::rabitq::decode_i8_code_into,
        )
    }

    /// Decodes a canonical `U4` `ChildEntry` from a borrowed slice by appending
    /// its validated packed nibble bytes directly into `packed_out`, validating
    /// dimension eligibility (`D > 256`), frame, canonical code, canonical
    /// dispersion, and exact byte exhaustion. Returns
    /// `(scale, code_norm_squared, dispersion)` and leaves `packed_out`
    /// unchanged on error.
    pub(crate) fn decode_child_entry_u4_into(
        self,
        bytes: impl AsRef<[u8]>,
        packed_out: &mut Vec<u8>,
    ) -> Result<(f32, u32, f64)> {
        self.decode_child_entry_code_into(
            bytes.as_ref(),
            crate::search::rabitq::CentroidFormat::U4,
            packed_out,
            crate::search::rabitq::decode_u4_code_into,
        )
    }

    /// Shared fail-closed `ChildEntry` decoder validating format eligibility,
    /// frame, canonical centroid code payload, canonical dispersion, and exact
    /// byte exhaustion, rolling back `out` on any error.
    fn decode_child_entry_code_into<T>(
        self,
        bytes: &[u8],
        format: crate::search::rabitq::CentroidFormat,
        out: &mut Vec<T>,
        decode_code: impl FnOnce(&[u8], usize, &mut Vec<T>) -> Result<(f32, u32)>,
    ) -> Result<(f32, u32, f64)> {
        let manifest = self.require_manifest()?;
        let dim = manifest.config().dimension();
        if !format.is_valid_for_dimension(dim) {
            return Err(corrupt());
        }
        let start = out.len();
        let mut decoder = Decoder::framed(ValueKind::ChildEntry, bytes)?;
        let result = (|| {
            let code_len =
                crate::search::rabitq::centroid_encoded_len(dim, format).map_err(|_| corrupt())?;
            let (scale, norm) =
                decode_code(decoder.take(code_len)?, dim, out).map_err(|_| corrupt())?;
            let dispersion = decoder.canonical_f64()?;
            if !(0.0..=1.0).contains(&dispersion) {
                return Err(corrupt());
            }
            decoder.finish()?;
            Ok((scale, norm, dispersion))
        })();
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Decodes a canonical `LeafEntry` from a borrowed slice directly into
    /// columnar non-Tree-Key buffers (`columns_out`) and FastScan code blocks
    /// (`codes_out`) in a single fused pass, validating its frame, non-Tree-Key
    /// typed fields, canonical sign-code payload, and exact byte exhaustion
    /// without allocating intermediate `LeafEntry`, `Value`, or `String`
    /// buffers.
    pub(crate) fn decode_leaf_entry_into(
        self,
        bytes: impl AsRef<[u8]>,
        row: usize,
        columns_out: &mut crate::search::cache::LeafColumnsBuilder,
        codes_out: &mut crate::search::rabitq::SignBlocksBuilder,
    ) -> Result<()> {
        let manifest = self.require_manifest()?;
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(ValueKind::LeafEntry, bytes)?;
        for (col_idx, field) in manifest.leaf_field_schemas().iter().enumerate() {
            match data::decode_field_scalar(&mut decoder, field.data_type(), field.is_nullable())? {
                None => columns_out.push_null(col_idx, row),
                Some(TypedScalarRef::Bool(v)) => columns_out.push_bool(col_idx, v)?,
                Some(TypedScalarRef::I64(v)) => columns_out.push_i64(col_idx, v)?,
                Some(TypedScalarRef::F64(v)) => columns_out.push_f64(col_idx, v)?,
                Some(TypedScalarRef::Str(v)) => {
                    columns_out.push_str_bytes(col_idx, v.as_bytes())?
                }
            }
        }
        let dimension = manifest.config().dimension();
        let expected_len = crate::search::rabitq::encoded_len(dimension).map_err(|_| corrupt())?;
        if decoder.position().checked_add(expected_len) != Some(bytes.len()) {
            return Err(corrupt());
        }
        let payload = decoder.take(expected_len)?;
        codes_out.push(payload)?;
        decoder.finish()
    }

    /// Decodes a canonical `LeafCenter` value read from a leaf-body range.
    pub(crate) fn decode_leaf_center(
        self,
        bytes: Bytes,
    ) -> Result<crate::search::rabitq::LeafCenter> {
        let manifest = self.require_manifest()?;
        let mut decoder = Decoder::framed(ValueKind::LeafCenter, bytes)?;
        let value = entry::decode_leaf_center(&mut decoder, manifest)?;
        decoder.finish()?;
        Ok(value.into_center())
    }

    /// Validates a canonical `VectorRecord` key scope and value bytes in place
    /// without allocating `Box<[f32]>` or `Box<[Value]>`, writing canonical
    /// non-Tree-Key leaf field bytes into `leaf_fields_out` and projected Tree
    /// Key bytes into `tree_key_out`.
    ///
    /// Returns `Ok(Ok(tree_key_hash))` when both wire validation and projection
    /// succeed, `Ok(Err(()))` when the record is canonically encoded but its
    /// projected `TreeKey` exceeds `MAX_TREE_KEY_BYTES`, and `Err(Corruption)`
    /// on key-scope or wire-encoding corruption.
    pub(crate) fn validate_and_project_vector_record(
        self,
        key: &LogicalKey,
        bytes: &[u8],
        leaf_fields_out: &mut Encoder,
        tree_key_out: &mut Vec<u8>,
    ) -> Result<std::result::Result<[u8; 32], ()>> {
        let manifest = self.require_manifest()?;
        if value_kind_for_key(key) != ValueKind::VectorRecord {
            return Err(corrupt());
        }
        validate_key_scope(key, manifest)?;
        let mut decoder = Decoder::framed(ValueKind::VectorRecord, bytes)?;
        let projected = record::validate_and_project_vector_record(
            &mut decoder,
            bytes,
            manifest,
            leaf_fields_out,
            tree_key_out,
        )?;
        decoder.finish()?;
        Ok(projected)
    }

    /// Validates a canonical `OpaquePayload` key scope and wire framing in place
    /// without copying its payload bytes.
    pub(crate) fn validate_opaque_payload(self, key: &LogicalKey, bytes: &[u8]) -> Result<()> {
        let manifest = self.require_manifest()?;
        if value_kind_for_key(key) != ValueKind::OpaquePayload {
            return Err(corrupt());
        }
        validate_key_scope(key, manifest)?;
        let mut decoder = Decoder::framed(ValueKind::OpaquePayload, bytes)?;
        record::validate_opaque_payload(&mut decoder)?;
        decoder.finish()
    }

    /// Validates a canonical `LeafEntry` key scope, value frame, non-Tree-Key
    /// typed fields, canonical RaBitQ code, and exact byte exhaustion in place
    /// without allocating, returning the raw encoded non-Tree-Key fields slice.
    pub(crate) fn validate_leaf_entry_fields<'b>(
        self,
        key: &LogicalKey,
        bytes: &'b [u8],
    ) -> Result<&'b [u8]> {
        let manifest = self.require_manifest()?;
        if value_kind_for_key(key) != ValueKind::LeafEntry {
            return Err(corrupt());
        }
        validate_key_scope(key, manifest)?;
        let mut decoder = Decoder::framed(ValueKind::LeafEntry, bytes)?;
        let fields_start = decoder.position();
        data::validate_fields(&mut decoder, manifest.leaf_field_schemas())?;
        let fields_end = decoder.position();
        let dimension = manifest.config().dimension();
        let expected_len = crate::search::rabitq::encoded_len(dimension).map_err(|_| corrupt())?;
        let rabitq = decoder.take(expected_len)?;
        crate::search::rabitq::validate(rabitq, dimension)?;
        decoder.finish()?;
        Ok(&bytes[fields_start..fields_end])
    }

    /// Validates a canonical `ChildEntry` key scope, value frame, centroid code,
    /// canonical dispersion, and exact byte exhaustion using reusable `scratch`
    /// buffers, returning its persistent [`CentroidFormat`].
    pub(crate) fn validate_child_entry_format(
        self,
        key: &LogicalKey,
        bytes: &[u8],
        scratch: &mut ChildEntryScratch,
    ) -> Result<crate::search::rabitq::CentroidFormat> {
        use crate::search::rabitq::{self, CentroidFormat};

        let manifest = self.require_manifest()?;
        if value_kind_for_key(key) != ValueKind::ChildEntry {
            return Err(corrupt());
        }
        validate_key_scope(key, manifest)?;
        let mut decoder = Decoder::framed(ValueKind::ChildEntry, bytes)?;
        let dim = manifest.config().dimension();
        let i8_len = rabitq::centroid_encoded_len(dim, CentroidFormat::I8)
            .map_err(|_| corrupt())?
            .checked_add(8)
            .ok_or_else(corrupt)?;
        let remaining = decoder.remaining();
        let format = if remaining == i8_len {
            CentroidFormat::I8
        } else if CentroidFormat::U4.is_valid_for_dimension(dim) {
            let u4_len = rabitq::centroid_encoded_len(dim, CentroidFormat::U4)
                .map_err(|_| corrupt())?
                .checked_add(8)
                .ok_or_else(corrupt)?;
            if remaining == u4_len {
                CentroidFormat::U4
            } else {
                return Err(corrupt());
            }
        } else {
            return Err(corrupt());
        };
        let code_len = rabitq::centroid_encoded_len(dim, format).map_err(|_| corrupt())?;
        let code_bytes = decoder.take(code_len)?;
        match format {
            CentroidFormat::I8 => {
                scratch.i8_codes.clear();
                rabitq::decode_i8_code_into(code_bytes, dim, &mut scratch.i8_codes)
                    .map_err(|_| corrupt())?;
            }
            CentroidFormat::U4 => {
                scratch.u4_packed.clear();
                rabitq::decode_u4_code_into(code_bytes, dim, &mut scratch.u4_packed)
                    .map_err(|_| corrupt())?;
            }
        }
        let dispersion = decoder.canonical_f64()?;
        if !(0.0..=1.0).contains(&dispersion) {
            return Err(corrupt());
        }
        decoder.finish()?;
        Ok(format)
    }

    fn require_manifest(self) -> Result<&'a IndexManifest> {
        self.manifest.ok_or_else(Error::invalid_argument)
    }
}

/// Reusable scratch buffers for zero-per-entry-allocation streaming `ChildEntry`
/// validation.
#[derive(Default)]
pub(crate) struct ChildEntryScratch {
    i8_codes: Vec<i8>,
    u4_packed: Vec<u8>,
}

/// Rejects a logical key whose index ID or Tree ID falls outside `manifest`.
fn validate_key_scope(key: &LogicalKey, manifest: &IndexManifest) -> Result<()> {
    if key
        .index()
        .is_some_and(|actual| manifest.logical_index_id() != actual)
    {
        return Err(corrupt());
    }
    if key
        .tree_id()
        .is_some_and(|tree_id| !manifest.allows_tree_id(tree_id))
    {
        return Err(corrupt());
    }
    Ok(())
}

const fn value_kind_for_key(key: &LogicalKey) -> ValueKind {
    match key {
        LogicalKey::IndexIdAllocator => ValueKind::IndexIdAllocator,
        LogicalKey::IndexNameDirectory(_) => ValueKind::IndexNameEntry,
        LogicalKey::Manifest(_) => ValueKind::IndexManifest,
        LogicalKey::BuildState(_) => ValueKind::BuildState,
        LogicalKey::KeyAllocator(_) => ValueKind::KeyAllocator,
        LogicalKey::Record { .. } => ValueKind::VectorRecord,
        LogicalKey::Location { .. } => ValueKind::RecordLocation,
        LogicalKey::Payload { .. } => ValueKind::OpaquePayload,
        LogicalKey::TreeManifest { .. } => ValueKind::TreeManifest,
        LogicalKey::TreeReverse { .. } => ValueKind::TreeReverse,
        LogicalKey::Header { .. } => ValueKind::PartitionHeader,
        LogicalKey::LeafCounter { .. } => ValueKind::LeafCounter,
        LogicalKey::LeafEntry { .. } => ValueKind::LeafEntry,
        LogicalKey::LeafCenter { .. } => ValueKind::LeafCenter,
        LogicalKey::ChildEntry { .. } => ValueKind::ChildEntry,
        LogicalKey::ChildDelta { .. } => ValueKind::ChildDelta,
        LogicalKey::MaintenanceHint { .. } => ValueKind::MaintenanceHint,
        LogicalKey::UnitAttempt { .. } => ValueKind::UnitAttempt,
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
    if let Some(expected) = manifest {
        if let Some(tree_id) = key.tree_id()
            && !expected.allows_tree_id(tree_id)
        {
            return Err(corrupt());
        }
        match value {
            PersistentValue::TreeManifest(tm) if !expected.allows_tree_id(tm.tree_id()) => {
                return Err(corrupt());
            }
            PersistentValue::RecordLocation(loc) if !expected.allows_tree_id(loc.tree_id()) => {
                return Err(corrupt());
            }
            _ => {}
        }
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
        (LogicalKey::Header { partition, .. }, PersistentValue::PartitionHeader(actual)) => {
            actual.validate_for_partition(*partition)
        }
        _ => Ok(()),
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

const _: () = assert!(size_of::<PersistentValue>() <= 96);

#[cfg(test)]
mod codec_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_slice_decoders_accept_borrowed_slices_directly() {
        use crate::api::{DataType, FieldSchema, IndexConfig, Metric, Value};
        use crate::storage::test_support::id;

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
            [1.5_f32, -2.25_f32],
            [Value::Bool(true), Value::String("ok".to_owned())],
        );
        let encoded_rec = codec
            .encode(&PersistentValue::VectorRecord(record))
            .unwrap();
        let decoded_vec = codec
            .decode_vector_record_with(encoded_rec.as_slice(), |raw| {
                Ok([
                    f32::from_le_bytes(raw[0..4].try_into().unwrap()),
                    f32::from_le_bytes(raw[4..8].try_into().unwrap()),
                ])
            })
            .unwrap();
        assert_eq!(decoded_vec, [1.5_f32, -2.25_f32]);

        let centroid = PartitionCentroid::with_dispersion(&[0.25_f32, 0.75_f32], 0.5).unwrap();
        let child = ChildEntry::from_centroid(centroid);
        let encoded_child = codec.encode(&PersistentValue::ChildEntry(child)).unwrap();
        let mut centroid_out = Vec::with_capacity(2);
        let (scale, code_norm, dispersion) = codec
            .decode_child_entry_i8_into(encoded_child.as_slice(), &mut centroid_out)
            .unwrap();
        assert_eq!(centroid_out, [42_i8, 127]);
        assert_eq!(code_norm, 42 * 42 + 127 * 127);
        assert!((f64::from(scale) * 127.0 - 0.75).abs() < 1e-3);
        assert_eq!(dispersion, 0.5);

        let mut bad_child = encoded_child.clone();
        bad_child.push(0);
        let err = codec
            .decode_child_entry_i8_into(bad_child.as_slice(), &mut centroid_out)
            .unwrap_err();
        assert_eq!(err.kind(), crate::api::ErrorKind::Corruption);
        assert_eq!(centroid_out, [42_i8, 127]);

        let code = crate::search::rabitq::ValidatedRaBitQ::encode_origin(&[1.0_f32, 0.5_f32])
            .map(crate::search::rabitq::ValidatedRaBitQ::into_bytes)
            .unwrap();
        let leaf = LeafEntry::new([Value::Bool(false), Value::String("leaf".to_owned())], code);
        let encoded_leaf = codec.encode(&PersistentValue::LeafEntry(leaf)).unwrap();
        let mut columns =
            crate::search::cache::LeafColumnsBuilder::new(manifest.leaf_field_schemas(), 1);
        let mut codes = crate::search::rabitq::SignBlocksBuilder::new(2, 1);
        codec
            .decode_leaf_entry_into(encoded_leaf.as_slice(), 0, &mut columns, &mut codes)
            .unwrap();
        let codes = codes.finish();
        assert_eq!(codes.len(), 1);
        assert_eq!(codes.row(0).len(), 2);
        assert!(codes.block(0).factors.residual_norm[0] > 0.0);

        // The zero-alloc validator matches full decode and fails closed on corruption.
        codec.validate_leaf_entry(encoded_leaf.as_slice()).unwrap();
        let mut bad_leaf = encoded_leaf.clone();
        *bad_leaf.last_mut().unwrap() = (-128_i8) as u8;
        assert_eq!(
            codec
                .validate_leaf_entry(bad_leaf.as_slice())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn streaming_verify_validators_match_decode_and_project_reordered_tree_keys() {
        use crate::api::{
            DataType, FieldId, FieldSchema, IndexConfig, Metric, PartitionKey, TreeId, Value,
        };
        use crate::search::rabitq::{CentroidFormat, ValidatedRaBitQ};
        use crate::storage::keys::{TreeKey, tree_key_hash};
        use crate::storage::test_support::id;

        // Schema has 3 fields; Tree Key uses [2, 0] (reordered) leaving [1] as leaf field.
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![
                FieldSchema::new("a", DataType::I64).unwrap(),
                FieldSchema::new("b", DataType::String).unwrap().nullable(),
                FieldSchema::new("c", DataType::Bool).unwrap(),
            ])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(2), FieldId(0)])
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [9; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);

        let rec_fields = [
            Value::I64(-42),
            Value::String("leaf-val".to_owned()),
            Value::Bool(true),
        ];
        let encoded_rec = codec
            .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                [1.0_f32, -2.0_f32],
                rec_fields.clone(),
            )))
            .unwrap();
        let rec_key = LogicalKey::Record {
            index: id(1),
            id: Bytes::from_static(b"r1"),
        };
        let mut leaf_enc = Encoder::raw();
        let mut tk_buf = Vec::new();
        let tk_hash = codec
            .validate_and_project_vector_record(&rec_key, &encoded_rec, &mut leaf_enc, &mut tk_buf)
            .unwrap()
            .unwrap();
        let expected_tk = TreeKey::encode(
            &[DataType::Bool, DataType::I64],
            &[Value::Bool(true), Value::I64(-42)],
        )
        .unwrap();
        assert_eq!(tk_hash, tree_key_hash(&expected_tk));
        let expected_leaf_fields = codec
            .encode_leaf_fields(&[Value::String("leaf-val".to_owned())])
            .unwrap();
        assert_eq!(leaf_enc.as_bytes(), expected_leaf_fields.as_slice());

        // Rejects -0.0 vector component and wrong index ID.
        let mut neg_zero_rec = encoded_rec.clone();
        neg_zero_rec[1..5].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        assert_eq!(
            codec
                .validate_and_project_vector_record(
                    &rec_key,
                    &neg_zero_rec,
                    &mut leaf_enc,
                    &mut tk_buf
                )
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let wrong_index_key = LogicalKey::Record {
            index: id(2),
            id: Bytes::from_static(b"r1"),
        };
        assert_eq!(
            codec
                .validate_and_project_vector_record(
                    &wrong_index_key,
                    &encoded_rec,
                    &mut leaf_enc,
                    &mut tk_buf
                )
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // OpaquePayload in-place validation.
        let pay_key = LogicalKey::Payload {
            index: id(1),
            id: Bytes::from_static(b"r1"),
        };
        let encoded_pay = codec
            .encode(&PersistentValue::OpaquePayload(
                OpaquePayload::new(Bytes::from_static(b"hello")).unwrap(),
            ))
            .unwrap();
        codec
            .validate_opaque_payload(&pay_key, &encoded_pay)
            .unwrap();
        let mut bad_pay = encoded_pay.clone();
        bad_pay.push(0);
        assert_eq!(
            codec
                .validate_opaque_payload(&pay_key, &bad_pay)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // LeafEntry in-place validation returns exact non-Tree-Key fields slice.
        let rabitq = ValidatedRaBitQ::encode_origin(&[1.0_f32, 2.0_f32])
            .unwrap()
            .into_bytes();
        let encoded_leaf = codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                [Value::String("leaf-val".to_owned())],
                rabitq,
            )))
            .unwrap();
        let leaf_key = LogicalKey::LeafEntry {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: PartitionKey::INITIAL_ROOT,
            id: Bytes::from_static(b"r1"),
        };
        let fields_slice = codec
            .validate_leaf_entry_fields(&leaf_key, &encoded_leaf)
            .unwrap();
        assert_eq!(fields_slice, expected_leaf_fields.as_slice());

        // ChildEntry streaming format validation + zero-tree-key tree_id scope check.
        let centroid = PartitionCentroid::with_dispersion(&[0.5_f32, -0.5_f32], 0.25).unwrap();
        let encoded_child = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                centroid,
            )))
            .unwrap();
        let child_key = LogicalKey::ChildEntry {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: PartitionKey::INITIAL_ROOT,
            child: PartitionKey::new(2).unwrap(),
        };
        let mut scratch = ChildEntryScratch::default();
        assert_eq!(
            codec
                .validate_child_entry_format(&child_key, &encoded_child, &mut scratch)
                .unwrap(),
            CentroidFormat::I8
        );

        // Zero-tree-key index rejects TreeId != 1 on LeafEntry and ChildEntry.
        let zero_tk_manifest = IndexManifest::new(
            IndexLifecycle::Active,
            id(1),
            IndexConfig::new(2, Metric::L2).unwrap(),
            [9; 32],
        )
        .unwrap();
        let zero_codec = ValueCodec::for_index(&zero_tk_manifest);
        let bad_tree_child = LogicalKey::ChildEntry {
            index: id(1),
            tree_id: TreeId::new(2).unwrap(),
            partition: PartitionKey::INITIAL_ROOT,
            child: PartitionKey::new(2).unwrap(),
        };
        assert_eq!(
            zero_codec
                .validate_child_entry_format(&bad_tree_child, &encoded_child, &mut scratch)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
