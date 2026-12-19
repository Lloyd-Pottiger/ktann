//! Persistent Vector Record ownership values.

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, MAX_FIELDS, PartitionKey, Result, TreeId, Value};

use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::tree_key::tree_key_hash_bytes;

use super::data::{
    decode_field_scalar, decode_fields, decode_vector, encode_fields, encode_vector,
    validate_fields,
};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};
use super::{MAX_PAYLOAD_BYTES, TAG_OPAQUE_PAYLOAD, TAG_RECORD_LOCATION, TAG_VECTOR_RECORD};

/// A persistent Vector Record body, excluding its key-carried Record ID and
/// separately stored payload.
#[derive(Clone, PartialEq)]
pub struct VectorRecord {
    vector: Box<[f32]>,
    fields: Box<[Value]>,
}

impl VectorRecord {
    /// Creates a Vector Record body.
    #[must_use]
    pub fn new(vector: impl Into<Box<[f32]>>, fields: impl Into<Box<[Value]>>) -> Self {
        Self {
            vector: vector.into(),
            fields: fields.into(),
        }
    }

    /// Returns the original vector.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn vector(&self) -> &[f32] {
        &self.vector
    }

    /// Returns the positional typed fields.
    #[must_use]
    pub fn fields(&self) -> &[Value] {
        &self.fields
    }

    /// Consumes the record body and returns its owned parts.
    #[must_use]
    pub fn into_parts(self) -> (Box<[f32]>, Box<[Value]>) {
        (self.vector, self.fields)
    }

    /// Encodes this Vector Record into canonical framed wire bytes for `manifest`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_VECTOR_RECORD);
        encode_vector_record_parts(&mut encoder, manifest, &self.vector, &self.fields)?;
        encoder.finish()
    }

    /// Encodes a canonical `VectorRecord` directly from borrowed slices without
    /// allocating an intermediate owned [`VectorRecord`].
    pub(crate) fn encode_parts(
        manifest: &IndexManifest,
        vector: &[f32],
        fields: &[Value],
    ) -> Result<Bytes> {
        let mut encoder = Encoder::new(TAG_VECTOR_RECORD);
        encode_vector_record_parts(&mut encoder, manifest, vector, fields)?;
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Widens the canonical encoded vector prefix of a `VectorRecord` produced
    /// by [`Self::encode_parts`] into `dst` (matching `manifest.config().dimension()`),
    /// keeping wire framing offsets encapsulated inside `storage::values`.
    pub(crate) fn decode_encoded_vector_into(
        manifest: &IndexManifest,
        encoded: &[u8],
        dst: &mut [f32],
    ) -> Result<()> {
        let config = manifest.config();
        let dim = config.dimension();
        if dst.len() != dim {
            return Err(Error::invalid_argument());
        }
        let mut decoder = Decoder::framed(TAG_VECTOR_RECORD, encoded)?;
        let byte_count = config
            .vector_precision()
            .encoded_vector_bytes(dim)
            .ok_or_else(Error::corruption)?;
        let raw_vec = decoder.take(byte_count)?;
        match config.vector_precision() {
            crate::api::VectorPrecision::F32 => {
                for (out, &bytes) in dst.iter_mut().zip(raw_vec.as_chunks::<4>().0) {
                    *out = f32::from_le_bytes(bytes);
                }
            }
            crate::api::VectorPrecision::F16 => {
                for (out, &bytes) in dst.iter_mut().zip(raw_vec.as_chunks::<2>().0) {
                    *out = super::wire::f16_bits_to_f32_finite(u16::from_le_bytes(bytes));
                }
            }
        }
        Ok(())
    }

    /// Decodes a canonical framed `VectorRecord` for `manifest`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_VECTOR_RECORD, bytes.as_ref())?;
        let vector = decode_vector(
            &mut decoder,
            manifest.config().vector_precision(),
            manifest.config().dimension(),
        )?;
        let fields = decode_fields(&mut decoder, manifest.config().fields())?;
        decoder.finish()?;
        Ok(Self::new(vector, fields))
    }

    /// Validates a canonical `VectorRecord` frame, vector byte length, trailing
    /// filter fields, and exact byte exhaustion over a borrowed slice, then
    /// invokes `f` on the raw little-endian vector byte slice.
    pub(crate) fn decode_with<R>(
        manifest: &IndexManifest,
        bytes: impl AsRef<[u8]>,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(TAG_VECTOR_RECORD, bytes)?;
        let byte_count = manifest
            .config()
            .vector_precision()
            .encoded_vector_bytes(manifest.config().dimension())
            .ok_or_else(Error::corruption)?;
        let vec_start = decoder.position();
        let _ = decoder.take(byte_count)?;
        let vec_end = decoder.position();
        validate_fields(&mut decoder, manifest.config().fields())?;
        decoder.finish()?;
        f(&bytes[vec_start..vec_end])
    }

    /// Validates a canonical `VectorRecord` value in place without allocating
    /// `Box<[f32]>` or `Box<[Value]>`, writing canonical non-Tree-Key leaf
    /// field bytes into `leaf_fields_out` and projected Tree Key bytes into
    /// `tree_key_out`.
    pub(crate) fn validate_and_project(
        manifest: &IndexManifest,
        bytes: &[u8],
        leaf_fields_out: &mut Encoder,
        tree_key_out: &mut Vec<u8>,
    ) -> Result<std::result::Result<[u8; 32], ()>> {
        let mut decoder = Decoder::framed(TAG_VECTOR_RECORD, bytes)?;
        let projected = validate_and_project_vector_record(
            &mut decoder,
            bytes,
            manifest,
            leaf_fields_out,
            tree_key_out,
        )?;
        decoder.finish()?;
        Ok(projected)
    }
}

impl fmt::Debug for VectorRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("VectorRecord([REDACTED])")
    }
}

/// A separately stored Opaque Payload, including an existing empty payload.
#[derive(Clone, Eq, PartialEq)]
pub struct OpaquePayload(Bytes);

impl OpaquePayload {
    /// Creates a bounded Opaque Payload.
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(bytes: Bytes) -> Result<Self> {
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(Self(bytes))
    }

    /// Returns the opaque bytes.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn as_bytes(&self) -> &Bytes {
        &self.0
    }

    /// Consumes the payload and returns its opaque bytes.
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.0
    }

    /// Encodes this Opaque Payload into canonical framed wire bytes.
    #[cfg(any(test, feature = "test-support"))]
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_OPAQUE_PAYLOAD);
        encoder.sized_bytes(self.as_bytes(), MAX_PAYLOAD_BYTES)?;
        encoder.finish()
    }

    /// Encodes a canonical `OpaquePayload` directly from a borrowed byte slice.
    pub(crate) fn encode_bytes(payload: &[u8]) -> Result<Bytes> {
        let mut encoder = Encoder::new(TAG_OPAQUE_PAYLOAD);
        encoder.sized_bytes(payload, MAX_PAYLOAD_BYTES)?;
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Decodes a canonical framed `OpaquePayload` from raw wire bytes, copying
    /// the payload out of backend slabs.
    pub fn decode(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_OPAQUE_PAYLOAD, bytes.as_ref())?;
        let slice = decoder.sized_slice(MAX_PAYLOAD_BYTES)?;
        let payload = Self(Bytes::copy_from_slice(slice));
        decoder.finish()?;
        Ok(payload)
    }

    /// Validates a canonical `OpaquePayload` wire frame in place without
    /// copying its payload bytes.
    pub(crate) fn validate(bytes: &[u8]) -> Result<()> {
        let mut decoder = Decoder::framed(TAG_OPAQUE_PAYLOAD, bytes)?;
        let _ = decoder.sized_slice(MAX_PAYLOAD_BYTES)?;
        decoder.finish()
    }
}

impl fmt::Debug for OpaquePayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("OpaquePayload([REDACTED])")
    }
}

/// Byte length of an encoded `OpaquePayload` value ahead of its raw bytes
/// (`1 tag + 4 u32 length BE`).
pub(crate) const OPAQUE_PAYLOAD_HEADER_LEN: usize = 1 + 4;

/// Exact encoded byte length of every `RecordLocation` value
/// (`1 tag + 8 tree_id BE + 8 leaf PartitionKey BE`).
pub(super) const RECORD_LOCATION_ENCODED_LEN: usize = 1 + 8 + 8;

/// The authoritative tree and leaf membership of a Vector Record.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RecordLocation {
    tree_id: TreeId,
    leaf: PartitionKey,
}

impl RecordLocation {
    /// Creates a Record Location.
    #[must_use]
    pub const fn new(tree_id: TreeId, leaf: PartitionKey) -> Self {
        Self { tree_id, leaf }
    }

    /// Returns the immutable Tree ID.
    #[must_use]
    pub const fn tree_id(self) -> TreeId {
        self.tree_id
    }

    /// Returns the authoritative Leaf Partition.
    #[must_use]
    pub const fn leaf(self) -> PartitionKey {
        self.leaf
    }

    /// Consumes the location and returns its Tree ID and leaf Partition Key.
    #[must_use]
    pub const fn into_parts(self) -> (TreeId, PartitionKey) {
        (self.tree_id, self.leaf)
    }

    /// Encodes this Record Location into its canonical 17-byte framed wire value.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut encoder = Encoder::new(TAG_RECORD_LOCATION);
        encoder.u64(self.tree_id.get());
        encoder.u64(self.leaf.get());
        encoder.into_bytes()
    }

    /// Decodes a canonical framed `RecordLocation` and validates its `TreeId`
    /// against `manifest`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_RECORD_LOCATION, bytes.as_ref())?;
        let tree_id = decoder.tree_id()?;
        let leaf = decoder.partition_key()?;
        decoder.finish()?;
        if !manifest.allows_tree_id(tree_id) {
            return Err(Error::corruption());
        }
        Ok(Self::new(tree_id, leaf))
    }
}

pub(super) fn encode_record_id(encoder: &mut Encoder, record_id: &[u8]) -> Result<()> {
    if record_id.is_empty() || record_id.len() > MAX_RECORD_ID_BYTES {
        return Err(Error::invalid_argument());
    }
    encoder.sized_u16_bytes(record_id)
}

pub(super) fn decode_record_id(decoder: &mut Decoder) -> Result<Bytes> {
    let record_id = decoder.sized_u16_bytes(MAX_RECORD_ID_BYTES)?;
    if record_id.is_empty() {
        return Err(Error::corruption());
    }
    Ok(record_id)
}

fn encode_vector_record_parts(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    vector: &[f32],
    fields: &[Value],
) -> Result<()> {
    encode_vector(
        encoder,
        manifest.config().vector_precision(),
        manifest.config().dimension(),
        vector,
    )?;
    encode_fields(encoder, manifest.config().fields(), fields)
}

/// Validates a canonical `VectorRecord` body in place without allocating
/// `Box<[f32]>` or `Box<[Value]>`, writing its canonical non-Tree-Key leaf
/// field bytes into `leaf_fields_out` and its projected Tree Key bytes into
/// `tree_key_out`.
///
/// Returns `Ok(Ok(tree_key_hash))` when both wire validation and projection
/// succeed, `Ok(Err(()))` when the wire bytes are canonical but Tree Key
/// projection fails (e.g., encoded Tree Key exceeds `MAX_TREE_KEY_BYTES`), and
/// `Err(Corruption)` when the wire bytes are malformed.
pub(super) fn validate_and_project_vector_record(
    decoder: &mut Decoder<&[u8]>,
    bytes: &[u8],
    manifest: &IndexManifest,
    leaf_fields_out: &mut Encoder,
    tree_key_out: &mut Vec<u8>,
) -> Result<std::result::Result<[u8; 32], ()>> {
    decoder.validate_canonical_vector(
        manifest.config().vector_precision(),
        manifest.config().dimension(),
    )?;
    leaf_fields_out.clear();
    tree_key_out.clear();

    let tk_ordinals = manifest.tree_key_ordinals();
    let tk_fields = manifest.config().tree_key_fields();
    let mut tk_spans = [(0_usize, 0_usize); MAX_FIELDS];
    for (schema_idx, field) in manifest.config().fields().iter().enumerate() {
        let start = decoder.position();
        let _ = decode_field_scalar(decoder, field.data_type(), field.is_nullable())?;
        let end = decoder.position();
        if let Some(ord) = tk_ordinals[schema_idx] {
            tk_spans[usize::from(ord.get()) - 1] = (start, end);
        } else {
            leaf_fields_out.bytes(&bytes[start..end]);
        }
    }
    if decoder.remaining() != 0 {
        return Err(Error::corruption());
    }

    for (tk_idx, field_id) in tk_fields.iter().enumerate() {
        let (start, end) = tk_spans[tk_idx];
        let field = &manifest.config().fields()[usize::from(field_id.0)];
        let mut field_dec = Decoder::raw(&bytes[start..end])?;
        let Some(scalar) =
            decode_field_scalar(&mut field_dec, field.data_type(), field.is_nullable())?
        else {
            return Ok(Err(()));
        };
        TreeKey::push_scalar(scalar, tree_key_out);
    }
    if tree_key_out.len() > MAX_TREE_KEY_BYTES {
        return Ok(Err(()));
    }
    Ok(Ok(tree_key_hash_bytes(tree_key_out)))
}
