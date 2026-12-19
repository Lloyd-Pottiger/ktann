//! Persistent Vector Record ownership values.

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, MAX_FIELDS, PartitionKey, Result, TreeId, Value};

use crate::storage::keys::{MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::tree_key::tree_key_hash_bytes;

use super::MAX_PAYLOAD_BYTES;
use super::data::{
    decode_field_scalar, decode_fields, decode_vector, encode_fields, encode_vector,
};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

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
    #[must_use]
    pub const fn as_bytes(&self) -> &Bytes {
        &self.0
    }

    /// Consumes the payload and returns its opaque bytes.
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.0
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

pub(super) fn encode_vector_record(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    record: &VectorRecord,
) -> Result<()> {
    encode_vector_record_parts(encoder, manifest, &record.vector, &record.fields)
}

pub(super) fn encode_vector_record_parts(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    vector: &[f32],
    fields: &[Value],
) -> Result<()> {
    encode_vector(encoder, manifest.config().dimension(), vector)?;
    encode_fields(encoder, manifest.config().fields(), fields)
}

pub(super) fn decode_vector_record(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<VectorRecord> {
    let vector = decode_vector(decoder, manifest.config().dimension())?;
    let fields = decode_fields(decoder, manifest.config().fields())?;
    Ok(VectorRecord::new(vector, fields))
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
    decoder.validate_canonical_f32s(manifest.config().dimension())?;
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

pub(super) fn validate_opaque_payload<B: AsRef<[u8]>>(decoder: &mut Decoder<B>) -> Result<()> {
    let _ = decoder.sized_slice(MAX_PAYLOAD_BYTES)?;
    Ok(())
}

pub(super) fn encode_opaque_payload(encoder: &mut Encoder, payload: &OpaquePayload) -> Result<()> {
    encode_opaque_payload_bytes(encoder, payload.as_bytes())
}

pub(super) fn encode_opaque_payload_bytes(encoder: &mut Encoder, payload: &[u8]) -> Result<()> {
    encoder.sized_bytes(payload, MAX_PAYLOAD_BYTES)
}

pub(super) fn decode_opaque_payload(decoder: &mut Decoder) -> Result<OpaquePayload> {
    // Copy out of the decoder buffer so callers retaining a returned payload
    // cannot pin a larger backend batch slab; `sized_bytes` enforces the bound.
    let bytes = decoder.sized_bytes(MAX_PAYLOAD_BYTES)?;
    Ok(OpaquePayload(Bytes::copy_from_slice(&bytes)))
}

pub(super) fn encode_record_location(encoder: &mut Encoder, location: RecordLocation) {
    encoder.u64(location.tree_id.get());
    encoder.u64(location.leaf.get());
}

pub(super) fn decode_record_location(decoder: &mut Decoder) -> Result<RecordLocation> {
    let tree_id = decoder.tree_id()?;
    let leaf = decoder.partition_key()?;
    Ok(RecordLocation::new(tree_id, leaf))
}
