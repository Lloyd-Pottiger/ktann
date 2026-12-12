//! Schema-directed source records, before a Logical Index identity is allocated.

use bytes::Bytes;

use crate::api::{Error, IndexConfig, MAX_PAYLOAD_BYTES, Record, Result, Value, validate_id};
use crate::storage::keys::TreeKey;

use super::data::{
    decode_fields, decode_vector, decode_vector_into, encode_fields, encode_typed_value,
    encode_vector, validate_fields, validate_vector, visit_typed_value_bytes,
};
use super::record::{OpaquePayload, decode_record_id, encode_opaque_payload, encode_record_id};
use super::wire::{Decoder, Encoder};
use super::{IndexManifest, TAG_VECTOR_RECORD, ValueKind, corrupt};

/// Projects the canonical `TreeKey` from positional `fields` using checked indexing.
pub(crate) fn project_tree_key(manifest: &IndexManifest, fields: &[Value]) -> Result<TreeKey> {
    let config = manifest.config();
    if config.tree_key_fields().is_empty() {
        return TreeKey::encode(&[], &[]);
    }
    let (types, count) = manifest.tree_key_types();
    let mut values = Vec::with_capacity(count);
    for field_id in config.tree_key_fields() {
        let val = fields
            .get(usize::from(field_id.0))
            .ok_or_else(Error::invalid_argument)?;
        values.push(val.clone());
    }
    TreeKey::encode(&types[..count], &values)
}

// Segment frame layout:
// `[sized16<u8 record_id>][TAG_VECTOR_RECORD][vector][fields][has_payload][optional payload]`
// Placing `record_id` ahead of `[TAG_VECTOR_RECORD][vector][fields]` allows
// `split_serving_bytes` to slice the serving `LogicalKey::Record` value body
// zero-copy directly from the segment buffer.
pub(crate) fn encode(config: &IndexConfig, record: &mut Record) -> Result<Vec<u8>> {
    record.validate(config.dimension(), config.fields())?;
    let mut encoder = Encoder::raw();
    encode_record_id(&mut encoder, record.id())?;
    encoder.u8(TAG_VECTOR_RECORD);
    encode_vector(&mut encoder, config.dimension(), record.vector())?;
    encode_fields(&mut encoder, config.fields(), record.fields())?;
    encoder.bool(record.payload().is_some());
    if let Some(payload) = record.payload() {
        encoder.sized_bytes(payload, MAX_PAYLOAD_BYTES)?;
    }
    encoder.finish()
}

pub(crate) fn decode(config: &IndexConfig, bytes: Bytes) -> Result<Record> {
    let mut decoder = Decoder::raw(bytes)?;
    let id = decode_record_id(&mut decoder)?;
    if decoder.u8()? != TAG_VECTOR_RECORD {
        return Err(corrupt());
    }
    let vector = decode_vector(&mut decoder, config.dimension())?;
    let fields = decode_fields(&mut decoder, config.fields())?;
    let mut record = Record::new(id, vector, fields).map_err(|_| corrupt())?;
    if decoder.bool()? {
        record = record
            .with_payload(decoder.sized_bytes(MAX_PAYLOAD_BYTES)?)
            .map_err(|_| corrupt())?;
    }
    decoder.finish()?;
    Ok(record)
}

/// Decodes a canonical source frame into caller-reused `vector_out` without allocating
/// per-record `Box<[f32]>` buffers or pinning the raw frame buffer via `Bytes::slice`.
pub(crate) fn decode_into_buf(
    config: &IndexConfig,
    bytes: Bytes,
    vector_out: &mut [f32],
) -> Result<(Bytes, Box<[Value]>, Option<usize>)> {
    let mut decoder = Decoder::raw(bytes)?;
    let id_view = decode_record_id(&mut decoder)?;
    validate_id(&id_view).map_err(|_| corrupt())?;
    let id = Bytes::copy_from_slice(&id_view);
    if decoder.u8()? != TAG_VECTOR_RECORD {
        return Err(corrupt());
    }
    decode_vector_into(&mut decoder, config.dimension(), vector_out)?;
    let fields = decode_fields(&mut decoder, config.fields())?;
    let payload_len = if decoder.bool()? {
        Some(decoder.sized_bytes(MAX_PAYLOAD_BYTES)?.len())
    } else {
        None
    };
    decoder.finish()?;
    Ok((id, fields, payload_len))
}

/// Validates a canonical source frame in place, extracts its canonical `TreeKey` and canonical
/// field-projection bytes, and slices out the persistent `VectorRecord` wire body (plus optional
/// encoded `OpaquePayload`) without pinning large payload tails.
pub(crate) fn split_serving_bytes(
    manifest: &IndexManifest,
    bytes: Bytes,
) -> Result<(Bytes, TreeKey, Bytes, Bytes, Option<Bytes>)> {
    let config = manifest.config();
    let mut decoder = Decoder::raw(bytes.clone())?;
    let id_view = decode_record_id(&mut decoder)?;
    validate_id(&id_view).map_err(|_| corrupt())?;
    let id = Bytes::copy_from_slice(&id_view);
    let vec_record_start = decoder.position();
    if decoder.u8()? != TAG_VECTOR_RECORD {
        return Err(corrupt());
    }
    validate_vector(&mut decoder, config.dimension())?;
    let fields_start = decoder.position();
    let (tree_key, decoded_fields) = if config.tree_key_fields().is_empty() {
        validate_fields(&mut decoder, config.fields())?;
        (TreeKey::encode(&[], &[]).map_err(|_| corrupt())?, None)
    } else {
        let fields = decode_fields(&mut decoder, config.fields())?;
        let tk = project_tree_key(manifest, &fields).map_err(|_| corrupt())?;
        (tk, Some(fields))
    };
    let vec_record_end = decoder.position();
    // Match `LeafEntry::encoded_fields_slice`: canonical non-Tree-Key typed
    // values without a count prefix (0 bytes on pure-vector / Tree-Key-only indexes).
    let fields_bytes = if manifest.leaf_field_schemas().is_empty() {
        Bytes::new()
    } else if let Some(fields) = decoded_fields {
        let leaf_fields = manifest
            .project_leaf_fields(&fields)
            .map_err(|_| corrupt())?;
        let mut enc = Encoder::new(ValueKind::LeafEntry);
        encode_fields(&mut enc, manifest.leaf_field_schemas(), &leaf_fields)
            .map_err(|_| corrupt())?;
        let encoded = enc.finish().map_err(|_| corrupt())?;
        Bytes::copy_from_slice(&encoded[1..])
    } else {
        // Zero Tree Key fields: `VectorRecord` fields are already uncounted `[TypedValue...]`.
        Bytes::copy_from_slice(&bytes[fields_start..vec_record_end])
    };
    let record_bytes = if bytes.len().saturating_sub(vec_record_end) > 64 {
        Bytes::copy_from_slice(&bytes[vec_record_start..vec_record_end])
    } else {
        bytes.slice(vec_record_start..vec_record_end)
    };
    let payload_bytes = if decoder.bool()? {
        let raw_payload = decoder.sized_bytes(MAX_PAYLOAD_BYTES)?;
        let payload = OpaquePayload::new(raw_payload).map_err(|_| corrupt())?;
        let mut enc = Encoder::new(ValueKind::OpaquePayload);
        encode_opaque_payload(&mut enc, &payload)?;
        Some(Bytes::from(enc.finish()?))
    } else {
        None
    };
    decoder.finish()?;
    Ok((id, tree_key, fields_bytes, record_bytes, payload_bytes))
}

/// Encodes a record's non-Tree-Key fields for Bulk Build scratch rows.
///
/// Scratch rows already carry the Record ID and Tree Key, so only the leaf projection that
/// `LeafEntry` and `PartitionSynopsis` emission consume is stored: the `LeafEntry`-tagged
/// canonical [`encode_fields`] body over the leaf field schemas. Callers skip this on schemas
/// without non-Tree-Key fields.
pub(crate) fn encode_leaf_row_fields(
    manifest: &IndexManifest,
    fields: &[Value],
) -> Result<Vec<u8>> {
    let schemas = manifest.leaf_field_schemas();
    if fields.len() != manifest.config().fields().len() {
        return Err(Error::invalid_argument());
    }
    let mut encoder = Encoder::new(ValueKind::LeafEntry);
    for (&field_idx, schema) in manifest.leaf_field_indices().iter().zip(schemas) {
        encode_typed_value(
            &mut encoder,
            schema.data_type(),
            schema.is_nullable(),
            &fields[field_idx],
        )?;
    }
    encoder.finish()
}

/// Exact byte length that [`encode_leaf_row_fields`] emits, without allocating.
pub(crate) fn encoded_leaf_row_fields_len(
    manifest: &IndexManifest,
    fields: &[Value],
) -> Result<usize> {
    let schemas = manifest.leaf_field_schemas();
    if fields.len() != manifest.config().fields().len() {
        return Err(Error::invalid_argument());
    }
    let mut len = 1_usize; // `ValueKind::LeafEntry` tag byte.
    for (&field_idx, schema) in manifest.leaf_field_indices().iter().zip(schemas) {
        visit_typed_value_bytes(
            schema.data_type(),
            schema.is_nullable(),
            &fields[field_idx],
            |bytes| {
                len = len.saturating_add(bytes.len());
            },
        )?;
    }
    Ok(len)
}

/// Decodes the typed leaf fields written by [`encode_leaf_row_fields`].
pub(crate) fn decode_leaf_row_fields(
    manifest: &IndexManifest,
    bytes: Bytes,
) -> Result<Box<[Value]>> {
    let mut decoder = Decoder::framed(ValueKind::LeafEntry, bytes)?;
    let fields = decode_fields(&mut decoder, manifest.leaf_field_schemas())?;
    decoder.finish()?;
    Ok(fields)
}
