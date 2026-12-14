//! Schema-directed source record encoding and serving projection for Bulk Build.

use std::io::Read;

use bytes::Bytes;

use crate::api::{
    Error, ErrorKind, IndexConfig, MAX_PAYLOAD_BYTES, MAX_RECORD_ID_BYTES, Record, Result, Value,
    validate_id,
};
use crate::storage::keys::TreeKey;

use super::data::{
    decode_fields, decode_vector, encode_fields, encode_typed_value, encode_vector,
    visit_typed_value_bytes,
};
use super::record::{decode_record_id, encode_opaque_payload_bytes, encode_record_id};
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

/// Exact encoded serving `VectorRecord` value length for a validated `Record`, without allocating.
pub(crate) fn encoded_vector_record_len(config: &IndexConfig, record: &Record) -> Result<usize> {
    // Tag byte (`0x04`) + vector (`dim * 4`) + encoded fields.
    let mut len = 1_usize.saturating_add(config.dimension().saturating_mul(4));
    for (schema, value) in config.fields().iter().zip(record.fields()) {
        visit_typed_value_bytes(schema.data_type(), schema.is_nullable(), value, |bytes| {
            len = len.saturating_add(bytes.len());
        })?;
    }
    Ok(len)
}

/// Estimated raw record byte footprint (ID + `VectorRecord` body + optional `OpaquePayload`)
/// for resident-mode memory sizing and sub-batching.
pub(crate) fn estimated_record_bytes(config: &IndexConfig, record: &Record) -> Result<usize> {
    let rec_len = encoded_vector_record_len(config, record)?;
    let pay_len = record.payload().map_or(0, |p| p.len().saturating_add(5));
    Ok(record
        .id()
        .len()
        .saturating_add(rec_len)
        .saturating_add(pay_len))
}

// Spill source frame layout:
// `[sized16<u8 record_id>][TAG_VECTOR_RECORD][vector][fields][has_payload][optional payload]`
// Placing `record_id` ahead of `[TAG_VECTOR_RECORD][vector][fields]` allows
// `peek_record_id` during sorted spill indexing without decoding the record.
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

/// Decodes one canonical spill frame written by [`encode`] back into its [`Record`];
/// malformed or noncanonical bytes are `Corruption`.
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
        let payload = decoder.sized_bytes(MAX_PAYLOAD_BYTES)?;
        record = record.with_payload(payload).map_err(|_| corrupt())?;
    }
    decoder.finish()?;
    Ok(record)
}

/// Reads only the leading `[u16 len][record_id]` prefix from a canonical spill frame.
pub(crate) fn peek_record_id(reader: &mut impl Read) -> Result<Bytes> {
    let mut len_buf = [0_u8; 2];
    reader
        .read_exact(&mut len_buf)
        .map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    let len = usize::from(u16::from_be_bytes(len_buf));
    if len == 0 || len > MAX_RECORD_ID_BYTES {
        return Err(corrupt());
    }
    let mut id = vec![0_u8; len];
    reader
        .read_exact(&mut id)
        .map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    let id = Bytes::from(id);
    validate_id(&id).map_err(|_| corrupt())?;
    Ok(id)
}

/// Validates one `Record` and encodes its canonical serving components directly
/// (`(TreeKey, leaf_fields_bytes, VectorRecord value, optional OpaquePayload value)`)
/// without an intermediate spill frame.
pub(crate) fn encode_serving_parts(
    manifest: &IndexManifest,
    record: &mut Record,
) -> Result<(TreeKey, Bytes, Bytes, Option<Bytes>)> {
    let config = manifest.config();
    record.validate(config.dimension(), config.fields())?;
    let tree_key = project_tree_key(manifest, record.fields())?;

    let mut rec_enc = Encoder::raw();
    rec_enc.u8(TAG_VECTOR_RECORD);
    encode_vector(&mut rec_enc, config.dimension(), record.vector())?;
    let fields_start = rec_enc.len();
    encode_fields(&mut rec_enc, config.fields(), record.fields())?;
    let rec_vec = rec_enc.finish()?;

    // Match `LeafEntry::encoded_fields_slice`: canonical non-Tree-Key typed values
    // without a count prefix (0 bytes on pure-vector / Tree-Key-only indexes).
    let fields_bytes = if manifest.leaf_field_schemas().is_empty() {
        Bytes::new()
    } else if config.tree_key_fields().is_empty() {
        Bytes::copy_from_slice(&rec_vec[fields_start..])
    } else {
        let encoded = encode_leaf_row_fields(manifest, record.fields())?;
        Bytes::copy_from_slice(&encoded[1..])
    };
    let record_bytes = Bytes::from(rec_vec);

    let payload_bytes = if let Some(raw_payload) = record.payload() {
        let mut enc = Encoder::new(ValueKind::OpaquePayload);
        encode_opaque_payload_bytes(&mut enc, raw_payload)?;
        Some(Bytes::from(enc.finish()?))
    } else {
        None
    };

    Ok((tree_key, fields_bytes, record_bytes, payload_bytes))
}

/// Encodes a record's non-Tree-Key fields for Bulk Build scratch rows.
///
/// Scratch rows already carry the Record ID and Tree Key, so only the leaf projection that
/// `LeafEntry` emission consumes is stored: the `LeafEntry`-tagged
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
