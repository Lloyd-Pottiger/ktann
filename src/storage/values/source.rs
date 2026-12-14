//! Schema-directed source record encoding and serving projection for Bulk Build.

use std::io::Read;

use bytes::Bytes;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{
    Error, ErrorKind, IndexConfig, MAX_PAYLOAD_BYTES, MAX_RECORD_ID_BYTES, Record, Result, Value,
    validate_id,
};
use crate::storage::keys::TreeKey;

use super::data::{
    decode_fields, encode_fields, encode_typed_value, encode_vector, validate_fields,
    validate_vector, visit_typed_value_bytes,
};
use super::record::{
    OpaquePayload, decode_record_id, encode_opaque_payload, encode_opaque_payload_bytes,
    encode_record_id,
};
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
// Placing `record_id` ahead of `[TAG_VECTOR_RECORD][vector][fields]` allows both
// `peek_record_id` during sorted spill indexing and zero-copy `split_serving_bytes`
// slicing of the serving `LogicalKey::Record` value body directly from the spill buffer.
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

/// Fingerprints a validated (finite) caller vector as `xxh3_64` over its canonical
/// persistent `VectorRecord` bytes (little-endian `f32` bits with `-0.0` stored as
/// `+0.0`), equal to [`record_vector_fingerprint`] of the record's encoded value.
///
/// Bulk Build binds it into both membership digests so a vector that changed between
/// the Scatter pass (which codes the Leaf Entry) and the record pass (which writes the
/// `VectorRecord`) fails publication conservation.
pub(crate) fn vector_fingerprint(vector: &[f32]) -> u64 {
    let mut hasher = Xxh3::new();
    let mut buf = [0_u8; 256];
    for chunk in vector.chunks(buf.len() / 4) {
        for (dst, &component) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            let bits = if component == 0.0 {
                0
            } else {
                component.to_bits()
            };
            *dst = bits.to_le_bytes();
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    hasher.digest()
}

/// Fingerprints the vector of an encoded `VectorRecord` value (`record_bytes` from
/// [`encode_serving_parts`] or [`split_serving_bytes`]); see [`vector_fingerprint`].
pub(crate) fn record_vector_fingerprint(dimension: usize, record_bytes: &[u8]) -> Result<u64> {
    let end = dimension
        .checked_mul(4)
        .and_then(|len| len.checked_add(1))
        .ok_or_else(corrupt)?;
    let vector = record_bytes.get(1..end).ok_or_else(corrupt)?;
    Ok(xxh3_64(vector))
}

/// Validates a canonical source spill frame in place, extracts its canonical `TreeKey` and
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{IndexConfig, Metric};
    use crate::storage::test_support::test_manifest;

    /// The Scatter-side fingerprint of a caller vector equals the record-pass
    /// fingerprint of its encoded `VectorRecord`, including `-0.0` canonicalization,
    /// and differs once any component changes.
    #[test]
    fn vector_fingerprint_matches_encoded_record_bytes() {
        let dim = 130;
        let manifest = test_manifest(1, IndexConfig::new(dim, Metric::L2).unwrap(), [0; 32]);
        let mut vector: Vec<f32> = (0..dim).map(|i| i as f32 * 0.25 - 3.0).collect();
        vector[7] = -0.0;
        let mut record =
            Record::new(Bytes::from_static(b"id"), vector.clone(), Vec::new()).unwrap();
        let (_, _, record_bytes, _) = encode_serving_parts(&manifest, &mut record).unwrap();
        let fingerprint = record_vector_fingerprint(dim, &record_bytes).unwrap();
        assert_eq!(vector_fingerprint(&vector), fingerprint);
        vector[7] = 0.0;
        assert_eq!(vector_fingerprint(&vector), fingerprint);
        vector[dim - 1] += 1.0;
        assert_ne!(vector_fingerprint(&vector), fingerprint);
        assert_eq!(
            record_vector_fingerprint(dim + 1, &record_bytes)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
