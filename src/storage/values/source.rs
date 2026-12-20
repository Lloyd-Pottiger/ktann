//! Schema-directed source record encoding and serving projection for Bulk Build.

use std::io::Read;

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use crate::api::{
    Error, ErrorKind, IndexConfig, MAX_PAYLOAD_BYTES, MAX_RECORD_ID_BYTES, Record, Result, Value,
    validate_id,
};
use crate::storage::keys::TreeKey;

use super::data::{
    encode_fields, encode_typed_value, encode_vector, validate_fields, visit_typed_value_bytes,
};
use super::record::{OPAQUE_PAYLOAD_HEADER_LEN, decode_record_id, encode_record_id};
use super::wire::{Decoder, Encoder, visit_canonical_vector_le_bytes};
use super::{
    IndexManifest, MAX_VALUE_BYTES, TAG_LEAF_ENTRY, TAG_OPAQUE_PAYLOAD, TAG_VECTOR_RECORD,
};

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
    // Tag byte (`TAG_VECTOR_RECORD`) + vector (`dim * element_bytes`) + encoded fields.
    let vector_bytes = config
        .vector_precision()
        .encoded_vector_bytes(config.dimension())
        .unwrap_or(usize::MAX);
    let mut len = 1_usize.saturating_add(vector_bytes);
    for (schema, value) in config.fields().iter().zip(record.fields()) {
        visit_typed_value_bytes(schema.data_type(), schema.is_nullable(), value, |bytes| {
            len = len.saturating_add(bytes.len());
        })?;
    }
    Ok(len)
}

/// Converts a serving `VectorRecord` wire length into the corresponding
/// in-memory `Record` body estimate (`Record::vector` always holds `Arc<[f32]>`
/// in RAM regardless of `VectorPrecision`).
pub(crate) const fn resident_record_body_bytes(
    config: &IndexConfig,
    encoded_rec_len: usize,
) -> usize {
    let extra_ram_per_dim =
        size_of::<f32>().saturating_sub(config.vector_precision().element_bytes());
    encoded_rec_len.saturating_add(config.dimension().saturating_mul(extra_ram_per_dim))
}

/// Estimated in-memory raw record byte footprint (ID + in-memory `Arc<[f32]>`
/// vector & fields + optional `OpaquePayload`) for resident-mode memory sizing
/// and scatter chunking.
pub(crate) fn estimated_record_bytes(config: &IndexConfig, record: &Record) -> Result<usize> {
    let rec_len = resident_record_body_bytes(config, encoded_vector_record_len(config, record)?);
    let pay_len = record
        .payload()
        .map_or(0, |p| p.len().saturating_add(OPAQUE_PAYLOAD_HEADER_LEN));
    Ok(record
        .id()
        .len()
        .saturating_add(rec_len)
        .saturating_add(pay_len))
}

/// A validated record's canonical serving bytes, as `EmitRecords` writes them.
pub(crate) struct ServingParts {
    /// Canonical leaf field bytes (the `LeafEntry` fields slice: [`encode_leaf_row_fields`]
    /// without its tag, empty without non-Tree-Key fields) for the membership digest.
    pub leaf_fields: Bytes,
    /// Encoded `VectorRecord` value.
    pub record: Bytes,
    /// Encoded `OpaquePayload` value, present iff the record has a payload.
    pub payload: Option<Bytes>,
}

impl ServingParts {
    /// [`record_fingerprint`] of the record these parts encode, computed from the bytes
    /// `EmitRecords` writes.
    pub(crate) fn fingerprint(&self) -> u64 {
        let mut hasher = Xxh3::new();
        let payload = self.payload.as_deref().unwrap_or_default();
        hasher.update(&(payload.len() as u64).to_le_bytes());
        hasher.update(payload);
        hasher.update(&self.record);
        hasher.digest()
    }
}

/// Validates one `Record` and encodes its [`ServingParts`].
pub(crate) fn encode_serving_parts(
    manifest: &IndexManifest,
    record: &mut Record,
) -> Result<ServingParts> {
    let config = manifest.config();
    record.validate(config.dimension(), config.fields())?;

    let mut rec_enc = Encoder::raw();
    rec_enc.u8(TAG_VECTOR_RECORD);
    encode_vector(
        &mut rec_enc,
        config.vector_precision(),
        config.dimension(),
        record.vector(),
    )?;
    let fields_start = rec_enc.len();
    encode_fields(&mut rec_enc, config.fields(), record.fields())?;
    let rec_vec = rec_enc.finish()?;

    // Match `LeafEntry::encoded_fields_slice`: canonical non-Tree-Key typed values
    // without a count prefix (0 bytes on pure-vector / Tree-Key-only indexes).
    let leaf_fields = if manifest.leaf_field_schemas().is_empty() {
        Bytes::new()
    } else if config.tree_key_fields().is_empty() {
        Bytes::copy_from_slice(&rec_vec[fields_start..])
    } else {
        Bytes::from(encode_leaf_row_fields(manifest, record.fields())?).slice(1..)
    };

    let payload = if let Some(raw_payload) = record.payload() {
        let mut enc = Encoder::new(TAG_OPAQUE_PAYLOAD);
        enc.sized_bytes(raw_payload, MAX_PAYLOAD_BYTES)?;
        Some(Bytes::from(enc.finish()?))
    } else {
        None
    };

    Ok(ServingParts {
        leaf_fields,
        record: Bytes::from(rec_vec),
        payload,
    })
}

// Spill `rec` frame layout:
// `[sized16<u8 record_id>][VectorRecord value][leaf fields][OpaquePayload value]`.
// The leaf fields appear only when they are not already the `VectorRecord` value's field
// suffix (Tree-Key schemas with non-Tree-Key fields), and the payload value only when present.
// Every section after the Record ID is self-delimiting under the index schema, so
// `decode_spill_frame` validates and slices it in place, and the leading `record_id` serves
// `peek_record_id` during sorted spill indexing.

/// Whether a spill frame stores leaf fields separately from its `VectorRecord` value.
fn spill_stores_leaf_fields(manifest: &IndexManifest) -> bool {
    !manifest.leaf_field_schemas().is_empty() && !manifest.config().tree_key_fields().is_empty()
}

/// Validates one `Record` and appends its canonical spill frame directly into `out`
/// (cleared first, preserving capacity so callers reuse one buffer across records).
///
/// Produces the exact same bytes as [`encode_serving_parts`] followed by [`encode_spill_frame`]
/// without allocating intermediate `VectorRecord`, `OpaquePayload`, or frame buffers.
pub(crate) fn encode_spill_frame_into(
    manifest: &IndexManifest,
    record: &mut Record,
    out: &mut Encoder,
) -> Result<()> {
    let config = manifest.config();
    record.validate(config.dimension(), config.fields())?;
    out.clear();
    encode_record_id(out, record.id())?;
    let rec_start = out.len();
    out.u8(TAG_VECTOR_RECORD);
    encode_vector(
        out,
        config.vector_precision(),
        config.dimension(),
        record.vector(),
    )?;
    encode_fields(out, config.fields(), record.fields())?;
    if out.len() - rec_start > MAX_VALUE_BYTES {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    if spill_stores_leaf_fields(manifest) {
        for (&field_idx, schema) in manifest
            .leaf_field_indices()
            .iter()
            .zip(manifest.leaf_field_schemas())
        {
            encode_typed_value(
                out,
                schema.data_type(),
                schema.is_nullable(),
                &record.fields()[field_idx],
            )?;
        }
    }
    if let Some(raw_payload) = record.payload() {
        out.u8(TAG_OPAQUE_PAYLOAD);
        out.sized_bytes(raw_payload, MAX_PAYLOAD_BYTES)?;
    }
    Ok(())
}

/// Encodes one record's spill frame from its Record ID and [`encode_serving_parts`] output.
#[cfg(test)]
pub(crate) fn encode_spill_frame(
    manifest: &IndexManifest,
    id: &[u8],
    parts: &ServingParts,
) -> Result<Vec<u8>> {
    let leaf_fields: &[u8] = if spill_stores_leaf_fields(manifest) {
        &parts.leaf_fields
    } else {
        &[]
    };
    let payload = parts.payload.as_deref().unwrap_or_default();
    let mut encoder = Encoder::raw();
    encoder.reserve(2 + id.len() + parts.record.len() + leaf_fields.len() + payload.len());
    encode_record_id(&mut encoder, id)?;
    encoder.bytes(&parts.record);
    encoder.bytes(leaf_fields);
    encoder.bytes(payload);
    encoder.finish()
}

/// Validates one spill frame in place and slices out its Record ID and [`ServingParts`]
/// without copying. Malformed bytes fail as `Corruption`; a well-formed frame whose
/// content differs from the routed record fails the caller's fingerprint check instead.
pub(crate) fn decode_spill_frame(
    manifest: &IndexManifest,
    frame: Bytes,
) -> Result<(Bytes, ServingParts)> {
    let config = manifest.config();
    let mut decoder = Decoder::raw(frame.clone())?;
    let id = decode_record_id(&mut decoder)?;
    validate_id(&id).map_err(|_| Error::corruption())?;
    let record_start = decoder.position();
    if decoder.u8()? != TAG_VECTOR_RECORD {
        return Err(Error::corruption());
    }
    decoder.validate_canonical_vector(config.vector_precision(), config.dimension())?;
    let fields_start = decoder.position();
    validate_fields(&mut decoder, config.fields())?;
    let record_end = decoder.position();
    let leaf_fields = if spill_stores_leaf_fields(manifest) {
        validate_fields(&mut decoder, manifest.leaf_field_schemas())?;
        frame.slice(record_end..decoder.position())
    } else if manifest.leaf_field_schemas().is_empty() {
        Bytes::new()
    } else {
        frame.slice(fields_start..record_end)
    };
    let payload_start = decoder.position();
    let payload = if payload_start == frame.len() {
        None
    } else {
        if decoder.u8()? != TAG_OPAQUE_PAYLOAD {
            return Err(Error::corruption());
        }
        decoder.sized_slice(MAX_PAYLOAD_BYTES)?;
        Some(frame.slice(payload_start..decoder.position()))
    };
    decoder.finish()?;
    let parts = ServingParts {
        leaf_fields,
        record: frame.slice(record_start..record_end),
        payload,
    };
    Ok((id, parts))
}

/// Reads only the leading `[u16 len][record_id]` prefix from a spill frame.
pub(crate) fn peek_record_id(reader: &mut impl Read) -> Result<Bytes> {
    let mut len_buf = [0_u8; 2];
    reader
        .read_exact(&mut len_buf)
        .map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    let len = usize::from(u16::from_be_bytes(len_buf));
    if len == 0 || len > MAX_RECORD_ID_BYTES {
        return Err(Error::corruption());
    }
    let mut id = vec![0_u8; len];
    reader
        .read_exact(&mut id)
        .map_err(|e| Error::with_source(ErrorKind::Other, e))?;
    let id = Bytes::from(id);
    validate_id(&id).map_err(|_| Error::corruption())?;
    Ok(id)
}

/// Fingerprints the source record a Bulk Build Leaf Entry is coded from: `xxh3_64` over
/// the length (little-endian `u64`) and bytes of the record's encoded `OpaquePayload` value
/// (empty without a payload; a present one is never empty), then its encoded `VectorRecord`
/// value. The length prefix delimits the payload, so the concatenation is unambiguous.
/// Scatter computes it from the validated `record` without encoding it; `EmitRecords`
/// computes the same value from the bytes it writes ([`ServingParts::fingerprint`]).
///
/// Scatter carries it in each routed row to Wave 0's `ShardLocations`, and `EmitRecords`
/// compares it per record, so a vector, field, or payload that changed between the pass
/// coding the Leaf Entry and the pass writing the `VectorRecord` fails as `InvalidArgument`
/// before that record's KVs are sent. The Tree Key and leaf fields are projections of the
/// fields, and a row's leaf is built from rows of its Tree Key only, so a matching
/// fingerprint also binds the record to its leaf's tree and Leaf Entry fields. Because it
/// covers every written record byte, a spilled record that changed on scratch also fails;
/// a spilled leaf-field copy feeds only the location digest, which `publish`
/// conservation checks. Covering the payload makes every attempt that writes a record write the same
/// `OpaquePayload` presence and bytes, which `EmitRecords`' blind puts (it never deletes)
/// rely on.
/// Fingerprints the source record a Bulk Build Leaf Entry is coded from and
/// writes its persisted (`f32`-widened) vector into `widened_out` in one pass,
/// avoiding double `f32 -> f16` quantization during Bulk Build scatter.
pub(crate) fn record_fingerprint_and_widen_into(
    config: &IndexConfig,
    record: &Record,
    widened_out: &mut [f32],
) -> Result<u64> {
    fingerprint_record(config, record, Some(widened_out))
}

#[cfg(test)]
pub(crate) fn record_fingerprint(config: &IndexConfig, record: &Record) -> Result<u64> {
    fingerprint_record(config, record, None)
}

fn fingerprint_record(
    config: &IndexConfig,
    record: &Record,
    widened_out: Option<&mut [f32]>,
) -> Result<u64> {
    let mut hasher = Xxh3::new();
    match record.payload() {
        Some(payload) => {
            let len = u32::try_from(payload.len()).map_err(|_| Error::invalid_argument())?;
            let value_len = u64::from(len) + OPAQUE_PAYLOAD_HEADER_LEN as u64;
            hasher.update(&value_len.to_le_bytes());
            hasher.update(&[TAG_OPAQUE_PAYLOAD]);
            hasher.update(&len.to_be_bytes());
            hasher.update(payload);
        }
        None => hasher.update(&0_u64.to_le_bytes()),
    }
    hasher.update(&[TAG_VECTOR_RECORD]);
    visit_canonical_vector_le_bytes(
        config.vector_precision(),
        record.vector(),
        widened_out,
        |chunk| hasher.update(chunk),
    )?;
    for (schema, value) in config.fields().iter().zip(record.fields()) {
        visit_typed_value_bytes(schema.data_type(), schema.is_nullable(), value, |bytes| {
            hasher.update(bytes);
        })?;
    }
    Ok(hasher.digest())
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
    let mut encoder = Encoder::new(TAG_LEAF_ENTRY);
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
    let mut len = 1_usize; // `TAG_LEAF_ENTRY` tag byte.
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

/// Validates untrusted scratch bytes as [`encode_leaf_row_fields`] output, failing closed
/// with `Corruption`, so leaf emission can copy them into `LeafEntry` values undecoded.
pub(crate) fn validate_leaf_row_fields(manifest: &IndexManifest, bytes: &[u8]) -> Result<()> {
    let mut decoder = Decoder::framed(TAG_LEAF_ENTRY, bytes)?;
    validate_fields(&mut decoder, manifest.leaf_field_schemas())?;
    decoder.finish()
}

/// Builds a canonical `LeafEntry` value from a routed row's validated
/// [`encode_leaf_row_fields`] bytes (empty without non-Tree-Key fields), which already are
/// the value's `[tag][fields]` prefix, and its RaBitQ code bytes.
pub(crate) fn leaf_entry_value(row_fields: &[u8], rabitq: &[u8]) -> Result<Bytes> {
    let fields = row_fields.get(1..).unwrap_or_default();
    let mut encoder = Encoder::new(TAG_LEAF_ENTRY);
    encoder.reserve(fields.len() + rabitq.len());
    encoder.bytes(fields);
    encoder.bytes(rabitq);
    Ok(Bytes::from(encoder.finish()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, FieldId, FieldSchema, Metric, VectorPrecision};
    use crate::storage::test_support::test_manifest;

    /// The Scatter-side record fingerprint equals the fingerprint of the same record's
    /// serving parts, directly and after a spill-frame round trip (with and without a Tree
    /// Key and leaf fields, including `-0.0` canonicalization), and differs once a vector
    /// component, a Tree Key or leaf field, or payload presence or bytes change. The serving
    /// leaf fields equal the routed row's, and malformed spill frames fail as `Corruption`.
    #[test]
    fn record_fingerprint_matches_serving_parts() {
        let dim = 130;
        let fields = vec![
            FieldSchema::new("k", DataType::I64).unwrap(),
            FieldSchema::new("tag", DataType::String).unwrap(),
        ];
        let plain = IndexConfig::new(dim, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap();
        let keyed = plain
            .clone()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let vector_only = IndexConfig::new(dim, Metric::L2).unwrap();
        for base_config in [plain, keyed, vector_only] {
            for precision in [VectorPrecision::F32, VectorPrecision::F16] {
                let config = base_config.clone().with_vector_precision(precision);
                let manifest = test_manifest(1, config.clone(), [0; 32]);
                let field_values = |k: i64, tag: &str| {
                    if config.fields().is_empty() {
                        Vec::new()
                    } else {
                        vec![Value::I64(k), Value::string(tag).unwrap()]
                    }
                };
                let record = |vector: &[f32], values: Vec<Value>, payload: Option<&[u8]>| {
                    let record =
                        Record::new(Bytes::from_static(b"id"), vector.to_vec(), values).unwrap();
                    match payload {
                        Some(payload) => record
                            .with_payload(Bytes::copy_from_slice(payload))
                            .unwrap(),
                        None => record,
                    }
                };
                for payload in [None, Some(&b""[..]), Some(&b"payload"[..])] {
                    let mut vector: Vec<f32> = (0..dim).map(|i| i as f32 * 0.25 - 3.0).collect();
                    vector[7] = -0.0;
                    if precision == VectorPrecision::F16 {
                        vector[8] = -1.0e-9; // underflows to -0.0 -> canonical +0.0
                    }
                    let values = field_values(4, "a");
                    let scatter_fp =
                        |vector: &[f32], values: Vec<Value>, payload: Option<&[u8]>| {
                            record_fingerprint(&config, &record(vector, values, payload)).unwrap()
                        };
                    let parts = encode_serving_parts(
                        &manifest,
                        &mut record(&vector, values.clone(), payload),
                    )
                    .unwrap();
                    let fingerprint = parts.fingerprint();
                    assert_eq!(scatter_fp(&vector, values.clone(), payload), fingerprint);
                    let mut widened = vec![0.0_f32; dim];
                    let fused_fp = record_fingerprint_and_widen_into(
                        &config,
                        &record(&vector, values.clone(), payload),
                        &mut widened,
                    )
                    .unwrap();
                    assert_eq!(fused_fp, fingerprint);
                    let decoded_rec =
                        crate::storage::values::VectorRecord::decode(&manifest, &parts.record)
                            .unwrap();
                    assert_eq!(widened.as_slice(), decoded_rec.vector());
                    assert_eq!(
                        encoded_vector_record_len(
                            &config,
                            &record(&vector, values.clone(), payload)
                        )
                        .unwrap(),
                        parts.record.len()
                    );
                    let est =
                        estimated_record_bytes(&config, &record(&vector, values.clone(), payload))
                            .unwrap();
                    let extra_ram = dim * (size_of::<f32>() - precision.element_bytes());
                    assert_eq!(
                        est,
                        b"id".len()
                            + parts.record.len()
                            + extra_ram
                            + parts.payload.as_ref().map_or(0, Bytes::len)
                    );
                    if !manifest.leaf_field_schemas().is_empty() {
                        let packed = encode_leaf_row_fields(&manifest, &values).unwrap();
                        assert_eq!(parts.leaf_fields, packed[1..]);
                    }

                    let frame = encode_spill_frame(&manifest, b"id", &parts).unwrap();
                    let mut reusable = Encoder::raw();
                    encode_spill_frame_into(
                        &manifest,
                        &mut record(&vector, values.clone(), payload),
                        &mut reusable,
                    )
                    .unwrap();
                    assert_eq!(reusable.as_bytes(), frame.as_slice());
                    let (id, spilled) =
                        decode_spill_frame(&manifest, Bytes::from(frame.clone())).unwrap();
                    assert_eq!(id, &b"id"[..]);
                    assert_eq!(spilled.leaf_fields, parts.leaf_fields);
                    assert_eq!(spilled.record, parts.record);
                    assert_eq!(spilled.payload, parts.payload);
                    assert_eq!(spilled.fingerprint(), fingerprint);
                    // `[u16 id length][id][VectorRecord tag]` precede the first vector component.
                    let vector_start = 2 + b"id".len() + 1;
                    let mut nan_vector = frame.clone();
                    match precision {
                        VectorPrecision::F32 => {
                            nan_vector[vector_start..vector_start + 4]
                                .copy_from_slice(&f32::NAN.to_le_bytes());
                        }
                        VectorPrecision::F16 => {
                            nan_vector[vector_start..vector_start + 2]
                                .copy_from_slice(&0x7c01_u16.to_le_bytes());
                        }
                    }
                    for bad in [
                        frame[..frame.len() - 1].to_vec(),
                        [&frame[..], &[0xff_u8][..]].concat(),
                        nan_vector,
                    ] {
                        assert_eq!(
                            decode_spill_frame(&manifest, Bytes::from(bad))
                                .err()
                                .unwrap()
                                .kind(),
                            ErrorKind::Corruption
                        );
                    }

                    vector[7] = 0.0;
                    if precision == VectorPrecision::F16 {
                        vector[8] = 0.0;
                    }
                    assert_eq!(scatter_fp(&vector, values.clone(), payload), fingerprint);
                    for other in [None, Some(&b""[..]), Some(&b"payloae"[..])] {
                        if other != payload {
                            assert_ne!(scatter_fp(&vector, values.clone(), other), fingerprint);
                        }
                    }
                    if !config.fields().is_empty() {
                        for changed in [field_values(4, "b"), field_values(5, "a")] {
                            assert_ne!(scatter_fp(&vector, changed, payload), fingerprint);
                        }
                    }
                    vector[dim - 1] += 1.0;
                    assert_ne!(scatter_fp(&vector, values, payload), fingerprint);
                }
            }
        }
    }
}
