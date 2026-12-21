//! Canonical codecs for persistent logical values.
//!
//! Every stored value begins with a one-byte type tag followed by its payload,
//! except `MaintenanceHint`, which encodes canonically as the empty byte slice
//! `b""`. Integer and floating-point payloads use big-endian bytes; vectors use
//! little-endian `f32`; lengths use fixed-width unsigned integers; strings are
//! unnormalized UTF-8; finite floating-point zero has exactly one
//! representation: positive zero.
//!
//! Each persistent value type exposes direct typed `encode` and `decode`
//! methods. An unsupported Manifest format is
//! [`crate::api::ErrorKind::UnsupportedFormat`]. An unknown type tag,
//! discriminant, malformed length, noncanonical scalar, inconsistent identity,
//! or trailing byte is [`crate::api::ErrorKind::Corruption`]. See
//! `docs/design/storage.md` section 6 for the authoritative value wire layout
//! and type tags.

use crate::api::{Error, Result};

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

/// The maximum encoded Opaque Payload size.
pub const MAX_PAYLOAD_BYTES: usize = crate::api::MAX_PAYLOAD_BYTES;

/// Canonical wire bytes for a persistent `MaintenanceHint` value (tagless empty slice).
pub const MAINTENANCE_HINT_VALUE: &[u8] = b"";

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
pub(super) const TAG_RECORD_LOCATION: u8 = 0x06;
const TAG_PARTITION_HEADER: u8 = 0x07;
const TAG_CHILD_ENTRY: u8 = 0x08;
const TAG_LEAF_ENTRY: u8 = 0x09;
const TAG_LEAF_CENTER: u8 = 0x0a;
const TAG_BUILD_STATE: u8 = 0x0b;
const TAG_CHILD_DELTA: u8 = 0x0c;
const TAG_LEAF_COUNTER: u8 = 0x0d;
const TAG_KEY_ALLOCATOR: u8 = 0x0e;
const TAG_TREE_REVERSE: u8 = 0x0f;
const TAG_UNIT_ATTEMPT: u8 = 0x10;

/// Validates a canonical `MaintenanceHint` value (must be the tagless empty slice `b""`).
pub fn validate_maintenance_hint(bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        Ok(())
    } else {
        Err(Error::corruption())
    }
}

/// Reusable scratch buffers for zero-per-entry-allocation streaming `ChildEntry`
/// validation.
#[derive(Default)]
pub(crate) struct ChildEntryScratch {
    pub(super) i8_codes: Vec<i8>,
    pub(super) u4_packed: Vec<u8>,
}

#[cfg(test)]
mod codec_tests;

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::api::{
        DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, Value, VectorPrecision,
    };
    use crate::search::rabitq::{CentroidFormat, ValidatedRaBitQ};
    use crate::storage::keys::{TreeKey, tree_key_hash};
    use crate::storage::test_support::id;

    use super::wire::Encoder;
    use super::*;

    #[test]
    fn raw_slice_decoders_accept_borrowed_slices_directly() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![
                FieldSchema::new("flag", DataType::Bool).unwrap(),
                FieldSchema::new("tag", DataType::String).unwrap(),
            ])
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [7; 32]).unwrap();

        let record = VectorRecord::new(
            [1.5_f32, -2.25_f32],
            [Value::Bool(true), Value::String("ok".to_owned())],
        );
        let encoded_rec = record.encode(&manifest).unwrap();
        let decoded_vec = VectorRecord::decode_with(&manifest, encoded_rec.as_slice(), |raw| {
            Ok([
                f32::from_le_bytes(raw[0..4].try_into().unwrap()),
                f32::from_le_bytes(raw[4..8].try_into().unwrap()),
            ])
        })
        .unwrap();
        assert_eq!(decoded_vec, [1.5_f32, -2.25_f32]);

        let centroid = PartitionCentroid::with_dispersion(&[0.25_f32, 0.75_f32], 0.5).unwrap();
        let child = ChildEntry::from_centroid(centroid);
        let encoded_child = child.encode(&manifest).unwrap();
        let mut centroid_out = Vec::with_capacity(2);
        let (scale, code_norm, dispersion) =
            ChildEntry::decode_i8_into(&manifest, encoded_child.as_slice(), &mut centroid_out)
                .unwrap();
        assert_eq!(centroid_out, [42_i8, 127]);
        assert_eq!(code_norm, 42 * 42 + 127 * 127);
        assert!((f64::from(scale) * 127.0 - 0.75).abs() < 1e-3);
        assert_eq!(dispersion, 0.5);

        let mut bad_child = encoded_child.clone();
        bad_child.push(0);
        let err = ChildEntry::decode_i8_into(&manifest, bad_child.as_slice(), &mut centroid_out)
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Corruption);
        assert_eq!(centroid_out, [42_i8, 127]);

        let code = ValidatedRaBitQ::encode_origin(&[1.0_f32, 0.5_f32])
            .map(ValidatedRaBitQ::into_bytes)
            .unwrap();
        let leaf = LeafEntry::new([Value::Bool(false), Value::String("leaf".to_owned())], code);
        let encoded_leaf = leaf.encode(&manifest).unwrap();
        let mut columns =
            crate::search::cache::LeafColumnsBuilder::new(manifest.leaf_field_schemas(), 1);
        let mut codes = crate::search::rabitq::SignBlocksBuilder::new(2, 1);
        LeafEntry::decode_into(
            &manifest,
            encoded_leaf.as_slice(),
            0,
            &mut columns,
            &mut codes,
        )
        .unwrap();
        let codes = codes.finish();
        assert_eq!(codes.len(), 1);
        assert_eq!(codes.row(0).len(), 2);
        assert!(codes.block(0).factors.residual_norm[0] > 0.0);

        // The zero-alloc validator matches full decode and fails closed on corruption.
        LeafEntry::validate(&manifest, encoded_leaf.as_slice()).unwrap();
        let mut bad_leaf = encoded_leaf.clone();
        *bad_leaf.last_mut().unwrap() = (-128_i8) as u8;
        assert_eq!(
            LeafEntry::validate(&manifest, bad_leaf.as_slice())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn streaming_verify_validators_match_decode_and_project_reordered_tree_keys() {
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

        let rec_fields = [
            Value::I64(-42),
            Value::String("leaf-val".to_owned()),
            Value::Bool(true),
        ];
        let encoded_rec = VectorRecord::new([1.0_f32, -2.0_f32], rec_fields.clone())
            .encode(&manifest)
            .unwrap();
        let mut leaf_enc = Encoder::raw();
        let mut tk_buf = Vec::new();
        let tk_hash =
            VectorRecord::validate_and_project(&manifest, &encoded_rec, &mut leaf_enc, &mut tk_buf)
                .unwrap()
                .unwrap();
        let expected_tk = TreeKey::encode(
            &[DataType::Bool, DataType::I64],
            &[Value::Bool(true), Value::I64(-42)],
        )
        .unwrap();
        assert_eq!(tk_hash, tree_key_hash(&expected_tk));
        let expected_leaf_fields =
            LeafEntry::encode_fields(&manifest, &[Value::String("leaf-val".to_owned())]).unwrap();
        assert_eq!(leaf_enc.as_bytes(), expected_leaf_fields.as_slice());

        // Rejects -0.0 vector component.
        let mut neg_zero_rec = encoded_rec.clone();
        neg_zero_rec[1..5].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        assert_eq!(
            VectorRecord::validate_and_project(
                &manifest,
                &neg_zero_rec,
                &mut leaf_enc,
                &mut tk_buf
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );

        // Rejects a noncanonical F16 `-0.0` (`0x8000`) component, which
        // streaming verify reports as `InvalidEncoding`.
        let f16_manifest = IndexManifest::new(
            IndexLifecycle::Active,
            id(2),
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_vector_precision(VectorPrecision::F16),
            [9; 32],
        )
        .unwrap();
        let mut f16_rec = VectorRecord::new([1.0_f32, -2.0_f32], Vec::<Value>::new())
            .encode(&f16_manifest)
            .unwrap();
        VectorRecord::validate_and_project(&f16_manifest, &f16_rec, &mut leaf_enc, &mut tk_buf)
            .unwrap()
            .unwrap();
        f16_rec[1..3].copy_from_slice(&0x8000_u16.to_le_bytes());
        assert_eq!(
            VectorRecord::validate_and_project(&f16_manifest, &f16_rec, &mut leaf_enc, &mut tk_buf)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // OpaquePayload in-place validation.
        let encoded_pay = OpaquePayload::new(Bytes::from_static(b"hello"))
            .unwrap()
            .encode()
            .unwrap();
        OpaquePayload::validate(&encoded_pay).unwrap();
        let mut bad_pay = encoded_pay.clone();
        bad_pay.push(0);
        assert_eq!(
            OpaquePayload::validate(&bad_pay).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // LeafEntry in-place validation returns exact non-Tree-Key fields slice.
        let rabitq = ValidatedRaBitQ::encode_origin(&[1.0_f32, 2.0_f32])
            .unwrap()
            .into_bytes();
        let encoded_leaf = LeafEntry::new([Value::String("leaf-val".to_owned())], rabitq)
            .encode(&manifest)
            .unwrap();
        let fields_slice = LeafEntry::validate_fields(&manifest, &encoded_leaf).unwrap();
        assert_eq!(fields_slice, expected_leaf_fields.as_slice());

        // ChildEntry streaming format validation.
        let centroid = PartitionCentroid::with_dispersion(&[0.5_f32, -0.5_f32], 0.25).unwrap();
        let encoded_child = ChildEntry::from_centroid(centroid)
            .encode(&manifest)
            .unwrap();
        let mut scratch = ChildEntryScratch::default();
        assert_eq!(
            ChildEntry::validate_format(&manifest, &encoded_child, &mut scratch).unwrap(),
            CentroidFormat::I8
        );
    }
}
