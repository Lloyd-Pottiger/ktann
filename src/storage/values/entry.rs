//! Persistent Child and Leaf Entry values.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, PartitionKey, Result, Value, maximum_typed_value_len};
use crate::search::rabitq::{self, ValidatedRaBitQ};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::authority::{PartitionCentroid, decode_partition_centroid, encode_partition_centroid};
use super::corrupt;
use super::data::{decode_leaf_fields, encode_leaf_fields};
use super::manifest::IndexManifest;
use super::record::{decode_record_id, encode_record_id};
use super::wire::{Decoder, Encoder};

/// An internal-partition entry and its immutable routing projection.
#[derive(Clone, PartialEq)]
pub struct ChildEntry {
    child: PartitionKey,
    model: PartitionCentroid,
}

impl ChildEntry {
    /// Creates a Child Entry envelope.
    #[must_use]
    pub fn new(child: PartitionKey, centroid: impl Into<Arc<[f32]>>) -> Self {
        Self {
            child,
            model: PartitionCentroid::new(centroid),
        }
    }

    /// Projects the complete immutable routing model into the parent body.
    #[must_use]
    pub fn from_centroid(child: PartitionKey, model: PartitionCentroid) -> Self {
        Self { child, model }
    }

    /// Returns the model bound to this child projection.
    #[must_use]
    pub fn model(&self) -> &PartitionCentroid {
        &self.model
    }

    /// Returns the child identity duplicated from the logical key.
    #[must_use]
    pub const fn child(&self) -> PartitionKey {
        self.child
    }

    /// Returns the child centroid projection.
    #[must_use]
    pub fn centroid(&self) -> &[f32] {
        self.model.components()
    }

    /// Returns the unframed `PartitionCentroid` payload slice inside a
    /// `ValueCodec`-encoded `ChildEntry`, checking tag and exact payload byte
    /// length (`1 + 8 + dimension * 4 + 8`) fail-closed as `Corruption`.
    pub(crate) fn encoded_centroid_slice(encoded: &[u8], dimension: usize) -> Result<&[u8]> {
        // Layout: `[tag: 1B][child: u64][centroid f32s: dimension * 4][dispersion: u64]`.
        let expected_centroid_len = dimension
            .checked_mul(4)
            .and_then(|n| n.checked_add(8))
            .ok_or_else(corrupt)?;
        let rest = encoded
            .strip_prefix(&[super::TAG_CHILD_ENTRY])
            .ok_or_else(corrupt)?;
        let centroid = rest.get(8..).ok_or_else(corrupt)?;
        if centroid.len() != expected_centroid_len {
            return Err(corrupt());
        }
        Ok(centroid)
    }
}

impl PartitionCentroid {
    /// Returns the unframed `PartitionCentroid` payload slice inside a `ValueCodec`-encoded `PartitionCentroid`.
    pub(crate) fn encoded_payload_slice(encoded: &[u8]) -> Result<&[u8]> {
        encoded
            .strip_prefix(&[super::TAG_PARTITION_CENTROID])
            .ok_or_else(corrupt)
    }
}

impl fmt::Debug for ChildEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChildEntry")
            .field("child", &self.child)
            .field("centroid", &"[REDACTED]")
            .finish()
    }
}

/// Internal representation of a Leaf Entry's RaBitQ payload,
/// distinguishing already-validated crate producers from untrusted callers.
#[derive(Clone)]
enum LeafRaBitQ {
    Unvalidated(Bytes),
    Validated(ValidatedRaBitQ),
}

impl LeafRaBitQ {
    const fn as_bytes(&self) -> &Bytes {
        match self {
            Self::Unvalidated(bytes) => bytes,
            Self::Validated(validated) => validated.as_bytes(),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn into_bytes(self) -> Bytes {
        match self {
            Self::Unvalidated(bytes) => bytes,
            Self::Validated(validated) => validated.into_bytes(),
        }
    }
}

impl PartialEq for LeafRaBitQ {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

/// A leaf-partition entry envelope.
///
/// The RaBitQ payload length (`8 + dimension`) is fixed by `IndexManifest`;
/// its canonicality (including rejecting `-128` code bytes) is owned by the
/// `rabitq` module.
#[derive(Clone, PartialEq)]
pub struct LeafEntry {
    record_id: Bytes,
    fields: Box<[Value]>,
    rabitq: LeafRaBitQ,
}

impl LeafEntry {
    /// Creates a Leaf Entry envelope from untrusted RaBitQ bytes that will be
    /// validated against the target Index Manifest on encode.
    #[must_use]
    pub fn new(record_id: Bytes, fields: impl Into<Box<[Value]>>, rabitq: Bytes) -> Self {
        Self {
            record_id,
            fields: fields.into(),
            rabitq: LeafRaBitQ::Unvalidated(rabitq),
        }
    }

    /// Creates a Leaf Entry envelope from canonical RaBitQ bytes already
    /// produced or validated by the RaBitQ codec for a known dimension.
    #[must_use]
    pub(crate) fn new_validated(
        record_id: Bytes,
        fields: impl Into<Box<[Value]>>,
        rabitq: ValidatedRaBitQ,
    ) -> Self {
        Self {
            record_id,
            fields: fields.into(),
            rabitq: LeafRaBitQ::Validated(rabitq),
        }
    }

    /// Returns the Record ID duplicated from the logical key.
    #[must_use]
    pub const fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Returns the exact non-Tree-Key typed filter projection in ascending
    /// schema order (empty for pure-vector and Tree-Key-only indexes).
    #[must_use]
    pub fn fields(&self) -> &[Value] {
        &self.fields
    }

    /// Returns the absolute contiguous `i8` RaBitQ bytes.
    #[must_use]
    pub const fn rabitq(&self) -> &Bytes {
        self.rabitq.as_bytes()
    }

    /// Consumes the entry and returns its Record ID, filter projection, and
    /// RaBitQ bytes without copying.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn into_parts(self) -> (Bytes, Box<[Value]>, Bytes) {
        (self.record_id, self.fields, self.rabitq.into_bytes())
    }

    /// Returns the canonical encoded non-Tree-Key typed-fields slice inside a
    /// `ValueCodec`-encoded `LeafEntry` (empty slice when the index has no
    /// non-Tree-Key fields).
    pub(crate) fn encoded_fields_slice(encoded: &[u8], rabitq_len: usize) -> Result<&[u8]> {
        // Layout: `[tag: 1B][id_len: u16][id][non-TK fields...][rabitq]`.
        let rest = encoded
            .strip_prefix(&[super::TAG_LEAF_ENTRY])
            .ok_or_else(corrupt)?;
        if rest.len() < 2 {
            return Err(corrupt());
        }
        let id_len = usize::from(u16::from_be_bytes([rest[0], rest[1]]));
        if id_len == 0 || id_len > MAX_RECORD_ID_BYTES {
            return Err(corrupt());
        }
        let fields_start = 2 + id_len;
        let rabitq_start = rest.len().checked_sub(rabitq_len).ok_or_else(corrupt)?;
        if fields_start > rabitq_start {
            return Err(corrupt());
        }
        Ok(&rest[fields_start..rabitq_start])
    }
}

impl fmt::Debug for LeafEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafEntry([REDACTED])")
    }
}

pub(super) fn encode_child_entry(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    entry: &ChildEntry,
) -> Result<()> {
    encoder.u64(entry.child.get());
    encode_partition_centroid(encoder, manifest, entry.model())
}

pub(super) fn decode_child_entry(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<ChildEntry> {
    let child = decoder.partition_key()?;
    let model = decode_partition_centroid(decoder, manifest)?;
    Ok(ChildEntry::from_centroid(child, model))
}

pub(super) fn encode_leaf_entry(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    entry: &LeafEntry,
) -> Result<()> {
    let dimension = manifest.config().dimension();
    let rabitq = match &entry.rabitq {
        LeafRaBitQ::Validated(validated) => {
            if validated.dimension() != dimension {
                return Err(Error::invalid_argument());
            }
            validated.as_bytes()
        }
        LeafRaBitQ::Unvalidated(bytes) => {
            rabitq::validate(bytes, dimension).map_err(|_| Error::invalid_argument())?;
            bytes
        }
    };
    encode_leaf_entry_raw(encoder, manifest, &entry.record_id, &entry.fields, rabitq)
}

pub(super) fn encode_leaf_entry_parts(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    record_id: &[u8],
    fields: &[Value],
    rabitq: &ValidatedRaBitQ,
) -> Result<()> {
    if rabitq.dimension() != manifest.config().dimension() {
        return Err(Error::invalid_argument());
    }
    encode_leaf_entry_raw(encoder, manifest, record_id, fields, rabitq.as_bytes())
}

fn encode_leaf_entry_raw(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    record_id: &[u8],
    fields: &[Value],
    rabitq_bytes: &[u8],
) -> Result<()> {
    encode_record_id(encoder, record_id)?;
    encode_leaf_fields(encoder, manifest.leaf_field_schemas(), fields)?;
    debug_assert_eq!(
        rabitq_bytes.len(),
        rabitq::encoded_len(manifest.config().dimension())?
    );
    encoder.bytes(rabitq_bytes);
    Ok(())
}

/// Returns the exact maximum encoded Leaf Entry length for one Manifest.
pub(super) fn maximum_leaf_entry_encoded_len(manifest: &IndexManifest) -> Result<usize> {
    let field_bytes = manifest
        .leaf_field_schemas()
        .iter()
        .try_fold(0_usize, |size, field| {
            size.checked_add(maximum_typed_value_len(field.data_type()))
                .ok_or_else(Error::invalid_argument)
        })?;
    let rabitq_bytes = rabitq::encoded_len(manifest.config().dimension())?;

    // Frame, sized Record ID, non-Tree-Key typed fields (0 bytes when none),
    // and fixed-length RaBitQ.
    1_usize
        .checked_add(2 + MAX_RECORD_ID_BYTES)
        .and_then(|size| size.checked_add(field_bytes))
        .and_then(|size| size.checked_add(rabitq_bytes))
        .ok_or_else(Error::invalid_argument)
}

pub(super) fn decode_leaf_entry(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<LeafEntry> {
    let record_id = decode_record_id(decoder)?;
    let fields = decode_leaf_fields(decoder, manifest.leaf_field_schemas())?;
    let dimension = manifest.config().dimension();
    let expected = rabitq::encoded_len(dimension).map_err(|_| corrupt())?;
    let rabitq = decoder.take_bytes(expected)?;
    let validated = ValidatedRaBitQ::validate_bytes(rabitq, dimension)?;
    Ok(LeafEntry::new_validated(record_id, fields, validated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, LogicalIndexId, Metric};
    use crate::storage::values::{IndexLifecycle, PersistentValue, ValueCodec, ValueKind};

    #[test]
    fn encoded_slice_accessors_match_value_codec_and_fail_closed() {
        let schemas = vec![
            FieldSchema::new("tag", DataType::I64).unwrap(),
            FieldSchema::new("label", DataType::String).unwrap(),
        ];
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(4, Metric::L2)
                .unwrap()
                .with_fields(schemas)
                .unwrap(),
            [3; 32],
        )
        .unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let fields = [Value::I64(42), Value::String("alpha".to_owned())];
        let rabitq = ValidatedRaBitQ::quantize(&[1.0, 2.0, 3.0, 4.0])
            .unwrap()
            .into_bytes();
        let encoded_leaf = codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                Bytes::from_static(b"rec-1"),
                fields.clone(),
                rabitq.clone(),
            )))
            .unwrap();
        let mut exp = Encoder::new(ValueKind::LeafEntry);
        encode_leaf_fields(&mut exp, manifest.leaf_field_schemas(), &fields).unwrap();
        assert_eq!(
            LeafEntry::encoded_fields_slice(&encoded_leaf, rabitq.len()).unwrap(),
            &exp.finish().unwrap()[1..]
        );
        for (raw, rlen) in [(&encoded_leaf[..], encoded_leaf.len()), (&[0; 16][..], 4)] {
            assert_eq!(
                LeafEntry::encoded_fields_slice(raw, rlen)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }

        let c = PartitionCentroid::with_dispersion(vec![1.0, 2.0, 3.0, 4.0], 0.25).unwrap();
        let enc_c = codec
            .encode(&PersistentValue::PartitionCentroid(c.clone()))
            .unwrap();
        let enc_child = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                PartitionKey::new(7).unwrap(),
                c,
            )))
            .unwrap();
        assert_eq!(
            PartitionCentroid::encoded_payload_slice(&enc_c).unwrap(),
            ChildEntry::encoded_centroid_slice(&enc_child, 4).unwrap()
        );
        assert_eq!(
            PartitionCentroid::encoded_payload_slice(&enc_child)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            ChildEntry::encoded_centroid_slice(&enc_c, 4)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        // Truncated or trailing-byte ChildEntry payloads must fail closed.
        assert_eq!(
            ChildEntry::encoded_centroid_slice(&enc_child[..enc_child.len() - 1], 4)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut with_trailing = enc_child.clone();
        with_trailing.push(0);
        assert_eq!(
            ChildEntry::encoded_centroid_slice(&with_trailing, 4)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn validated_rabitq_encodes_identically_and_rejects_dimension_mismatch() {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(4, Metric::L2).unwrap(),
            [3; 32],
        )
        .unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let validated = ValidatedRaBitQ::quantize(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let raw_entry = LeafEntry::new(
            Bytes::from_static(b"rec-1"),
            Vec::<Value>::new(),
            validated.as_bytes().clone(),
        );
        let trusted_entry =
            LeafEntry::new_validated(Bytes::from_static(b"rec-1"), Vec::<Value>::new(), validated);
        assert_eq!(raw_entry, trusted_entry);

        let raw_bytes = codec
            .encode(&PersistentValue::LeafEntry(raw_entry.clone()))
            .unwrap();
        // Pure-vector LeafEntry has 0 field bytes: [tag 1B][id_len 2B][id 5B][rabitq 12B].
        assert_eq!(raw_bytes.len(), 1 + 2 + 5 + (8 + 4));
        assert!(
            LeafEntry::encoded_fields_slice(&raw_bytes, 8 + 4)
                .unwrap()
                .is_empty()
        );
        let trusted_bytes = codec
            .encode(&PersistentValue::LeafEntry(trusted_entry))
            .unwrap();
        assert_eq!(raw_bytes, trusted_bytes);

        let mut decoder =
            Decoder::framed(ValueKind::LeafEntry, Bytes::from(trusted_bytes)).unwrap();
        let decoded = decode_leaf_entry(&mut decoder, &manifest).unwrap();
        decoder.finish().unwrap();
        assert_eq!(decoded, raw_entry);
        assert!(matches!(decoded.rabitq, LeafRaBitQ::Validated(_)));
        assert_eq!(
            codec.encode(&PersistentValue::LeafEntry(decoded)).unwrap(),
            raw_bytes
        );

        let wrong_dim = ValidatedRaBitQ::quantize(&[1.0, 2.0, 3.0]).unwrap();
        let mismatched =
            LeafEntry::new_validated(Bytes::from_static(b"rec-1"), Vec::<Value>::new(), wrong_dim);
        assert_eq!(
            codec
                .encode(&PersistentValue::LeafEntry(mismatched))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
