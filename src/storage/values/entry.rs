//! Persistent Child and Leaf Entry values.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, PartitionKey, Result, Value};
use crate::search::rabitq::{RaBitQ7, ValidatedRaBitQ7};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::authority::{PartitionCentroid, decode_partition_centroid, encode_partition_centroid};
use super::data::{decode_fields, encode_fields, maximum_typed_value_len};
use super::manifest::IndexManifest;
use super::record::{decode_record_id, encode_record_id};
use super::wire::{Decoder, Encoder};
use super::{ValueKind, corrupt};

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

    /// Returns the unframed `PartitionCentroid` payload slice inside a `ValueCodec`-encoded `ChildEntry`.
    pub(crate) fn encoded_centroid_slice(encoded: &[u8]) -> Result<&[u8]> {
        // Layout: `[tag: 1B][child: u64][centroid payload...]`.
        encoded
            .strip_prefix(&[ValueKind::ChildEntry.tag()])
            .and_then(|rest| rest.get(8..))
            .ok_or_else(corrupt)
    }
}

impl PartitionCentroid {
    /// Returns the unframed `PartitionCentroid` payload slice inside a `ValueCodec`-encoded `PartitionCentroid`.
    pub(crate) fn encoded_payload_slice(encoded: &[u8]) -> Result<&[u8]> {
        encoded
            .strip_prefix(&[ValueKind::PartitionCentroid.tag()])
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

/// Internal representation of a Leaf Entry's RaBitQ7 payload, distinguishing
/// already-validated crate producers from untrusted external callers.
#[derive(Clone)]
enum LeafRaBitQ7 {
    Unvalidated(Bytes),
    Validated(ValidatedRaBitQ7),
}

impl LeafRaBitQ7 {
    const fn as_bytes(&self) -> &Bytes {
        match self {
            Self::Unvalidated(bytes) => bytes,
            Self::Validated(validated) => validated.as_bytes(),
        }
    }

    fn into_bytes(self) -> Bytes {
        match self {
            Self::Unvalidated(bytes) => bytes,
            Self::Validated(validated) => validated.into_bytes(),
        }
    }
}

impl PartialEq for LeafRaBitQ7 {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

/// A leaf-partition entry envelope.
///
/// The RaBitQ7 bytes have their exact dimension-derived length checked here;
/// their bit-level canonicality is owned by the RaBitQ7 module.
#[derive(Clone, PartialEq)]
pub struct LeafEntry {
    record_id: Bytes,
    fields: Box<[Value]>,
    rabitq7: LeafRaBitQ7,
}

impl LeafEntry {
    /// Creates a Leaf Entry envelope from untrusted RaBitQ7 bytes that will be
    /// validated against the target Index Manifest on encode.
    #[must_use]
    pub fn new(record_id: Bytes, fields: impl Into<Box<[Value]>>, rabitq7: Bytes) -> Self {
        Self {
            record_id,
            fields: fields.into(),
            rabitq7: LeafRaBitQ7::Unvalidated(rabitq7),
        }
    }

    /// Creates a Leaf Entry envelope from canonical RaBitQ7 bytes already
    /// produced or validated by the RaBitQ7 codec for a known dimension.
    #[must_use]
    pub(crate) fn new_validated(
        record_id: Bytes,
        fields: impl Into<Box<[Value]>>,
        rabitq7: ValidatedRaBitQ7,
    ) -> Self {
        Self {
            record_id,
            fields: fields.into(),
            rabitq7: LeafRaBitQ7::Validated(rabitq7),
        }
    }

    /// Returns the Record ID duplicated from the logical key.
    #[must_use]
    pub const fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Returns the exact typed filter projection.
    #[must_use]
    pub fn fields(&self) -> &[Value] {
        &self.fields
    }

    /// Returns the absolute RaBitQ7 bytes.
    #[must_use]
    pub const fn rabitq7(&self) -> &Bytes {
        self.rabitq7.as_bytes()
    }

    /// Consumes the entry and returns its Record ID, filter projection, and
    /// RaBitQ7 bytes without copying.
    #[must_use]
    pub fn into_parts(self) -> (Bytes, Box<[Value]>, Bytes) {
        (self.record_id, self.fields, self.rabitq7.into_bytes())
    }

    /// Returns the canonical encoded typed-fields slice inside a `ValueCodec`-encoded `LeafEntry`.
    pub(crate) fn encoded_fields_slice(encoded: &[u8], rabitq_len: usize) -> Result<&[u8]> {
        // Layout: `[tag: 1B][id_len: u16][id][fields...][rabitq_len: u32][rabitq]`.
        let rest = encoded
            .strip_prefix(&[ValueKind::LeafEntry.tag()])
            .ok_or_else(corrupt)?;
        if rest.len() < 6 {
            return Err(corrupt());
        }
        let id_len = usize::from(u16::from_be_bytes([rest[0], rest[1]]));
        let fields_start = 2 + id_len;
        let rabitq_header = rest
            .len()
            .checked_sub(4_usize.checked_add(rabitq_len).ok_or_else(corrupt)?)
            .ok_or_else(corrupt)?;
        if fields_start > rabitq_header {
            return Err(corrupt());
        }
        let len_bytes: [u8; 4] = rest[rabitq_header..rabitq_header + 4]
            .try_into()
            .map_err(|_| corrupt())?;
        if u32::from_be_bytes(len_bytes) as usize != rabitq_len {
            return Err(corrupt());
        }
        Ok(&rest[fields_start..rabitq_header])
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
    encode_record_id(encoder, &entry.record_id)?;
    encode_fields(encoder, manifest.config().fields(), &entry.fields)?;
    let dimension = manifest.config().dimension();
    let expected = RaBitQ7::encoded_len(dimension)?;
    let rabitq7 = match &entry.rabitq7 {
        LeafRaBitQ7::Validated(validated) => {
            if validated.dimension() != dimension {
                return Err(Error::invalid_argument());
            }
            validated.as_bytes()
        }
        LeafRaBitQ7::Unvalidated(bytes) => {
            RaBitQ7::validate(bytes, dimension).map_err(|_| Error::invalid_argument())?;
            bytes
        }
    };
    debug_assert_eq!(rabitq7.len(), expected);
    encoder.sized_bytes(rabitq7, expected)
}

/// Returns the exact maximum encoded Leaf Entry length for one Manifest.
pub(super) fn maximum_leaf_entry_encoded_len(manifest: &IndexManifest) -> Result<usize> {
    let field_bytes = manifest
        .config()
        .fields()
        .iter()
        .try_fold(0_usize, |size, field| {
            size.checked_add(maximum_typed_value_len(field.data_type()))
                .ok_or_else(Error::invalid_argument)
        })?;
    let rabitq7_bytes = RaBitQ7::encoded_len(manifest.config().dimension())?;

    // Frame, sized Record ID, field count, typed fields, and sized RaBitQ7.
    1_usize
        .checked_add(2 + MAX_RECORD_ID_BYTES)
        .and_then(|size| size.checked_add(2 + field_bytes))
        .and_then(|size| size.checked_add(4 + rabitq7_bytes))
        .ok_or_else(Error::invalid_argument)
}

pub(super) fn decode_leaf_entry(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<LeafEntry> {
    let record_id = decode_record_id(decoder)?;
    let fields = decode_fields(decoder, manifest.config().fields())?;
    let dimension = manifest.config().dimension();
    let expected = RaBitQ7::encoded_len(dimension).map_err(|_| corrupt())?;
    let rabitq7 = decoder.sized_bytes(expected)?;
    let validated = RaBitQ7::validate_bytes(rabitq7, dimension)?;
    Ok(LeafEntry::new_validated(record_id, fields, validated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, LogicalIndexId, Metric};
    use crate::storage::values::{IndexLifecycle, PersistentValue, ValueCodec};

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
            vec![None; 2],
        )
        .unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let fields = [Value::I64(42), Value::String("alpha".to_owned())];
        let rabitq = RaBitQ7::quantize(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let encoded_leaf = codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                Bytes::from_static(b"rec-1"),
                fields.clone(),
                rabitq.clone(),
            )))
            .unwrap();
        let mut exp = Encoder::new(ValueKind::LeafEntry);
        encode_fields(&mut exp, manifest.config().fields(), &fields).unwrap();
        assert_eq!(
            LeafEntry::encoded_fields_slice(&encoded_leaf, rabitq.len()).unwrap(),
            &exp.finish().unwrap()[1..]
        );
        for (raw, rlen) in [(&encoded_leaf[..], rabitq.len() + 1), (&[0; 16][..], 4)] {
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
            ChildEntry::encoded_centroid_slice(&enc_child).unwrap()
        );
        assert_eq!(
            PartitionCentroid::encoded_payload_slice(&enc_child)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            ChildEntry::encoded_centroid_slice(&enc_c)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn validated_rabitq7_encodes_identically_and_rejects_dimension_mismatch() {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            IndexConfig::new(4, Metric::L2).unwrap(),
            [3; 32],
            Vec::new(),
        )
        .unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let validated = RaBitQ7::quantize_validated(&[1.0, 2.0, 3.0, 4.0]).unwrap();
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
        let trusted_bytes = codec
            .encode(&PersistentValue::LeafEntry(trusted_entry))
            .unwrap();
        assert_eq!(raw_bytes, trusted_bytes);

        let mut decoder =
            Decoder::framed(ValueKind::LeafEntry, Bytes::from(trusted_bytes)).unwrap();
        let decoded = decode_leaf_entry(&mut decoder, &manifest).unwrap();
        decoder.finish().unwrap();
        assert_eq!(decoded, raw_entry);
        assert!(matches!(decoded.rabitq7, LeafRaBitQ7::Validated(_)));
        assert_eq!(
            codec.encode(&PersistentValue::LeafEntry(decoded)).unwrap(),
            raw_bytes
        );

        let wrong_dim = RaBitQ7::quantize_validated(&[1.0, 2.0, 3.0]).unwrap();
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
