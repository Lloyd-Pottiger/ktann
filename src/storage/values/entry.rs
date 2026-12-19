//! Persistent Child and Leaf Entry values.

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, Result, Value};
use crate::search::rabitq::{self, CentroidFormat, LeafCenter, ValidatedRaBitQ};

use super::authority::{PartitionCentroid, decode_partition_centroid, encode_partition_centroid};
use super::data::{decode_fields, encode_fields};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

/// An internal-partition entry's immutable routing projection (its child
/// Partition Key is carried solely by the logical key).
#[derive(Clone, PartialEq)]
pub struct ChildEntry {
    model: PartitionCentroid,
}

impl ChildEntry {
    /// Quantizes a finite fixture centroid into a Child Entry with zero
    /// dispersion.
    ///
    /// # Panics
    ///
    /// Panics if a component is not finite.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn new(centroid: impl AsRef<[f32]>) -> Self {
        Self {
            model: PartitionCentroid::new(centroid.as_ref()).expect("finite fixture centroid"),
        }
    }

    /// Projects the complete immutable routing model into the parent body.
    #[must_use]
    pub const fn from_centroid(model: PartitionCentroid) -> Self {
        Self { model }
    }

    /// Returns the model bound to this child projection.
    #[must_use]
    pub const fn model(&self) -> &PartitionCentroid {
        &self.model
    }

    /// Consumes this Child Entry and returns its routing model without cloning.
    #[must_use]
    pub(crate) fn into_model(self) -> PartitionCentroid {
        self.model
    }

    /// Returns the dequantized child centroid projection.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn centroid(&self) -> Box<[f32]> {
        self.model.components()
    }

    /// Returns the unframed `PartitionCentroid` payload slice inside a
    /// `ValueCodec`-encoded `ChildEntry`, enforcing the exact format required
    /// for a parent internal partition at `parent_level` fail-closed as
    /// `Corruption`.
    pub(crate) fn encoded_centroid_slice_for_level(
        encoded: &[u8],
        dimension: usize,
        parent_level: u32,
    ) -> Result<&[u8]> {
        let format = CentroidFormat::for_child_level(dimension, parent_level);
        let expected_centroid_len = rabitq::centroid_encoded_len(dimension, format)
            .ok()
            .and_then(|n| n.checked_add(8))
            .ok_or_else(Error::corruption)?;
        let centroid = encoded
            .strip_prefix(&[super::TAG_CHILD_ENTRY])
            .ok_or_else(Error::corruption)?;
        if centroid.len() != expected_centroid_len {
            return Err(Error::corruption());
        }
        Ok(centroid)
    }
}

impl fmt::Debug for ChildEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChildEntry")
            .field("centroid", &"[REDACTED]")
            .finish()
    }
}

/// Internal representation of a Leaf Entry's RaBitQ payload,
/// distinguishing already-validated crate producers from untrusted callers.
#[derive(Clone)]
enum LeafRaBitQ {
    #[cfg(any(test, feature = "test-support"))]
    Unvalidated(Bytes),
    Validated(ValidatedRaBitQ),
}

impl LeafRaBitQ {
    const fn as_bytes(&self) -> &Bytes {
        match self {
            #[cfg(any(test, feature = "test-support"))]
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

/// A leaf-partition entry envelope (its Record ID is carried solely by the
/// logical key).
///
/// The RaBitQ payload length (`20 + B * 8 * ceil(dimension / 64)` where
/// `B = 2` for `dimension <= 256` and `B = 1` otherwise) is fixed by
/// `IndexManifest`; its canonicality is owned by the `rabitq` module.
#[derive(Clone, PartialEq)]
pub struct LeafEntry {
    fields: Box<[Value]>,
    rabitq: LeafRaBitQ,
}

impl LeafEntry {
    /// Creates a Leaf Entry envelope from untrusted RaBitQ bytes that will be
    /// validated against the target Index Manifest on encode.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn new(fields: impl Into<Box<[Value]>>, rabitq: Bytes) -> Self {
        Self {
            fields: fields.into(),
            rabitq: LeafRaBitQ::Unvalidated(rabitq),
        }
    }

    /// Creates a Leaf Entry envelope from canonical RaBitQ bytes already
    /// produced or validated by the RaBitQ codec for a known dimension.
    #[must_use]
    pub(crate) fn new_validated(fields: impl Into<Box<[Value]>>, rabitq: ValidatedRaBitQ) -> Self {
        Self {
            fields: fields.into(),
            rabitq: LeafRaBitQ::Validated(rabitq),
        }
    }

    /// Returns the exact non-Tree-Key typed filter projection in ascending
    /// schema order (empty for pure-vector and Tree-Key-only indexes).
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn fields(&self) -> &[Value] {
        &self.fields
    }

    /// Returns the canonical center-relative sign-code bytes.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn rabitq(&self) -> &Bytes {
        self.rabitq.as_bytes()
    }

    /// Consumes the entry and returns its filter projection and RaBitQ bytes
    /// without copying.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn into_parts(self) -> (Box<[Value]>, Bytes) {
        (self.fields, self.rabitq.into_bytes())
    }

    /// Returns the canonical encoded non-Tree-Key typed-fields slice inside a
    /// `ValueCodec`-encoded `LeafEntry` (empty slice when the index has no
    /// non-Tree-Key fields).
    pub(crate) fn encoded_fields_slice(encoded: &[u8], rabitq_len: usize) -> Result<&[u8]> {
        // Layout: `[tag: 1B][non-TK fields...][rabitq]`.
        let rest = encoded
            .strip_prefix(&[super::TAG_LEAF_ENTRY])
            .ok_or_else(Error::corruption)?;
        let rabitq_start = rest
            .len()
            .checked_sub(rabitq_len)
            .ok_or_else(Error::corruption)?;
        Ok(&rest[..rabitq_start])
    }
}

impl fmt::Debug for LeafEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafEntry([REDACTED])")
    }
}

/// A leaf's persistent, immutable encoding center: canonical absolute `i8`
/// RaBitQ bytes anchoring every Leaf Entry code of that leaf.
#[derive(Clone, PartialEq)]
pub struct LeafCenterValue {
    center: LeafCenter,
}

impl LeafCenterValue {
    /// Wraps a decoded or freshly quantized center.
    pub(crate) const fn new(center: LeafCenter) -> Self {
        Self { center }
    }

    /// Quantizes a preprocessed rotated vector into a center, for fixtures
    /// that stage leaf partitions by hand.
    #[cfg(any(test, feature = "test-support"))]
    pub fn quantize(vector: &[f32]) -> Result<Self> {
        LeafCenter::quantize(vector).map(Self::new)
    }

    /// Borrows the underlying immutable `i8` leaf encoding center.
    pub(crate) const fn center(&self) -> &LeafCenter {
        &self.center
    }

    /// Consumes the value and returns the decoded center.
    pub(crate) fn into_center(self) -> LeafCenter {
        self.center
    }
}

impl fmt::Debug for LeafCenterValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCenterValue([REDACTED])")
    }
}

pub(super) fn encode_leaf_center(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    value: &LeafCenterValue,
) -> Result<()> {
    if value.center.dimension() != manifest.config().dimension() {
        return Err(Error::invalid_argument());
    }
    value
        .center
        .code_ref()
        .for_each_wire_chunk(|chunk| encoder.bytes(chunk));
    Ok(())
}

pub(super) fn decode_leaf_center(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<LeafCenterValue> {
    let dimension = manifest.config().dimension();
    let expected = rabitq::center_encoded_len(dimension).map_err(|_| Error::corruption())?;
    let center =
        LeafCenter::decode(decoder.take(expected)?, dimension).map_err(|_| Error::corruption())?;
    Ok(LeafCenterValue::new(center))
}

pub(super) fn encode_child_entry(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    entry: &ChildEntry,
) -> Result<()> {
    encode_partition_centroid(encoder, manifest, entry.model())
}

pub(super) fn decode_child_entry(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<ChildEntry> {
    let model = decode_partition_centroid(decoder, manifest)?;
    Ok(ChildEntry::from_centroid(model))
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
        #[cfg(any(test, feature = "test-support"))]
        LeafRaBitQ::Unvalidated(bytes) => {
            rabitq::validate(bytes, dimension).map_err(|_| Error::invalid_argument())?;
            bytes
        }
    };
    encode_leaf_entry_raw(encoder, manifest, &entry.fields, rabitq)
}

pub(super) fn encode_fields_only(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    fields: &[Value],
) -> Result<()> {
    encode_fields(encoder, manifest.leaf_field_schemas(), fields)
}

fn encode_leaf_entry_raw(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    fields: &[Value],
    rabitq_bytes: &[u8],
) -> Result<()> {
    encode_fields(encoder, manifest.leaf_field_schemas(), fields)?;
    debug_assert_eq!(
        rabitq_bytes.len(),
        rabitq::encoded_len(manifest.config().dimension())?
    );
    encoder.bytes(rabitq_bytes);
    Ok(())
}

pub(super) fn decode_leaf_entry(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<LeafEntry> {
    let fields = decode_fields(decoder, manifest.leaf_field_schemas())?;
    let dimension = manifest.config().dimension();
    let expected = rabitq::encoded_len(dimension).map_err(|_| Error::corruption())?;
    let rabitq = decoder.take_bytes(expected)?;
    let validated = ValidatedRaBitQ::validate_bytes(rabitq, dimension)?;
    Ok(LeafEntry::new_validated(fields, validated))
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
        let rabitq = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0, 4.0])
            .unwrap()
            .into_bytes();
        let encoded_leaf = codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                fields.clone(),
                rabitq.clone(),
            )))
            .unwrap();
        let mut exp = Encoder::new(ValueKind::LeafEntry);
        encode_fields(&mut exp, manifest.leaf_field_schemas(), &fields).unwrap();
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

        let c = PartitionCentroid::with_dispersion(&[1.0, 2.0, 3.0, 4.0], 0.25).unwrap();
        let enc_child = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(c)))
            .unwrap();
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_child, 4, 2).unwrap(),
            &enc_child[1..]
        );
        // Wrong tag byte fails closed as Corruption.
        let mut wrong_tag = enc_child.clone();
        wrong_tag[0] = 0x11;
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&wrong_tag, 4, 2)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        // Truncated or trailing-byte ChildEntry payloads must fail closed.
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_child[..enc_child.len() - 1], 4, 2)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut with_trailing = enc_child.clone();
        with_trailing.push(0);
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&with_trailing, 4, 2)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // At D > 256, level-2 expects U4 and level-3 expects I8; cross-level bytes fail closed.
        let manifest_hi = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(2).unwrap(),
            IndexConfig::new(257, Metric::L2).unwrap(),
            [4; 32],
        )
        .unwrap();
        let codec_hi = ValueCodec::for_index(&manifest_hi);
        let c_l2 = PartitionCentroid::new_for_level(&vec![0.5_f32; 257], 2).unwrap();
        let c_l3 = PartitionCentroid::new_for_level(&vec![0.5_f32; 257], 3).unwrap();
        let enc_l2 = codec_hi
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                c_l2,
            )))
            .unwrap();
        let enc_l3 = codec_hi
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                c_l3,
            )))
            .unwrap();
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_l2, 257, 2).unwrap(),
            &enc_l2[1..]
        );
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_l3, 257, 3).unwrap(),
            &enc_l3[1..]
        );
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_l2, 257, 3)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            ChildEntry::encoded_centroid_slice_for_level(&enc_l3, 257, 2)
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
        let validated = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let raw_entry = LeafEntry::new(Vec::<Value>::new(), validated.as_bytes().clone());
        let trusted_entry = LeafEntry::new_validated(Vec::<Value>::new(), validated);
        assert_eq!(raw_entry, trusted_entry);

        let raw_bytes = codec
            .encode(&PersistentValue::LeafEntry(raw_entry.clone()))
            .unwrap();
        // Pure-vector LeafEntry has 0 field bytes and no embedded Record ID: [tag 1B][code 36B].
        let code_len = rabitq::encoded_len(4).unwrap();
        assert_eq!(raw_bytes.len(), 1 + code_len);
        assert!(
            LeafEntry::encoded_fields_slice(&raw_bytes, code_len)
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

        let wrong_dim = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0]).unwrap();
        let mismatched = LeafEntry::new_validated(Vec::<Value>::new(), wrong_dim);
        assert_eq!(
            codec
                .encode(&PersistentValue::LeafEntry(mismatched))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
