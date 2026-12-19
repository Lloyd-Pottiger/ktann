//! Persistent Child and Leaf Entry values.

use std::fmt;

use bytes::Bytes;

use crate::api::{Error, Result, Value};
use crate::search::rabitq::{self, CentroidFormat, LeafCenter, ValidatedRaBitQ};

use super::authority::{
    PartitionCentroid, decode_partition_centroid, encode_partition_centroid, infer_centroid_format,
};
#[cfg(any(test, feature = "test-support"))]
use super::data::decode_fields;
use super::data::{TypedScalarRef, decode_field_scalar, encode_fields, validate_fields};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};
use super::{ChildEntryScratch, TAG_CHILD_ENTRY, TAG_LEAF_CENTER, TAG_LEAF_ENTRY};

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

    /// Returns the worst-case encoded byte length of a `ChildEntry` across all
    /// internal levels (`I8` centroid code + 1-byte tag + 8-byte dispersion).
    pub(crate) fn worst_case_encoded_len(dimension: usize) -> Result<usize> {
        rabitq::centroid_encoded_len(dimension, CentroidFormat::I8)?
            .checked_add(1 + 8)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the unframed `PartitionCentroid` payload slice inside an encoded
    /// `ChildEntry`, enforcing the exact format required for a parent internal
    /// partition at `parent_level` fail-closed as `Corruption`.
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
            .strip_prefix(&[TAG_CHILD_ENTRY])
            .ok_or_else(Error::corruption)?;
        if centroid.len() != expected_centroid_len {
            return Err(Error::corruption());
        }
        Ok(centroid)
    }

    /// Encodes this Child Entry into canonical framed wire bytes for `manifest`.
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_CHILD_ENTRY);
        encode_partition_centroid(&mut encoder, manifest, self.model())?;
        encoder.finish()
    }

    /// Decodes a canonical framed `ChildEntry` for `manifest`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_CHILD_ENTRY, bytes.as_ref())?;
        let model = decode_partition_centroid(&mut decoder, manifest)?;
        decoder.finish()?;
        Ok(Self::from_centroid(model))
    }

    /// Decodes a canonical `I8` `ChildEntry` from a borrowed slice by appending
    /// its validated signed centroid codes directly into `codes_out`, returning
    /// `(scale, code_norm_squared, dispersion)` and leaving `codes_out`
    /// unchanged on error.
    pub(crate) fn decode_i8_into(
        manifest: &IndexManifest,
        bytes: impl AsRef<[u8]>,
        codes_out: &mut Vec<i8>,
    ) -> Result<(f32, u32, f64)> {
        Self::decode_code_into(
            manifest,
            bytes.as_ref(),
            CentroidFormat::I8,
            codes_out,
            rabitq::decode_i8_code_into,
        )
    }

    /// Decodes a canonical `U4` `ChildEntry` from a borrowed slice by appending
    /// its validated packed nibble bytes directly into `packed_out`, returning
    /// `(scale, code_norm_squared, dispersion)` and leaving `packed_out`
    /// unchanged on error.
    pub(crate) fn decode_u4_into(
        manifest: &IndexManifest,
        bytes: impl AsRef<[u8]>,
        packed_out: &mut Vec<u8>,
    ) -> Result<(f32, u32, f64)> {
        Self::decode_code_into(
            manifest,
            bytes.as_ref(),
            CentroidFormat::U4,
            packed_out,
            rabitq::decode_u4_code_into,
        )
    }

    fn decode_code_into<T>(
        manifest: &IndexManifest,
        bytes: &[u8],
        format: CentroidFormat,
        out: &mut Vec<T>,
        decode_code: impl FnOnce(&[u8], usize, &mut Vec<T>) -> Result<(f32, u32)>,
    ) -> Result<(f32, u32, f64)> {
        let dim = manifest.config().dimension();
        if !format.is_valid_for_dimension(dim) {
            return Err(Error::corruption());
        }
        let start = out.len();
        let mut decoder = Decoder::framed(TAG_CHILD_ENTRY, bytes)?;
        let result = (|| {
            let code_len =
                rabitq::centroid_encoded_len(dim, format).map_err(|_| Error::corruption())?;
            let (scale, norm) =
                decode_code(decoder.take(code_len)?, dim, out).map_err(|_| Error::corruption())?;
            let dispersion = decoder.canonical_f64()?;
            if !(0.0..=1.0).contains(&dispersion) {
                return Err(Error::corruption());
            }
            decoder.finish()?;
            Ok((scale, norm, dispersion))
        })();
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Validates a canonical `ChildEntry` value frame, centroid code, canonical
    /// dispersion, and exact byte exhaustion using reusable `scratch` buffers,
    /// returning its persistent [`CentroidFormat`].
    pub(crate) fn validate_format(
        manifest: &IndexManifest,
        bytes: &[u8],
        scratch: &mut ChildEntryScratch,
    ) -> Result<CentroidFormat> {
        let mut decoder = Decoder::framed(TAG_CHILD_ENTRY, bytes)?;
        let dim = manifest.config().dimension();
        let format = infer_centroid_format(dim, decoder.remaining())?;
        let code_len =
            rabitq::centroid_encoded_len(dim, format).map_err(|_| Error::corruption())?;
        let code_bytes = decoder.take(code_len)?;
        match format {
            CentroidFormat::I8 => {
                scratch.i8_codes.clear();
                rabitq::decode_i8_code_into(code_bytes, dim, &mut scratch.i8_codes)
                    .map_err(|_| Error::corruption())?;
            }
            CentroidFormat::U4 => {
                scratch.u4_packed.clear();
                rabitq::decode_u4_code_into(code_bytes, dim, &mut scratch.u4_packed)
                    .map_err(|_| Error::corruption())?;
            }
        }
        let dispersion = decoder.canonical_f64()?;
        if !(0.0..=1.0).contains(&dispersion) {
            return Err(Error::corruption());
        }
        decoder.finish()?;
        Ok(format)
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
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
enum LeafRaBitQ {
    Unvalidated(Bytes),
    Validated(ValidatedRaBitQ),
}

#[cfg(any(test, feature = "test-support"))]
impl LeafRaBitQ {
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

#[cfg(any(test, feature = "test-support"))]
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
    #[cfg(any(test, feature = "test-support"))]
    fields: Box<[Value]>,
    #[cfg(any(test, feature = "test-support"))]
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
    #[cfg(any(test, feature = "test-support"))]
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

    /// Returns the canonical encoded non-Tree-Key typed-fields slice inside an
    /// encoded `LeafEntry` (empty slice when the index has no non-Tree-Key
    /// fields).
    pub(crate) fn encoded_fields_slice(encoded: &[u8], rabitq_len: usize) -> Result<&[u8]> {
        // Layout: `[tag: 1B][non-TK fields...][rabitq]`.
        let rest = encoded
            .strip_prefix(&[TAG_LEAF_ENTRY])
            .ok_or_else(Error::corruption)?;
        let rabitq_start = rest
            .len()
            .checked_sub(rabitq_len)
            .ok_or_else(Error::corruption)?;
        Ok(&rest[..rabitq_start])
    }

    /// Encodes this Leaf Entry into canonical framed wire bytes for `manifest`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        let mut encoder = Encoder::new(TAG_LEAF_ENTRY);
        encode_leaf_entry(&mut encoder, manifest, self)?;
        encoder.finish()
    }

    /// Encodes the canonical non-Tree-Key field bytes of a Leaf Entry, exactly
    /// as [`Self::encoded_fields_slice`] returns them from a stored entry.
    pub(crate) fn encode_fields(
        manifest: &IndexManifest,
        leaf_fields: &[Value],
    ) -> Result<Vec<u8>> {
        let mut encoder = Encoder::raw();
        encode_fields(&mut encoder, manifest.leaf_field_schemas(), leaf_fields)?;
        encoder.finish()
    }

    /// Encodes a canonical `LeafEntry` from pre-encoded canonical non-Tree-Key
    /// field bytes (as produced by [`Self::encode_fields`]) and an
    /// already-validated RaBitQ code.
    pub(crate) fn encode_from_fields(
        manifest: &IndexManifest,
        encoded_fields: &[u8],
        rabitq: &ValidatedRaBitQ,
    ) -> Result<Bytes> {
        if rabitq.dimension() != manifest.config().dimension() {
            return Err(Error::invalid_argument());
        }
        let mut encoder = Encoder::new(TAG_LEAF_ENTRY);
        encoder.bytes(encoded_fields);
        encoder.bytes(rabitq.as_bytes());
        Ok(Bytes::from(encoder.finish()?))
    }

    /// Decodes a canonical framed `LeafEntry` for `manifest`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_LEAF_ENTRY, bytes.as_ref())?;
        let fields = decode_fields(&mut decoder, manifest.leaf_field_schemas())?;
        let dimension = manifest.config().dimension();
        let expected = rabitq::encoded_len(dimension).map_err(|_| Error::corruption())?;
        let rabitq = Bytes::copy_from_slice(decoder.take(expected)?);
        let validated = ValidatedRaBitQ::validate_bytes(rabitq, dimension)?;
        decoder.finish()?;
        Ok(Self::new_validated(fields, validated))
    }

    /// Decodes a canonical `LeafEntry` from a borrowed slice directly into
    /// columnar non-Tree-Key buffers (`columns_out`) and FastScan code blocks
    /// (`codes_out`) in a single fused pass.
    pub(crate) fn decode_into(
        manifest: &IndexManifest,
        bytes: impl AsRef<[u8]>,
        row: usize,
        columns_out: &mut crate::search::cache::LeafColumnsBuilder,
        codes_out: &mut crate::search::rabitq::SignBlocksBuilder,
    ) -> Result<()> {
        let bytes = bytes.as_ref();
        let mut decoder = Decoder::framed(TAG_LEAF_ENTRY, bytes)?;
        for (col_idx, field) in manifest.leaf_field_schemas().iter().enumerate() {
            match decode_field_scalar(&mut decoder, field.data_type(), field.is_nullable())? {
                None => columns_out.push_null(col_idx, row),
                Some(TypedScalarRef::Bool(v)) => columns_out.push_bool(col_idx, v)?,
                Some(TypedScalarRef::I64(v)) => columns_out.push_i64(col_idx, v)?,
                Some(TypedScalarRef::F64(v)) => columns_out.push_f64(col_idx, v)?,
                Some(TypedScalarRef::Str(v)) => {
                    columns_out.push_str_bytes(col_idx, v.as_bytes())?
                }
            }
        }
        let dimension = manifest.config().dimension();
        let expected_len = rabitq::encoded_len(dimension).map_err(|_| Error::corruption())?;
        if decoder.position().checked_add(expected_len) != Some(bytes.len()) {
            return Err(Error::corruption());
        }
        let payload = decoder.take(expected_len)?;
        codes_out.push(payload)?;
        decoder.finish()
    }

    /// Validates a canonical `LeafEntry` value frame, non-Tree-Key typed fields,
    /// canonical center-relative sign code, and exact byte exhaustion without
    /// allocating.
    pub(crate) fn validate(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<()> {
        Self::validate_fields(manifest, bytes.as_ref()).map(|_| ())
    }

    /// Validates a canonical `LeafEntry` value frame, non-Tree-Key typed fields,
    /// canonical RaBitQ code, and exact byte exhaustion in place without
    /// allocating, returning the raw encoded non-Tree-Key fields slice.
    pub(crate) fn validate_fields<'b>(
        manifest: &IndexManifest,
        bytes: &'b [u8],
    ) -> Result<&'b [u8]> {
        let mut decoder = Decoder::framed(TAG_LEAF_ENTRY, bytes)?;
        let fields_start = decoder.position();
        validate_fields(&mut decoder, manifest.leaf_field_schemas())?;
        let fields_end = decoder.position();
        let dimension = manifest.config().dimension();
        let expected_len = rabitq::encoded_len(dimension).map_err(|_| Error::corruption())?;
        let rabitq = decoder.take(expected_len)?;
        rabitq::validate(rabitq, dimension)?;
        decoder.finish()?;
        Ok(&bytes[fields_start..fields_end])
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

    /// Encodes this leaf encoding center into canonical framed wire bytes for
    /// `manifest`.
    pub fn encode(&self, manifest: &IndexManifest) -> Result<Vec<u8>> {
        if self.center.dimension() != manifest.config().dimension() {
            return Err(Error::invalid_argument());
        }
        let mut encoder = Encoder::new(TAG_LEAF_CENTER);
        self.center
            .code_ref()
            .for_each_wire_chunk(|chunk| encoder.bytes(chunk));
        encoder.finish()
    }

    /// Decodes a canonical framed `LeafCenterValue` for `manifest`.
    pub fn decode(manifest: &IndexManifest, bytes: impl AsRef<[u8]>) -> Result<Self> {
        let mut decoder = Decoder::framed(TAG_LEAF_CENTER, bytes.as_ref())?;
        let dimension = manifest.config().dimension();
        let expected = rabitq::center_encoded_len(dimension).map_err(|_| Error::corruption())?;
        let center = LeafCenter::decode(decoder.take(expected)?, dimension)
            .map_err(|_| Error::corruption())?;
        decoder.finish()?;
        Ok(Self::new(center))
    }

    /// Decodes a canonical framed `LeafCenter` directly for `manifest`.
    pub(crate) fn decode_center(
        manifest: &IndexManifest,
        bytes: impl AsRef<[u8]>,
    ) -> Result<LeafCenter> {
        Self::decode(manifest, bytes).map(Self::into_center)
    }
}

impl fmt::Debug for LeafCenterValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCenterValue([REDACTED])")
    }
}

#[cfg(any(test, feature = "test-support"))]
fn encode_leaf_entry(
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
    encode_fields(encoder, manifest.leaf_field_schemas(), &entry.fields)?;
    debug_assert_eq!(rabitq.len(), rabitq::encoded_len(dimension)?);
    encoder.bytes(rabitq);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, ErrorKind, FieldSchema, IndexConfig, LogicalIndexId, Metric};
    use crate::storage::values::IndexLifecycle;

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
        let fields = [Value::I64(42), Value::String("alpha".to_owned())];
        let rabitq = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0, 4.0])
            .unwrap()
            .into_bytes();
        let encoded_leaf = LeafEntry::new(fields.clone(), rabitq.clone())
            .encode(&manifest)
            .unwrap();
        let mut exp = Encoder::new(TAG_LEAF_ENTRY);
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
        let enc_child = ChildEntry::from_centroid(c).encode(&manifest).unwrap();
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
        let c_l2 = PartitionCentroid::new_for_level(&vec![0.5_f32; 257], 2).unwrap();
        let c_l3 = PartitionCentroid::new_for_level(&vec![0.5_f32; 257], 3).unwrap();
        let enc_l2 = ChildEntry::from_centroid(c_l2)
            .encode(&manifest_hi)
            .unwrap();
        let enc_l3 = ChildEntry::from_centroid(c_l3)
            .encode(&manifest_hi)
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
        let validated = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let raw_entry = LeafEntry::new(Vec::<Value>::new(), validated.as_bytes().clone());
        let trusted_entry = LeafEntry::new_validated(Vec::<Value>::new(), validated);
        assert_eq!(raw_entry, trusted_entry);

        let raw_bytes = raw_entry.encode(&manifest).unwrap();
        // Pure-vector LeafEntry has 0 field bytes and no embedded Record ID: [tag 1B][code 36B].
        let code_len = rabitq::encoded_len(4).unwrap();
        assert_eq!(raw_bytes.len(), 1 + code_len);
        assert!(
            LeafEntry::encoded_fields_slice(&raw_bytes, code_len)
                .unwrap()
                .is_empty()
        );
        let trusted_bytes = trusted_entry.encode(&manifest).unwrap();
        assert_eq!(raw_bytes, trusted_bytes);

        let decoded = LeafEntry::decode(&manifest, &trusted_bytes).unwrap();
        assert_eq!(decoded, raw_entry);
        assert!(matches!(decoded.rabitq, LeafRaBitQ::Validated(_)));
        assert_eq!(decoded.encode(&manifest).unwrap(), raw_bytes);

        let wrong_dim = ValidatedRaBitQ::encode_origin(&[1.0, 2.0, 3.0]).unwrap();
        let mismatched = LeafEntry::new_validated(Vec::<Value>::new(), wrong_dim);
        assert_eq!(
            mismatched.encode(&manifest).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }
}
