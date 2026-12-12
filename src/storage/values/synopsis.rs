//! Persistent Partition Synopsis values.
//!
//! `PartitionSynopsis` tracks ONLY non-Tree-Key fields with
//! [`SynopsisConfig::MinMax`](crate::api::SynopsisConfig::MinMax) configured,
//! in ascending schema order. Indexes with zero synopsis-tracked fields persist
//! no `Synopsis` KV rows; attempting to encode or decode a synopsis for such an
//! index fails closed.

use std::cmp::Ordering;
use std::fmt;

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value};

use super::MAX_SYNOPSIS_BYTES;
use super::corrupt;
use super::data::{TypedScalarRef, canonical_f64, visit_scalar_bytes};
use super::manifest::IndexManifest;
use super::wire::{Decoder, Encoder};

// Compact typed extrema keep `FieldSynopsis` within 48 bytes.
const _: () = assert!(size_of::<FieldSynopsis>() <= 48);

/// Typed observed non-NULL minimum and maximum bounds for one field synopsis.
///
/// Storing both extrema behind one type tag eliminates half-present and
/// mismatched-type states while shrinking [`FieldSynopsis`] from 88 to 64 bytes.
#[derive(Clone, PartialEq)]
pub(crate) enum FieldExtrema {
    Empty,
    Bool(bool, bool),
    I64(i64, i64),
    F64(f64, f64),
    String(Box<str>, Box<str>),
}

impl FieldExtrema {
    const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub(crate) fn as_scalar_pair(&self) -> Option<(TypedScalarRef<'_>, TypedScalarRef<'_>)> {
        match self {
            Self::Empty => None,
            Self::Bool(min, max) => Some((TypedScalarRef::Bool(*min), TypedScalarRef::Bool(*max))),
            Self::I64(min, max) => Some((TypedScalarRef::I64(*min), TypedScalarRef::I64(*max))),
            Self::F64(min, max) => Some((TypedScalarRef::F64(*min), TypedScalarRef::F64(*max))),
            Self::String(min, max) => Some((TypedScalarRef::Str(min), TypedScalarRef::Str(max))),
        }
    }

    fn validate(&self, data_type: DataType) -> Result<()> {
        let Some((lo, hi)) = self.as_scalar_pair() else {
            return Ok(());
        };
        if lo.data_type() != data_type || lo.cmp_same_domain(hi) == Some(Ordering::Greater) {
            return Err(Error::invalid_argument());
        }
        match self {
            Self::F64(a, b) if !a.is_finite() || !b.is_finite() => Err(Error::invalid_argument()),
            Self::String(a, b) if a.len() > MAX_STRING_BYTES || b.len() > MAX_STRING_BYTES => {
                Err(Error::invalid_argument())
            }
            _ => Ok(()),
        }
    }

    fn widen_pair(&mut self, lo: TypedScalarRef<'_>, hi: TypedScalarRef<'_>) -> bool {
        match (self, lo, hi) {
            (slot @ Self::Empty, TypedScalarRef::Bool(a), TypedScalarRef::Bool(b)) => {
                *slot = Self::Bool(a, b);
                true
            }
            (slot @ Self::Empty, TypedScalarRef::I64(a), TypedScalarRef::I64(b)) => {
                *slot = Self::I64(a, b);
                true
            }
            (slot @ Self::Empty, TypedScalarRef::F64(a), TypedScalarRef::F64(b)) => {
                *slot = Self::F64(canonical_f64(a), canonical_f64(b));
                true
            }
            (slot @ Self::Empty, TypedScalarRef::Str(a), TypedScalarRef::Str(b)) => {
                *slot = Self::String(Box::from(a), Box::from(b));
                true
            }
            (Self::Bool(min, max), TypedScalarRef::Bool(a), TypedScalarRef::Bool(b)) => {
                widen(min, max, a, b, Ord::cmp, |x| x)
            }
            (Self::I64(min, max), TypedScalarRef::I64(a), TypedScalarRef::I64(b)) => {
                widen(min, max, a, b, Ord::cmp, |x| x)
            }
            (Self::F64(min, max), TypedScalarRef::F64(a), TypedScalarRef::F64(b)) => widen(
                min,
                max,
                canonical_f64(a),
                canonical_f64(b),
                f64::total_cmp,
                |x| x,
            ),
            (Self::String(min, max), TypedScalarRef::Str(a), TypedScalarRef::Str(b)) => widen(
                min,
                max,
                a,
                b,
                |s, cur| s.as_bytes().cmp(cur.as_bytes()),
                Box::from,
            ),
            _ => unreachable!("validated synopsis extrema match scalar domain"),
        }
    }

    fn expand_scalar(&mut self, scalar: TypedScalarRef<'_>) -> bool {
        self.widen_pair(scalar, scalar)
    }

    fn merge_from(&mut self, source: &Self) -> bool {
        source
            .as_scalar_pair()
            .is_some_and(|(lo, hi)| self.widen_pair(lo, hi))
    }
}

fn widen<T, U: Copy>(
    min: &mut T,
    max: &mut T,
    lo: U,
    hi: U,
    cmp: impl Fn(&U, &T) -> Ordering,
    to_owned: impl Fn(U) -> T,
) -> bool {
    let mut changed = false;
    if cmp(&lo, min) == Ordering::Less {
        *min = to_owned(lo);
        changed = true;
    }
    if cmp(&hi, max) == Ordering::Greater {
        *max = to_owned(hi);
        changed = true;
    }
    changed
}

/// One field's conservative synopsis state.
#[derive(Clone, PartialEq)]
pub struct FieldSynopsis {
    extrema: FieldExtrema,
    has_null: bool,
}

impl FieldSynopsis {
    /// Returns whether the synopsis has observed NULL.
    #[must_use]
    pub const fn has_null(&self) -> bool {
        self.has_null
    }

    /// Returns whether the synopsis has observed at least one non-NULL value.
    #[must_use]
    pub(crate) const fn has_non_null(&self) -> bool {
        !self.extrema.is_empty()
    }

    /// Returns the minimum observed non-NULL value.
    #[must_use]
    pub fn minimum(&self) -> Option<Value> {
        self.extrema.as_scalar_pair().map(|(min, _)| min.to_value())
    }

    /// Returns the maximum observed non-NULL value.
    #[must_use]
    pub fn maximum(&self) -> Option<Value> {
        self.extrema.as_scalar_pair().map(|(_, max)| max.to_value())
    }

    /// Returns the compact typed extrema without constructing [`Value`].
    #[must_use]
    pub(crate) const fn extrema(&self) -> &FieldExtrema {
        &self.extrema
    }

    /// Accounted heap bytes owned by this field synopsis (including envelope
    /// and string extrema payloads).
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        let string_bytes = match &self.extrema {
            FieldExtrema::String(min, max) => min.len().saturating_add(max.len()),
            _ => 0,
        };
        (size_of::<Self>() as u64).saturating_add(string_bytes as u64)
    }
}

impl fmt::Debug for FieldSynopsis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("FieldSynopsis([REDACTED])")
    }
}

/// Conservative synopses aligned with the synopsis-tracked non-Tree-Key fields
/// of an Index Manifest in ascending schema order.
#[derive(Clone, PartialEq)]
pub struct PartitionSynopsis(Box<[FieldSynopsis]>);

impl PartitionSynopsis {
    /// Creates the canonical empty synopsis for an Index Manifest's synopsis-tracked fields.
    #[must_use]
    pub fn empty(manifest: &IndexManifest) -> Self {
        Self(
            manifest
                .synopsis_field_indices()
                .iter()
                .map(|_| FieldSynopsis {
                    extrema: FieldExtrema::Empty,
                    has_null: false,
                })
                .collect(),
        )
    }

    /// Monotonically expands this synopsis with one exact Leaf Entry projection.
    ///
    /// `projection` contains the non-Tree-Key fields of `manifest` in ascending
    /// schema order (including any `SynopsisConfig::None` fields, which are
    /// validated against the schema and omitted from the synopsis). Delete and
    /// source-side movement deliberately do not call this method or otherwise
    /// shrink historical state. A split or merge target starts empty and calls
    /// this method once for each entry actually moved into it.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if the projection or existing synopsis does
    /// not match the Index Manifest.
    ///
    /// On success, returns whether the persisted Synopsis changed.
    pub fn expand(&mut self, manifest: &IndexManifest, projection: &[Value]) -> Result<bool> {
        validate_synopsis_shape(self, manifest)?;
        validate_projection(projection, manifest.leaf_field_schemas())?;
        Ok(self.expand_fields_unchecked(manifest, projection))
    }

    /// Monotonically expands an already-validated synopsis with one
    /// schema-validated Leaf Entry projection, skipping per-record full-shape
    /// re-validation in trusted internal write/build loops.
    pub(crate) fn expand_validated(
        &mut self,
        manifest: &IndexManifest,
        projection: &[Value],
    ) -> bool {
        debug_assert!(validate_synopsis_shape(self, manifest).is_ok());
        debug_assert!(validate_projection(projection, manifest.leaf_field_schemas()).is_ok());
        self.expand_fields_unchecked(manifest, projection)
    }

    fn expand_fields_unchecked(&mut self, manifest: &IndexManifest, projection: &[Value]) -> bool {
        let leaf_ordinals = manifest.leaf_field_ordinals();

        let mut changed = false;
        for (synopsis, &schema_idx) in self
            .0
            .iter_mut()
            .zip(manifest.synopsis_field_indices().iter())
        {
            let leaf_idx = usize::from(
                leaf_ordinals[schema_idx]
                    .expect("synopsis-tracked field is always a non-Tree-Key field")
                    .get()
                    - 1,
            );
            changed |= expand_field(synopsis, &projection[leaf_idx]);
        }
        changed
    }

    /// Monotonically merges `other` into this synopsis.
    ///
    /// Computes the exact join-semilattice union per non-Tree-Key field:
    /// `has_null` OR and typed minimum/maximum bounds.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if either synopsis does not match the Index
    /// Manifest.
    ///
    /// On success, returns whether this synopsis changed.
    pub fn merge(&mut self, manifest: &IndexManifest, other: &Self) -> Result<bool> {
        validate_synopsis_shape(self, manifest)?;
        validate_synopsis_shape(other, manifest)?;

        let mut changed = false;
        for (target, source) in self.0.iter_mut().zip(other.0.iter()) {
            changed |= merge_field(target, source);
        }
        Ok(changed)
    }

    /// Returns synopsis-tracked field synopses in ascending schema order.
    #[must_use]
    pub fn fields(&self) -> &[FieldSynopsis] {
        &self.0
    }

    /// Accounted heap bytes owned by this persisted `PartitionSynopsis`.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        self.0.iter().fold(size_of::<Self>() as u64, |acc, field| {
            acc.saturating_add(field.heap_bytes())
        })
    }

    pub(crate) fn has_shape_for(&self, manifest: &IndexManifest) -> bool {
        validate_synopsis_shape(self, manifest).is_ok()
    }

    /// Decodes a canonical framed `PartitionSynopsis` directly from raw KV bytes
    /// without constructing `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) fn decode_raw(bytes: bytes::Bytes, manifest: &IndexManifest) -> Result<Self> {
        if bytes.len() > MAX_SYNOPSIS_BYTES {
            return Err(corrupt());
        }
        let mut decoder = Decoder::framed(super::ValueKind::PartitionSynopsis, bytes)?;
        let synopsis = decode_partition_synopsis(&mut decoder, manifest)?;
        decoder.finish()?;
        Ok(synopsis)
    }
}

impl fmt::Debug for PartitionSynopsis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PartitionSynopsis([REDACTED])")
    }
}

/// Validates a synopsis against its index configuration before encoding its
/// ordered synopsis-tracked fields. Rejects indexes with no synopsis-tracked fields.
pub(super) fn encode_partition_synopsis(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    synopsis: &PartitionSynopsis,
) -> Result<()> {
    if !manifest.has_synopsis() {
        return Err(Error::invalid_argument());
    }
    validate_synopsis_shape(synopsis, manifest)?;
    let synopsis_indices = manifest.synopsis_field_indices();
    encoder.u16(u16::try_from(synopsis_indices.len()).map_err(|_| Error::invalid_argument())?);
    for field_synopsis in synopsis.fields() {
        let has_non_null = field_synopsis.has_non_null();
        encoder.u8(u8::from(field_synopsis.has_null) | (u8::from(has_non_null) << 1));
        if let Some((minimum, maximum)) = field_synopsis.extrema.as_scalar_pair() {
            visit_scalar_bytes(minimum, |bytes| encoder.bytes(bytes));
            visit_scalar_bytes(maximum, |bytes| encoder.bytes(bytes));
        }
    }
    if encoder.len() > MAX_SYNOPSIS_BYTES {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Decodes configured synopsis-tracked fields and validates wire framing,
/// nullability, and extrema order fail-closed.
pub(super) fn decode_partition_synopsis(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<PartitionSynopsis> {
    if !manifest.has_synopsis() {
        return Err(corrupt());
    }
    let schema = manifest.config().fields();
    let synopsis_indices = manifest.synopsis_field_indices();
    if usize::from(decoder.u16()?) != synopsis_indices.len() {
        return Err(corrupt());
    }
    let mut fields = Vec::with_capacity(synopsis_indices.len());
    for &schema_idx in synopsis_indices {
        let field = &schema[schema_idx];
        let flags = decoder.u8()?;
        if flags & !0b11 != 0 {
            return Err(corrupt());
        }
        let has_null = flags & 1 != 0;
        if has_null && !field.is_nullable() {
            return Err(corrupt());
        }
        let has_non_null = flags & 2 != 0;
        let extrema = if has_non_null {
            decode_field_extrema(decoder, field.data_type())?
        } else {
            FieldExtrema::Empty
        };
        fields.push(FieldSynopsis { extrema, has_null });
    }
    Ok(PartitionSynopsis(fields.into_boxed_slice()))
}

fn decode_ordered_pair<T>(
    decoder: &mut Decoder,
    tag: u8,
    mut read: impl FnMut(&mut Decoder) -> Result<T>,
    ordered: impl FnOnce(&T, &T) -> bool,
) -> Result<(T, T)> {
    let mut one = || -> Result<T> {
        if decoder.u8()? != tag {
            return Err(corrupt());
        }
        read(decoder)
    };
    let (lo, hi) = (one()?, one()?);
    ordered(&lo, &hi).then_some((lo, hi)).ok_or_else(corrupt)
}

fn decode_field_extrema(decoder: &mut Decoder, data_type: DataType) -> Result<FieldExtrema> {
    match data_type {
        DataType::Bool => {
            let (lo, hi) = decode_ordered_pair(decoder, 1, Decoder::bool, |a, b| a <= b)?;
            Ok(FieldExtrema::Bool(lo, hi))
        }
        DataType::I64 => {
            let (lo, hi) = decode_ordered_pair(decoder, 2, Decoder::i64, |a, b| a <= b)?;
            Ok(FieldExtrema::I64(lo, hi))
        }
        DataType::F64 => {
            let (lo, hi) = decode_ordered_pair(decoder, 3, Decoder::canonical_f64, |a, b| {
                a.total_cmp(b) != Ordering::Greater
            })?;
            Ok(FieldExtrema::F64(lo, hi))
        }
        DataType::String => {
            let (lo, hi) = decode_ordered_pair(
                decoder,
                4,
                |d| {
                    let raw = d.sized_slice(MAX_STRING_BYTES)?;
                    Ok(Box::<str>::from(
                        std::str::from_utf8(raw).map_err(|_| corrupt())?,
                    ))
                },
                |a, b| a.as_bytes() <= b.as_bytes(),
            )?;
            Ok(FieldExtrema::String(lo, hi))
        }
    }
}

fn validate_synopsis_shape(synopsis: &PartitionSynopsis, manifest: &IndexManifest) -> Result<()> {
    let schema = manifest.config().fields();
    let synopsis_indices = manifest.synopsis_field_indices();
    if synopsis.fields().len() != synopsis_indices.len() {
        return Err(Error::invalid_argument());
    }
    for (field_synopsis, &schema_idx) in synopsis.fields().iter().zip(synopsis_indices) {
        validate_field_synopsis(field_synopsis, &schema[schema_idx])?;
    }
    Ok(())
}

fn validate_projection(projection: &[Value], fields: &[FieldSchema]) -> Result<()> {
    if projection.len() != fields.len() {
        return Err(Error::invalid_argument());
    }
    for (value, field) in projection.iter().zip(fields) {
        if matches!(value, Value::Null) {
            if !field.is_nullable() {
                return Err(Error::invalid_argument());
            }
        } else {
            let _ = TypedScalarRef::from_value(field.data_type(), value)?;
        }
    }
    Ok(())
}

/// Expands one already validated field without introducing a failure point.
fn expand_field(synopsis: &mut FieldSynopsis, value: &Value) -> bool {
    let scalar = match value {
        Value::Null => {
            let changed = !synopsis.has_null;
            synopsis.has_null = true;
            return changed;
        }
        Value::Bool(v) => TypedScalarRef::Bool(*v),
        Value::I64(v) => TypedScalarRef::I64(*v),
        Value::F64(v) => TypedScalarRef::F64(canonical_f64(*v)),
        Value::String(v) => TypedScalarRef::Str(v),
    };
    synopsis.extrema.expand_scalar(scalar)
}

/// Merges one already validated field synopsis into `target`.
fn merge_field(target: &mut FieldSynopsis, source: &FieldSynopsis) -> bool {
    let mut changed = false;
    if source.has_null && !target.has_null {
        target.has_null = true;
        changed = true;
    }
    changed |= target.extrema.merge_from(&source.extrema);
    changed
}

/// Checks null presence and typed bounds against the field schema.
fn validate_field_synopsis(synopsis: &FieldSynopsis, field: &FieldSchema) -> Result<()> {
    if synopsis.has_null && !field.is_nullable() {
        return Err(Error::invalid_argument());
    }
    synopsis.extrema.validate(field.data_type())
}

#[cfg(test)]
mod tests {
    use crate::api::{
        DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric, Value,
    };

    use crate::storage::values::IndexLifecycle;

    use super::{IndexManifest, PartitionSynopsis};

    #[test]
    fn expansion_is_atomic_and_canonical() {
        let fields = vec![
            FieldSchema::new("number", DataType::I64)
                .unwrap()
                .nullable(),
            FieldSchema::new("float", DataType::F64).unwrap(),
        ];
        let manifest = manifest(fields);
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        assert!(
            synopsis
                .expand(&manifest, &[Value::Null, Value::F64(-0.0)])
                .unwrap()
        );
        synopsis
            .expand(&manifest, &[Value::I64(5), Value::F64(2.0)])
            .unwrap();
        synopsis
            .expand(&manifest, &[Value::I64(-2), Value::F64(-1.0)])
            .unwrap();
        assert!(
            !synopsis
                .expand(&manifest, &[Value::I64(5), Value::F64(-1.0)])
                .unwrap()
        );

        assert!(synopsis.fields()[0].has_null());
        assert_eq!(synopsis.fields()[0].minimum(), Some(Value::I64(-2)));
        assert_eq!(synopsis.fields()[0].maximum(), Some(Value::I64(5)));
        assert_eq!(synopsis.fields()[1].minimum(), Some(Value::F64(-1.0)));
        assert_eq!(synopsis.fields()[1].maximum(), Some(Value::F64(2.0)));

        let before = synopsis.clone();
        assert_eq!(
            synopsis
                .expand(&manifest, &[Value::I64(7), Value::F64(f64::NAN)])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(synopsis, before);
    }

    #[test]
    fn tree_key_fields_are_omitted_from_partition_synopsis() {
        let fields = vec![
            FieldSchema::new("tenant", DataType::String).unwrap(),
            FieldSchema::new("score", DataType::I64).unwrap(),
            FieldSchema::new("region", DataType::I64).unwrap(),
        ];
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0), FieldId(2)])
            .unwrap();
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            config,
            [0; 32],
        )
        .unwrap();
        assert!(manifest.has_synopsis());
        assert_eq!(manifest.synopsis_field_indices(), &[1]);

        let mut synopsis = PartitionSynopsis::empty(&manifest);
        assert_eq!(synopsis.fields().len(), 1);
        let leaf_fields = manifest
            .project_leaf_fields(&[Value::String("t1".into()), Value::I64(42), Value::I64(7)])
            .unwrap();
        assert_eq!(leaf_fields.as_ref(), &[Value::I64(42)]);
        synopsis.expand(&manifest, &leaf_fields).unwrap();
        assert_eq!(synopsis.fields()[0].minimum(), Some(Value::I64(42)));
        assert_eq!(synopsis.fields()[0].maximum(), Some(Value::I64(42)));
    }

    #[test]
    fn merge_computes_exact_union_of_nulls_and_extrema() {
        let fields = vec![
            FieldSchema::new("number", DataType::I64)
                .unwrap()
                .nullable(),
            FieldSchema::new("float", DataType::F64).unwrap(),
        ];
        let manifest = manifest(fields);
        let mut left = PartitionSynopsis::empty(&manifest);
        left.expand(&manifest, &[Value::I64(5), Value::F64(1.0)])
            .unwrap();
        let mut right = PartitionSynopsis::empty(&manifest);
        right
            .expand(&manifest, &[Value::Null, Value::F64(-2.0)])
            .unwrap();
        right
            .expand(&manifest, &[Value::I64(-3), Value::F64(4.0)])
            .unwrap();

        let mut expected = PartitionSynopsis::empty(&manifest);
        expected
            .expand(&manifest, &[Value::I64(5), Value::F64(1.0)])
            .unwrap();
        expected
            .expand(&manifest, &[Value::Null, Value::F64(-2.0)])
            .unwrap();
        expected
            .expand(&manifest, &[Value::I64(-3), Value::F64(4.0)])
            .unwrap();

        assert!(left.merge(&manifest, &right).unwrap());
        assert_eq!(left, expected);
        // Merging again or merging an empty synopsis is an idempotent no-op.
        assert!(!left.merge(&manifest, &right).unwrap());
        assert!(
            !left
                .merge(&manifest, &PartitionSynopsis::empty(&manifest))
                .unwrap()
        );

        let other_manifest =
            super::tests::manifest(vec![FieldSchema::new("x", DataType::Bool).unwrap()]);
        assert_eq!(
            left.merge(&manifest, &PartitionSynopsis::empty(&other_manifest))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn expand_validated_matches_expand() {
        let manifest = manifest(vec![
            FieldSchema::new("b", DataType::Bool).unwrap().nullable(),
            FieldSchema::new("i", DataType::I64).unwrap().nullable(),
            FieldSchema::new("f", DataType::F64).unwrap().nullable(),
            FieldSchema::new("s", DataType::String).unwrap().nullable(),
        ]);
        let rows = [
            [
                Value::Null,
                Value::I64(10),
                Value::F64(-0.0),
                Value::String("b".into()),
            ],
            [
                Value::Bool(true),
                Value::Null,
                Value::F64(-2.5),
                Value::String("a".into()),
            ],
            [
                Value::Bool(false),
                Value::I64(-3),
                Value::F64(4.0),
                Value::String("z".into()),
            ],
            [
                Value::Bool(true),
                Value::I64(10),
                Value::F64(0.0),
                Value::String("b".into()),
            ],
        ];
        let (mut checked, mut fast) = (
            PartitionSynopsis::empty(&manifest),
            PartitionSynopsis::empty(&manifest),
        );
        for row in &rows {
            assert_eq!(
                checked.expand(&manifest, row).unwrap(),
                fast.expand_validated(&manifest, row)
            );
        }
        assert_eq!(fast, checked);
    }

    fn manifest(fields: Vec<FieldSchema>) -> IndexManifest {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap();
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            config,
            [0; 32],
        )
        .unwrap()
    }
}
