//! Shared schema-directed vector and field encoding.

use std::cmp::Ordering;

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value};

use super::corrupt;
use super::wire::{Decoder, Encoder};

pub(super) fn encode_vector(encoder: &mut Encoder, dimension: usize, vector: &[f32]) -> Result<()> {
    if vector.len() != dimension {
        return Err(Error::invalid_argument());
    }
    let encoded_bytes = dimension
        .checked_mul(4)
        .ok_or_else(Error::invalid_argument)?;
    encoder.reserve(encoded_bytes);
    for &component in vector {
        encoder.f32_le(component)?;
    }
    Ok(())
}

pub(super) fn decode_vector(decoder: &mut Decoder, dimension: usize) -> Result<Box<[f32]>> {
    decoder.canonical_f32s(dimension)
}

pub(super) fn decode_vector_into(
    decoder: &mut Decoder,
    dimension: usize,
    dst: &mut [f32],
) -> Result<()> {
    if dst.len() != dimension {
        return Err(corrupt());
    }
    decoder.canonical_f32s_into(dst)
}

pub(super) fn validate_vector<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    dimension: usize,
) -> Result<()> {
    decoder.validate_canonical_f32s(dimension)
}

pub(super) fn encode_fields(
    encoder: &mut Encoder,
    schema: &[FieldSchema],
    fields: &[Value],
) -> Result<()> {
    if fields.len() != schema.len() {
        return Err(Error::invalid_argument());
    }
    encoder.u16(u16::try_from(fields.len()).map_err(|_| Error::invalid_argument())?);
    encode_leaf_fields(encoder, schema, fields)
}

/// Encodes non-Tree-Key leaf fields without a redundant count prefix (0 bytes
/// when `leaf_schema` is empty).
pub(super) fn encode_leaf_fields(
    encoder: &mut Encoder,
    leaf_schema: &[FieldSchema],
    fields: &[Value],
) -> Result<()> {
    if fields.len() != leaf_schema.len() {
        return Err(Error::invalid_argument());
    }
    for (value, field) in fields.iter().zip(leaf_schema) {
        encode_typed_value(encoder, field.data_type(), field.is_nullable(), value)?;
    }
    Ok(())
}

pub(super) fn decode_fields(decoder: &mut Decoder, schema: &[FieldSchema]) -> Result<Box<[Value]>> {
    if usize::from(decoder.u16()?) != schema.len() {
        return Err(corrupt());
    }
    decode_leaf_fields(decoder, schema)
}

/// Decodes non-Tree-Key leaf fields governed by `leaf_schema` (reads 0 bytes
/// when `leaf_schema` is empty).
pub(super) fn decode_leaf_fields(
    decoder: &mut Decoder,
    leaf_schema: &[FieldSchema],
) -> Result<Box<[Value]>> {
    if leaf_schema.is_empty() {
        return Ok(Box::default());
    }
    let mut fields = Vec::with_capacity(leaf_schema.len());
    for field in leaf_schema {
        fields.push(decode_typed_value(
            decoder,
            field.data_type(),
            field.is_nullable(),
        )?);
    }
    Ok(fields.into_boxed_slice())
}

pub(super) fn encode_typed_value(
    encoder: &mut Encoder,
    data_type: DataType,
    nullable: bool,
    value: &Value,
) -> Result<()> {
    visit_typed_value_bytes(data_type, nullable, value, |bytes| encoder.bytes(bytes))
}

/// Canonicalizes finite floating-point `-0.0` to `+0.0`.
pub(crate) const fn canonical_f64(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

/// Borrowed validated canonical non-NULL scalar shared across wire encoding,
/// Bloom hashing, synopsis comparisons, and memcomparable Tree Key codecs.
#[derive(Clone, Copy)]
pub(crate) enum TypedScalarRef<'a> {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(&'a str),
}

impl<'a> TypedScalarRef<'a> {
    /// Validates a non-NULL caller [`Value`] against `data_type`, canonicalizing `-0.0` to `+0.0`.
    pub(crate) fn from_value(data_type: DataType, value: &'a Value) -> Result<Self> {
        match (data_type, value) {
            (DataType::Bool, Value::Bool(v)) => Ok(Self::Bool(*v)),
            (DataType::I64, Value::I64(v)) => Ok(Self::I64(*v)),
            (DataType::F64, Value::F64(v)) if v.is_finite() => Ok(Self::F64(canonical_f64(*v))),
            (DataType::String, Value::String(v)) if v.len() <= MAX_STRING_BYTES => Ok(Self::Str(v)),
            _ => Err(Error::invalid_argument()),
        }
    }

    /// Returns the static scalar domain of this reference.
    pub(crate) const fn data_type(self) -> DataType {
        match self {
            Self::Bool(_) => DataType::Bool,
            Self::I64(_) => DataType::I64,
            Self::F64(_) => DataType::F64,
            Self::Str(_) => DataType::String,
        }
    }

    /// Orders two canonical scalars from the same scalar domain.
    pub(crate) fn cmp_same_domain(self, other: Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Bool(l), Self::Bool(r)) => Some(l.cmp(&r)),
            (Self::I64(l), Self::I64(r)) => Some(l.cmp(&r)),
            (Self::F64(l), Self::F64(r)) => Some(l.total_cmp(&r)),
            (Self::Str(l), Self::Str(r)) => Some(l.as_bytes().cmp(r.as_bytes())),
            _ => None,
        }
    }

    /// Materializes an owned [`Value`].
    pub(crate) fn to_value(self) -> Value {
        match self {
            Self::Bool(v) => Value::Bool(v),
            Self::I64(v) => Value::I64(v),
            Self::F64(v) => Value::F64(v),
            Self::Str(v) => Value::String(v.to_owned()),
        }
    }
}

/// Visits the canonical wire chunks for one validated non-NULL scalar.
///
/// Canonicalizes `-0.0` to `+0.0`; callers must pass finite `F64` values and
/// UTF-8 strings bounded by [`MAX_STRING_BYTES`].
pub(super) fn visit_scalar_bytes(scalar: TypedScalarRef<'_>, mut visit: impl FnMut(&[u8])) {
    match scalar {
        TypedScalarRef::Bool(value) => visit(&[1, u8::from(value)]),
        TypedScalarRef::I64(value) => {
            visit(&[2]);
            visit(&value.to_be_bytes());
        }
        TypedScalarRef::F64(value) => {
            debug_assert!(value.is_finite());
            visit(&[3]);
            visit(&canonical_f64(value).to_bits().to_be_bytes());
        }
        TypedScalarRef::Str(value) => {
            debug_assert!(value.len() <= MAX_STRING_BYTES);
            visit(&[4]);
            let len = u32::try_from(value.len()).expect("validated string fits u32");
            visit(&len.to_be_bytes());
            visit(value.as_bytes());
        }
    }
}

/// Visits the canonical wire chunks for one schema-directed typed value.
pub(super) fn visit_typed_value_bytes(
    data_type: DataType,
    nullable: bool,
    value: &Value,
    mut visit: impl FnMut(&[u8]),
) -> Result<()> {
    if matches!(value, Value::Null) {
        return if nullable {
            visit(&[0]);
            Ok(())
        } else {
            Err(Error::invalid_argument())
        };
    }
    visit_scalar_bytes(TypedScalarRef::from_value(data_type, value)?, visit);
    Ok(())
}

/// Decodes one schema-directed wire field into a borrowed canonical scalar
/// (`None` for `NULL`), failing closed on tag, range, or UTF-8 corruption.
#[inline]
pub(super) fn decode_field_scalar<'a, B: AsRef<[u8]>>(
    decoder: &'a mut Decoder<B>,
    data_type: DataType,
    nullable: bool,
) -> Result<Option<TypedScalarRef<'a>>> {
    match decoder.u8()? {
        0 if nullable => Ok(None),
        1 if data_type == DataType::Bool => Ok(Some(TypedScalarRef::Bool(decoder.bool()?))),
        2 if data_type == DataType::I64 => Ok(Some(TypedScalarRef::I64(decoder.i64()?))),
        // `canonical_f64` already enforces finiteness and rejects `-0.0`.
        3 if data_type == DataType::F64 => Ok(Some(TypedScalarRef::F64(decoder.canonical_f64()?))),
        // `sized_slice` enforces `len <= MAX_STRING_BYTES` without `Bytes` refcount churn.
        4 if data_type == DataType::String => {
            let bytes = decoder.sized_slice(MAX_STRING_BYTES)?;
            let value = std::str::from_utf8(bytes).map_err(|_| corrupt())?;
            Ok(Some(TypedScalarRef::Str(value)))
        }
        _ => Err(corrupt()),
    }
}

pub(super) fn decode_typed_value(
    decoder: &mut Decoder,
    data_type: DataType,
    nullable: bool,
) -> Result<Value> {
    Ok(decode_field_scalar(decoder, data_type, nullable)?
        .map_or(Value::Null, TypedScalarRef::to_value))
}

pub(super) fn validate_fields<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    schema: &[FieldSchema],
) -> Result<()> {
    if usize::from(decoder.u16()?) != schema.len() {
        return Err(corrupt());
    }
    validate_leaf_fields(decoder, schema)
}

/// Validates uncounted non-Tree-Key leaf fields in place without allocating.
pub(super) fn validate_leaf_fields<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    leaf_schema: &[FieldSchema],
) -> Result<()> {
    for field in leaf_schema {
        let _ = decode_field_scalar(decoder, field.data_type(), field.is_nullable())?;
    }
    Ok(())
}

/// Decodes non-Tree-Key leaf fields into `out`, reusing its allocation and
/// sharing the single canonical [`decode_field_scalar`] wire decoder.
pub(super) fn decode_leaf_fields_into<B: AsRef<[u8]>>(
    decoder: &mut Decoder<B>,
    leaf_schema: &[FieldSchema],
    out: &mut Vec<Value>,
) -> Result<()> {
    out.clear();
    for field in leaf_schema {
        out.push(
            decode_field_scalar(decoder, field.data_type(), field.is_nullable())?
                .map_or(Value::Null, TypedScalarRef::to_value),
        );
    }
    Ok(())
}
