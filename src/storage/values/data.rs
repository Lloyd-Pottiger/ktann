//! Shared schema-directed vector and field encoding.

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value};

use super::corrupt;
use super::wire::{Decoder, Encoder, canonical_f64_bits};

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

pub(super) fn validate_vector(decoder: &mut Decoder, dimension: usize) -> Result<()> {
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
    for (value, field) in fields.iter().zip(schema) {
        encode_typed_value(encoder, field.data_type(), field.is_nullable(), value)?;
    }
    Ok(())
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
    let mut fields = Vec::with_capacity(schema.len());
    for field in schema {
        fields.push(decode_typed_value(
            decoder,
            field.data_type(),
            field.is_nullable(),
        )?);
    }
    Ok(fields.into_boxed_slice())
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

/// Borrowed validated canonical non-NULL scalar for wire encoding and Bloom hashing.
#[derive(Clone, Copy)]
pub(super) enum TypedScalarRef<'a> {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(&'a str),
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
            let bits = if value == 0.0 {
                0.0_f64.to_bits()
            } else {
                value.to_bits()
            };
            visit(&[3]);
            visit(&bits.to_be_bytes());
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
    match value {
        Value::Null if nullable => visit(&[0]),
        Value::Bool(value) if data_type == DataType::Bool => {
            visit_scalar_bytes(TypedScalarRef::Bool(*value), visit);
        }
        Value::I64(value) if data_type == DataType::I64 => {
            visit_scalar_bytes(TypedScalarRef::I64(*value), visit);
        }
        Value::F64(value) if data_type == DataType::F64 => {
            let _ = canonical_f64_bits(*value)?;
            visit_scalar_bytes(TypedScalarRef::F64(*value), visit);
        }
        Value::String(value) if data_type == DataType::String => {
            if value.len() > MAX_STRING_BYTES {
                return Err(Error::invalid_argument());
            }
            visit_scalar_bytes(TypedScalarRef::Str(value), visit);
        }
        _ => return Err(Error::invalid_argument()),
    }
    Ok(())
}

pub(super) fn expect_value_tag(decoder: &mut Decoder, data_type: DataType) -> Result<()> {
    let expected = match data_type {
        DataType::Bool => 1,
        DataType::I64 => 2,
        DataType::F64 => 3,
        DataType::String => 4,
    };
    if decoder.u8()? != expected {
        return Err(corrupt());
    }
    Ok(())
}

pub(super) fn decode_typed_value(
    decoder: &mut Decoder,
    data_type: DataType,
    nullable: bool,
) -> Result<Value> {
    match decoder.u8()? {
        0 if nullable => Ok(Value::Null),
        1 if data_type == DataType::Bool => Ok(Value::Bool(decoder.bool()?)),
        2 if data_type == DataType::I64 => Ok(Value::I64(decoder.i64()?)),
        // `canonical_f64` already enforces finiteness and rejects `-0.0`.
        3 if data_type == DataType::F64 => Ok(Value::F64(decoder.canonical_f64()?)),
        // `sized_slice` already enforces `len <= MAX_STRING_BYTES` without `Bytes` refcount churn.
        4 if data_type == DataType::String => {
            let bytes = decoder.sized_slice(MAX_STRING_BYTES)?;
            let value = std::str::from_utf8(bytes).map_err(|_| corrupt())?;
            Ok(Value::String(value.to_owned()))
        }
        _ => Err(corrupt()),
    }
}

pub(super) fn validate_fields(decoder: &mut Decoder, schema: &[FieldSchema]) -> Result<()> {
    if usize::from(decoder.u16()?) != schema.len() {
        return Err(corrupt());
    }
    for field in schema {
        match decoder.u8()? {
            0 if field.is_nullable() => {}
            1 if field.data_type() == DataType::Bool => {
                let _ = decoder.bool()?;
            }
            2 if field.data_type() == DataType::I64 => {
                let _ = decoder.i64()?;
            }
            3 if field.data_type() == DataType::F64 => {
                let _ = decoder.canonical_f64()?;
            }
            4 if field.data_type() == DataType::String => {
                let bytes = decoder.sized_slice(MAX_STRING_BYTES)?;
                std::str::from_utf8(bytes).map_err(|_| corrupt())?;
            }
            _ => return Err(corrupt()),
        }
    }
    Ok(())
}
