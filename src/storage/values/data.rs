//! Shared schema-directed vector and field encoding.

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value};

use super::corrupt;
use super::wire::{Decoder, Encoder, canonical_f64_bits};

/// Returns the exact maximum encoded length of one non-NULL typed value.
pub(super) const fn maximum_typed_value_len(data_type: DataType) -> usize {
    match data_type {
        DataType::Bool => 2,
        DataType::I64 | DataType::F64 => 9,
        DataType::String => 1 + 4 + MAX_STRING_BYTES,
    }
}

pub(super) fn encode_vector(encoder: &mut Encoder, dimension: usize, vector: &[f32]) -> Result<()> {
    if vector.len() != dimension {
        return Err(Error::invalid_argument());
    }
    let encoded_bytes = dimension
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(4))
        .ok_or_else(Error::invalid_argument)?;
    encoder.reserve(encoded_bytes);
    encoder.u32(u32::try_from(dimension).map_err(|_| Error::invalid_argument())?);
    for component in vector {
        encoder.f32(*component)?;
    }
    Ok(())
}

pub(super) fn decode_vector(decoder: &mut Decoder, dimension: usize) -> Result<Box<[f32]>> {
    if usize::try_from(decoder.u32()?).map_err(|_| corrupt())? != dimension {
        return Err(corrupt());
    }
    decoder.canonical_f32s(dimension)
}

pub(super) fn decode_vector_into(
    decoder: &mut Decoder,
    dimension: usize,
    dst: &mut [f32],
) -> Result<()> {
    if dst.len() != dimension
        || usize::try_from(decoder.u32()?).map_err(|_| corrupt())? != dimension
    {
        return Err(corrupt());
    }
    decoder.canonical_f32s_into(dst)
}

pub(super) fn validate_vector(decoder: &mut Decoder, dimension: usize) -> Result<()> {
    if usize::try_from(decoder.u32()?).map_err(|_| corrupt())? != dimension {
        return Err(corrupt());
    }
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

pub(super) fn encode_typed_value(
    encoder: &mut Encoder,
    data_type: DataType,
    nullable: bool,
    value: &Value,
) -> Result<()> {
    visit_typed_value_bytes(data_type, nullable, value, |bytes| encoder.bytes(bytes))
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
            visit(&[1, u8::from(*value)]);
        }
        Value::I64(value) if data_type == DataType::I64 => {
            visit(&[2]);
            visit(&value.to_be_bytes());
        }
        Value::F64(value) if data_type == DataType::F64 => {
            let bits = canonical_f64_bits(*value)?;
            visit(&[3]);
            visit(&bits.to_be_bytes());
        }
        Value::String(value) if data_type == DataType::String => {
            if value.len() > MAX_STRING_BYTES {
                return Err(Error::invalid_argument());
            }
            visit(&[4]);
            visit(
                &u32::try_from(value.len())
                    .map_err(|_| Error::invalid_argument())?
                    .to_be_bytes(),
            );
            visit(value.as_bytes());
        }
        _ => return Err(Error::invalid_argument()),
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
