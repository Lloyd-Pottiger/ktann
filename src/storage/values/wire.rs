//! Canonical framing and primitive wire encoding.

use bytes::Bytes;

use crate::api::{Error, LogicalIndexId, PartitionKey, Result};

use super::{MAX_VALUE_BYTES, ValueKind, corrupt};

/// Builds canonical big-endian value bodies; format-specific callers supply the field order.
pub(super) struct Encoder {
    bytes: Vec<u8>,
}

impl Encoder {
    pub(super) fn new(kind: ValueKind) -> Self {
        let tag = kind
            .tag()
            .expect("Encoder is only constructed for tagged persistent value kinds");
        Self { bytes: vec![tag] }
    }

    pub(super) fn raw() -> Self {
        Self { bytes: Vec::new() }
    }

    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        self.bytes.reserve(additional);
    }

    pub(super) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(super) fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    pub(super) fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn f32_le(&mut self, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::invalid_argument());
        }
        let bits = if value == 0.0 { 0_u32 } else { value.to_bits() };
        self.bytes.extend_from_slice(&bits.to_le_bytes());
        Ok(())
    }

    pub(super) fn f64(&mut self, value: f64) -> Result<()> {
        self.u64(canonical_f64_bits(value)?);
        Ok(())
    }

    pub(super) fn bytes(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }

    pub(super) fn sized_bytes(&mut self, value: &[u8], maximum: usize) -> Result<()> {
        if value.len() > maximum {
            return Err(Error::invalid_argument());
        }
        self.u32(u32::try_from(value.len()).map_err(|_| Error::invalid_argument())?);
        self.bytes(value);
        Ok(())
    }

    pub(super) fn sized_u8_bytes(&mut self, value: &[u8]) -> Result<()> {
        self.u8(u8::try_from(value.len()).map_err(|_| Error::invalid_argument())?);
        self.bytes(value);
        Ok(())
    }

    pub(super) fn sized_u16_bytes(&mut self, value: &[u8]) -> Result<()> {
        self.u16(u16::try_from(value.len()).map_err(|_| Error::invalid_argument())?);
        self.bytes(value);
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Vec<u8>> {
        if self.bytes.len() > MAX_VALUE_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(self.bytes)
    }
}

/// Returns the canonical persisted bits of a finite value; positive zero is
/// the only canonical zero.
pub(super) fn canonical_f64_bits(value: f64) -> Result<u64> {
    if !value.is_finite() {
        return Err(Error::invalid_argument());
    }
    Ok(if value == 0.0 { 0 } else { value.to_bits() })
}

/// Consumes a value body without reading past its bounds; callers must also require exact exhaustion.
pub(super) struct Decoder<B = Bytes> {
    bytes: B,
    position: usize,
}

impl<B: AsRef<[u8]>> Decoder<B> {
    pub(super) fn framed(expected: ValueKind, bytes: B) -> Result<Self> {
        let Some(tag) = expected.tag() else {
            return Err(corrupt());
        };
        let raw = bytes.as_ref();
        if raw.is_empty() || raw.len() > MAX_VALUE_BYTES || raw[0] != tag {
            return Err(corrupt());
        }
        Ok(Self { bytes, position: 1 })
    }

    pub(super) fn raw(bytes: B) -> Result<Self> {
        let raw = bytes.as_ref();
        if raw.is_empty() || raw.len() > MAX_VALUE_BYTES {
            return Err(corrupt());
        }
        Ok(Self { bytes, position: 0 })
    }

    pub(super) const fn position(&self) -> usize {
        self.position
    }

    fn take_range(&mut self, length: usize) -> Result<(usize, usize)> {
        let end = self.position.checked_add(length).ok_or_else(corrupt)?;
        if end > self.bytes.as_ref().len() {
            return Err(corrupt());
        }
        let start = self.position;
        self.position = end;
        Ok((start, end))
    }

    pub(super) fn take(&mut self, length: usize) -> Result<&[u8]> {
        let (start, end) = self.take_range(length)?;
        Ok(&self.bytes.as_ref()[start..end])
    }

    pub(super) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| corrupt())
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(corrupt()),
        }
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub(super) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.array()?))
    }

    pub(super) fn logical_index_id(&mut self) -> Result<LogicalIndexId> {
        LogicalIndexId::new(self.u64()?).map_err(|_| corrupt())
    }

    pub(super) fn partition_key(&mut self) -> Result<PartitionKey> {
        PartitionKey::new(self.u64()?).map_err(|_| corrupt())
    }

    pub(super) fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_be_bytes(self.array()?))
    }

    /// Decodes a contiguous vector before checking canonical component bits.
    pub(super) fn canonical_f32s(&mut self, count: usize) -> Result<Box<[f32]>> {
        let byte_count = count.checked_mul(4).ok_or_else(corrupt)?;
        if byte_count > self.bytes.as_ref().len().saturating_sub(self.position) {
            return Err(corrupt());
        }
        let mut values = Vec::with_capacity(count);
        self.canonical_f32s_extend(count, &mut values)?;
        Ok(values.into_boxed_slice())
    }

    /// Validates `count` canonical little-endian `f32` values (rejecting `NaN`,
    /// `±Inf`, and `-0.0`) and appends them directly into `out` without
    /// pre-zeroing; leaves `out` unchanged on error.
    pub(super) fn canonical_f32s_extend(&mut self, count: usize, out: &mut Vec<f32>) -> Result<()> {
        let byte_count = count.checked_mul(4).ok_or_else(corrupt)?;
        let chunks = self.take(byte_count)?.as_chunks::<4>().0;
        let mut invalid = 0_u32;
        for &bytes in chunks {
            let bits = u32::from_le_bytes(bytes);
            invalid |=
                u32::from((bits & 0x7f80_0000) == 0x7f80_0000) | u32::from(bits == 0x8000_0000);
        }
        if invalid != 0 {
            return Err(corrupt());
        }
        out.extend(chunks.iter().copied().map(f32::from_le_bytes));
        Ok(())
    }

    /// Decodes a contiguous little-endian vector into caller-provided storage and validates canonical bits.
    pub(super) fn canonical_f32s_into(&mut self, dst: &mut [f32]) -> Result<()> {
        let byte_count = dst.len().checked_mul(4).ok_or_else(corrupt)?;
        let chunks = self.take(byte_count)?.as_chunks::<4>().0;
        let mut invalid = false;
        for (out, bytes) in dst.iter_mut().zip(chunks.iter()) {
            let bits = u32::from_le_bytes(*bytes);
            let value = f32::from_bits(bits);
            invalid |= !value.is_finite() | (bits == 0x8000_0000);
            *out = value;
        }
        if invalid {
            return Err(corrupt());
        }
        Ok(())
    }

    /// Validates a contiguous little-endian vector's canonical finite bits in place without allocating.
    pub(super) fn validate_canonical_f32s(&mut self, count: usize) -> Result<()> {
        let byte_count = count.checked_mul(4).ok_or_else(corrupt)?;
        let chunks = self.take(byte_count)?.as_chunks::<4>().0;
        let invalid = chunks.iter().fold(false, |inv, bytes| {
            let bits = u32::from_le_bytes(*bytes);
            let value = f32::from_bits(bits);
            inv | !value.is_finite() | (bits == 0x8000_0000)
        });
        if invalid {
            return Err(corrupt());
        }
        Ok(())
    }

    pub(super) fn canonical_f64(&mut self) -> Result<f64> {
        let bits = self.u64()?;
        let value = f64::from_bits(bits);
        if !value.is_finite() || (value == 0.0 && bits != 0) {
            return Err(corrupt());
        }
        Ok(value)
    }

    /// Borrows a `u32`-length-prefixed slice without slicing `Bytes` or bumping
    /// its atomic reference count.
    pub(super) fn sized_slice(&mut self, maximum: usize) -> Result<&[u8]> {
        let length = usize::try_from(self.u32()?).map_err(|_| corrupt())?;
        if length > maximum {
            return Err(corrupt());
        }
        self.take(length)
    }

    pub(super) fn finish(self) -> Result<()> {
        if self.position != self.bytes.as_ref().len() {
            return Err(corrupt());
        }
        Ok(())
    }
}

impl Decoder<Bytes> {
    pub(super) fn take_bytes(&mut self, length: usize) -> Result<Bytes> {
        let (start, end) = self.take_range(length)?;
        Ok(self.bytes.slice(start..end))
    }

    pub(super) fn sized_bytes(&mut self, maximum: usize) -> Result<Bytes> {
        let length = usize::try_from(self.u32()?).map_err(|_| corrupt())?;
        if length > maximum {
            return Err(corrupt());
        }
        self.take_bytes(length)
    }

    pub(super) fn sized_u8_bytes(&mut self) -> Result<Bytes> {
        let length = usize::from(self.u8()?);
        self.take_bytes(length)
    }

    pub(super) fn sized_u16_bytes(&mut self, maximum: usize) -> Result<Bytes> {
        let length = usize::from(self.u16()?);
        if length > maximum {
            return Err(corrupt());
        }
        self.take_bytes(length)
    }
}
