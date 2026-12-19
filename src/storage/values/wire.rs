//! Canonical framing and primitive wire encoding shared by persistent KV values
//! and Bulk Build boundary tokens, plain row shuffles, and spill scratch.
//!
//! Integers and canonical `f64` values use big-endian bytes; canonical `f32`
//! vectors use little-endian bytes (`-0.0` normalized to `+0.0` on encode and
//! rejected on decode, non-finite values rejected). Persistent value entry
//! points ([`Encoder::finish`], [`Decoder::framed`], [`Decoder::raw`]) enforce
//! [`MAX_VALUE_BYTES`]; unbounded entry points ([`Encoder::into_bytes`],
//! [`Decoder::unbounded`]) serve multi-MiB Bulk Build tokens, row shuffles, and spill frames.

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::storage::FORMAT_VERSION;

use super::{MAX_VALUE_BYTES, ValueKind};

/// Magic-tagged, [`FORMAT_VERSION`]-checked, `xxh3_64`-checksummed boundary frame codec.
///
/// Wire layout: `magic (7 bytes) || u16(FORMAT_VERSION) || u8(kind) || body || u64(xxh3_64)`.
/// A version mismatch returns [`ErrorKind::UnsupportedFormat`]; truncation, bad magic, bad
/// checksum, or kind mismatch returns [`ErrorKind::Corruption`].
#[derive(Clone, Copy)]
pub(crate) struct ChecksummedFrame {
    magic: &'static [u8; 7],
}

impl ChecksummedFrame {
    /// Bytes preceding the body (`magic[7] || version[2] || kind[1]`).
    pub(crate) const PREFIX_BYTES: usize = 7 + 2 + 1;

    /// Trailing big-endian `xxh3_64` checksum size in bytes.
    pub(crate) const CHECKSUM_BYTES: usize = 8;

    /// Creates a frame codec bound to a 7-byte ASCII `magic` tag (e.g., `b"KTANNBF"` or `b"KTANNVF"`).
    pub(crate) const fn new(magic: &'static [u8; 7]) -> Self {
        Self { magic }
    }

    /// Starts a checksummed frame of `kind`; the returned [`Encoder`] already holds the frame prefix.
    pub(crate) fn writer(self, kind: u8) -> Encoder {
        let mut w = Encoder::with_capacity(64);
        w.bytes(self.magic);
        w.u16(FORMAT_VERSION);
        w.u8(kind);
        w
    }

    /// Finalizes a frame started by [`Self::writer`] by appending its big-endian `xxh3_64` checksum.
    pub(crate) fn finish(w: Encoder) -> Bytes {
        let mut buf = w.into_bytes();
        let sum = xxh3_64(&buf);
        buf.reserve_exact(Self::CHECKSUM_BYTES);
        buf.extend_from_slice(&sum.to_be_bytes());
        Bytes::from(buf)
    }

    /// Encodes one framed value of `kind`, appending the trailing `xxh3_64` checksum.
    pub(crate) fn build(
        self,
        kind: u8,
        encode: impl FnOnce(&mut Encoder) -> Result<()>,
    ) -> Result<Bytes> {
        let mut w = self.writer(kind);
        encode(&mut w)?;
        Ok(Self::finish(w))
    }

    /// Validates `magic`, [`FORMAT_VERSION`], and trailing `xxh3_64`, returning `(kind, body)`.
    pub(crate) fn decode(self, bytes: &[u8]) -> Result<(u8, &[u8])> {
        if bytes.len() < Self::PREFIX_BYTES + Self::CHECKSUM_BYTES || &bytes[..7] != self.magic {
            return Err(Error::corruption());
        }
        if u16::from_be_bytes([bytes[7], bytes[8]]) != FORMAT_VERSION {
            return Err(Error::new(ErrorKind::UnsupportedFormat));
        }
        let (framed, sum) = bytes.split_at(bytes.len() - Self::CHECKSUM_BYTES);
        if xxh3_64(framed).to_be_bytes() != sum {
            return Err(Error::corruption());
        }
        Ok((bytes[9], &framed[Self::PREFIX_BYTES..]))
    }

    /// Validates `magic`, [`FORMAT_VERSION`], checksum, and exact `expected_kind`, returning the body slice.
    pub(crate) fn decode_kind(self, bytes: &[u8], expected_kind: u8) -> Result<&[u8]> {
        let (kind, body) = self.decode(bytes)?;
        if kind != expected_kind {
            return Err(Error::corruption());
        }
        Ok(body)
    }

    /// Validates `magic`, [`FORMAT_VERSION`], checksum, and exact `expected_kind`, returning a
    /// zero-copy [`Bytes`] body slice.
    pub(crate) fn decode_bytes(self, bytes: &Bytes, expected_kind: u8) -> Result<Bytes> {
        self.decode_kind(bytes, expected_kind)?;
        Ok(Self::validated_body(bytes))
    }

    /// Returns the zero-copy body slice of a frame already validated by [`Self::decode_bytes`]
    /// or built by [`Self::build`], without recomputing `xxh3_64`.
    pub(crate) fn validated_body(bytes: &Bytes) -> Bytes {
        debug_assert!(bytes.len() >= Self::PREFIX_BYTES + Self::CHECKSUM_BYTES);
        bytes.slice(Self::PREFIX_BYTES..bytes.len() - Self::CHECKSUM_BYTES)
    }
}

/// Builds canonical wire payloads; format-specific callers supply the field order.
pub(crate) struct Encoder {
    bytes: Vec<u8>,
}

impl Encoder {
    pub(super) fn new(kind: ValueKind) -> Self {
        let tag = kind
            .tag()
            .expect("Encoder is only constructed for tagged persistent value kinds");
        Self { bytes: vec![tag] }
    }

    pub(crate) fn raw() -> Self {
        Self { bytes: Vec::new() }
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
        }
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        self.bytes.reserve(additional);
    }

    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(crate) fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    pub(crate) fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn len_u32(&mut self, len: usize) -> Result<u32> {
        let len = u32::try_from(len).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.u32(len);
        Ok(len)
    }

    /// Encodes a slice of canonical little-endian `f32` values (`-0.0` folded to
    /// `+0.0`), leaving the buffer unchanged if any element is non-finite.
    pub(crate) fn f32s_le(&mut self, values: &[f32]) -> Result<()> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid_argument());
        }
        let encoded_bytes = values
            .len()
            .checked_mul(4)
            .ok_or_else(Error::invalid_argument)?;
        self.bytes.reserve(encoded_bytes);
        for &value in values {
            let bits = if value == 0.0 { 0_u32 } else { value.to_bits() };
            self.bytes.extend_from_slice(&bits.to_le_bytes());
        }
        Ok(())
    }

    /// Encodes a finite canonical big-endian `f64` (`-0.0` folded to `+0.0`).
    pub(crate) fn canonical_f64(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::invalid_argument());
        }
        let bits = if value == 0.0 { 0_u64 } else { value.to_bits() };
        self.u64(bits);
        Ok(())
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }

    pub(crate) fn sized_u32_bytes(&mut self, value: &[u8]) -> Result<()> {
        self.len_u32(value.len())?;
        self.bytes(value);
        Ok(())
    }

    /// Encodes an optional value prefixed with a canonical `0`/`1` presence byte.
    pub(crate) fn opt<T>(
        &mut self,
        value: Option<&T>,
        encode: impl FnOnce(&mut Self, &T) -> Result<()>,
    ) -> Result<()> {
        match value {
            None => {
                self.u8(0);
                Ok(())
            }
            Some(v) => {
                self.u8(1);
                encode(self, v)
            }
        }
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

/// Consumes a wire buffer without reading past its bounds; callers must also require exact exhaustion.
pub(crate) struct Decoder<B = Bytes> {
    bytes: B,
    position: usize,
}

impl<B: AsRef<[u8]>> Decoder<B> {
    pub(super) fn framed(expected: ValueKind, bytes: B) -> Result<Self> {
        let Some(tag) = expected.tag() else {
            return Err(Error::corruption());
        };
        let raw = bytes.as_ref();
        if raw.is_empty() || raw.len() > MAX_VALUE_BYTES || raw[0] != tag {
            return Err(Error::corruption());
        }
        Ok(Self { bytes, position: 1 })
    }

    pub(super) fn raw(bytes: B) -> Result<Self> {
        let raw = bytes.as_ref();
        if raw.is_empty() || raw.len() > MAX_VALUE_BYTES {
            return Err(Error::corruption());
        }
        Ok(Self { bytes, position: 0 })
    }

    /// Creates a cursor over an arbitrary buffer (possibly empty or larger than [`MAX_VALUE_BYTES`]).
    pub(crate) const fn unbounded(bytes: B) -> Self {
        Self { bytes, position: 0 }
    }

    pub(super) const fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn remaining(&self) -> usize {
        self.bytes.as_ref().len() - self.position
    }

    fn take_range(&mut self, length: usize) -> Result<(usize, usize)> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(Error::corruption)?;
        if end > self.bytes.as_ref().len() {
            return Err(Error::corruption());
        }
        let start = self.position;
        self.position = end;
        Ok((start, end))
    }

    pub(crate) fn take(&mut self, length: usize) -> Result<&[u8]> {
        let (start, end) = self.take_range(length)?;
        Ok(&self.bytes.as_ref()[start..end])
    }

    pub(super) fn sized_u8_bytes(&mut self) -> Result<&[u8]> {
        let length = usize::from(self.u8()?);
        self.take(length)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| Error::corruption())
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::corruption()),
        }
    }

    /// Decodes an optional value prefixed with a canonical `0`/`1` presence byte.
    pub(crate) fn opt<T>(
        &mut self,
        decode: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<Option<T>> {
        if self.bool()? {
            Ok(Some(decode(self)?))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.array()?))
    }

    /// Reads a `u32` count whose items occupy at least `min_item_bytes` each,
    /// rejecting counts that exceed the remaining bytes before any allocation.
    pub(crate) fn count(&mut self, min_item_bytes: usize) -> Result<usize> {
        let n = usize::try_from(self.u32()?).map_err(|_| Error::corruption())?;
        if n.checked_mul(min_item_bytes.max(1))
            .is_none_or(|min| min > self.remaining())
        {
            return Err(Error::corruption());
        }
        Ok(n)
    }

    pub(super) fn logical_index_id(&mut self) -> Result<LogicalIndexId> {
        LogicalIndexId::new(self.u64()?).map_err(|_| Error::corruption())
    }

    pub(crate) fn partition_key(&mut self) -> Result<PartitionKey> {
        PartitionKey::new(self.u64()?).map_err(|_| Error::corruption())
    }

    pub(crate) fn tree_id(&mut self) -> Result<TreeId> {
        TreeId::new(self.u64()?).map_err(|_| Error::corruption())
    }

    pub(super) fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_be_bytes(self.array()?))
    }

    /// Decodes a contiguous little-endian vector after validating canonical component bits.
    pub(crate) fn canonical_f32s(&mut self, count: usize) -> Result<Box<[f32]>> {
        let byte_count = count.checked_mul(4).ok_or_else(Error::corruption)?;
        if byte_count > self.remaining() {
            return Err(Error::corruption());
        }
        let mut values = Vec::with_capacity(count);
        self.canonical_f32s_extend(count, &mut values)?;
        Ok(values.into_boxed_slice())
    }

    /// Reads and validates `count` canonical little-endian `f32` chunks
    /// (rejecting `NaN`, `±Inf`, and `-0.0`).
    fn take_canonical_f32_chunks(&mut self, count: usize) -> Result<&[[u8; 4]]> {
        let byte_count = count.checked_mul(4).ok_or_else(Error::corruption)?;
        let chunks = self.take(byte_count)?.as_chunks::<4>().0;
        let mut invalid = 0_u32;
        for &bytes in chunks {
            let bits = u32::from_le_bytes(bytes);
            invalid |=
                u32::from((bits & 0x7f80_0000) == 0x7f80_0000) | u32::from(bits == 0x8000_0000);
        }
        if invalid != 0 {
            return Err(Error::corruption());
        }
        Ok(chunks)
    }

    /// Validates `count` canonical little-endian `f32` values (rejecting `NaN`,
    /// `±Inf`, and `-0.0`) and appends them directly into `out` without
    /// pre-zeroing; leaves `out` unchanged on error.
    pub(crate) fn canonical_f32s_extend(&mut self, count: usize, out: &mut Vec<f32>) -> Result<()> {
        let chunks = self.take_canonical_f32_chunks(count)?;
        out.extend(chunks.iter().copied().map(f32::from_le_bytes));
        Ok(())
    }

    /// Validates a contiguous little-endian vector's canonical finite bits in place without allocating.
    pub(crate) fn validate_canonical_f32s(&mut self, count: usize) -> Result<()> {
        let _ = self.take_canonical_f32_chunks(count)?;
        Ok(())
    }

    pub(crate) fn canonical_f64(&mut self) -> Result<f64> {
        let bits = self.u64()?;
        let value = f64::from_bits(bits);
        if !value.is_finite() || (value == 0.0 && bits != 0) {
            return Err(Error::corruption());
        }
        Ok(value)
    }

    /// Borrows a `u32`-length-prefixed slice without slicing `Bytes` or bumping
    /// its atomic reference count.
    pub(super) fn sized_slice(&mut self, maximum: usize) -> Result<&[u8]> {
        self.sized_slice_range(0, maximum)
    }

    /// Borrows a `u32`-length-prefixed byte slice in `[minimum, maximum]` without allocating.
    pub(crate) fn sized_slice_range(&mut self, minimum: usize, maximum: usize) -> Result<&[u8]> {
        let length = usize::try_from(self.u32()?).map_err(|_| Error::corruption())?;
        if length < minimum || length > maximum {
            return Err(Error::corruption());
        }
        self.take(length)
    }

    /// Reads a `u32`-length-prefixed byte string in `[minimum, maximum]` into a freshly copied [`Bytes`].
    pub(crate) fn copy_sized_bytes(&mut self, minimum: usize, maximum: usize) -> Result<Bytes> {
        Ok(Bytes::copy_from_slice(
            self.sized_slice_range(minimum, maximum)?,
        ))
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.position != self.bytes.as_ref().len() {
            return Err(Error::corruption());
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
        self.slice_sized_bytes(0, maximum)
    }

    /// Reads a `u32`-length-prefixed byte string in `[minimum, maximum]` as a zero-copy [`Bytes`] slice.
    pub(crate) fn slice_sized_bytes(&mut self, minimum: usize, maximum: usize) -> Result<Bytes> {
        let length = usize::try_from(self.u32()?).map_err(|_| Error::corruption())?;
        if length < minimum || length > maximum {
            return Err(Error::corruption());
        }
        self.take_bytes(length)
    }

    pub(super) fn sized_u16_bytes(&mut self, maximum: usize) -> Result<Bytes> {
        let length = usize::from(self.u16()?);
        if length > maximum {
            return Err(Error::corruption());
        }
        self.take_bytes(length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbounded_codec_handles_empty_large_payloads_and_rejects_forged_counts() {
        let empty = Decoder::unbounded(&[][..]);
        assert_eq!(empty.remaining(), 0);
        empty.finish().unwrap();

        let big = vec![0xab_u8; MAX_VALUE_BYTES + 64];
        let mut w = Encoder::with_capacity(big.len() + 32);
        w.sized_u32_bytes(&big).unwrap();
        w.f32s_le(&[-0.0, 1.5, -2.25]).unwrap();
        w.canonical_f64(-0.0).unwrap();
        let raw = w.into_bytes();
        assert!(raw.len() > MAX_VALUE_BYTES);

        let mut r = Decoder::unbounded(raw.as_slice());
        assert_eq!(r.sized_slice(big.len()).unwrap(), big.as_slice());
        let decoded_f32s = r.canonical_f32s(3).unwrap();
        assert_eq!(decoded_f32s.as_ref(), &[0.0_f32, 1.5, -2.25]);
        assert_eq!(decoded_f32s[0].to_bits(), 0_u32);
        assert_eq!(r.canonical_f64().unwrap().to_bits(), 0_u64);
        r.finish().unwrap();

        // `copy_sized_bytes` enforces `[minimum, maximum]` and truncation.
        let mut sized = Encoder::raw();
        sized.sized_u32_bytes(b"ab").unwrap();
        let sized_bytes = sized.into_bytes();
        assert_eq!(
            Decoder::unbounded(sized_bytes.as_slice())
                .copy_sized_bytes(1, 4)
                .unwrap(),
            Bytes::from_static(b"ab")
        );
        assert_eq!(
            Decoder::unbounded(sized_bytes.as_slice())
                .copy_sized_bytes(3, 4)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            Decoder::unbounded(sized_bytes.as_slice())
                .copy_sized_bytes(0, 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            Decoder::unbounded(&sized_bytes[..sized_bytes.len() - 1])
                .copy_sized_bytes(0, 4)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // `canonical_f32s_extend` leaves `out` unchanged when a later element is noncanonical.
        for bad in [-0.0_f32, f32::NAN] {
            let mut raw_bad = Vec::with_capacity(8);
            raw_bad.extend_from_slice(&1.0_f32.to_le_bytes());
            raw_bad.extend_from_slice(&bad.to_bits().to_le_bytes());
            let mut out = vec![7.0_f32];
            assert_eq!(
                Decoder::unbounded(raw_bad.as_slice())
                    .canonical_f32s_extend(2, &mut out)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
            assert_eq!(out, vec![7.0_f32]);
        }

        // Forged count exceeding remaining bytes fails closed without allocating.
        let mut forged = Encoder::raw();
        forged.u32(1_000_000);
        let forged_bytes = forged.into_bytes();
        let mut r = Decoder::unbounded(forged_bytes.as_slice());
        assert_eq!(r.count(4).unwrap_err().kind(), ErrorKind::Corruption);

        // Non-finite inputs fail closed without mutating the encoder buffer.
        let mut w = Encoder::raw();
        w.u32(42);
        assert_eq!(
            w.f32s_le(&[1.0, f32::NAN]).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            w.canonical_f64(f64::INFINITY).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(w.len(), 4);
    }

    #[test]
    fn checksummed_frame_validates_magic_version_kind_and_checksum() {
        const FRAME_A: ChecksummedFrame = ChecksummedFrame::new(b"KTANNBF");
        const FRAME_B: ChecksummedFrame = ChecksummedFrame::new(b"KTANNVF");

        let encoded = FRAME_A
            .build(3, |w| {
                w.bytes(b"hello");
                Ok(())
            })
            .unwrap();
        assert_eq!(FRAME_A.decode(&encoded).unwrap(), (3, &b"hello"[..]));
        assert_eq!(
            FRAME_A.decode_bytes(&encoded, 3).unwrap().as_ref(),
            b"hello"
        );
        assert_eq!(
            FRAME_B.decode(&encoded).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            FRAME_A.decode_kind(&encoded, 4).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        let mut bad_version = encoded.to_vec();
        bad_version[8] ^= 1;
        assert_eq!(
            FRAME_A.decode(&bad_version).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );

        let mut bad_sum = encoded.to_vec();
        *bad_sum.last_mut().unwrap() ^= 1;
        assert_eq!(
            FRAME_A.decode(&bad_sum).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        assert_eq!(
            FRAME_A
                .decode(&encoded[..encoded.len() - 1])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
