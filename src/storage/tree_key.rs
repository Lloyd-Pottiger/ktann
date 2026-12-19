//! Canonical memcomparable encoding for Tree Keys.
//!
//! A Tree Key is the ordered tuple of the declared non-null Tree Key fields.
//! Each scalar encodes to a self-delimiting byte string whose order matches
//! typed comparison:
//!
//! * `Bool` is one byte: `0x00` for `false`, `0x01` for `true`.
//! * `I64` is eight big-endian bytes of `bits ^ 0x8000_0000_0000_0000`.
//! * `F64` is eight bytes: `bits | 0x8000_0000_0000_0000` for non-negative
//!   values and `!bits` for negative values. `-0.0` is noncanonical.
//! * `String` escapes `0x00` as `0x00 0xFF` and ends with `0x00 0x00`.
//!
//! Concatenating fields preserves tuple order and makes the encoding of leading
//! fields a byte prefix of exactly the Tree Keys sharing those fields. The
//! two-byte String terminator sorts before every continuation, including an
//! escaped NUL, and cannot consume bytes from the next field or key suffix.

use std::borrow::Cow;
use std::fmt;

use bytes::{BufMut, Bytes};
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{DataType, Error, MAX_FIELDS, Result, Value};

use super::values::TypedScalarRef;

/// The maximum encoded length of a single String Tree Key field in bytes.
pub const MAX_STRING_BYTES: usize = crate::api::MAX_STRING_BYTES;
/// The maximum encoded length of a complete Tree Key in bytes.
pub const MAX_TREE_KEY_BYTES: usize = 8 * 1_024;

/// The high bit used by the memcomparable `I64` and `F64` transforms.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Domain-separates the redacted Tree Key hash from every other hash.
const TREE_KEY_HASH_DOMAIN: u64 = 0x4b54_414e_4e01_b1a0;
/// The second pass domain deriving the upper 16 hash bytes.
const TREE_KEY_HASH_SECOND_DOMAIN: u64 = 0x4b54_414e_4e01_b1a1;

/// The canonical memcomparable encoding of one Tree Key.
///
/// The bytes are opaque and always interpreted through the schema-derived field
/// types; byte order matches typed comparison. The buffer is reference-counted,
/// so decoding a persistent key shares the scanned key's allocation instead of
/// copying. `Debug` is redacted because a Tree Key carries caller field values.
#[derive(Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TreeKey(Bytes);

impl TreeKey {
    /// Encodes `values` as a memcomparable Tree Key under the ordered `types`.
    ///
    /// `types` and `values` must have the same length, and every value must be a
    /// canonical non-`Null` value of its declared type. A `String` longer than
    /// [`MAX_STRING_BYTES`], a non-finite `F64`, or a `-0.0` is rejected as
    /// [`crate::api::ErrorKind::InvalidArgument`], as is any result longer than
    /// [`MAX_TREE_KEY_BYTES`].
    pub fn encode(types: &[DataType], values: &[Value]) -> Result<Self> {
        let mut bytes = Vec::new();
        Self::append_fields(types, values, &mut bytes)?;
        if bytes.len() > MAX_TREE_KEY_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(Self(Bytes::from(bytes)))
    }

    /// The canonical encoded bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Decodes this Tree Key into its typed field values.
    ///
    /// Malformed, truncated, noncanonical, overlong, or trailing bytes fail as
    /// [`crate::api::ErrorKind::Corruption`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn values(&self, types: &[DataType]) -> Result<Vec<Value>> {
        decode_complete(types, &self.0)
    }

    /// Validates this complete encoding against ordered field types.
    pub(super) fn validate(&self, types: &[DataType]) -> Result<()> {
        check_complete(types, &self.0)
    }

    /// Appends an ordered field sequence without an intermediate key buffer.
    fn append_fields(types: &[DataType], values: &[Value], out: &mut Vec<u8>) -> Result<()> {
        if types.len() != values.len() {
            return Err(Error::invalid_argument());
        }
        for (ty, value) in types.iter().zip(values) {
            encode_scalar(*ty, value, out)?;
        }
        Ok(())
    }

    /// Validates and shares an already encoded complete Tree Key.
    ///
    /// Malformed, truncated, noncanonical, overlong, or trailing bytes fail as
    /// [`crate::api::ErrorKind::Corruption`]. The Tree Key borrows `bytes` instead of
    /// copying it.
    pub(crate) fn from_encoded(types: &[DataType], bytes: Bytes) -> Result<Self> {
        check_complete(types, &bytes)?;
        Ok(Self(bytes))
    }

    /// Validates canonical encoded Tree Key bytes against `types` without cloning.
    pub(crate) fn validate_encoded(types: &[DataType], bytes: &[u8]) -> Result<()> {
        check_complete(types, bytes)
    }

    /// Shares the canonical encoded Tree Key bytes zero-copy.
    pub(crate) fn to_bytes(&self) -> Bytes {
        self.0.clone()
    }

    /// Appends one pre-validated canonical scalar's memcomparable Tree Key bytes.
    pub(crate) fn push_scalar(scalar: TypedScalarRef<'_>, out: &mut Vec<u8>) {
        match scalar {
            TypedScalarRef::Bool(v) => out.push(u8::from(v)),
            TypedScalarRef::I64(v) => out.extend_from_slice(&((v as u64) ^ SIGN).to_be_bytes()),
            TypedScalarRef::F64(v) => out.extend_from_slice(&encode_f64_bytes(v)),
            TypedScalarRef::Str(v) => {
                debug_assert!(v.len() <= MAX_STRING_BYTES);
                push_escaped_terminated(out, v.as_bytes());
            }
        }
    }

    /// Encodes one pre-validated canonical scalar directly into a [`TreeKey`].
    pub(crate) fn encode_scalar(ty: DataType, scalar: TypedScalarRef<'_>) -> Result<Self> {
        if scalar.data_type() != ty {
            return Err(Error::invalid_argument());
        }
        let bytes = match scalar {
            TypedScalarRef::Bool(false) => Bytes::from_static(&[0x00]),
            TypedScalarRef::Bool(true) => Bytes::from_static(&[0x01]),
            TypedScalarRef::I64(v) => Bytes::copy_from_slice(&((v as u64) ^ SIGN).to_be_bytes()),
            TypedScalarRef::F64(v) => Bytes::copy_from_slice(&encode_f64_bytes(v)),
            TypedScalarRef::Str(v) => {
                let mut buf = Vec::with_capacity(v.len().saturating_add(2));
                Self::push_scalar(scalar, &mut buf);
                if buf.len() > MAX_TREE_KEY_BYTES {
                    return Err(Error::invalid_argument());
                }
                Bytes::from(buf)
            }
        };
        debug_assert!(check_complete(&[ty], &bytes).is_ok());
        Ok(Self(bytes))
    }

    /// Encodes pre-validated canonical scalars directly into a [`TreeKey`]
    /// without round-tripping through [`Value`].
    pub(crate) fn encode_scalars<'a>(
        types: &[DataType],
        scalars: impl IntoIterator<Item = TypedScalarRef<'a>>,
    ) -> Result<Self> {
        let mut iter = scalars.into_iter();
        if let &[ty] = types {
            let scalar = iter.next().ok_or_else(Error::invalid_argument)?;
            if iter.next().is_some() {
                return Err(Error::invalid_argument());
            }
            return Self::encode_scalar(ty, scalar);
        }
        let mut buf = Vec::with_capacity(types.len().saturating_mul(8));
        for &ty in types {
            let scalar = iter.next().ok_or_else(Error::invalid_argument)?;
            if scalar.data_type() != ty {
                return Err(Error::invalid_argument());
            }
            Self::push_scalar(scalar, &mut buf);
        }
        if iter.next().is_some() || buf.len() > MAX_TREE_KEY_BYTES {
            return Err(Error::invalid_argument());
        }
        debug_assert!(check_complete(types, &buf).is_ok());
        Ok(Self(Bytes::from(buf)))
    }

    /// Validates and decodes a complete encoded Tree Key slice into
    /// stack-resident borrowed scalars (allocating only for strings containing
    /// escaped NULs), then invokes `f` on the decoded slice.
    fn with_decoded_bytes<R>(
        types: &[DataType],
        bytes: &[u8],
        f: impl FnOnce(&[TypedScalarRef<'_>]) -> Result<R>,
    ) -> Result<R> {
        if bytes.len() > MAX_TREE_KEY_BYTES || types.len() > MAX_FIELDS {
            return Err(Error::corruption());
        }
        let mut decoded = std::array::from_fn::<_, MAX_FIELDS, _>(|_| DecodedScalar::Bool(false));
        let mut offset = 0_usize;
        for (slot, &ty) in decoded.iter_mut().zip(types) {
            let (scalar, consumed) = decode_scalar_borrowed(ty, &bytes[offset..])?;
            *slot = scalar;
            offset += consumed;
        }
        if offset != bytes.len() {
            return Err(Error::corruption());
        }
        let mut refs = [TypedScalarRef::Bool(false); MAX_FIELDS];
        for (dst, src) in refs.iter_mut().zip(&decoded[..types.len()]) {
            *dst = src.as_ref();
        }
        f(&refs[..types.len()])
    }

    /// Validates and decodes this Tree Key into stack-resident borrowed scalars.
    pub(crate) fn with_decoded<R>(
        &self,
        types: &[DataType],
        f: impl FnOnce(&[TypedScalarRef<'_>]) -> Result<R>,
    ) -> Result<R> {
        Self::with_decoded_bytes(types, &self.0, f)
    }
}

impl fmt::Debug for TreeKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("TreeKey([REDACTED])")
    }
}

/// The stable redacted Tree Key hash attached to verification issues
/// (ADR 0019, design `runtime-operations.md` section 6).
#[must_use]
pub(crate) fn tree_key_hash(tree_key: &TreeKey) -> [u8; 32] {
    tree_key_hash_bytes(tree_key.as_bytes())
}

/// Computes [`tree_key_hash`] directly over canonical encoded Tree Key bytes
/// without allocating a [`TreeKey`].
#[must_use]
pub(crate) fn tree_key_hash_bytes(bytes: &[u8]) -> [u8; 32] {
    let first = xxh3_128_with_seed(bytes, TREE_KEY_HASH_DOMAIN);
    let second = xxh3_128_with_seed(
        &first.to_le_bytes(),
        TREE_KEY_HASH_SECOND_DOMAIN ^ (first as u64),
    );
    let mut hash = [0; 32];
    hash[..16].copy_from_slice(&first.to_le_bytes());
    hash[16..].copy_from_slice(&second.to_le_bytes());
    hash
}

/// Reads exactly `N` bytes as an array, failing closed on truncation.
pub(super) fn take_array<const N: usize>(bytes: &[u8]) -> Result<[u8; N]> {
    let slice = bytes.get(..N).ok_or_else(Error::corruption)?;
    slice.try_into().map_err(|_| Error::corruption())
}

/// Appends `bytes` with canonical tuple escaping (`0x00` becomes `0x00 0xFF`)
/// without writing a trailing terminator.
pub(crate) fn push_escaped(out: &mut impl BufMut, bytes: &[u8]) {
    if !bytes.contains(&0x00) {
        out.put_slice(bytes);
        return;
    }
    for &byte in bytes {
        if byte == 0x00 {
            out.put_slice(&[0x00, 0xFF]);
        } else {
            out.put_u8(byte);
        }
    }
}

/// Appends `bytes` with canonical tuple escaping: `0x00` becomes `0x00 0xFF` and
/// `0x00 0x00` terminates the string. Other bytes after `0x00` are invalid.
pub(crate) fn push_escaped_terminated(out: &mut impl BufMut, bytes: &[u8]) {
    push_escaped(out, bytes);
    out.put_slice(&[0x00, 0x00]);
}

/// Decodes one tuple-escaped string whose layout was already validated by
/// [`scan_escaped_terminated`], returning its raw bytes in one exactly sized
/// buffer. The scan guarantees the input is well-formed, so the walk cannot
/// fail.
pub(crate) fn decode_escaped_terminated(bytes: &[u8], scan: &EscapedScan) -> Vec<u8> {
    debug_assert!(scan.consumed <= bytes.len());
    let mut value = Vec::with_capacity(scan.decoded_len);
    let mut offset = 0;
    while offset < scan.consumed - 2 {
        let byte = bytes[offset];
        if byte == 0x00 {
            value.push(0x00);
            offset += 2;
        } else {
            value.push(byte);
            offset += 1;
        }
    }
    value
}

/// The layout of one tuple-escaped string, scanned without decoding it.
pub(crate) struct EscapedScan {
    /// The decoded length in bytes.
    pub(crate) decoded_len: usize,
    /// The consumed length including the terminator.
    pub(crate) consumed: usize,
    /// Whether the encoded form contains any `0x00 0xFF` escape pair.
    pub(super) escaped: bool,
}

/// Scans one tuple-escaped string without materializing it. Truncated input, a
/// missing terminator, or a decoded string longer than `maximum` fails closed.
pub(crate) fn scan_escaped_terminated(bytes: &[u8], maximum: usize) -> Result<EscapedScan> {
    let mut scan = EscapedScan {
        decoded_len: 0,
        consumed: 0,
        escaped: false,
    };
    loop {
        let byte = *bytes.get(scan.consumed).ok_or_else(Error::corruption)?;
        if byte == 0x00 {
            if bytes.get(scan.consumed + 1) == Some(&0xFF) {
                scan.escaped = true;
                scan.consumed += 2;
            } else if bytes.get(scan.consumed + 1) == Some(&0x00) {
                scan.consumed += 2;
                return Ok(scan);
            } else {
                return Err(Error::corruption());
            }
        } else {
            scan.consumed += 1;
        }
        scan.decoded_len += 1;
        if scan.decoded_len > maximum {
            return Err(Error::corruption());
        }
    }
}

/// Validates one tuple-escaped String field without materializing it, returning
/// the consumed length including the terminator.
///
/// The escape pair decodes to `0x00`, an ASCII byte that no multi-byte UTF-8
/// sequence contains, so the decoded string is valid UTF-8 exactly when every
/// literal segment between escapes is; validating the borrowed segments keeps
/// the check allocation-free while accepting the same encodings as
/// [`decode_scalar_borrowed`].
fn check_string(bytes: &[u8]) -> Result<usize> {
    let mut decoded = 0;
    let mut offset = 0;
    let mut segment = 0;
    loop {
        let byte = *bytes.get(offset).ok_or_else(Error::corruption)?;
        if byte == 0x00 {
            std::str::from_utf8(&bytes[segment..offset]).map_err(|_| Error::corruption())?;
            if bytes.get(offset + 1) == Some(&0xFF) {
                offset += 2;
                segment = offset;
            } else if bytes.get(offset + 1) == Some(&0x00) {
                return Ok(offset + 2);
            } else {
                return Err(Error::corruption());
            }
        } else {
            offset += 1;
        }
        decoded += 1;
        if decoded > MAX_STRING_BYTES {
            return Err(Error::corruption());
        }
    }
}

/// Validates one scalar Tree Key field without materializing its value,
/// returning the consumed length. Byte-exact with [`decode_scalar_borrowed`]:
/// both accept exactly the canonical encodings.
fn check_scalar(ty: DataType, bytes: &[u8]) -> Result<usize> {
    match ty {
        DataType::Bool => match bytes.first() {
            Some(0x00 | 0x01) => Ok(1),
            _ => Err(Error::corruption()),
        },
        DataType::I64 => {
            take_array::<8>(bytes)?;
            Ok(8)
        }
        DataType::F64 => decode_scalar_borrowed(ty, bytes).map(|(_, consumed)| consumed),
        DataType::String => check_string(bytes),
    }
}

/// Validates a Tree Key field sequence and reports the consumed prefix length.
///
/// The buffer may be a larger key whose leading bytes are the Tree Key (a
/// partition-scoped logical key carries a suffix after it), so the length cap
/// applies to the consumed Tree Key prefix rather than to the whole buffer.
fn check_fields(types: &[DataType], bytes: &[u8]) -> Result<usize> {
    let mut offset = 0;
    for ty in types {
        offset += check_scalar(*ty, &bytes[offset..])?;
    }
    if offset > MAX_TREE_KEY_BYTES {
        return Err(Error::corruption());
    }
    Ok(offset)
}

/// Validates a complete Tree Key encoding, rejecting trailing bytes.
fn check_complete(types: &[DataType], bytes: &[u8]) -> Result<()> {
    let consumed = check_fields(types, bytes)?;
    if consumed != bytes.len() {
        return Err(Error::corruption());
    }
    Ok(())
}

fn encode_f64_bytes(value: f64) -> [u8; 8] {
    debug_assert!(value.is_finite() && !(value == 0.0 && value.is_sign_negative()));
    let bits = value.to_bits();
    let encoded = if bits & SIGN != 0 { !bits } else { bits | SIGN };
    encoded.to_be_bytes()
}

/// Encodes one scalar Tree Key field into `out`.
fn encode_scalar(ty: DataType, value: &Value, out: &mut Vec<u8>) -> Result<()> {
    let scalar = match (ty, value) {
        (DataType::Bool, Value::Bool(v)) => TypedScalarRef::Bool(*v),
        (DataType::I64, Value::I64(v)) => TypedScalarRef::I64(*v),
        (DataType::F64, Value::F64(v)) if v.is_finite() && !(*v == 0.0 && v.is_sign_negative()) => {
            TypedScalarRef::F64(*v)
        }
        (DataType::String, Value::String(v)) if v.len() <= MAX_STRING_BYTES => {
            TypedScalarRef::Str(v)
        }
        _ => return Err(Error::invalid_argument()),
    };
    TreeKey::push_scalar(scalar, out);
    Ok(())
}

enum DecodedScalar<'a> {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(Cow<'a, str>),
}

impl DecodedScalar<'_> {
    fn as_ref(&self) -> TypedScalarRef<'_> {
        match self {
            Self::Bool(v) => TypedScalarRef::Bool(*v),
            Self::I64(v) => TypedScalarRef::I64(*v),
            Self::F64(v) => TypedScalarRef::F64(*v),
            Self::Str(v) => TypedScalarRef::Str(v),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn into_value(self) -> Value {
        match self {
            Self::Bool(v) => Value::Bool(v),
            Self::I64(v) => Value::I64(v),
            Self::F64(v) => Value::F64(v),
            Self::Str(v) => Value::String(v.into_owned()),
        }
    }
}

/// Decodes one scalar Tree Key field, borrowing unescaped UTF-8 strings directly.
fn decode_scalar_borrowed(ty: DataType, bytes: &[u8]) -> Result<(DecodedScalar<'_>, usize)> {
    match ty {
        DataType::Bool => match bytes.first() {
            Some(0x00) => Ok((DecodedScalar::Bool(false), 1)),
            Some(0x01) => Ok((DecodedScalar::Bool(true), 1)),
            _ => Err(Error::corruption()),
        },
        DataType::I64 => {
            let raw = take_array::<8>(bytes)?;
            Ok((
                DecodedScalar::I64((u64::from_be_bytes(raw) ^ SIGN) as i64),
                8,
            ))
        }
        DataType::F64 => {
            let encoded = u64::from_be_bytes(take_array::<8>(bytes)?);
            let bits = if encoded & SIGN != 0 {
                encoded ^ SIGN
            } else {
                !encoded
            };
            let value = f64::from_bits(bits);
            if !value.is_finite() || (value == 0.0 && value.is_sign_negative()) {
                return Err(Error::corruption());
            }
            Ok((DecodedScalar::F64(value), 8))
        }
        DataType::String => {
            let scan = scan_escaped_terminated(bytes, MAX_STRING_BYTES)?;
            let value = if !scan.escaped {
                Cow::Borrowed(
                    std::str::from_utf8(&bytes[..scan.decoded_len])
                        .map_err(|_| Error::corruption())?,
                )
            } else {
                let raw = decode_escaped_terminated(bytes, &scan);
                Cow::Owned(String::from_utf8(raw).map_err(|_| Error::corruption())?)
            };
            Ok((DecodedScalar::Str(value), scan.consumed))
        }
    }
}

/// Decodes a complete Tree Key encoding, rejecting trailing bytes.
#[cfg(any(test, feature = "test-support"))]
fn decode_complete(types: &[DataType], bytes: &[u8]) -> Result<Vec<Value>> {
    if bytes.len() > MAX_TREE_KEY_BYTES {
        return Err(Error::corruption());
    }
    let mut values = Vec::with_capacity(types.len());
    let mut offset = 0;
    for &ty in types {
        let (scalar, consumed) = decode_scalar_borrowed(ty, &bytes[offset..])?;
        offset += consumed;
        values.push(scalar.into_value());
    }
    if offset != bytes.len() {
        return Err(Error::corruption());
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use crate::api::ErrorKind;

    use super::*;

    #[test]
    fn string_validation_and_decoding_reject_the_same_malformed_framing() {
        let assert_corrupt = |bytes: &[u8]| {
            assert_eq!(
                check_string(bytes).unwrap_err().kind(),
                ErrorKind::Corruption
            );
            assert_eq!(
                decode_scalar_borrowed(DataType::String, bytes)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        };
        // Invalid UTF-8, both literal and split across a valid NUL escape.
        for bytes in [&b"\xff\0\0"[..], b"\xc3\0\xff\xa9\0\0"] {
            assert_corrupt(bytes);
        }
        // Every second byte except the terminator and escape tags is invalid.
        for tag in 1..=254 {
            assert_corrupt(&[b'a', 0, tag, 0, 0]);
        }
        let bytes = b"a\0\xffb\0\0";
        for end in 0..bytes.len() {
            assert_corrupt(&bytes[..end]);
        }
        assert_eq!(check_string(bytes).unwrap(), bytes.len());
        let (decoded, consumed) = decode_scalar_borrowed(DataType::String, bytes).unwrap();
        assert_eq!(
            (decoded.into_value(), consumed),
            (Value::String("a\0b".into()), bytes.len())
        );
        assert!(check_complete(&[DataType::String], b"a\0\0x").is_err());
        assert!(decode_complete(&[DataType::String], b"a\0\0x").is_err());
    }
}
