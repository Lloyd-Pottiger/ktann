//! Persistent Partition Synopsis values.
//!
//! `PartitionSynopsis` tracks ONLY non-Tree-Key fields with `MinMax` or
//! `MinMaxBloom` configured, in ascending schema order. Indexes with zero
//! synopsis-tracked fields persist no `Synopsis` or `DrainSynopsis` KV rows;
//! attempting to encode or decode a synopsis for such an index fails closed.
//!
//! `MinMaxBloom` uses compact enhanced double-hashed multi-probe
//! Bloom summaries over both 64-bit halves `(h1, h2)` of `XXH3-128`.

use std::cmp::Ordering;
use std::fmt;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{
    DataType, Error, FieldSchema, MAX_FIELDS, MAX_STRING_BYTES, Result, Value, typed_order,
};
use crate::observe::metrics;
use crate::search::predicate::{
    CompiledPredicate, RawFieldSynopsis, RawValue, SynopsisClassification,
};

use super::MAX_SYNOPSIS_BYTES;
use super::ValueKind;
use super::corrupt;
use super::data::{decode_typed_value, encode_typed_value, visit_typed_value_bytes};
use super::manifest::{BloomParameters, IndexManifest};
use super::wire::{Decoder, Encoder};

/// Domain-separates Bloom hashes from every other persistent hash.
const BLOOM_XXH3_SEED: u64 = 0x4b54_414e_4e01_b100;

// Every legal Bloom byte index fits in u16 (`0..MAX_SYNOPSIS_BYTES = 0..65536`).
const _: () = assert!(MAX_SYNOPSIS_BYTES - 1 <= u16::MAX as usize);

fn set_bloom_bit(bytes: &mut [u8], bit: usize) -> bool {
    let byte = bit / 8;
    let mask = 1_u8 << (bit % 8);
    if bytes[byte] & mask == 0 {
        bytes[byte] |= mask;
        true
    } else {
        false
    }
}

fn merge_bloom(dst: &mut [u8], src: &[u8]) -> bool {
    let mut changed = false;
    for (target, &source) in dst.iter_mut().zip(src.iter()) {
        let newly_set = source & !*target;
        if newly_set != 0 {
            *target |= newly_set;
            changed = true;
        }
    }
    changed
}

/// One field's conservative synopsis state.
#[derive(Clone, PartialEq)]
pub struct FieldSynopsis {
    has_null: bool,
    minimum: Option<Value>,
    maximum: Option<Value>,
    bloom: Option<Box<[u8]>>,
}

impl FieldSynopsis {
    /// Creates a field synopsis.
    #[must_use]
    fn new(
        has_null: bool,
        minimum: Option<Value>,
        maximum: Option<Value>,
        bloom: Option<Box<[u8]>>,
    ) -> Self {
        Self {
            has_null,
            minimum,
            maximum,
            bloom,
        }
    }

    /// Returns whether the synopsis has observed NULL.
    #[must_use]
    pub const fn has_null(&self) -> bool {
        self.has_null
    }

    /// Returns the minimum observed non-NULL value.
    #[must_use]
    pub const fn minimum(&self) -> Option<&Value> {
        self.minimum.as_ref()
    }

    /// Returns the maximum observed non-NULL value.
    #[must_use]
    pub const fn maximum(&self) -> Option<&Value> {
        self.maximum.as_ref()
    }

    /// Returns the optional fixed-size Bloom bytes.
    #[must_use]
    pub fn bloom(&self) -> Option<&[u8]> {
        self.bloom.as_deref()
    }

    /// Accounted heap bytes owned by this field synopsis (including envelope,
    /// string extrema payloads, and optional Bloom buffer).
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        let min_bytes = match self.minimum.as_ref() {
            Some(Value::String(s)) => s.len(),
            _ => 0,
        };
        let max_bytes = match self.maximum.as_ref() {
            Some(Value::String(s)) => s.len(),
            _ => 0,
        };
        let bloom_bytes = self.bloom.as_deref().map_or(0, <[u8]>::len);
        (size_of::<Self>() as u64)
            .saturating_add(min_bytes as u64)
            .saturating_add(max_bytes as u64)
            .saturating_add(bloom_bytes as u64)
    }

    pub(crate) fn bloom_might_contain(
        &self,
        value: &Value,
        data_type: DataType,
        parameters: Option<BloomParameters>,
    ) -> bool {
        let (Some(parameters), Some(bloom)) = (parameters, self.bloom.as_deref()) else {
            return true;
        };
        bloom_bits(value, data_type, parameters)
            .all(|bit| bloom[bit / 8] & (1_u8 << (bit % 8)) != 0)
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
    /// Creates a Partition Synopsis envelope.
    #[must_use]
    fn new(fields: impl Into<Box<[FieldSynopsis]>>) -> Self {
        Self(fields.into())
    }

    /// Creates the canonical empty synopsis for an Index Manifest's synopsis-tracked fields.
    #[must_use]
    pub fn empty(manifest: &IndexManifest) -> Self {
        let bloom_params = manifest.bloom_parameters();
        Self(
            manifest
                .synopsis_field_indices()
                .iter()
                .map(|&schema_idx| FieldSynopsis {
                    has_null: false,
                    minimum: None,
                    maximum: None,
                    bloom: bloom_params[schema_idx]
                        .map(|parameters| vec![0; parameters.byte_count()].into_boxed_slice()),
                })
                .collect(),
        )
    }

    /// Monotonically expands this synopsis with one exact Leaf Entry projection.
    ///
    /// `projection` contains the non-Tree-Key fields in ascending schema order
    /// (matching [`IndexManifest::leaf_field_schemas`], including any
    /// `SynopsisConfig::None` fields which are validated against the schema and
    /// omitted from the synopsis). Delete and source-side movement deliberately
    /// do not call this method or otherwise shrink historical state. A split or
    /// merge target starts empty and calls this method once for each entry
    /// actually moved into it.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if the projection or existing synopsis does
    /// not match the Index Manifest.
    ///
    /// On success, returns whether the persisted Synopsis changed.
    pub fn expand(&mut self, manifest: &IndexManifest, projection: &[Value]) -> Result<bool> {
        validate_synopsis_shape(self, manifest)?;
        let leaf_schemas = manifest.leaf_field_schemas();
        validate_projection(projection, leaf_schemas)?;
        let schema = manifest.config().fields();
        let bloom_params = manifest.bloom_parameters();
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
            changed |= expand_field(
                synopsis,
                &projection[leaf_idx],
                schema[schema_idx].data_type(),
                bloom_params[schema_idx],
            );
        }
        Ok(changed)
    }

    /// Monotonically merges `other` into this synopsis.
    ///
    /// Computes the exact join-semilattice union per non-Tree-Key field:
    /// `has_null` OR, typed minimum and maximum, and bitwise Bloom OR. Used to
    /// combine a `ReceivingSplit` leaf's Drain Synopsis with its primary
    /// Synopsis on search, verification, and split completion.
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

    /// Verifies offline (ADR 0019) that Bloom filters agree with their recorded
    /// extrema and emptiness. Hot-path decode validates wire framing only.
    pub(crate) fn validate_bloom_consistency(&self, manifest: &IndexManifest) -> Result<()> {
        validate_synopsis_shape(self, manifest)?;
        let schema = manifest.config().fields();
        let bloom_params = manifest.bloom_parameters();
        for (field_synopsis, &schema_idx) in
            self.fields().iter().zip(manifest.synopsis_field_indices())
        {
            let field = &schema[schema_idx];
            if let (Some(bloom), Some(parameters)) =
                (field_synopsis.bloom(), bloom_params[schema_idx])
            {
                let has_set_bits = bloom.iter().any(|&byte| byte != 0);
                if field_synopsis.minimum.is_none() && has_set_bits {
                    return Err(Error::invalid_argument());
                }
                if field_synopsis.minimum.is_some() && !has_set_bits {
                    return Err(Error::invalid_argument());
                }
                if field_synopsis.minimum.as_ref().is_some_and(|minimum| {
                    !field_synopsis.bloom_might_contain(
                        minimum,
                        field.data_type(),
                        Some(parameters),
                    )
                }) || field_synopsis.maximum.as_ref().is_some_and(|maximum| {
                    !field_synopsis.bloom_might_contain(
                        maximum,
                        field.data_type(),
                        Some(parameters),
                    )
                }) {
                    return Err(Error::invalid_argument());
                }
            }
        }
        Ok(())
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

    /// Validates raw persisted `PartitionSynopsis` bytes fail-closed and
    /// classifies `predicate` directly over borrowed slices with zero heap
    /// allocations.
    pub(crate) fn classify_raw(
        raw: &[u8],
        manifest: &IndexManifest,
        predicate: &CompiledPredicate,
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        let mut fields = [RawFieldSynopsis::default(); MAX_FIELDS];
        let count = parse_raw_synopsis(raw, manifest, &mut fields)?;
        predicate.classify_raw_fields(&fields[..count], entry_count)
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
    let schema = manifest.config().fields();
    let bloom_params = manifest.bloom_parameters();
    let synopsis_indices = manifest.synopsis_field_indices();
    encoder.u16(u16::try_from(synopsis_indices.len()).map_err(|_| Error::invalid_argument())?);
    for (field_synopsis, &schema_idx) in synopsis.fields().iter().zip(synopsis_indices) {
        let field = &schema[schema_idx];
        let has_non_null = field_synopsis.minimum.is_some();
        encoder.u8(u8::from(field_synopsis.has_null) | (u8::from(has_non_null) << 1));
        if let (Some(minimum), Some(maximum)) = (&field_synopsis.minimum, &field_synopsis.maximum) {
            encode_typed_value(encoder, field.data_type(), field.is_nullable(), minimum)?;
            encode_typed_value(encoder, field.data_type(), field.is_nullable(), maximum)?;
        }
        if let Some(parameters) = bloom_params[schema_idx] {
            let bloom = field_synopsis.bloom().ok_or_else(Error::invalid_argument)?;
            encoder.sized_bytes(bloom, parameters.byte_count())?;
        }
    }
    if encoder.len() > MAX_SYNOPSIS_BYTES {
        return Err(Error::invalid_argument());
    }
    // Saturation only weakens pruning; it never breaks the conservative
    // contract. Compute popcount and record fill ratio only when encoding a
    // non-empty Bloom filter, avoiding read-path popcount tracking altogether.
    for (field_synopsis, &schema_idx) in synopsis.fields().iter().zip(synopsis_indices) {
        if field_synopsis.minimum.is_some()
            && let (Some(parameters), Some(bloom)) =
                (bloom_params[schema_idx], field_synopsis.bloom())
        {
            let set_bits: u32 = bloom.iter().map(|byte| byte.count_ones()).sum();
            if set_bits > 0 {
                metrics::bloom_fill_ratio(f64::from(set_bits) / f64::from(parameters.bit_count()));
            }
        }
    }
    Ok(())
}

/// Decodes configured synopsis-tracked fields and validates wire framing,
/// nullability, extrema order, and Bloom padding fail-closed without
/// read-path popcount scans or `XXH3-128` Bloom re-hashing (ADR 0019).
pub(super) fn decode_partition_synopsis(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<PartitionSynopsis> {
    if !manifest.has_synopsis() {
        return Err(corrupt());
    }
    let schema = manifest.config().fields();
    let bloom_params = manifest.bloom_parameters();
    let synopsis_indices = manifest.synopsis_field_indices();
    if usize::from(decoder.u16()?) != synopsis_indices.len() {
        return Err(corrupt());
    }
    let mut fields = Vec::with_capacity(synopsis_indices.len());
    for &schema_idx in synopsis_indices {
        let field = &schema[schema_idx];
        let bloom_parameters = bloom_params[schema_idx];
        let flags = decoder.u8()?;
        if flags & !0b11 != 0 {
            return Err(corrupt());
        }
        let has_null = flags & 1 != 0;
        if has_null && !field.is_nullable() {
            return Err(corrupt());
        }
        let has_non_null = flags & 2 != 0;
        let (minimum, maximum) = if has_non_null {
            let minimum = decode_typed_value(decoder, field.data_type(), false)?;
            let maximum = decode_typed_value(decoder, field.data_type(), false)?;
            if typed_order(&minimum, &maximum).ok_or_else(corrupt)? == Ordering::Greater {
                return Err(corrupt());
            }
            (Some(minimum), Some(maximum))
        } else {
            (None, None)
        };
        let bloom = bloom_parameters
            .map(|parameters| {
                let bytes = decoder.sized_slice(parameters.byte_count())?;
                validate_bloom_padding(bytes, parameters)?;
                Ok::<Box<[u8]>, Error>(Box::from(bytes))
            })
            .transpose()?;
        fields.push(FieldSynopsis::new(has_null, minimum, maximum, bloom));
    }
    Ok(PartitionSynopsis::new(fields))
}

/// Zero-copy wire cursor for validating and borrowing raw `PartitionSynopsis` bytes.
struct RawCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RawCursor<'a> {
    fn framed(bytes: &'a [u8]) -> Result<Self> {
        if bytes.is_empty()
            || bytes.len() > MAX_SYNOPSIS_BYTES
            || bytes[0] != ValueKind::PartitionSynopsis.tag()
        {
            return Err(corrupt());
        }
        Ok(Self { bytes, pos: 1 })
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(corrupt)?;
        if end > self.bytes.len() {
            return Err(corrupt());
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let raw: [u8; 2] = self.take(2)?.try_into().map_err(|_| corrupt())?;
        Ok(u16::from_be_bytes(raw))
    }

    fn u32(&mut self) -> Result<u32> {
        let raw: [u8; 4] = self.take(4)?.try_into().map_err(|_| corrupt())?;
        Ok(u32::from_be_bytes(raw))
    }

    fn i64(&mut self) -> Result<i64> {
        let raw: [u8; 8] = self.take(8)?.try_into().map_err(|_| corrupt())?;
        Ok(i64::from_be_bytes(raw))
    }

    fn canonical_f64(&mut self) -> Result<f64> {
        let raw: [u8; 8] = self.take(8)?.try_into().map_err(|_| corrupt())?;
        let bits = u64::from_be_bytes(raw);
        let value = f64::from_bits(bits);
        if !value.is_finite() || (value == 0.0 && bits != 0) {
            return Err(corrupt());
        }
        Ok(value)
    }

    fn sized_slice(&mut self, maximum: usize) -> Result<&'a [u8]> {
        let len = usize::try_from(self.u32()?).map_err(|_| corrupt())?;
        if len > maximum {
            return Err(corrupt());
        }
        self.take(len)
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.bytes.len() {
            return Err(corrupt());
        }
        Ok(())
    }
}

fn decode_raw_non_null_value<'a>(
    cursor: &mut RawCursor<'a>,
    data_type: DataType,
) -> Result<RawValue<'a>> {
    match cursor.u8()? {
        1 if data_type == DataType::Bool => match cursor.u8()? {
            0 => Ok(RawValue::Bool(false)),
            1 => Ok(RawValue::Bool(true)),
            _ => Err(corrupt()),
        },
        2 if data_type == DataType::I64 => Ok(RawValue::I64(cursor.i64()?)),
        3 if data_type == DataType::F64 => Ok(RawValue::F64(cursor.canonical_f64()?)),
        4 if data_type == DataType::String => {
            let bytes = cursor.sized_slice(MAX_STRING_BYTES)?;
            let value = std::str::from_utf8(bytes).map_err(|_| corrupt())?;
            Ok(RawValue::String(value))
        }
        _ => Err(corrupt()),
    }
}

fn raw_value_order(left: RawValue<'_>, right: RawValue<'_>) -> Option<Ordering> {
    match (left, right) {
        (RawValue::Bool(l), RawValue::Bool(r)) => Some(l.cmp(&r)),
        (RawValue::I64(l), RawValue::I64(r)) => Some(l.cmp(&r)),
        (RawValue::F64(l), RawValue::F64(r)) => l.partial_cmp(&r),
        (RawValue::String(l), RawValue::String(r)) => Some(l.as_bytes().cmp(r.as_bytes())),
        _ => None,
    }
}

/// Validates raw persisted `PartitionSynopsis` wire bytes fail-closed and
/// populates `out[..count]` with borrowed field views without heap allocations.
fn parse_raw_synopsis<'a>(
    raw: &'a [u8],
    manifest: &IndexManifest,
    out: &mut [RawFieldSynopsis<'a>; MAX_FIELDS],
) -> Result<usize> {
    if !manifest.has_synopsis() {
        return Err(corrupt());
    }
    let mut cursor = RawCursor::framed(raw)?;
    let schema = manifest.config().fields();
    let bloom_params = manifest.bloom_parameters();
    let synopsis_indices = manifest.synopsis_field_indices();
    if usize::from(cursor.u16()?) != synopsis_indices.len() {
        return Err(corrupt());
    }
    for (slot, &schema_idx) in synopsis_indices.iter().enumerate() {
        let field = &schema[schema_idx];
        let bloom_parameters = bloom_params[schema_idx];
        let flags = cursor.u8()?;
        if flags & !0b11 != 0 {
            return Err(corrupt());
        }
        let has_null = flags & 1 != 0;
        if has_null && !field.is_nullable() {
            return Err(corrupt());
        }
        let has_non_null = flags & 2 != 0;
        let (minimum, maximum) = if has_non_null {
            let minimum = decode_raw_non_null_value(&mut cursor, field.data_type())?;
            let maximum = decode_raw_non_null_value(&mut cursor, field.data_type())?;
            if raw_value_order(minimum, maximum).ok_or_else(corrupt)? == Ordering::Greater {
                return Err(corrupt());
            }
            (Some(minimum), Some(maximum))
        } else {
            (None, None)
        };
        let bloom = bloom_parameters
            .map(|parameters| {
                let bytes = cursor.sized_slice(parameters.byte_count())?;
                validate_bloom_padding(bytes, parameters)?;
                Ok::<&'a [u8], Error>(bytes)
            })
            .transpose()?;
        out[slot] = RawFieldSynopsis {
            has_null,
            minimum,
            maximum,
            bloom,
        };
    }
    cursor.finish()?;
    Ok(synopsis_indices.len())
}

fn validate_synopsis_shape(synopsis: &PartitionSynopsis, manifest: &IndexManifest) -> Result<()> {
    let schema = manifest.config().fields();
    let bloom_params = manifest.bloom_parameters();
    let synopsis_indices = manifest.synopsis_field_indices();
    if synopsis.fields().len() != synopsis_indices.len() {
        return Err(Error::invalid_argument());
    }
    for (field_synopsis, &schema_idx) in synopsis.fields().iter().zip(synopsis_indices) {
        validate_field_synopsis(
            field_synopsis,
            &schema[schema_idx],
            bloom_params[schema_idx],
        )?;
    }
    Ok(())
}

fn validate_projection(projection: &[Value], fields: &[FieldSchema]) -> Result<()> {
    if projection.len() != fields.len() {
        return Err(Error::invalid_argument());
    }
    for (value, field) in projection.iter().zip(fields) {
        match value {
            Value::Null if field.is_nullable() => {}
            Value::Null => return Err(Error::invalid_argument()),
            value => validate_non_null_value(value, field.data_type())?,
        }
    }
    Ok(())
}

/// Expands one already validated field without introducing a failure point.
fn expand_field(
    synopsis: &mut FieldSynopsis,
    value: &Value,
    data_type: DataType,
    bloom_parameters: Option<BloomParameters>,
) -> bool {
    if matches!(value, Value::Null) {
        let changed = !synopsis.has_null;
        synopsis.has_null = true;
        return changed;
    }

    let replace_minimum = synopsis
        .minimum
        .as_ref()
        .is_none_or(|minimum| value_order(value, minimum) == Ordering::Less);
    let replace_maximum = synopsis
        .maximum
        .as_ref()
        .is_none_or(|maximum| value_order(value, maximum) == Ordering::Greater);
    if replace_minimum {
        synopsis.minimum = Some(canonical_value(value));
    }
    if replace_maximum {
        synopsis.maximum = Some(canonical_value(value));
    }

    let mut changed = replace_minimum || replace_maximum;
    if let (Some(parameters), Some(bloom)) = (bloom_parameters, synopsis.bloom.as_deref_mut()) {
        for bit in bloom_bits(value, data_type, parameters) {
            changed |= set_bloom_bit(bloom, bit);
        }
    }
    changed
}

/// Merges one already validated field synopsis into `target`.
fn merge_field(target: &mut FieldSynopsis, source: &FieldSynopsis) -> bool {
    let mut changed = false;
    if source.has_null && !target.has_null {
        target.has_null = true;
        changed = true;
    }
    if let Some(source_min) = source.minimum.as_ref()
        && target
            .minimum
            .as_ref()
            .is_none_or(|target_min| value_order(source_min, target_min) == Ordering::Less)
    {
        target.minimum = Some(canonical_value(source_min));
        changed = true;
    }
    if let Some(source_max) = source.maximum.as_ref()
        && target
            .maximum
            .as_ref()
            .is_none_or(|target_max| value_order(source_max, target_max) == Ordering::Greater)
    {
        target.maximum = Some(canonical_value(source_max));
        changed = true;
    }
    if let (Some(source_bloom), Some(target_bloom)) =
        (source.bloom.as_deref(), target.bloom.as_deref_mut())
    {
        changed |= merge_bloom(target_bloom, source_bloom);
    }
    changed
}

fn canonical_value(value: &Value) -> Value {
    match value {
        Value::F64(value) if *value == 0.0 => Value::F64(0.0),
        value => value.clone(),
    }
}

fn value_order(left: &Value, right: &Value) -> Ordering {
    typed_order(left, right).expect("validated synopsis values have the same scalar domain")
}

fn bloom_hash(value: &Value, data_type: DataType) -> u128 {
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED);
    visit_typed_value_bytes(data_type, false, value, |bytes| hasher.update(bytes))
        .expect("validated non-NULL synopsis value matches its scalar domain");
    hasher.digest128()
}

fn bloom_hash_raw(value: RawValue<'_>) -> u128 {
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED);
    match value {
        RawValue::Bool(v) => hasher.update(&[1, u8::from(v)]),
        RawValue::I64(v) => {
            hasher.update(&[2]);
            hasher.update(&v.to_be_bytes());
        }
        RawValue::F64(v) => {
            let canonical = if v == 0.0 { 0.0 } else { v };
            hasher.update(&[3]);
            hasher.update(&canonical.to_bits().to_be_bytes());
        }
        RawValue::String(v) => {
            hasher.update(&[4]);
            let len = u32::try_from(v.len()).expect("validated string fits u32");
            hasher.update(&len.to_be_bytes());
            hasher.update(v.as_bytes());
        }
    }
    hasher.digest128()
}

/// Yields the `parameters.hash_count()` bit indices using enhanced double
/// hashing over both 64-bit halves `(h1, h2)` of `XXH3-128`:
/// `probe(i) = (h1 + i * h2 + i * (i + 1) / 2) mod bit_count` in wrapping `u64`.
fn bloom_bits_from_digest(
    digest: u128,
    parameters: BloomParameters,
) -> impl Iterator<Item = usize> {
    let h1 = digest as u64;
    let h2 = (digest >> 64) as u64;
    let bit_count = u64::from(parameters.bit_count());
    let hash_count = u64::from(parameters.hash_count());
    (0..hash_count).map(move |probe| {
        let triangular = probe.wrapping_mul(probe + 1) / 2;
        let combined = h1
            .wrapping_add(probe.wrapping_mul(h2))
            .wrapping_add(triangular);
        let bit = combined % bit_count;
        usize::try_from(bit).expect("Bloom bit index fits usize")
    })
}

fn bloom_bits(
    value: &Value,
    data_type: DataType,
    parameters: BloomParameters,
) -> impl Iterator<Item = usize> {
    bloom_bits_from_digest(bloom_hash(value, data_type), parameters)
}

/// Appends the precomputed `(byte_index, bit_mask)` multi-probe coordinates
/// for one validated non-NULL canonical value into `out` without allocating.
pub(crate) fn append_bloom_probes(
    value: RawValue<'_>,
    parameters: BloomParameters,
    out: &mut Vec<(u16, u8)>,
) {
    out.reserve(usize::from(parameters.hash_count()));
    for bit in bloom_bits_from_digest(bloom_hash_raw(value), parameters) {
        let byte_idx = u16::try_from(bit / 8)
            .expect("Bloom byte index bounded by MAX_SYNOPSIS_BYTES fits u16");
        let mask = 1_u8 << (bit % 8);
        out.push((byte_idx, mask));
    }
}

/// Checks null presence, typed bounds, and Bloom shape against the configured synopsis policy.
fn validate_field_synopsis(
    synopsis: &FieldSynopsis,
    field: &FieldSchema,
    bloom_parameters: Option<BloomParameters>,
) -> Result<()> {
    if synopsis.has_null && !field.is_nullable() {
        return Err(Error::invalid_argument());
    }
    match (&synopsis.minimum, &synopsis.maximum) {
        (None, None) => {}
        (Some(minimum), Some(maximum)) => {
            validate_non_null_value(minimum, field.data_type())?;
            validate_non_null_value(maximum, field.data_type())?;
            if typed_order(minimum, maximum).ok_or_else(Error::invalid_argument)?
                == Ordering::Greater
            {
                return Err(Error::invalid_argument());
            }
        }
        _ => return Err(Error::invalid_argument()),
    }
    match (bloom_parameters, &synopsis.bloom) {
        (None, None) => {}
        (Some(parameters), Some(bloom)) if bloom.len() == parameters.byte_count() => {
            validate_bloom_padding(bloom, parameters).map_err(|_| Error::invalid_argument())?;
        }
        _ => return Err(Error::invalid_argument()),
    }
    Ok(())
}

fn validate_non_null_value(value: &Value, data_type: DataType) -> Result<()> {
    match (data_type, value) {
        (DataType::Bool, Value::Bool(_))
        | (DataType::I64, Value::I64(_))
        | (DataType::String, Value::String(_)) => {}
        (DataType::F64, Value::F64(value)) if value.is_finite() => {}
        _ => return Err(Error::invalid_argument()),
    }
    if let Value::String(value) = value
        && value.len() > MAX_STRING_BYTES
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

fn validate_bloom_padding(bytes: &[u8], parameters: BloomParameters) -> Result<()> {
    if bytes.len() != parameters.byte_count() {
        return Err(corrupt());
    }
    let used_bits = parameters.bit_count() % 8;
    if used_bits != 0 {
        let mask = !((1_u8 << used_bits) - 1);
        if bytes.last().is_some_and(|byte| byte & mask != 0) {
            return Err(corrupt());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use crate::api::{
        DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        SynopsisConfig, Value,
    };

    use crate::storage::values::IndexLifecycle;

    use super::{BloomParameters, IndexManifest, PartitionSynopsis, RawValue, append_bloom_probes};

    #[test]
    fn expansion_is_atomic_and_canonical() {
        let fields = vec![
            FieldSchema::new("number", DataType::I64)
                .unwrap()
                .nullable()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(8).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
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
        assert_eq!(synopsis.fields()[0].minimum(), Some(&Value::I64(-2)));
        assert_eq!(synopsis.fields()[0].maximum(), Some(&Value::I64(5)));
        assert_eq!(synopsis.fields()[1].minimum(), Some(&Value::F64(-1.0)));
        assert_eq!(synopsis.fields()[1].maximum(), Some(&Value::F64(2.0)));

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
            FieldSchema::new("score", DataType::I64)
                .unwrap()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(16).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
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
        assert_eq!(synopsis.fields()[0].minimum(), Some(&Value::I64(42)));
        assert_eq!(synopsis.fields()[0].maximum(), Some(&Value::I64(42)));
        assert!(synopsis.fields()[0].bloom_might_contain(
            &Value::I64(42),
            DataType::I64,
            manifest.bloom_parameters()[1],
        ));
    }

    #[test]
    fn merge_computes_exact_union_of_nulls_extrema_and_bloom() {
        let fields = vec![
            FieldSchema::new("number", DataType::I64)
                .unwrap()
                .nullable()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(8).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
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
    fn multi_probe_bloom_meets_empirical_fpr_and_matches_precomputed_probes() {
        let fields = vec![
            FieldSchema::new("tag", DataType::I64)
                .unwrap()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(128).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
        ];
        let manifest = manifest(fields);
        let params = manifest.bloom_parameters()[0].expect("bloom params");
        // Compact multi-probe sizing: 1227 bits (154 bytes), 7 probes (vs 1,600 B 1-probe).
        assert_eq!((params.bit_count(), params.hash_count()), (1_227, 7));

        let mut synopsis = PartitionSynopsis::empty(&manifest);
        for value in 0..128_i64 {
            synopsis.expand(&manifest, &[Value::I64(value)]).unwrap();
        }
        // Every inserted value must match via both direct and precomputed probes.
        let bloom_bytes = synopsis.fields()[0].bloom().expect("bloom bytes");
        for value in 0..128_i64 {
            let val = Value::I64(value);
            assert!(synopsis.fields()[0].bloom_might_contain(&val, DataType::I64, Some(params)));
            let mut probes = Vec::new();
            append_bloom_probes(RawValue::I64(value), params, &mut probes);
            assert_eq!(probes.len(), usize::from(params.hash_count()));
            assert!(
                probes
                    .iter()
                    .all(|&(byte_idx, mask)| bloom_bytes[usize::from(byte_idx)] & mask != 0)
            );
        }
        // Measure empirical false-positive rate across 10,000 absent values.
        let mut false_positives = 0_usize;
        for absent in 1_000..11_000_i64 {
            let val = Value::I64(absent);
            let direct =
                synopsis.fields()[0].bloom_might_contain(&val, DataType::I64, Some(params));
            let mut probes = Vec::new();
            append_bloom_probes(RawValue::I64(absent), params, &mut probes);
            let via_probes = probes
                .iter()
                .all(|&(byte_idx, mask)| bloom_bytes[usize::from(byte_idx)] & mask != 0);
            assert_eq!(direct, via_probes);
            if direct {
                false_positives += 1;
            }
        }
        // Expected ~100 false positives (1%); allow generous deterministic statistical headroom.
        assert!(
            false_positives <= 200,
            "unexpectedly high false-positive count: {false_positives}/10000"
        );
    }

    #[test]
    fn bloom_hash_has_stable_golden_values_for_every_scalar_family() {
        let cases = [
            (DataType::Bool, Value::Bool(true)),
            (DataType::I64, Value::I64(-7)),
            (DataType::F64, Value::F64(1.5)),
            (DataType::String, Value::String("ktann".to_owned())),
        ];
        let hashes = cases
            .into_iter()
            .map(|(data_type, value)| super::bloom_hash(&value, data_type))
            .collect::<Vec<_>>();

        assert_eq!(
            hashes,
            vec![
                0xb202_285b_0901_f22d_24f3_6f48_8673_1ec8,
                0x53b7_79fe_8cda_6696_20e4_eebe_2bf2_55d3,
                0xb47c_3828_9492_441b_20d8_9706_4446_f999,
                0xf8c5_68d7_1177_7557_61f2_bba0_0fba_cbec,
            ]
        );
    }

    #[test]
    fn bloom_padding_outside_the_derived_bit_count_is_corruption() {
        let config = SynopsisConfig::MinMaxBloom {
            expected_distinct: NonZeroU32::new(2).unwrap(),
            false_positive_rate: 0.03,
        };
        let parameters = BloomParameters::derive(&config)
            .unwrap()
            .expect("Bloom parameters");
        assert_ne!(parameters.bit_count() % 8, 0);
        let mut bytes = vec![0; parameters.byte_count()];
        *bytes.last_mut().unwrap() = 0x80;
        assert_eq!(
            super::validate_bloom_padding(&bytes, parameters)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn bloom_metrics_emitted_only_on_non_empty_encode_and_offline_consistency_checks() {
        use bytes::Bytes;
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        use crate::storage::values::ValueKind;
        use crate::storage::values::wire::{Decoder, Encoder};

        let fields = vec![
            FieldSchema::new("number", DataType::I64)
                .unwrap()
                .nullable()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(16).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
        ];
        let manifest = manifest(fields);
        let parameters = manifest.bloom_parameters()[0].expect("bloom params");

        let exact_popcount = |synopsis: &PartitionSynopsis| -> u32 {
            synopsis.fields()[0]
                .bloom()
                .expect("bloom bytes")
                .iter()
                .map(|byte| byte.count_ones())
                .sum()
        };

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let mut left = PartitionSynopsis::empty(&manifest);
        let mut right = PartitionSynopsis::empty(&manifest);
        metrics::with_local_recorder(&recorder, || {
            assert_eq!(exact_popcount(&left), 0);
            left.expand(&manifest, &[Value::Null]).unwrap();
            assert_eq!(exact_popcount(&left), 0);

            for v in [1_i64, 2, 3, 2, 1, 10, 20] {
                left.expand(&manifest, &[Value::I64(v)]).unwrap();
            }
            for v in [3_i64, 20, 30, 40] {
                right.expand(&manifest, &[Value::I64(v)]).unwrap();
            }
            assert!(left.merge(&manifest, &right).unwrap());
            assert!(!left.merge(&manifest, &right).unwrap());
        });
        // `expand` and `merge` must never emit `ktann.bloom.fill_ratio` samples.
        assert!(snapshotter.snapshot().into_vec().is_empty());

        // Encoding an empty synopsis emits no fill-ratio sample.
        let empty = PartitionSynopsis::empty(&manifest);
        let empty_recorder = DebuggingRecorder::new();
        let empty_snapshotter = empty_recorder.snapshotter();
        metrics::with_local_recorder(&empty_recorder, || {
            let mut encoder = Encoder::new(ValueKind::PartitionSynopsis);
            super::encode_partition_synopsis(&mut encoder, &manifest, &empty).unwrap();
            encoder.finish().unwrap();
        });
        assert!(empty_snapshotter.snapshot().into_vec().is_empty());

        // Encoding a non-empty synopsis emits one exact fill-ratio sample and
        // decoding round-trips without running offline Bloom re-hashing.
        let encode_recorder = DebuggingRecorder::new();
        let encode_snapshotter = encode_recorder.snapshotter();
        let encoded = metrics::with_local_recorder(&encode_recorder, || {
            let mut encoder = Encoder::new(ValueKind::PartitionSynopsis);
            super::encode_partition_synopsis(&mut encoder, &manifest, &left).unwrap();
            encoder.finish().unwrap()
        });
        let samples = encode_snapshotter.snapshot().into_vec();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].0.key().name(), "ktann.bloom.fill_ratio");
        let DebugValue::Histogram(values) = &samples[0].3 else {
            panic!("expected histogram sample");
        };
        assert_eq!(values.len(), 1);
        assert_eq!(
            values[0].into_inner(),
            f64::from(exact_popcount(&left)) / f64::from(parameters.bit_count())
        );

        let mut decoder =
            Decoder::framed(ValueKind::PartitionSynopsis, Bytes::from(encoded.clone())).unwrap();
        let decoded = super::decode_partition_synopsis(&mut decoder, &manifest).unwrap();
        decoder.finish().unwrap();
        assert_eq!(decoded, left);
        decoded.validate_bloom_consistency(&manifest).unwrap();

        // Corrupting Bloom bytes passes wire framing decode (ADR 0019) and is
        // caught by offline `validate_bloom_consistency`.
        let mut zeroed_bloom = encoded;
        let bloom_start = zeroed_bloom.len() - parameters.byte_count();
        zeroed_bloom[bloom_start..].fill(0);
        let mut decoder =
            Decoder::framed(ValueKind::PartitionSynopsis, Bytes::from(zeroed_bloom)).unwrap();
        let tampered = super::decode_partition_synopsis(&mut decoder, &manifest).unwrap();
        decoder.finish().unwrap();
        assert!(tampered.validate_bloom_consistency(&manifest).is_err());
    }

    #[test]
    fn bloom_hash_raw_matches_value_hash_across_all_types() {
        assert_eq!(
            super::bloom_hash_raw(RawValue::Bool(false)),
            super::bloom_hash(&Value::Bool(false), DataType::Bool)
        );
        assert_eq!(
            super::bloom_hash_raw(RawValue::Bool(true)),
            super::bloom_hash(&Value::Bool(true), DataType::Bool)
        );
        for v in [i64::MIN, -1, 0, 42, i64::MAX] {
            assert_eq!(
                super::bloom_hash_raw(RawValue::I64(v)),
                super::bloom_hash(&Value::I64(v), DataType::I64)
            );
        }
        for v in [f64::MIN, -1.5, -0.0, 0.0, 3.25, f64::MAX] {
            assert_eq!(
                super::bloom_hash_raw(RawValue::F64(v)),
                super::bloom_hash(&Value::F64(v), DataType::F64)
            );
        }
        for s in ["", "alpha", "tenant/us-east-1", "日本語"] {
            assert_eq!(
                super::bloom_hash_raw(RawValue::String(s)),
                super::bloom_hash(&Value::String(s.to_owned()), DataType::String)
            );
        }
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
