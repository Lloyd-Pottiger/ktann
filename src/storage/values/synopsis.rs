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
use std::sync::Arc;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value};
use crate::observe::metrics;

use super::MAX_SYNOPSIS_BYTES;
use super::corrupt;
#[cfg(test)]
use super::data::visit_typed_value_bytes;
use super::data::{TypedScalarRef, expect_value_tag, visit_scalar_bytes};
use super::manifest::{BloomParameters, IndexManifest};
use super::wire::{Decoder, Encoder};

/// Domain-separates Bloom hashes from every other persistent hash.
const BLOOM_XXH3_SEED: u64 = 0x4b54_414e_4e01_b100;

// Every legal Bloom byte index fits in u16 (`0..MAX_SYNOPSIS_BYTES = 0..65536`).
const _: () = assert!(MAX_SYNOPSIS_BYTES - 1 <= u16::MAX as usize);

// Compact typed extrema keep `FieldSynopsis` within one 64-byte cache line.
const _: () = assert!(size_of::<FieldSynopsis>() <= 64);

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

/// Typed observed non-NULL minimum and maximum bounds for one field synopsis.
///
/// Storing both extrema behind one type tag eliminates half-present and
/// mismatched-type states while shrinking [`FieldSynopsis`] from 88 to 64 bytes.
#[derive(Clone, PartialEq)]
enum FieldExtrema {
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

    fn as_scalar_pair(&self) -> Option<(TypedScalarRef<'_>, TypedScalarRef<'_>)> {
        match self {
            Self::Empty => None,
            Self::Bool(min, max) => Some((TypedScalarRef::Bool(*min), TypedScalarRef::Bool(*max))),
            Self::I64(min, max) => Some((TypedScalarRef::I64(*min), TypedScalarRef::I64(*max))),
            Self::F64(min, max) => Some((TypedScalarRef::F64(*min), TypedScalarRef::F64(*max))),
            Self::String(min, max) => Some((TypedScalarRef::Str(min), TypedScalarRef::Str(max))),
        }
    }

    fn validate(&self, data_type: DataType) -> Result<()> {
        match (data_type, self) {
            (_, Self::Empty) => Ok(()),
            (DataType::Bool, Self::Bool(min, max)) if min <= max => Ok(()),
            (DataType::I64, Self::I64(min, max)) if min <= max => Ok(()),
            (DataType::F64, Self::F64(min, max))
                if min.is_finite()
                    && max.is_finite()
                    && min.total_cmp(max) != Ordering::Greater =>
            {
                Ok(())
            }
            (DataType::String, Self::String(min, max))
                if min.len() <= MAX_STRING_BYTES
                    && max.len() <= MAX_STRING_BYTES
                    && min.as_bytes() <= max.as_bytes() =>
            {
                Ok(())
            }
            _ => Err(Error::invalid_argument()),
        }
    }

    fn expand_value(&mut self, value: &Value) -> bool {
        match (self, value) {
            (slot @ Self::Empty, Value::Bool(v)) => {
                *slot = Self::Bool(*v, *v);
                true
            }
            (Self::Bool(min, max), Value::Bool(v)) => widen_copy(min, max, *v, *v),
            (slot @ Self::Empty, Value::I64(v)) => {
                *slot = Self::I64(*v, *v);
                true
            }
            (Self::I64(min, max), Value::I64(v)) => widen_copy(min, max, *v, *v),
            (slot @ Self::Empty, Value::F64(v)) => {
                let v = canonical_f64(*v);
                *slot = Self::F64(v, v);
                true
            }
            (Self::F64(min, max), Value::F64(v)) => {
                let v = canonical_f64(*v);
                widen_copy(min, max, v, v)
            }
            (slot @ Self::Empty, Value::String(v)) => {
                *slot = Self::String(Box::from(v.as_str()), Box::from(v.as_str()));
                true
            }
            (Self::String(min, max), Value::String(v)) => {
                widen_str(min, max, v.as_str(), v.as_str())
            }
            _ => unreachable!("validated synopsis extrema and projection match scalar domain"),
        }
    }

    fn merge_from(&mut self, source: &Self) -> bool {
        match (self, source) {
            (_, Self::Empty) => false,
            (slot @ Self::Empty, other) => {
                *slot = other.clone();
                true
            }
            (Self::Bool(min, max), Self::Bool(s_min, s_max)) => {
                widen_copy(min, max, *s_min, *s_max)
            }
            (Self::I64(min, max), Self::I64(s_min, s_max)) => widen_copy(min, max, *s_min, *s_max),
            (Self::F64(min, max), Self::F64(s_min, s_max)) => {
                widen_copy(min, max, canonical_f64(*s_min), canonical_f64(*s_max))
            }
            (Self::String(min, max), Self::String(s_min, s_max)) => {
                widen_str(min, max, s_min, s_max)
            }
            _ => unreachable!("validated merged synopses have the same scalar domain"),
        }
    }
}

fn widen_copy<T: Copy + PartialOrd>(min: &mut T, max: &mut T, lo: T, hi: T) -> bool {
    let mut changed = false;
    if lo < *min {
        *min = lo;
        changed = true;
    }
    if hi > *max {
        *max = hi;
        changed = true;
    }
    changed
}

fn widen_str(min: &mut Box<str>, max: &mut Box<str>, lo: &str, hi: &str) -> bool {
    let mut changed = false;
    if lo.as_bytes() < min.as_bytes() {
        *min = Box::from(lo);
        changed = true;
    }
    if hi.as_bytes() > max.as_bytes() {
        *max = Box::from(hi);
        changed = true;
    }
    changed
}

fn scalar_to_value(scalar: TypedScalarRef<'_>) -> Value {
    match scalar {
        TypedScalarRef::Bool(v) => Value::Bool(v),
        TypedScalarRef::I64(v) => Value::I64(v),
        TypedScalarRef::F64(v) => Value::F64(v),
        TypedScalarRef::Str(v) => Value::String(v.to_owned()),
    }
}

/// One field's conservative synopsis state.
#[derive(Clone, PartialEq)]
pub struct FieldSynopsis {
    extrema: FieldExtrema,
    bloom: Option<Box<[u8]>>,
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
        self.extrema
            .as_scalar_pair()
            .map(|(min, _)| scalar_to_value(min))
    }

    /// Returns the maximum observed non-NULL value.
    #[must_use]
    pub fn maximum(&self) -> Option<Value> {
        self.extrema
            .as_scalar_pair()
            .map(|(_, max)| scalar_to_value(max))
    }

    /// Returns typed `Bool` extrema without constructing [`Value`], failing closed on domain mismatch.
    pub(crate) fn extrema_bool(&self) -> Result<Option<(bool, bool)>> {
        match self.extrema {
            FieldExtrema::Empty => Ok(None),
            FieldExtrema::Bool(min, max) => Ok(Some((min, max))),
            _ => Err(corrupt()),
        }
    }

    /// Returns typed `I64` extrema without constructing [`Value`], failing closed on domain mismatch.
    pub(crate) fn extrema_i64(&self) -> Result<Option<(i64, i64)>> {
        match self.extrema {
            FieldExtrema::Empty => Ok(None),
            FieldExtrema::I64(min, max) => Ok(Some((min, max))),
            _ => Err(corrupt()),
        }
    }

    /// Returns typed canonical finite `F64` extrema without constructing [`Value`].
    pub(crate) fn extrema_f64(&self) -> Result<Option<(f64, f64)>> {
        match self.extrema {
            FieldExtrema::Empty => Ok(None),
            FieldExtrema::F64(min, max) if min.is_finite() && max.is_finite() => {
                Ok(Some((canonical_f64(min), canonical_f64(max))))
            }
            _ => Err(corrupt()),
        }
    }

    /// Returns borrowed `String` extrema without allocating, failing closed on domain mismatch.
    pub(crate) fn extrema_str(&self) -> Result<Option<(&str, &str)>> {
        match &self.extrema {
            FieldExtrema::Empty => Ok(None),
            FieldExtrema::String(min, max) => Ok(Some((min.as_ref(), max.as_ref()))),
            _ => Err(corrupt()),
        }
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
        let string_bytes = match &self.extrema {
            FieldExtrema::String(min, max) => min.len().saturating_add(max.len()),
            _ => 0,
        };
        let bloom_bytes = self.bloom.as_deref().map_or(0, <[u8]>::len);
        (size_of::<Self>() as u64)
            .saturating_add(string_bytes as u64)
            .saturating_add(bloom_bytes as u64)
    }

    #[cfg(test)]
    pub(crate) fn bloom_might_contain(
        &self,
        value: &Value,
        data_type: DataType,
        parameters: Option<BloomParameters>,
    ) -> bool {
        let (Some(parameters), Some(bloom)) = (parameters, self.bloom.as_deref()) else {
            return true;
        };
        bloom_bits_from_digest(bloom_hash(value, data_type), parameters)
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
    /// Creates the canonical empty synopsis for an Index Manifest's synopsis-tracked fields.
    #[must_use]
    pub fn empty(manifest: &IndexManifest) -> Self {
        let bloom_params = manifest.bloom_parameters();
        Self(
            manifest
                .synopsis_field_indices()
                .iter()
                .map(|&schema_idx| FieldSynopsis {
                    extrema: FieldExtrema::Empty,
                    bloom: bloom_params[schema_idx]
                        .map(|parameters| vec![0; parameters.byte_count()].into_boxed_slice()),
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
    /// and Bloom-padding re-validation in trusted internal write/build loops.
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
            changed |= expand_field(synopsis, &projection[leaf_idx], bloom_params[schema_idx]);
        }
        changed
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
        let bloom_params = manifest.bloom_parameters();
        for (field_synopsis, &schema_idx) in
            self.fields().iter().zip(manifest.synopsis_field_indices())
        {
            if let (Some(bloom), Some(parameters)) =
                (field_synopsis.bloom(), bloom_params[schema_idx])
            {
                let has_set_bits = bloom.iter().any(|&byte| byte != 0);
                match field_synopsis.extrema.as_scalar_pair() {
                    None if has_set_bits => return Err(Error::invalid_argument()),
                    Some(_) if !has_set_bits => return Err(Error::invalid_argument()),
                    Some((min, max))
                        if !bloom_contains_scalar(bloom, min, parameters)
                            || !bloom_contains_scalar(bloom, max, parameters) =>
                    {
                        return Err(Error::invalid_argument());
                    }
                    _ => {}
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
    let bloom_params = manifest.bloom_parameters();
    let synopsis_indices = manifest.synopsis_field_indices();
    encoder.u16(u16::try_from(synopsis_indices.len()).map_err(|_| Error::invalid_argument())?);
    for (field_synopsis, &schema_idx) in synopsis.fields().iter().zip(synopsis_indices) {
        let has_non_null = field_synopsis.has_non_null();
        encoder.u8(u8::from(field_synopsis.has_null) | (u8::from(has_non_null) << 1));
        if let Some((minimum, maximum)) = field_synopsis.extrema.as_scalar_pair() {
            visit_scalar_bytes(minimum, |bytes| encoder.bytes(bytes));
            visit_scalar_bytes(maximum, |bytes| encoder.bytes(bytes));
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
        if field_synopsis.has_non_null()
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
        let extrema = if has_non_null {
            decode_field_extrema(decoder, field.data_type())?
        } else {
            FieldExtrema::Empty
        };
        let bloom = bloom_parameters
            .map(|parameters| {
                let bytes = decoder.sized_slice(parameters.byte_count())?;
                validate_bloom_padding(bytes, parameters)?;
                Ok::<Box<[u8]>, Error>(Box::from(bytes))
            })
            .transpose()?;
        fields.push(FieldSynopsis {
            extrema,
            bloom,
            has_null,
        });
    }
    Ok(PartitionSynopsis(fields.into_boxed_slice()))
}

fn decode_field_extrema(decoder: &mut Decoder, data_type: DataType) -> Result<FieldExtrema> {
    let decode_str = |dec: &mut Decoder| -> Result<Box<str>> {
        expect_value_tag(dec, DataType::String)?;
        let bytes = dec.sized_slice(MAX_STRING_BYTES)?;
        Ok(Box::from(
            std::str::from_utf8(bytes).map_err(|_| corrupt())?,
        ))
    };
    match data_type {
        DataType::Bool => {
            expect_value_tag(decoder, DataType::Bool)?;
            let min = decoder.bool()?;
            expect_value_tag(decoder, DataType::Bool)?;
            let max = decoder.bool()?;
            if min && !max {
                return Err(corrupt());
            }
            Ok(FieldExtrema::Bool(min, max))
        }
        DataType::I64 => {
            expect_value_tag(decoder, DataType::I64)?;
            let min = decoder.i64()?;
            expect_value_tag(decoder, DataType::I64)?;
            let max = decoder.i64()?;
            if min > max {
                return Err(corrupt());
            }
            Ok(FieldExtrema::I64(min, max))
        }
        DataType::F64 => {
            expect_value_tag(decoder, DataType::F64)?;
            let min = decoder.canonical_f64()?;
            expect_value_tag(decoder, DataType::F64)?;
            let max = decoder.canonical_f64()?;
            if min.total_cmp(&max) == Ordering::Greater {
                return Err(corrupt());
            }
            Ok(FieldExtrema::F64(min, max))
        }
        DataType::String => {
            let min = decode_str(decoder)?;
            let max = decode_str(decoder)?;
            if min.as_bytes() > max.as_bytes() {
                return Err(corrupt());
            }
            Ok(FieldExtrema::String(min, max))
        }
    }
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
    bloom_parameters: Option<BloomParameters>,
) -> bool {
    if matches!(value, Value::Null) {
        let changed = !synopsis.has_null;
        synopsis.has_null = true;
        return changed;
    }

    let mut changed = synopsis.extrema.expand_value(value);
    if let (Some(parameters), Some(bloom)) = (bloom_parameters, synopsis.bloom.as_deref_mut()) {
        let scalar = value_as_scalar_ref(value);
        for bit in bloom_bits_from_digest(bloom_hash_scalar_ref(scalar), parameters) {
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
    changed |= target.extrema.merge_from(&source.extrema);
    if let (Some(source_bloom), Some(target_bloom)) =
        (source.bloom.as_deref(), target.bloom.as_deref_mut())
    {
        changed |= merge_bloom(target_bloom, source_bloom);
    }
    changed
}

const fn canonical_f64(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn value_as_scalar_ref(value: &Value) -> TypedScalarRef<'_> {
    match value {
        Value::Bool(v) => TypedScalarRef::Bool(*v),
        Value::I64(v) => TypedScalarRef::I64(*v),
        Value::F64(v) => TypedScalarRef::F64(*v),
        Value::String(v) => TypedScalarRef::Str(v.as_str()),
        Value::Null => unreachable!("NULL values are handled before scalar hashing"),
    }
}

/// A validated non-NULL canonical scalar that feeds canonical wire bytes into Bloom hashing.
pub(crate) trait BloomScalar {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3);
}

impl BloomScalar for bool {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3) {
        visit_scalar_bytes(TypedScalarRef::Bool(*self), |b| hasher.update(b));
    }
}

impl BloomScalar for i64 {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3) {
        visit_scalar_bytes(TypedScalarRef::I64(*self), |b| hasher.update(b));
    }
}

impl BloomScalar for f64 {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3) {
        visit_scalar_bytes(TypedScalarRef::F64(*self), |b| hasher.update(b));
    }
}

impl BloomScalar for str {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3) {
        visit_scalar_bytes(TypedScalarRef::Str(self), |b| hasher.update(b));
    }
}

impl BloomScalar for Arc<str> {
    fn feed_bloom_hash(&self, hasher: &mut Xxh3) {
        self.as_ref().feed_bloom_hash(hasher);
    }
}

#[cfg(test)]
fn bloom_hash(value: &Value, data_type: DataType) -> u128 {
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED);
    visit_typed_value_bytes(data_type, false, value, |bytes| hasher.update(bytes))
        .expect("validated non-NULL synopsis value matches its scalar domain");
    hasher.digest128()
}

fn bloom_hash_scalar_ref(scalar: TypedScalarRef<'_>) -> u128 {
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED);
    visit_scalar_bytes(scalar, |bytes| hasher.update(bytes));
    hasher.digest128()
}

fn bloom_hash_scalar(value: &(impl BloomScalar + ?Sized)) -> u128 {
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED);
    value.feed_bloom_hash(&mut hasher);
    hasher.digest128()
}

fn bloom_contains_scalar(
    bloom: &[u8],
    scalar: TypedScalarRef<'_>,
    parameters: BloomParameters,
) -> bool {
    bloom_bits_from_digest(bloom_hash_scalar_ref(scalar), parameters)
        .all(|bit| bloom[bit / 8] & (1_u8 << (bit % 8)) != 0)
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

/// Appends the precomputed `(byte_index, bit_mask)` multi-probe coordinates
/// for one validated non-NULL canonical scalar into `out`.
pub(crate) fn append_bloom_probes(
    value: &(impl BloomScalar + ?Sized),
    parameters: BloomParameters,
    out: &mut Vec<(u16, u8)>,
) {
    out.reserve(usize::from(parameters.hash_count()));
    for bit in bloom_bits_from_digest(bloom_hash_scalar(value), parameters) {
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
    synopsis.extrema.validate(field.data_type())?;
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

    use super::{BloomParameters, IndexManifest, PartitionSynopsis, append_bloom_probes};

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
        assert_eq!(synopsis.fields()[0].minimum(), Some(Value::I64(42)));
        assert_eq!(synopsis.fields()[0].maximum(), Some(Value::I64(42)));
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
            append_bloom_probes(&value, params, &mut probes);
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
            append_bloom_probes(&absent, params, &mut probes);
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
    fn bloom_hash_scalar_matches_value_hash_across_all_types() {
        assert_eq!(
            super::bloom_hash_scalar(&false),
            super::bloom_hash(&Value::Bool(false), DataType::Bool)
        );
        assert_eq!(
            super::bloom_hash_scalar(&true),
            super::bloom_hash(&Value::Bool(true), DataType::Bool)
        );
        for v in [i64::MIN, -1, 0, 42, i64::MAX] {
            assert_eq!(
                super::bloom_hash_scalar(&v),
                super::bloom_hash(&Value::I64(v), DataType::I64)
            );
        }
        for v in [f64::MIN, -1.5, -0.0, 0.0, 3.25, f64::MAX] {
            assert_eq!(
                super::bloom_hash_scalar(&v),
                super::bloom_hash(&Value::F64(v), DataType::F64)
            );
        }
        for s in ["", "alpha", "tenant/us-east-1", "日本語"] {
            assert_eq!(
                super::bloom_hash_scalar(s),
                super::bloom_hash(&Value::String(s.to_owned()), DataType::String)
            );
            let arc: std::sync::Arc<str> = std::sync::Arc::from(s);
            assert_eq!(
                super::bloom_hash_scalar(&arc),
                super::bloom_hash(&Value::String(s.to_owned()), DataType::String)
            );
        }
    }

    #[test]
    fn field_synopsis_stays_within_64_bytes_and_expand_validated_matches_expand() {
        assert!(
            size_of::<super::FieldSynopsis>() <= 64,
            "FieldSynopsis grew to {} bytes",
            size_of::<super::FieldSynopsis>()
        );
        let fields = vec![
            FieldSchema::new("b", DataType::Bool).unwrap().nullable(),
            FieldSchema::new("i", DataType::I64)
                .unwrap()
                .nullable()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(8).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
            FieldSchema::new("f", DataType::F64).unwrap().nullable(),
            FieldSchema::new("s", DataType::String).unwrap().nullable(),
        ];
        let manifest = manifest(fields);
        let rows = [
            vec![
                Value::Null,
                Value::I64(10),
                Value::F64(-0.0),
                Value::String("b".into()),
            ],
            vec![
                Value::Bool(true),
                Value::Null,
                Value::F64(-2.5),
                Value::String("a".into()),
            ],
            vec![
                Value::Bool(false),
                Value::I64(-3),
                Value::F64(4.0),
                Value::String("z".into()),
            ],
            vec![
                Value::Bool(true),
                Value::I64(10),
                Value::F64(0.0),
                Value::String("b".into()),
            ],
        ];
        let mut checked = PartitionSynopsis::empty(&manifest);
        let mut fast = PartitionSynopsis::empty(&manifest);
        for row in &rows {
            let c1 = checked.expand(&manifest, row).unwrap();
            let c2 = fast.expand_validated(&manifest, row);
            assert_eq!(c1, c2);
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
