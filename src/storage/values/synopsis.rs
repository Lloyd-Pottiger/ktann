//! Persistent Partition Synopsis values.

use std::cmp::Ordering;
use std::fmt;

use xxhash_rust::xxh3::Xxh3;

use crate::api::{DataType, Error, FieldSchema, MAX_STRING_BYTES, Result, Value, typed_order};
use crate::observe::metrics;

use super::MAX_SYNOPSIS_BYTES;
use super::corrupt;
use super::data::{decode_typed_value, encode_typed_value, visit_typed_value_bytes};
use super::manifest::{BloomParameters, IndexManifest};
use super::wire::{Decoder, Encoder};

/// Domain-separates v1 Bloom hashes from every other persistent hash.
const BLOOM_XXH3_SEED_V1: u64 = 0x4b54_414e_4e01_b100;

/// Fixed-size mutable Bloom bitset with an incrementally maintained popcount.
#[derive(Clone, Eq, PartialEq)]
struct BloomBitset {
    bytes: Box<[u8]>,
    set_bits: u32,
}

impl BloomBitset {
    fn empty(byte_count: usize) -> Self {
        Self {
            bytes: vec![0; byte_count].into_boxed_slice(),
            set_bits: 0,
        }
    }

    fn from_bytes(bytes: Box<[u8]>) -> Result<Self> {
        let mut set_bits: u32 = 0;
        for &byte in &bytes {
            set_bits = set_bits
                .checked_add(byte.count_ones())
                .ok_or_else(corrupt)?;
        }
        Ok(Self { bytes, set_bits })
    }

    fn set_bit(&mut self, bit: usize) -> bool {
        let byte = bit / 8;
        let mask = 1_u8 << (bit % 8);
        if self.bytes[byte] & mask == 0 {
            self.bytes[byte] |= mask;
            self.set_bits = self.set_bits.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn merge_from(&mut self, source: &Self) -> bool {
        let mut added: u32 = 0;
        for (dst, &src) in self.bytes.iter_mut().zip(source.bytes.iter()) {
            let newly_set = src & !*dst;
            if newly_set != 0 {
                *dst |= newly_set;
                added = added.saturating_add(newly_set.count_ones());
            }
        }
        if added > 0 {
            self.set_bits = self.set_bits.saturating_add(added);
            true
        } else {
            false
        }
    }
}

/// One field's conservative synopsis state.
#[derive(Clone, PartialEq)]
pub struct FieldSynopsis {
    has_null: bool,
    minimum: Option<Value>,
    maximum: Option<Value>,
    bloom: Option<BloomBitset>,
}

impl FieldSynopsis {
    /// Creates a field synopsis.
    #[must_use]
    fn new(
        has_null: bool,
        minimum: Option<Value>,
        maximum: Option<Value>,
        bloom: Option<BloomBitset>,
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
        self.bloom.as_ref().map(|bloom| bloom.bytes.as_ref())
    }

    pub(crate) fn bloom_might_contain(
        &self,
        value: &Value,
        data_type: DataType,
        parameters: Option<BloomParameters>,
    ) -> bool {
        let (Some(parameters), Some(bloom)) = (parameters, self.bloom.as_ref()) else {
            return true;
        };
        let bit = bloom_bit(value, data_type, parameters);
        bloom.bytes[bit / 8] & (1_u8 << (bit % 8)) != 0
    }
}

impl fmt::Debug for FieldSynopsis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("FieldSynopsis([REDACTED])")
    }
}

/// Conservative synopses aligned with the complete Vector Record schema.
#[derive(Clone, PartialEq)]
pub struct PartitionSynopsis(Box<[FieldSynopsis]>);

impl PartitionSynopsis {
    /// Creates a Partition Synopsis envelope.
    #[must_use]
    fn new(fields: impl Into<Box<[FieldSynopsis]>>) -> Self {
        Self(fields.into())
    }

    /// Creates the canonical empty synopsis for an Index Manifest.
    #[must_use]
    pub fn empty(manifest: &IndexManifest) -> Self {
        Self(
            manifest
                .bloom_parameters()
                .iter()
                .map(|parameters| FieldSynopsis {
                    has_null: false,
                    minimum: None,
                    maximum: None,
                    bloom: parameters.map(|parameters| BloomBitset::empty(parameters.byte_count())),
                })
                .collect(),
        )
    }

    /// Monotonically expands this synopsis with one exact Leaf projection.
    ///
    /// Delete and source-side movement deliberately do not call this method or
    /// otherwise shrink historical state. A split or merge target starts empty
    /// and calls this method once for each entry actually moved into it.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if the projection or existing synopsis does
    /// not match the Index Manifest.
    ///
    /// On success, returns whether the persisted Synopsis changed.
    pub fn expand(&mut self, manifest: &IndexManifest, projection: &[Value]) -> Result<bool> {
        validate_synopsis_shape(self, manifest)?;
        validate_projection(projection, manifest.config().fields())?;

        let mut changed = false;
        for (((synopsis, value), field), parameters) in self
            .0
            .iter_mut()
            .zip(projection)
            .zip(manifest.config().fields())
            .zip(manifest.bloom_parameters())
        {
            changed |= expand_field(synopsis, value, field.data_type(), *parameters);
        }
        Ok(changed)
    }

    /// Monotonically merges `other` into this synopsis.
    ///
    /// Computes the exact join-semilattice union per field: `has_null` OR,
    /// typed minimum and maximum, and bitwise Bloom OR. Used to combine a
    /// `ReceivingSplit` leaf's Drain Synopsis with its primary Synopsis on
    /// search, verification, and split completion.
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

    /// Returns field synopses in schema order.
    #[must_use]
    pub fn fields(&self) -> &[FieldSynopsis] {
        &self.0
    }

    pub(crate) fn has_shape_for(&self, manifest: &IndexManifest) -> bool {
        validate_synopsis_shape(self, manifest).is_ok()
    }
}

impl fmt::Debug for PartitionSynopsis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PartitionSynopsis([REDACTED])")
    }
}

/// Validates a synopsis against its index configuration before encoding its ordered fields.
pub(super) fn encode_partition_synopsis(
    encoder: &mut Encoder,
    manifest: &IndexManifest,
    synopsis: &PartitionSynopsis,
) -> Result<()> {
    validate_synopsis(synopsis, manifest)?;
    let schema = manifest.config().fields();
    encoder.u16(u16::try_from(schema.len()).map_err(|_| Error::invalid_argument())?);
    for ((field_synopsis, field), bloom_parameters) in synopsis
        .fields()
        .iter()
        .zip(schema)
        .zip(manifest.bloom_parameters())
    {
        let has_non_null = field_synopsis.minimum.is_some();
        encoder.u8(u8::from(field_synopsis.has_null) | (u8::from(has_non_null) << 1));
        if let (Some(minimum), Some(maximum)) = (&field_synopsis.minimum, &field_synopsis.maximum) {
            encode_typed_value(encoder, field.data_type(), field.is_nullable(), minimum)?;
            encode_typed_value(encoder, field.data_type(), field.is_nullable(), maximum)?;
        }
        if let Some(parameters) = bloom_parameters {
            let bloom = field_synopsis
                .bloom
                .as_ref()
                .ok_or_else(Error::invalid_argument)?;
            encoder.sized_bytes(&bloom.bytes, parameters.byte_count())?;
        }
    }
    if encoder.len() > MAX_SYNOPSIS_BYTES {
        return Err(Error::invalid_argument());
    }
    // Saturation only weakens pruning; it never breaks the conservative
    // contract (ADR 0021). Record fill ratio once per persisted non-empty
    // Bloom filter instead of per row in `expand`, so read-only verify and
    // Bulk Build per-row loops emit no metric samples.
    for (field_synopsis, bloom_parameters) in
        synopsis.fields().iter().zip(manifest.bloom_parameters())
    {
        if let (Some(parameters), Some(bloom)) = (bloom_parameters, field_synopsis.bloom.as_ref())
            && bloom.set_bits > 0
        {
            metrics::bloom_fill_ratio(
                f64::from(bloom.set_bits) / f64::from(parameters.bit_count()),
            );
        }
    }
    Ok(())
}

/// Decodes configured synopsis fields and validates their shape and bounds before returning them.
pub(super) fn decode_partition_synopsis(
    decoder: &mut Decoder,
    manifest: &IndexManifest,
) -> Result<PartitionSynopsis> {
    let schema = manifest.config().fields();
    if usize::from(decoder.u16()?) != schema.len() {
        return Err(corrupt());
    }
    let mut fields = Vec::with_capacity(schema.len());
    for (field, bloom_parameters) in schema.iter().zip(manifest.bloom_parameters()) {
        let flags = decoder.u8()?;
        if flags & !0b11 != 0 {
            return Err(corrupt());
        }
        let has_null = flags & 1 != 0;
        let has_non_null = flags & 2 != 0;
        let (minimum, maximum) = if has_non_null {
            (
                Some(decode_typed_value(decoder, field.data_type(), false)?),
                Some(decode_typed_value(decoder, field.data_type(), false)?),
            )
        } else {
            (None, None)
        };
        let bloom = bloom_parameters
            .map(|parameters| {
                let bytes = decoder.sized_bytes(parameters.byte_count())?;
                BloomBitset::from_bytes(Box::from(bytes.as_ref()))
            })
            .transpose()?;
        fields.push(FieldSynopsis::new(has_null, minimum, maximum, bloom));
    }
    let synopsis = PartitionSynopsis::new(fields);
    validate_synopsis(&synopsis, manifest).map_err(|_| corrupt())?;
    Ok(synopsis)
}

/// Checks configured field shapes and that Bloom filters agree with their recorded extrema.
fn validate_synopsis(synopsis: &PartitionSynopsis, manifest: &IndexManifest) -> Result<()> {
    validate_synopsis_shape(synopsis, manifest)?;
    for ((synopsis, field), parameters) in synopsis
        .fields()
        .iter()
        .zip(manifest.config().fields())
        .zip(manifest.bloom_parameters())
    {
        if let (Some(bloom), Some(parameters)) = (&synopsis.bloom, parameters) {
            if synopsis.minimum.is_none() && bloom.set_bits != 0 {
                return Err(Error::invalid_argument());
            }
            if synopsis.minimum.is_some() && bloom.set_bits == 0 {
                return Err(Error::invalid_argument());
            }
            if synopsis.minimum.as_ref().is_some_and(|minimum| {
                !synopsis.bloom_might_contain(minimum, field.data_type(), Some(*parameters))
            }) || synopsis.maximum.as_ref().is_some_and(|maximum| {
                !synopsis.bloom_might_contain(maximum, field.data_type(), Some(*parameters))
            }) {
                return Err(Error::invalid_argument());
            }
        }
    }
    Ok(())
}

fn validate_synopsis_shape(synopsis: &PartitionSynopsis, manifest: &IndexManifest) -> Result<()> {
    let fields = manifest.config().fields();
    if synopsis.fields().len() != fields.len() {
        return Err(Error::invalid_argument());
    }
    for ((synopsis, field), parameters) in synopsis
        .fields()
        .iter()
        .zip(fields)
        .zip(manifest.bloom_parameters())
    {
        validate_field_synopsis(synopsis, field, *parameters)?;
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
    if let (Some(parameters), Some(bloom)) = (bloom_parameters, synopsis.bloom.as_mut()) {
        let bit = bloom_bit(value, data_type, parameters);
        changed |= bloom.set_bit(bit);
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
    if let (Some(source_bloom), Some(target_bloom)) = (source.bloom.as_ref(), target.bloom.as_mut())
    {
        changed |= target_bloom.merge_from(source_bloom);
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
    let mut hasher = Xxh3::with_seed(BLOOM_XXH3_SEED_V1);
    visit_typed_value_bytes(data_type, false, value, |bytes| hasher.update(bytes))
        .expect("validated non-NULL synopsis value matches its scalar domain");
    hasher.digest128()
}

/// Selects the single persisted probe from the low half of the v1 hash.
/// Manifest validation guarantees the one-probe shape (ADR 0021).
fn bloom_bit(value: &Value, data_type: DataType, parameters: BloomParameters) -> usize {
    let bit = (bloom_hash(value, data_type) as u64) % u64::from(parameters.bit_count());
    usize::try_from(bit).expect("Bloom bit index fits usize")
}

/// Computes the precomputed `(byte_index, bit_mask)` v1 Bloom probe for one
/// validated non-NULL value.
pub(crate) fn bloom_probe(
    value: &Value,
    data_type: DataType,
    parameters: BloomParameters,
) -> (usize, u8) {
    let bit = bloom_bit(value, data_type, parameters);
    (bit / 8, 1_u8 << (bit % 8))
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
        (Some(parameters), Some(bloom)) if bloom.bytes.len() == parameters.byte_count() => {
            validate_bloom_padding(&bloom.bytes, parameters)
                .map_err(|_| Error::invalid_argument())?;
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
        DataType, ErrorKind, FieldSchema, IndexConfig, LogicalIndexId, Metric, SynopsisConfig,
        Value,
    };

    use crate::storage::values::IndexLifecycle;

    use super::{BloomParameters, IndexManifest, PartitionSynopsis};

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
    fn bloom_set_bits_tracked_incrementally_and_metrics_emitted_only_on_encode() {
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
        let tracked_bits = |synopsis: &PartitionSynopsis| -> u32 {
            synopsis.fields()[0]
                .bloom
                .as_ref()
                .expect("bloom bitset")
                .set_bits
        };

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let mut left = PartitionSynopsis::empty(&manifest);
        let mut right = PartitionSynopsis::empty(&manifest);
        metrics::with_local_recorder(&recorder, || {
            assert_eq!(tracked_bits(&left), 0);
            left.expand(&manifest, &[Value::Null]).unwrap();
            assert_eq!(tracked_bits(&left), 0);

            for v in [1_i64, 2, 3, 2, 1, 10, 20] {
                left.expand(&manifest, &[Value::I64(v)]).unwrap();
                assert_eq!(tracked_bits(&left), exact_popcount(&left));
            }
            for v in [3_i64, 20, 30, 40] {
                right.expand(&manifest, &[Value::I64(v)]).unwrap();
                assert_eq!(tracked_bits(&right), exact_popcount(&right));
            }
            assert!(left.merge(&manifest, &right).unwrap());
            assert_eq!(tracked_bits(&left), exact_popcount(&left));
            assert!(!left.merge(&manifest, &right).unwrap());
            assert_eq!(tracked_bits(&left), exact_popcount(&left));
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
        // decoding restores the exact tracked popcount.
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
        let expected_ratio = f64::from(tracked_bits(&left)) / f64::from(parameters.bit_count());
        assert_eq!(
            samples[0].3,
            DebugValue::Histogram(vec![expected_ratio.into()])
        );

        let mut decoder =
            Decoder::framed(ValueKind::PartitionSynopsis, Bytes::from(encoded)).unwrap();
        let decoded = super::decode_partition_synopsis(&mut decoder, &manifest).unwrap();
        decoder.finish().unwrap();
        assert_eq!(decoded, left);
        assert_eq!(tracked_bits(&decoded), exact_popcount(&decoded));
    }

    fn manifest(fields: Vec<FieldSchema>) -> IndexManifest {
        let bloom_parameters = fields
            .iter()
            .map(|field| BloomParameters::derive(field.synopsis()).unwrap())
            .collect();
        let config = IndexConfig::new(1, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap();
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            config,
            [0; 32],
            bloom_parameters,
        )
        .unwrap()
    }
}
