//! Compact Structure-of-Arrays representation of one decoded Leaf Partition.
//!
//! Every entry lives in flat contiguous arrays rather than per-entry allocations:
//! - Record IDs packed into `(id_bytes, id_offsets)` and cloned as `Bytes` only
//!   for the small fraction admitted to `GlobalCandidatePool`.
//! - The leaf's `LeafCenter` plus the center-relative dimension-adaptive 1/2-bit
//!   RaBitQ codes in the FastScan block layout (`SignBlocks`).
//! - Typed columnar non-Tree-Key fields (`LeafColumns`, 0 bytes on pure-vector
//!   and Tree-Key-only indexes) with lazy per-column null bitmaps (0 bytes when
//!   no NULLs occur in the leaf).

use std::sync::Arc;

use bytes::Bytes;

#[cfg(test)]
use crate::api::Value;
use crate::api::{DataType, Error, ErrorKind, FieldSchema, Result};
use crate::search::grow_within;
use crate::search::rabitq::{LeafCenter, SignBlocks, SignBlocksBuilder};
use crate::storage::values::{IndexManifest, LeafCenterValue, LeafEntry};

use super::loader::parse_raw_leaf_entry_key;

/// Compact optional null bitset for one leaf column.
///
/// Empty (`bits.is_empty()`, 0 heap bytes) whenever the column is non-nullable
/// or contains zero `NULL` values in this leaf.
#[derive(Default)]
pub(crate) struct NullBitmap {
    bits: Box<[u64]>,
}

impl NullBitmap {
    /// Returns whether `row` is `NULL`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_null(&self, row: usize) -> bool {
        if self.bits.is_empty() {
            return false;
        }
        (self.bits[row >> 6] >> (row & 63)) & 1 != 0
    }

    /// Extracts up to 64 null bits for rows `[start..start + len]` (`len <= 64`)
    /// into a `u64` bitmask with bit `i` set iff row `start + i` is `NULL`.
    #[inline]
    pub(crate) fn word_mask(&self, start: usize, len: usize) -> u64 {
        debug_assert!(len <= 64);
        if len == 0 || self.bits.is_empty() {
            return 0;
        }
        let word_idx = start >> 6;
        let bit_off = start & 63;
        let mut raw = self.bits.get(word_idx).copied().unwrap_or(0) >> bit_off;
        if bit_off != 0 && bit_off + len > 64 {
            raw |= self.bits.get(word_idx + 1).copied().unwrap_or(0) << (64 - bit_off);
        }
        raw & (u64::MAX >> (64 - len))
    }

    fn heap_bytes(&self) -> u64 {
        size_of_val(self.bits.as_ref()) as u64
    }
}

/// Variable-length byte sequences packed into one contiguous buffer with
/// checked `u32` `row + 1` offsets (empty offsets slice when `row_count == 0`).
struct PackedBytesBuilder {
    bytes: Vec<u8>,
    offsets: Vec<u32>,
}

impl PackedBytesBuilder {
    fn new(initial_rows: usize, initial_byte_capacity: usize) -> Self {
        let mut offsets = Vec::with_capacity(initial_rows.saturating_add(1));
        offsets.push(0);
        Self {
            bytes: Vec::with_capacity(initial_byte_capacity),
            offsets,
        }
    }

    fn push(&mut self, raw: &[u8]) -> Result<()> {
        let next_end = self
            .bytes
            .len()
            .checked_add(raw.len())
            .and_then(|len| u32::try_from(len).ok())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.bytes.extend_from_slice(raw);
        self.offsets.push(next_end);
        Ok(())
    }

    fn push_empty(&mut self) {
        self.offsets.push(self.bytes.len() as u32);
    }

    /// Makes room for `rows` more offsets, growing within `row_limit` rows
    /// ([`grow_within`]), and `bytes` more value bytes, growing geometrically.
    fn reserve(&mut self, rows: usize, row_limit: usize, bytes: usize) -> Result<()> {
        grow_within(&mut self.offsets, rows, row_limit.saturating_add(1))?;
        grow_within(&mut self.bytes, bytes, usize::MAX)
    }

    fn finish(self, row_count: usize) -> (Box<[u8]>, Box<[u32]>) {
        let offsets = if row_count == 0 {
            Box::new([])
        } else {
            self.offsets.into_boxed_slice()
        };
        (self.bytes.into_boxed_slice(), offsets)
    }
}

/// One typed column of non-Tree-Key values across all entries of a Leaf Partition.
pub(crate) enum LeafColumn {
    /// Boolean values with optional lazy null bitset.
    Bool {
        values: Box<[bool]>,
        nulls: NullBitmap,
    },
    /// Signed 64-bit integer values with optional lazy null bitset.
    I64 {
        values: Box<[i64]>,
        nulls: NullBitmap,
    },
    /// Canonical finite `f64` values (`-0.0` canonicalized to `+0.0`) with optional lazy null bitset.
    F64 {
        values: Box<[f64]>,
        nulls: NullBitmap,
    },
    /// UTF-8 validated string bytes packed into one buffer with `len + 1` offsets.
    String {
        bytes: Box<[u8]>,
        offsets: Box<[u32]>,
        nulls: NullBitmap,
    },
}

impl LeafColumn {
    /// Returns whether `row` is `NULL` in this column.
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_null(&self, row: usize) -> bool {
        match self {
            Self::Bool { nulls, .. }
            | Self::I64 { nulls, .. }
            | Self::F64 { nulls, .. }
            | Self::String { nulls, .. } => nulls.is_null(row),
        }
    }

    fn heap_bytes(&self) -> u64 {
        let (data_bytes, nulls) = match self {
            Self::Bool { values, nulls } => (size_of_val(values.as_ref()), nulls),
            Self::I64 { values, nulls } => (size_of_val(values.as_ref()), nulls),
            Self::F64 { values, nulls } => (size_of_val(values.as_ref()), nulls),
            Self::String {
                bytes,
                offsets,
                nulls,
            } => (
                bytes.len().saturating_add(size_of_val(offsets.as_ref())),
                nulls,
            ),
        };
        (data_bytes as u64).saturating_add(nulls.heap_bytes())
    }
}

/// Typed columnar non-Tree-Key fields of one decoded Leaf Partition.
///
/// Consumes zero heap bytes when the Logical Index has no non-Tree-Key fields.
pub(crate) struct LeafColumns {
    columns: Box<[LeafColumn]>,
}

impl LeafColumns {
    /// Returns the number of non-Tree-Key columns stored for this leaf.
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.columns.len()
    }

    /// Returns column `index` (dense non-Tree-Key ordinal).
    #[inline]
    #[must_use]
    pub(crate) fn column(&self, index: usize) -> &LeafColumn {
        &self.columns[index]
    }

    /// Exact accounted heap bytes owned by these columns.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        if self.columns.is_empty() {
            return 0;
        }
        let header = size_of_val(self.columns.as_ref()) as u64;
        self.columns
            .iter()
            .fold(header, |acc, col| acc.saturating_add(col.heap_bytes()))
    }
}

enum ColumnDataBuilder {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    String(PackedBytesBuilder),
}

struct LeafColumnBuilder {
    data: ColumnDataBuilder,
    nulls: Vec<u64>,
}

impl LeafColumnBuilder {
    fn new(data_type: DataType, initial_rows: usize) -> Self {
        let data = match data_type {
            DataType::Bool => ColumnDataBuilder::Bool(Vec::with_capacity(initial_rows)),
            DataType::I64 => ColumnDataBuilder::I64(Vec::with_capacity(initial_rows)),
            DataType::F64 => ColumnDataBuilder::F64(Vec::with_capacity(initial_rows)),
            DataType::String => ColumnDataBuilder::String(PackedBytesBuilder::new(initial_rows, 0)),
        };
        Self {
            data,
            nulls: Vec::new(),
        }
    }

    /// Makes room for `rows` more fixed-width values (or `String` offsets),
    /// growing within `limit` rows ([`grow_within`]).
    fn reserve(&mut self, rows: usize, limit: usize) -> Result<()> {
        match &mut self.data {
            ColumnDataBuilder::Bool(values) => grow_within(values, rows, limit),
            ColumnDataBuilder::I64(values) => grow_within(values, rows, limit),
            ColumnDataBuilder::F64(values) => grow_within(values, rows, limit),
            ColumnDataBuilder::String(packed) => packed.reserve(rows, limit, 0),
        }
    }

    fn finish(mut self, row_count: usize) -> LeafColumn {
        let nulls = if self.nulls.is_empty() {
            NullBitmap { bits: Box::new([]) }
        } else {
            self.nulls.resize(row_count.div_ceil(64), 0);
            NullBitmap {
                bits: self.nulls.into_boxed_slice(),
            }
        };
        match self.data {
            ColumnDataBuilder::Bool(values) => LeafColumn::Bool {
                values: values.into_boxed_slice(),
                nulls,
            },
            ColumnDataBuilder::I64(values) => LeafColumn::I64 {
                values: values.into_boxed_slice(),
                nulls,
            },
            ColumnDataBuilder::F64(values) => LeafColumn::F64 {
                values: values.into_boxed_slice(),
                nulls,
            },
            ColumnDataBuilder::String(packed) => {
                let (bytes, offsets) = packed.finish(row_count);
                LeafColumn::String {
                    bytes,
                    offsets,
                    nulls,
                }
            }
        }
    }
}

macro_rules! define_scalar_push {
    ($(#[$meta:meta])* $method:ident, $variant:ident, $ty:ty) => {
        $(#[$meta])*
        pub(crate) fn $method(&mut self, col: usize, value: $ty) -> Result<()> {
            let ColumnDataBuilder::$variant(values) = &mut self.columns[col].data else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            values.push(value);
            Ok(())
        }
    };
}

/// Incremental builder populated directly from canonical `LeafEntry` wire bytes
/// without allocating intermediate `Value` or `String` buffers.
pub(crate) struct LeafColumnsBuilder {
    columns: Vec<LeafColumnBuilder>,
}

impl LeafColumnsBuilder {
    /// Creates one typed builder per non-Tree-Key schema field (allocates
    /// nothing when `leaf_schemas` is empty).
    pub(crate) fn new(leaf_schemas: &[FieldSchema], initial_rows: usize) -> Self {
        let columns = leaf_schemas
            .iter()
            .map(|field| LeafColumnBuilder::new(field.data_type(), initial_rows))
            .collect();
        Self { columns }
    }

    /// Makes room for `rows` more rows in every column, growing within
    /// `limit` rows.
    fn reserve(&mut self, rows: usize, limit: usize) -> Result<()> {
        self.columns
            .iter_mut()
            .try_for_each(|column| column.reserve(rows, limit))
    }

    /// Appends a `NULL` value to column `col` at ordinal `row`.
    pub(crate) fn push_null(&mut self, col: usize, row: usize) {
        let column = &mut self.columns[col];
        match &mut column.data {
            ColumnDataBuilder::Bool(values) => values.push(false),
            ColumnDataBuilder::I64(values) => values.push(0),
            ColumnDataBuilder::F64(values) => values.push(0.0),
            ColumnDataBuilder::String(packed) => packed.push_empty(),
        }
        let word = row >> 6;
        if word >= column.nulls.len() {
            column.nulls.resize(word + 1, 0);
        }
        column.nulls[word] |= 1_u64 << (row & 63);
    }

    define_scalar_push!(
        /// Appends a non-NULL `Bool` value to column `col`.
        push_bool,
        Bool,
        bool
    );

    define_scalar_push!(
        /// Appends a non-NULL `I64` value to column `col`.
        push_i64,
        I64,
        i64
    );

    define_scalar_push!(
        /// Appends a non-NULL canonical finite `F64` value to column `col`.
        push_f64,
        F64,
        f64
    );

    /// Appends validated UTF-8 string bytes to column `col`.
    pub(crate) fn push_str_bytes(&mut self, col: usize, raw: &[u8]) -> Result<()> {
        let ColumnDataBuilder::String(packed) = &mut self.columns[col].data else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        packed.push(raw)
    }

    /// Freezes all columns into compact immutable slices.
    pub(crate) fn finish(self, row_count: usize) -> LeafColumns {
        let columns = self
            .columns
            .into_iter()
            .map(|col| col.finish(row_count))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        LeafColumns { columns }
    }
}

/// Compact Structure-of-Arrays decoded Leaf Partition body.
///
/// Immutable after validation and stored directly as `Arc<LeafBody>` inside
/// the `Leaf` cache tier without wrapper indirection.
pub(crate) struct LeafBody {
    id_bytes: Box<[u8]>,
    id_offsets: Box<[u32]>,
    /// The leaf's immutable encoding center shared by every entry code.
    center: Arc<LeafCenter>,
    /// Every entry's sign code and factors, in entry order.
    codes: SignBlocks,
    columns: LeafColumns,
}

impl LeafBody {
    /// Returns the number of entries in this leaf body.
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.codes.len()
    }

    /// Returns the vector dimension of this leaf body.
    #[inline]
    #[must_use]
    pub(crate) fn dimension(&self) -> usize {
        self.center.dimension()
    }

    /// Borrows the Record ID bytes of entry `row` without allocation or refcount traffic.
    #[inline]
    #[must_use]
    pub(crate) fn record_id(&self, row: usize) -> &[u8] {
        let start = self.id_offsets[row] as usize;
        let end = self.id_offsets[row + 1] as usize;
        &self.id_bytes[start..end]
    }

    /// Borrows the leaf's encoding center.
    #[inline]
    #[must_use]
    pub(crate) fn center(&self) -> &LeafCenter {
        &self.center
    }

    /// Borrows the shared handle to the leaf's immutable encoding center.
    #[inline]
    #[must_use]
    pub(crate) const fn center_arc(&self) -> &Arc<LeafCenter> {
        &self.center
    }

    /// Borrows the entries' sign codes in FastScan blocks.
    #[inline]
    #[must_use]
    pub(crate) const fn codes(&self) -> &SignBlocks {
        &self.codes
    }

    /// Borrows the compact columnar non-Tree-Key fields of this leaf.
    #[inline]
    #[must_use]
    pub(crate) const fn columns(&self) -> &LeafColumns {
        &self.columns
    }

    /// Exact accounted heap bytes owned by this SoA leaf body.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        (size_of::<Self>() as u64)
            .saturating_add(size_of_val(self.id_bytes.as_ref()) as u64)
            .saturating_add(size_of_val(self.id_offsets.as_ref()) as u64)
            .saturating_add(self.center.heap_bytes() as u64)
            .saturating_add(self.codes.heap_bytes() as u64)
            .saturating_add(self.columns.heap_bytes())
    }

    /// Builds a `LeafBody` directly from a center and validated
    /// `(record_id, LeafEntry)` fixtures in tests.
    #[cfg(test)]
    pub(crate) fn from_test_entries(
        center: LeafCenter,
        leaf_schemas: &[FieldSchema],
        entries: Vec<(Bytes, LeafEntry)>,
    ) -> Self {
        let dimension = center.dimension();
        let mut builder = LeafBodyBuilder::with_parts(dimension, leaf_schemas, entries.len());
        builder.center = Some(center);
        for (row, (record_id, entry)) in entries.into_iter().enumerate() {
            let (fields, packed) = entry.into_parts();
            assert_eq!(fields.len(), leaf_schemas.len());
            builder
                .ids
                .push(&record_id)
                .expect("test leaf id bytes fit u32");
            builder
                .codes
                .push(&packed)
                .expect("test leaf code bytes are canonical");
            for (col, value) in fields.iter().enumerate() {
                match value {
                    Value::Null => builder.columns.push_null(col, row),
                    Value::Bool(v) => builder.columns.push_bool(col, *v).expect("bool col"),
                    Value::I64(v) => builder.columns.push_i64(col, *v).expect("i64 col"),
                    Value::F64(v) => builder
                        .columns
                        .push_f64(col, if *v == 0.0 { 0.0 } else { *v })
                        .expect("f64 col"),
                    Value::String(s) => builder
                        .columns
                        .push_str_bytes(col, s.as_bytes())
                        .expect("str col"),
                }
            }
        }
        builder.finish().expect("test leaf has a center")
    }
}

/// Incremental SoA decoder accumulating one complete Leaf Partition body
/// (its `LeafCenter`, then every Leaf Entry) across bounded raw-scan pages.
pub(super) struct LeafBodyBuilder {
    dimension: usize,
    ids: PackedBytesBuilder,
    center: Option<LeafCenter>,
    codes: SignBlocksBuilder,
    columns: LeafColumnsBuilder,
}

impl LeafBodyBuilder {
    fn with_parts(dimension: usize, leaf_schemas: &[FieldSchema], initial_items: usize) -> Self {
        Self {
            dimension,
            ids: PackedBytesBuilder::new(initial_items, initial_items.saturating_mul(16)),
            center: None,
            codes: SignBlocksBuilder::new(dimension, initial_items),
            columns: LeafColumnsBuilder::new(leaf_schemas, initial_items),
        }
    }

    pub(super) fn new(manifest: &IndexManifest) -> Self {
        Self::with_parts(
            manifest.config().dimension(),
            manifest.leaf_field_schemas(),
            0,
        )
    }

    /// Number of Leaf Entries decoded so far.
    pub(super) fn len(&self) -> usize {
        self.codes.len()
    }

    /// Decodes one raw page of a leaf-body range, which starts at the leaf's
    /// exact `LeafCenter` key (`center_key`); Leaf Entry keys replace its
    /// final subkind byte with `LeafEntry`.
    ///
    /// Buffers grow for the page's entries ([`grow_within`]): a single-page
    /// body is allocated exactly, multi-page growth is geometric, and
    /// per-entry buffers never grow past the Header's `expected_count`, which
    /// never sizes an allocation by itself.
    pub(super) fn push_raw_page(
        &mut self,
        center_key: &[u8],
        manifest: &IndexManifest,
        expected_count: usize,
        items: Vec<(Bytes, Bytes)>,
    ) -> Result<()> {
        let skip = usize::from(self.center.is_none());
        let rows = items
            .len()
            .saturating_sub(skip)
            .min(expected_count.saturating_sub(self.len()));
        // A Record ID is its key's suffix past the `LeafCenter` key's length.
        let id_bytes = items
            .iter()
            .skip(skip)
            .take(rows)
            .fold(0_usize, |bytes, (key, _)| {
                bytes.saturating_add(key.len().saturating_sub(center_key.len()))
            });
        self.ids.reserve(rows, expected_count, id_bytes)?;
        self.codes.reserve(rows, expected_count)?;
        self.columns.reserve(rows, expected_count)?;
        for (raw_key, raw_value) in items {
            if self.center.is_none() {
                if raw_key.as_ref() != center_key {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                let center = LeafCenterValue::decode_center(manifest, &raw_value)?;
                if center.dimension() != self.dimension {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                self.center = Some(center);
                continue;
            }
            let row = self.codes.len();
            if row >= expected_count {
                return Err(Error::new(ErrorKind::Corruption));
            }
            self.ids
                .push(parse_raw_leaf_entry_key(center_key, &raw_key)?)?;
            LeafEntry::decode_into(
                manifest,
                &raw_value,
                row,
                &mut self.columns,
                &mut self.codes,
            )?;
        }
        Ok(())
    }

    /// Freezes the decoded body; a leaf without its `LeafCenter` is
    /// `Corruption`.
    pub(super) fn finish(self) -> Result<LeafBody> {
        let count = self.codes.len();
        let center = self
            .center
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let (id_bytes, id_offsets) = self.ids.finish(count);
        Ok(LeafBody {
            id_bytes,
            id_offsets,
            center: Arc::new(center),
            codes: self.codes.finish(),
            columns: self.columns.finish(count),
        })
    }
}

/// Conservative upfront estimate of one decoded [`LeafBody`]'s byte footprint
/// from its snapshot `LeafCounter` entry count, vector dimension, and schema:
/// exact fixed bytes (`LeafBody`, `LeafCenter`, `SignBlocks`, `id_offsets`,
/// fixed-width columns, and nullable bitmaps) plus a per-entry allowance for
/// Record IDs (`16 B`) and variable-length string columns (`64 B` per string
/// column).
pub(crate) fn estimated_leaf_body_bytes(manifest: &IndexManifest, count: usize) -> usize {
    const RECORD_ID_EST_BYTES: usize = 16;
    const STRING_COL_EST_BYTES: usize = 64;

    let dim = manifest.config().dimension();
    let codes_bytes = SignBlocks::estimated_bytes(dim, count);
    let center_bytes = size_of::<LeafBody>()
        .saturating_add(size_of::<LeafCenter>())
        .saturating_add(dim);
    let id_bytes = count
        .saturating_add(1)
        .saturating_mul(size_of::<u32>())
        .saturating_add(count.saturating_mul(RECORD_ID_EST_BYTES));
    let null_words_bytes = count.div_ceil(64).saturating_mul(size_of::<u64>());
    let mut col_bytes = 0_usize;
    let mut string_cols = 0_usize;
    for field in manifest.leaf_field_schemas() {
        col_bytes = col_bytes.saturating_add(size_of::<LeafColumn>());
        if field.is_nullable() {
            col_bytes = col_bytes.saturating_add(null_words_bytes);
        }
        match field.data_type() {
            DataType::Bool => {
                col_bytes = col_bytes.saturating_add(count.saturating_mul(size_of::<bool>()));
            }
            DataType::I64 => {
                col_bytes = col_bytes.saturating_add(count.saturating_mul(size_of::<i64>()));
            }
            DataType::F64 => {
                col_bytes = col_bytes.saturating_add(count.saturating_mul(size_of::<f64>()));
            }
            DataType::String => {
                col_bytes = col_bytes
                    .saturating_add(count.saturating_add(1).saturating_mul(size_of::<u32>()));
                string_cols += 1;
            }
        }
    }
    let string_est = string_cols
        .saturating_mul(STRING_COL_EST_BYTES)
        .saturating_mul(count);
    center_bytes
        .saturating_add(codes_bytes)
        .saturating_add(id_bytes)
        .saturating_add(col_bytes)
        .saturating_add(string_est)
}

#[cfg(test)]
mod tests {
    use super::NullBitmap;

    #[test]
    fn null_bitmap_word_mask_matches_is_null_across_boundaries() {
        let empty = NullBitmap::default();
        for (start, len) in [(0, 0), (0, 1), (0, 64), (63, 2), (128, 64)] {
            assert_eq!(empty.word_mask(start, len), 0);
        }

        let total_rows = 135_usize;
        let null_rows = [0_usize, 1, 31, 62, 63, 64, 65, 96, 127, 128, 134];
        let mut words = vec![0_u64; total_rows.div_ceil(64)];
        for &row in &null_rows {
            words[row >> 6] |= 1_u64 << (row & 63);
        }
        let bitmap = NullBitmap {
            bits: words.into_boxed_slice(),
        };

        for start in [0, 1, 31, 60, 63, 64, 65, 127, 128, 134] {
            for len in [0, 1, 2, 7, 32, 63, 64] {
                if start + len > total_rows {
                    continue;
                }
                let mut expected = 0_u64;
                for i in 0..len {
                    expected |= u64::from(bitmap.is_null(start + i)) << i;
                }
                assert_eq!(
                    bitmap.word_mask(start, len),
                    expected,
                    "word_mask mismatch at start={start}, len={len}"
                );
            }
        }
    }
}
