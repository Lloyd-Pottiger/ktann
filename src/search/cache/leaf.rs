//! Compact Structure-of-Arrays representation of one decoded Leaf Partition.
//!
//! Replaces per-entry `CachedLeafEntry` allocations (`Bytes`, `Box<[Value]>`,
//! `Range<usize>`) with flat contiguous arrays:
//! - Record IDs packed into `(id_bytes, id_offsets)` and cloned as `Bytes` only
//!   for the small fraction admitted to `GlobalCandidatePool`.
//! - Fixed-stride `i8` RaBitQ codes with `scales: Box<[f32]>` and optional L2
//!   precomputed `recon_norm_sq: Box<[f64]>` (0 bytes for Cosine/InnerProduct).
//! - Typed columnar non-Tree-Key fields (`LeafColumns`, 0 bytes on pure-vector
//!   and Tree-Key-only indexes) with lazy per-column null bitmaps (0 bytes when
//!   no NULLs occur in the leaf).

use bytes::Bytes;

#[cfg(test)]
use crate::api::Value;
use crate::api::{DataType, Error, ErrorKind, FieldSchema, Metric, Result};
#[cfg(test)]
use crate::storage::values::LeafEntry;
use crate::storage::values::{IndexManifest, ValueCodec};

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
    #[inline]
    pub(crate) fn is_null(&self, row: usize) -> bool {
        if self.bits.is_empty() {
            return false;
        }
        (self.bits[row >> 6] >> (row & 63)) & 1 != 0
    }

    fn heap_bytes(&self) -> u64 {
        (self.bits.len() * size_of::<u64>()) as u64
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
        match self {
            Self::Bool { values, nulls } => {
                (values.len() as u64).saturating_add(nulls.heap_bytes())
            }
            Self::I64 { values, nulls } => {
                ((values.len() * size_of::<i64>()) as u64).saturating_add(nulls.heap_bytes())
            }
            Self::F64 { values, nulls } => {
                ((values.len() * size_of::<f64>()) as u64).saturating_add(nulls.heap_bytes())
            }
            Self::String {
                bytes,
                offsets,
                nulls,
            } => (bytes.len() as u64)
                .saturating_add((offsets.len() * size_of::<u32>()) as u64)
                .saturating_add(nulls.heap_bytes()),
        }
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
        let header = (self.columns.len() * size_of::<LeafColumn>()) as u64;
        self.columns
            .iter()
            .fold(header, |acc, col| acc.saturating_add(col.heap_bytes()))
    }
}

enum LeafColumnBuilder {
    Bool {
        values: Vec<bool>,
        nulls: Vec<u64>,
    },
    I64 {
        values: Vec<i64>,
        nulls: Vec<u64>,
    },
    F64 {
        values: Vec<f64>,
        nulls: Vec<u64>,
    },
    String {
        bytes: Vec<u8>,
        offsets: Vec<u32>,
        nulls: Vec<u64>,
    },
}

impl LeafColumnBuilder {
    fn new(data_type: DataType, initial_rows: usize) -> Self {
        match data_type {
            DataType::Bool => Self::Bool {
                values: Vec::with_capacity(initial_rows),
                nulls: Vec::new(),
            },
            DataType::I64 => Self::I64 {
                values: Vec::with_capacity(initial_rows),
                nulls: Vec::new(),
            },
            DataType::F64 => Self::F64 {
                values: Vec::with_capacity(initial_rows),
                nulls: Vec::new(),
            },
            DataType::String => {
                let mut offsets = Vec::with_capacity(initial_rows.saturating_add(1));
                offsets.push(0);
                Self::String {
                    bytes: Vec::new(),
                    offsets,
                    nulls: Vec::new(),
                }
            }
        }
    }

    fn finish(self, row_count: usize) -> LeafColumn {
        match self {
            Self::Bool { values, nulls } => LeafColumn::Bool {
                values: values.into_boxed_slice(),
                nulls: finish_nulls(nulls, row_count),
            },
            Self::I64 { values, nulls } => LeafColumn::I64 {
                values: values.into_boxed_slice(),
                nulls: finish_nulls(nulls, row_count),
            },
            Self::F64 { values, nulls } => LeafColumn::F64 {
                values: values.into_boxed_slice(),
                nulls: finish_nulls(nulls, row_count),
            },
            Self::String {
                bytes,
                offsets,
                nulls,
            } => LeafColumn::String {
                bytes: bytes.into_boxed_slice(),
                offsets: if row_count == 0 {
                    Box::new([])
                } else {
                    offsets.into_boxed_slice()
                },
                nulls: finish_nulls(nulls, row_count),
            },
        }
    }
}

fn mark_null(nulls: &mut Vec<u64>, row: usize) {
    let word = row >> 6;
    if word >= nulls.len() {
        nulls.resize(word + 1, 0);
    }
    nulls[word] |= 1_u64 << (row & 63);
}

fn finish_nulls(mut nulls: Vec<u64>, row_count: usize) -> NullBitmap {
    if nulls.is_empty() {
        NullBitmap { bits: Box::new([]) }
    } else {
        nulls.resize(row_count.div_ceil(64), 0);
        NullBitmap {
            bits: nulls.into_boxed_slice(),
        }
    }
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
        if leaf_schemas.is_empty() {
            return Self {
                columns: Vec::new(),
            };
        }
        let columns = leaf_schemas
            .iter()
            .map(|field| LeafColumnBuilder::new(field.data_type(), initial_rows))
            .collect();
        Self { columns }
    }

    /// Appends a `NULL` value to column `col` at ordinal `row`.
    pub(crate) fn push_null(&mut self, col: usize, row: usize) {
        match &mut self.columns[col] {
            LeafColumnBuilder::Bool { values, nulls } => {
                values.push(false);
                mark_null(nulls, row);
            }
            LeafColumnBuilder::I64 { values, nulls } => {
                values.push(0);
                mark_null(nulls, row);
            }
            LeafColumnBuilder::F64 { values, nulls } => {
                values.push(0.0);
                mark_null(nulls, row);
            }
            LeafColumnBuilder::String {
                bytes,
                offsets,
                nulls,
            } => {
                offsets.push(bytes.len() as u32);
                mark_null(nulls, row);
            }
        }
    }

    /// Appends a non-NULL `Bool` value to column `col`.
    pub(crate) fn push_bool(&mut self, col: usize, value: bool) -> Result<()> {
        let LeafColumnBuilder::Bool { values, .. } = &mut self.columns[col] else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        values.push(value);
        Ok(())
    }

    /// Appends a non-NULL `I64` value to column `col`.
    pub(crate) fn push_i64(&mut self, col: usize, value: i64) -> Result<()> {
        let LeafColumnBuilder::I64 { values, .. } = &mut self.columns[col] else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        values.push(value);
        Ok(())
    }

    /// Appends a non-NULL canonical finite `F64` value to column `col`.
    pub(crate) fn push_f64(&mut self, col: usize, value: f64) -> Result<()> {
        let LeafColumnBuilder::F64 { values, .. } = &mut self.columns[col] else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        values.push(value);
        Ok(())
    }

    /// Appends validated UTF-8 string bytes to column `col`.
    pub(crate) fn push_str_bytes(&mut self, col: usize, raw: &[u8]) -> Result<()> {
        let LeafColumnBuilder::String { bytes, offsets, .. } = &mut self.columns[col] else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        let next_len = bytes
            .len()
            .checked_add(raw.len())
            .and_then(|len| u32::try_from(len).ok())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        bytes.extend_from_slice(raw);
        offsets.push(next_len);
        Ok(())
    }

    /// Freezes all columns into compact immutable slices.
    pub(crate) fn finish(self, row_count: usize) -> LeafColumns {
        if self.columns.is_empty() {
            return LeafColumns {
                columns: Box::new([]),
            };
        }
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
/// Immutable after validation and shared inside `Arc<CachedBody>` without
/// double-`Arc` indirection.
pub(crate) struct LeafBody {
    dimension: usize,
    id_bytes: Box<[u8]>,
    id_offsets: Box<[u32]>,
    scales: Box<[f32]>,
    /// Precomputed `scale^2 * code_norm_squared` in `f64` for `Metric::L2`;
    /// empty (`Box::new([])`, 0 bytes) for `Cosine` and `InnerProduct`.
    recon_norm_sq: Box<[f64]>,
    codes: Box<[i8]>,
    columns: LeafColumns,
}

impl LeafBody {
    /// Returns the fixed vector dimension of this leaf body.
    #[inline]
    #[must_use]
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the number of entries in this leaf body.
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.scales.len()
    }

    /// Borrows the Record ID bytes of entry `row` without allocation or refcount traffic.
    #[inline]
    #[must_use]
    pub(crate) fn record_id(&self, row: usize) -> &[u8] {
        let start = self.id_offsets[row] as usize;
        let end = self.id_offsets[row + 1] as usize;
        &self.id_bytes[start..end]
    }

    /// Returns the RaBitQ least-squares scale of entry `row`.
    #[inline]
    #[must_use]
    pub(crate) fn scale(&self, row: usize) -> f32 {
        self.scales[row]
    }

    /// Returns the precomputed L2 reconstructed squared norm of entry `row`
    /// (`0.0` for non-L2 metrics where `recon_norm_sq` is omitted).
    #[inline]
    #[must_use]
    pub(crate) fn recon_norm_sq(&self, row: usize) -> f64 {
        if self.recon_norm_sq.is_empty() {
            0.0
        } else {
            self.recon_norm_sq[row]
        }
    }

    /// Borrows the contiguous signed `i8` RaBitQ code slice of entry `row`.
    #[inline]
    #[must_use]
    pub(crate) fn code(&self, row: usize) -> &[i8] {
        let start = row * self.dimension;
        &self.codes[start..start + self.dimension]
    }

    /// Borrows the flat expanded code slab (`len() * dimension()`).
    #[inline]
    #[must_use]
    pub(crate) fn codes(&self) -> &[i8] {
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
            .saturating_add(self.id_bytes.len() as u64)
            .saturating_add((self.id_offsets.len() * size_of::<u32>()) as u64)
            .saturating_add((self.scales.len() * size_of::<f32>()) as u64)
            .saturating_add((self.recon_norm_sq.len() * size_of::<f64>()) as u64)
            .saturating_add(self.codes.len() as u64)
            .saturating_add(self.columns.heap_bytes())
    }

    /// Builds a `LeafBody` directly from validated `LeafEntry` fixtures in tests.
    #[cfg(test)]
    pub(crate) fn from_test_entries(
        dimension: usize,
        metric: Metric,
        leaf_schemas: &[FieldSchema],
        entries: Vec<LeafEntry>,
    ) -> Self {
        let count = entries.len();
        let is_l2 = metric == Metric::L2;
        let mut id_bytes = Vec::new();
        let mut id_offsets = Vec::with_capacity(count.saturating_add(1));
        id_offsets.push(0);
        let mut scales = Vec::with_capacity(count);
        let mut recon_norm_sq = if is_l2 {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        let mut codes = Vec::with_capacity(count.saturating_mul(dimension));
        let mut columns = LeafColumnsBuilder::new(leaf_schemas, count);

        for (row, entry) in entries.into_iter().enumerate() {
            let (record_id, fields, packed) = entry.into_parts();
            assert_eq!(fields.len(), leaf_schemas.len());
            id_bytes.extend_from_slice(&record_id);
            id_offsets.push(u32::try_from(id_bytes.len()).expect("test leaf id bytes fit u32"));
            let header =
                crate::search::rabitq::append_validated_leaf_bytes(&packed, dimension, &mut codes);
            scales.push(header.scale);
            if is_l2 {
                recon_norm_sq.push(header.recon_norm_sq());
            }
            for (col, value) in fields.iter().enumerate() {
                match value {
                    Value::Null => columns.push_null(col, row),
                    Value::Bool(v) => columns.push_bool(col, *v).expect("bool col"),
                    Value::I64(v) => columns.push_i64(col, *v).expect("i64 col"),
                    Value::F64(v) => columns
                        .push_f64(col, if *v == 0.0 { 0.0 } else { *v })
                        .expect("f64 col"),
                    Value::String(s) => columns.push_str_bytes(col, s.as_bytes()).expect("str col"),
                }
            }
        }
        Self {
            dimension,
            id_bytes: id_bytes.into_boxed_slice(),
            id_offsets: if count == 0 {
                Box::new([])
            } else {
                id_offsets.into_boxed_slice()
            },
            scales: scales.into_boxed_slice(),
            recon_norm_sq: recon_norm_sq.into_boxed_slice(),
            codes: codes.into_boxed_slice(),
            columns: columns.finish(count),
        }
    }
}

/// Incremental SoA decoder accumulating one complete Leaf Partition body across
/// bounded raw-scan pages.
pub(super) struct LeafBodyBuilder {
    dimension: usize,
    is_l2: bool,
    id_bytes: Vec<u8>,
    id_offsets: Vec<u32>,
    scales: Vec<f32>,
    recon_norm_sq: Vec<f64>,
    codes: Vec<i8>,
    columns: LeafColumnsBuilder,
}

impl LeafBodyBuilder {
    pub(super) fn new(manifest: &IndexManifest, initial_items: usize) -> Self {
        let dimension = manifest.config().dimension();
        let is_l2 = manifest.config().metric() == Metric::L2;
        let mut id_offsets = Vec::with_capacity(initial_items.saturating_add(1));
        id_offsets.push(0);
        Self {
            dimension,
            is_l2,
            id_bytes: Vec::with_capacity(initial_items.saturating_mul(16)),
            id_offsets,
            scales: Vec::with_capacity(initial_items),
            recon_norm_sq: if is_l2 {
                Vec::with_capacity(initial_items)
            } else {
                Vec::new()
            },
            codes: Vec::with_capacity(initial_items.saturating_mul(dimension)),
            columns: LeafColumnsBuilder::new(manifest.leaf_field_schemas(), initial_items),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.scales.len()
    }

    pub(super) fn push_raw(
        &mut self,
        id: &[u8],
        raw_value: Bytes,
        codec: ValueCodec<'_>,
    ) -> Result<()> {
        let row = self.scales.len();
        let next_id_end = self
            .id_bytes
            .len()
            .checked_add(id.len())
            .and_then(|len| u32::try_from(len).ok())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let header =
            codec.decode_leaf_entry_into(id, raw_value, row, &mut self.columns, &mut self.codes)?;
        self.id_bytes.extend_from_slice(id);
        self.id_offsets.push(next_id_end);
        self.scales.push(header.scale);
        if self.is_l2 {
            self.recon_norm_sq.push(header.recon_norm_sq());
        }
        Ok(())
    }

    pub(super) fn finish(self) -> LeafBody {
        let count = self.scales.len();
        LeafBody {
            dimension: self.dimension,
            id_bytes: self.id_bytes.into_boxed_slice(),
            id_offsets: if count == 0 {
                Box::new([])
            } else {
                self.id_offsets.into_boxed_slice()
            },
            scales: self.scales.into_boxed_slice(),
            recon_norm_sq: self.recon_norm_sq.into_boxed_slice(),
            codes: self.codes.into_boxed_slice(),
            columns: self.columns.finish(count),
        }
    }
}
