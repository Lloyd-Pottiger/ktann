//! Contiguous Structure-of-Arrays internal partition projections and decoded
//! [`CachedBody`] wrappers shared by [`super::PartitionCache`] and lockstep
//! body loaders.

use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::footprint::{Footprint, grow_within};
use crate::search::rabitq::{CentroidFormat, CodeData, CodeRef};
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::parse_raw_child_key;
#[cfg(test)]
use crate::storage::values::ChildEntry;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, PartitionHeader, ValueCodec, child_code_digest, child_entry_digest_from_raw,
};

use super::leaf::LeafBody;

/// Contiguous packed centroid codes owned by an [`InternalBody`], matching the
/// partition's canonical [`CentroidFormat`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum InternalCodes {
    /// Tightly packed signed `i8` codes (`keys.len() * dimension`).
    I8(Box<[i8]>),
    /// Tightly packed canonical 4-bit nibble bytes (`keys.len() * ceil(dimension / 2)`).
    U4(Box<[u8]>),
}

impl InternalCodes {
    /// Returns the persistent format of these codes.
    #[inline]
    #[must_use]
    pub(crate) const fn format(&self) -> CentroidFormat {
        match self {
            Self::I8(_) => CentroidFormat::I8,
            Self::U4(_) => CentroidFormat::U4,
        }
    }

    /// Returns the packed code storage byte length.
    #[inline]
    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::I8(codes) => codes.len(),
            Self::U4(packed) => packed.len(),
        }
    }
}

/// Growable contiguous code buffer owned by [`SoaBuffers`].
enum SoaCodes {
    I8(Vec<i8>),
    U4(Vec<u8>),
}

impl SoaCodes {
    const fn new(format: CentroidFormat) -> Self {
        match format {
            CentroidFormat::I8 => Self::I8(Vec::new()),
            CentroidFormat::U4 => Self::U4(Vec::new()),
        }
    }

    const fn format(&self) -> CentroidFormat {
        match self {
            Self::I8(_) => CentroidFormat::I8,
            Self::U4(_) => CentroidFormat::U4,
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::I8(codes) => codes.len(),
            Self::U4(packed) => packed.len(),
        }
    }

    fn try_reserve_exact(&mut self, count: usize, dimension: usize) -> Result<()> {
        let limit = |_| Error::new(ErrorKind::LimitExceeded);
        let code_len = count
            .checked_mul(self.format().code_bytes(dimension))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        match self {
            Self::I8(codes) => codes.try_reserve_exact(code_len).map_err(limit),
            Self::U4(packed) => packed.try_reserve_exact(code_len).map_err(limit),
        }
    }

    fn grow_within(&mut self, rows: usize, expected_count: usize, dimension: usize) -> Result<()> {
        let stride = self.format().code_bytes(dimension);
        let add = rows.saturating_mul(stride);
        let max = expected_count.saturating_mul(stride);
        match self {
            Self::I8(codes) => grow_within(codes, add, max),
            Self::U4(packed) => grow_within(packed, add, max),
        }
    }

    fn footprint(&self) -> Footprint {
        match self {
            Self::I8(codes) => Footprint::of(codes),
            Self::U4(packed) => Footprint::of(packed),
        }
    }

    fn push(&mut self, code: CodeRef<'_>) -> Result<()> {
        match (self, code.data) {
            (Self::I8(dst), CodeData::I8(src)) => {
                dst.extend_from_slice(src);
                Ok(())
            }
            (Self::U4(dst), CodeData::U4(src)) => {
                dst.extend_from_slice(src);
                Ok(())
            }
            _ => Err(Error::new(ErrorKind::Corruption)),
        }
    }

    fn decode_child_entry(
        &mut self,
        codec: ValueCodec<'_>,
        raw_value: &[u8],
    ) -> Result<(f32, u32, f64)> {
        match self {
            Self::I8(codes) => codec.decode_child_entry_i8_into(raw_value, codes),
            Self::U4(packed) => codec.decode_child_entry_u4_into(raw_value, packed),
        }
    }

    fn into_internal(self) -> InternalCodes {
        match self {
            Self::I8(codes) => InternalCodes::I8(codes.into_boxed_slice()),
            Self::U4(packed) => InternalCodes::U4(packed.into_boxed_slice()),
        }
    }
}

/// Contiguous Structure-of-Arrays representation of one internal partition's
/// validated Child Entries.
///
/// Stores child Partition Keys, tightly packed `i8` or 4-bit (`u4`) centroid
/// codes with per-child scale and exact integer squared norm, and optional
/// exact `f64` training-time cosine dispersions in contiguous allocations
/// instead of per-child heap allocations. When every child's dispersion is
/// `0.0`, `dispersions` is empty (0 heap bytes).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InternalBody {
    dimension: usize,
    keys: Box<[PartitionKey]>,
    codes: InternalCodes,
    scales: Box<[f32]>,
    code_norms: Box<[u32]>,
    dispersions: Box<[f64]>,
    child_digest: [u8; 16],
}

/// Growable SoA buffers of [`InternalBody`] under construction.
pub(super) struct SoaBuffers {
    keys: Vec<PartitionKey>,
    codes: SoaCodes,
    scales: Vec<f32>,
    code_norms: Vec<u32>,
    dispersions: Vec<f64>,
}

impl SoaBuffers {
    /// Reserves exact buffers for `count` children of `dimension` in `format`,
    /// failing closed with `LimitExceeded` on overflow or allocation failure.
    pub(super) fn try_with_capacity(
        count: usize,
        dimension: usize,
        format: CentroidFormat,
    ) -> Result<Self> {
        let limit = |_| Error::new(ErrorKind::LimitExceeded);
        let mut buffers = Self {
            keys: Vec::new(),
            codes: SoaCodes::new(format),
            scales: Vec::new(),
            code_norms: Vec::new(),
            dispersions: Vec::new(),
        };
        buffers.keys.try_reserve_exact(count).map_err(limit)?;
        buffers.codes.try_reserve_exact(count, dimension)?;
        buffers.scales.try_reserve_exact(count).map_err(limit)?;
        buffers.code_norms.try_reserve_exact(count).map_err(limit)?;
        Ok(buffers)
    }

    pub(super) fn push(
        &mut self,
        key: PartitionKey,
        code: CodeRef<'_>,
        dispersion: f64,
    ) -> Result<()> {
        self.codes.push(code)?;
        push_lazy_dispersion(&mut self.dispersions, self.keys.len(), dispersion);
        self.keys.push(key);
        self.scales.push(code.scale);
        self.code_norms.push(code.code_norm_squared);
        Ok(())
    }

    pub(super) fn finish(self, dimension: usize, child_digest: [u8; 16]) -> InternalBody {
        debug_assert_eq!(
            self.keys
                .len()
                .saturating_mul(self.codes.format().code_bytes(dimension)),
            self.codes.byte_len()
        );
        debug_assert!(
            self.keys.windows(2).all(|pair| pair[0] < pair[1]),
            "InternalBody keys must be strictly ascending"
        );
        let dispersions = if self.dispersions.iter().all(|&d| d == 0.0) {
            Box::new([])
        } else {
            self.dispersions.into_boxed_slice()
        };
        InternalBody {
            dimension,
            keys: self.keys.into_boxed_slice(),
            codes: self.codes.into_internal(),
            scales: self.scales.into_boxed_slice(),
            code_norms: self.code_norms.into_boxed_slice(),
            dispersions,
            child_digest,
        }
    }
}

impl InternalBody {
    /// Validates dimension, uniform centroid format, and strictly ascending
    /// child Partition Keys, converting `(child, ChildEntry)` pairs into
    /// contiguous SoA storage.
    #[cfg(test)]
    pub(crate) fn try_from_child_entries(
        entries: &[(PartitionKey, ChildEntry)],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        check()?;
        let format = entries
            .first()
            .map_or(CentroidFormat::I8, |(_, entry)| entry.model().format());
        let mut buffers = SoaBuffers::try_with_capacity(entries.len(), dimension, format)?;
        let mut digest = MultisetDigest::ZERO;
        for (index, (child, entry)) in entries.iter().enumerate() {
            let model = entry.model();
            if index % 64 == 0 {
                check()?;
            }
            if buffers.keys.last().is_some_and(|&prev| prev >= *child)
                || model.dimension() != dimension
                || model.format() != format
            {
                return Err(Error::invalid_argument());
            }
            let code = model.code().code_ref();
            digest += child_code_digest(*child, code, model.dispersion());
            buffers.push(*child, code, model.dispersion())?;
        }
        Ok(buffers.finish(dimension, digest.to_be_bytes()))
    }

    /// Returns the canonical 16-byte homomorphic `child_digest` over all
    /// entries in this internal body.
    #[must_use]
    pub(crate) const fn child_digest(&self) -> [u8; 16] {
        self.child_digest
    }

    /// Returns the persistent centroid format stored in this internal body.
    #[inline]
    #[must_use]
    pub(crate) const fn format(&self) -> CentroidFormat {
        self.codes.format()
    }

    /// Computes inner products between `query` and child centroids `start..end`
    /// into `dots`, dispatching across `I8` and `U4` code layouts.
    #[inline]
    pub(crate) fn dot_tile(
        &self,
        query: &crate::search::rabitq::CentroidQuery,
        start: usize,
        end: usize,
        dots: &mut [i32],
    ) {
        let dim = self.dimension;
        match &self.codes {
            InternalCodes::I8(i8_codes) => {
                query.dot_batch_i8(&i8_codes[start * dim..end * dim], dots);
            }
            InternalCodes::U4(packed) => {
                let stride = dim.div_ceil(2);
                query.dot_batch_u4(
                    &packed[start * stride..end * stride],
                    &self.code_norms[start..end],
                    dots,
                );
            }
        }
    }

    /// Applies strictly ascending, disjoint `(net_removed, fetched_added)`
    /// delta sets, failing closed with `Corruption` on count, format,
    /// membership, or digest disagreement with the expected snapshot
    /// membership.
    ///
    /// Returns `Arc::clone(self)` without allocating when the delta is empty.
    pub(crate) fn apply_delta(
        self: &Arc<Self>,
        net_removed: &[PartitionKey],
        fetched_added: &Self,
        expected_count: usize,
        expected_digest: [u8; 16],
    ) -> Result<Arc<Self>> {
        if fetched_added.format() != self.format() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        if net_removed.is_empty() && fetched_added.is_empty() {
            self.check_membership(expected_count, expected_digest)?;
            return Ok(Arc::clone(self));
        }
        let merged = Self::merge_delta(
            self.dimension,
            self.format(),
            self.iter(),
            self.len(),
            self.child_digest,
            net_removed,
            fetched_added,
        )?;
        merged.check_membership(expected_count, expected_digest)?;
        Ok(Arc::new(merged))
    }

    /// Builds the strictly ascending body `live - removed + added` in one
    /// linear merge.
    ///
    /// `live` yields exactly `live_len` strictly ascending children whose
    /// homomorphic digest is `live_digest`; `removed` must be a strictly
    /// ascending subset of those keys and `added` must be disjoint from them.
    /// The output digest is derived homomorphically
    /// (`live_digest - sum(removed) + added.child_digest()`), so surviving
    /// children are never rehashed. Fails closed with `Corruption` when a
    /// removed key is not live, an added key collides with a live key, or the
    /// dimension, format, or count disagrees; callers compare the result
    /// against the snapshot Header.
    fn merge_delta<'a>(
        dimension: usize,
        format: CentroidFormat,
        live: impl IntoIterator<Item = (PartitionKey, CodeRef<'a>, f64)>,
        live_len: usize,
        live_digest: [u8; 16],
        removed: &[PartitionKey],
        added: &Self,
    ) -> Result<Self> {
        if added.dimension != dimension || added.format() != format {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let out_len = live_len
            .checked_sub(removed.len())
            .and_then(|n| n.checked_add(added.len()))
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let mut out = SoaBuffers::try_with_capacity(out_len, dimension, format)?;
        let mut digest = MultisetDigest::from_be_bytes(live_digest)
            + MultisetDigest::from_be_bytes(added.child_digest);
        let mut removed = removed.iter().copied().peekable();
        let add_keys = added.keys();
        let mut ai = 0_usize;
        for (key, code, dispersion) in live {
            if code.format() != format {
                return Err(Error::new(ErrorKind::Corruption));
            }
            while ai < add_keys.len() && add_keys[ai] < key {
                out.push(add_keys[ai], added.centroid(ai), added.dispersion(ai))?;
                ai += 1;
            }
            if add_keys.get(ai) == Some(&key) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            if removed.next_if_eq(&key).is_some() {
                digest -= child_code_digest(key, code, dispersion);
            } else {
                out.push(key, code, dispersion)?;
            }
        }
        for (idx, &key) in add_keys.iter().enumerate().skip(ai) {
            out.push(key, added.centroid(idx), added.dispersion(idx))?;
        }
        if removed.next().is_some() || out.keys.len() != out_len {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(out.finish(dimension, digest.to_be_bytes()))
    }

    /// Fails closed with `Corruption` unless this body holds exactly
    /// `expected_count` children with homomorphic digest `expected_digest`.
    fn check_membership(&self, expected_count: usize, expected_digest: [u8; 16]) -> Result<()> {
        if self.len() != expected_count || self.child_digest != expected_digest {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(())
    }

    /// Iterates every `(PartitionKey, centroid code, dispersion)` in strictly
    /// ascending `PartitionKey` order.
    pub(crate) fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (PartitionKey, CodeRef<'_>, f64)> + '_ {
        self.keys
            .iter()
            .enumerate()
            .map(|(idx, &key)| (key, self.centroid(idx), self.dispersion(idx)))
    }

    /// Returns whether this internal body has zero child entries.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns the fixed centroid dimension of this internal body.
    #[must_use]
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the number of child entries in this internal body.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns the canonical ordered child Partition Keys.
    #[must_use]
    pub(crate) fn keys(&self) -> &[PartitionKey] {
        &self.keys
    }

    /// Returns the per-child centroid dequantization scales.
    #[inline]
    #[must_use]
    pub(crate) fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Returns the per-child exact integer squared code norms.
    #[inline]
    #[must_use]
    pub(crate) fn code_norms(&self) -> &[u32] {
        &self.code_norms
    }

    /// Returns the centroid code of child ordinal `index`.
    #[inline]
    #[must_use]
    pub(crate) fn centroid(&self, index: usize) -> CodeRef<'_> {
        let data = match &self.codes {
            InternalCodes::I8(codes) => {
                let start = index * self.dimension;
                CodeData::I8(&codes[start..start + self.dimension])
            }
            InternalCodes::U4(packed) => {
                let stride = self.dimension.div_ceil(2);
                let start = index * stride;
                CodeData::U4(&packed[start..start + stride])
            }
        };
        CodeRef {
            scale: self.scales[index],
            code_norm_squared: self.code_norms[index],
            dimension: self.dimension,
            data,
        }
    }

    /// Appends the dequantized centroids (`len() * dimension()` floats, in
    /// canonical ascending child Partition Key order) to `out`, for training
    /// over persisted children.
    pub(crate) fn dequantize_into(&self, out: &mut Vec<f32>) -> Result<()> {
        let floats = self
            .len()
            .checked_mul(self.dimension)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        out.try_reserve(floats)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        for index in 0..self.len() {
            self.centroid(index).dequantize_into(out);
        }
        Ok(())
    }

    /// Returns the training-time cosine dispersion for child ordinal `index`
    /// (`0.0` when dispersions are omitted).
    #[inline]
    #[must_use]
    pub(crate) fn dispersion(&self, index: usize) -> f64 {
        if self.dispersions.is_empty() {
            0.0
        } else {
            self.dispersions[index]
        }
    }

    /// Returns whether this internal body stores any non-zero dispersions.
    #[inline]
    #[must_use]
    pub(crate) fn has_dispersions(&self) -> bool {
        !self.dispersions.is_empty()
    }

    /// Conservative upper-bound heap footprint in bytes for `count` SoA entries
    /// of `dimension` at internal `level` (including worst-case dispersion
    /// storage), projecting internal bodies in a search body wave.
    pub(crate) fn checked_bytes(count: usize, dimension: usize, level: u32) -> Option<usize> {
        let code_bytes = CentroidFormat::for_child_level(dimension, level).code_bytes(dimension);
        let per_entry = size_of::<PartitionKey>()
            .checked_add(size_of::<f64>())?
            .checked_add(size_of::<f32>() + size_of::<u32>())?
            .checked_add(code_bytes)?;
        count.checked_mul(per_entry)?.checked_add(size_of::<Self>())
    }

    /// Exact accounted heap bytes owned by this SoA body.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.keys.len().saturating_mul(size_of::<PartitionKey>()))
            .saturating_add(self.codes.byte_len())
            .saturating_add(self.scales.len().saturating_mul(size_of::<f32>()))
            .saturating_add(self.code_norms.len().saturating_mul(size_of::<u32>()))
            .saturating_add(self.dispersions.len().saturating_mul(size_of::<f64>()))
    }
}

/// Appends one child's dispersion into a lazily allocated `Vec<f64>`.
///
/// Keeps `dispersions` empty (0 heap allocations) until the first non-zero
/// dispersion is encountered, backfilling `index` zeros only when needed.
#[inline]
fn push_lazy_dispersion(dispersions: &mut Vec<f64>, index: usize, dispersion: f64) {
    if !dispersions.is_empty() {
        dispersions.push(dispersion);
    } else if dispersion != 0.0 {
        dispersions.resize(index, 0.0);
        dispersions.push(dispersion);
    }
}

/// Incremental SoA decoder accumulating one internal partition's validated
/// Child Entries and homomorphic `child_digest` across bounded raw-scan pages.
pub(crate) struct InternalBodyBuilder {
    dimension: usize,
    buffers: SoaBuffers,
    digest_sum: MultisetDigest,
}

impl InternalBodyBuilder {
    pub(crate) const fn new(dimension: usize, level: u32) -> Self {
        let format = CentroidFormat::for_child_level(dimension, level);
        Self {
            dimension,
            buffers: SoaBuffers {
                keys: Vec::new(),
                codes: SoaCodes::new(format),
                scales: Vec::new(),
                code_norms: Vec::new(),
                dispersions: Vec::new(),
            },
            digest_sum: MultisetDigest::ZERO,
        }
    }

    /// Number of Child Entries decoded so far.
    pub(crate) fn len(&self) -> usize {
        self.buffers.keys.len()
    }

    /// The bytes this builder holds and fills.
    pub(crate) fn footprint(&self) -> Footprint {
        let buffers = &self.buffers;
        Footprint::fixed(size_of::<InternalBody>())
            + Footprint::of(&buffers.keys)
            + buffers.codes.footprint()
            + Footprint::of(&buffers.scales)
            + Footprint::of(&buffers.code_norms)
            + Footprint::of(&buffers.dispersions)
    }

    /// Decodes one raw page of Child Entries.
    ///
    /// Buffers grow for the page's entries ([`grow_within`]): a single-page
    /// body is allocated exactly, multi-page growth is geometric, and no
    /// buffer grows past the Header's `expected_count` children, which never
    /// sizes an allocation by itself.
    pub(crate) fn push_raw_page(
        &mut self,
        prefix: &[u8],
        codec: ValueCodec<'_>,
        expected_count: usize,
        items: Vec<(Bytes, Bytes)>,
    ) -> Result<()> {
        let buffers = &mut self.buffers;
        let rows = items
            .len()
            .min(expected_count.saturating_sub(buffers.keys.len()));
        grow_within(&mut buffers.keys, rows, expected_count)?;
        buffers
            .codes
            .grow_within(rows, expected_count, self.dimension)?;
        grow_within(&mut buffers.scales, rows, expected_count)?;
        grow_within(&mut buffers.code_norms, rows, expected_count)?;
        if !buffers.dispersions.is_empty() {
            grow_within(&mut buffers.dispersions, rows, expected_count)?;
        }
        for (raw_key, raw_value) in items {
            if buffers.keys.len() >= expected_count {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let child = parse_raw_child_key(prefix, &raw_key)?;
            if buffers.keys.last().is_some_and(|&prev| prev >= child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let (scale, code_norm, dispersion) =
                buffers.codes.decode_child_entry(codec, &raw_value)?;
            self.digest_sum += child_entry_digest_from_raw(child, &raw_value);
            push_lazy_dispersion(&mut buffers.dispersions, buffers.keys.len(), dispersion);
            buffers.keys.push(child);
            buffers.scales.push(scale);
            buffers.code_norms.push(code_norm);
        }
        Ok(())
    }

    pub(crate) fn finish(
        self,
        expected_count: usize,
        expected_digest: [u8; 16],
    ) -> Result<InternalBody> {
        let digest = self.digest_sum.to_be_bytes();
        if self.buffers.keys.len() != expected_count || digest != expected_digest {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(self.buffers.finish(self.dimension, digest))
    }
}

/// The decoded search body of one partition.
pub(crate) enum BodyEntries {
    /// Validated compact Structure-of-Arrays Leaf Partition body.
    Leaf { body: LeafBody },
    /// Shared contiguous SoA Child Entries of an internal partition at `level`.
    Internal { level: u32, body: Arc<InternalBody> },
}

/// One immutable decoded partition body with its validation epoch.
///
/// Handles are shared behind `Arc`; entries are never mutated or pinned in
/// place.
pub(crate) struct CachedBody {
    epoch: u64,
    bytes: u64,
    entries: BodyEntries,
}

impl CachedBody {
    /// Validation `Header.cache_epoch` of this cached body.
    #[must_use]
    pub(crate) const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Accounted decoded byte footprint of this body (excluding the cache slot
    /// envelope).
    #[must_use]
    pub(super) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Wraps a complete, count- and digest-validated committed SoA internal body.
    pub(crate) fn from_internal_body(
        epoch: u64,
        level: u32,
        body: impl Into<Arc<InternalBody>>,
    ) -> Self {
        let body: Arc<InternalBody> = body.into();
        let bytes = (size_of::<Self>() as u64).saturating_add(body.heap_bytes() as u64);
        Self {
            epoch,
            bytes,
            entries: BodyEntries::Internal { level, body },
        }
    }

    /// Wraps a complete, count-validated compact SoA leaf body.
    pub(crate) fn from_leaf_body(epoch: u64, body: LeafBody) -> Self {
        let bytes = (size_of::<Self>() as u64).saturating_add(body.heap_bytes());
        Self {
            epoch,
            bytes,
            entries: BodyEntries::Leaf { body },
        }
    }

    /// Returns the decoded body entries.
    #[must_use]
    pub(crate) const fn entries(&self) -> &BodyEntries {
        &self.entries
    }

    /// Returns the internal tree level when this entry holds an internal body.
    #[must_use]
    pub(crate) fn internal_level(&self) -> Option<u32> {
        match &self.entries {
            BodyEntries::Internal { level, .. } => Some(*level),
            BodyEntries::Leaf { .. } => None,
        }
    }

    /// Returns whether this cached internal body exactly matches `header`'s
    /// live membership (`level`, `cache_epoch`, `entry_count`, `child_digest`).
    #[must_use]
    pub(crate) fn matches_internal_header(&self, header: PartitionHeader) -> bool {
        if self.epoch != header.cache_epoch() {
            return false;
        }
        match &self.entries {
            BodyEntries::Internal { level, body } => {
                *level == header.level()
                    && body.len() == header.entry_count() as usize
                    && body.child_digest() == header.child_digest()
            }
            BodyEntries::Leaf { .. } => false,
        }
    }

    /// Returns whether this cached internal body can catch up to `header` via
    /// the bounded `ChildDelta` window (`0 < snap_epoch - cached_epoch <= CHILD_DELTA_WINDOW`,
    /// at most half as many epochs as live children so inline delta scans never
    /// transfer more entries than a 1-RTT full body scan, and at the same tree
    /// level).
    #[must_use]
    pub(crate) fn can_catch_up_internal(&self, header: PartitionHeader) -> bool {
        let Some(delta_epochs) = header.cache_epoch().checked_sub(self.epoch) else {
            return false;
        };
        delta_epochs > 0
            && delta_epochs <= CHILD_DELTA_WINDOW
            && delta_epochs.saturating_mul(2) <= u64::from(header.entry_count())
            && self.internal_level() == Some(header.level())
    }

    fn validated_internal_arc(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<&Arc<InternalBody>> {
        if !self.matches_internal_header(header) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match &self.entries {
            BodyEntries::Internal { body, .. }
                if body.dimension() == dimension
                    && body.format()
                        == CentroidFormat::for_child_level(dimension, header.level()) =>
            {
                Ok(body)
            }
            BodyEntries::Internal { .. } | BodyEntries::Leaf { .. } => {
                Err(Error::new(ErrorKind::Corruption))
            }
        }
    }

    /// Returns the validated contiguous `Arc<InternalBody>` matching `header`
    /// and `dimension`, failing closed with `Corruption` on mismatch.
    pub(crate) fn internal_body_arc(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<Arc<InternalBody>> {
        self.validated_internal_arc(header, dimension)
            .map(Arc::clone)
    }

    /// Returns the validated contiguous [`InternalBody`] matching `header` and
    /// `dimension`, failing closed with `Corruption` on mismatch.
    pub(crate) fn internal_body(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<&InternalBody> {
        self.validated_internal_arc(header, dimension)
            .map(Arc::as_ref)
    }
}
