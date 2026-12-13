//! Contiguous Structure-of-Arrays internal partition projections and decoded
//! [`CachedBody`] wrappers shared by [`super::PartitionCache`], lockstep body
//! loaders, and local HNSW routing.

use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::rabitq::CodeRef;
#[cfg(test)]
use crate::storage::values::ChildEntry;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, PartitionCentroid, PartitionHeader, ValueCodec, child_code_digest_u128,
    child_entry_digest_from_raw,
};

use super::leaf::LeafBody;
use super::loader::parse_raw_child_key;

/// Contiguous Structure-of-Arrays representation of one internal partition's
/// validated Child Entries.
///
/// Stores child Partition Keys, tightly packed `i8` centroid codes
/// (`keys.len() * dimension`) with per-child scale and exact integer squared
/// norm, and optional exact `f64` training-time cosine dispersions in
/// contiguous allocations instead of per-child heap allocations. When every
/// child's dispersion is `0.0`, `dispersions` is empty (0 heap bytes).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InternalBody {
    dimension: usize,
    keys: Box<[PartitionKey]>,
    codes: Box<[i8]>,
    scales: Box<[f32]>,
    code_norms: Box<[u32]>,
    dispersions: Box<[f64]>,
    child_digest: [u8; 16],
}

/// Growable SoA buffers of [`InternalBody`] under construction.
pub(super) struct SoaBuffers {
    keys: Vec<PartitionKey>,
    codes: Vec<i8>,
    scales: Vec<f32>,
    code_norms: Vec<u32>,
    dispersions: Vec<f64>,
}

impl SoaBuffers {
    /// Reserves exact buffers for `count` children of `dimension`, failing
    /// closed with `LimitExceeded` on overflow or allocation failure.
    pub(super) fn try_with_capacity(count: usize, dimension: usize) -> Result<Self> {
        let limit = |_| Error::new(ErrorKind::LimitExceeded);
        let code_len = count
            .checked_mul(dimension)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut buffers = Self {
            keys: Vec::new(),
            codes: Vec::new(),
            scales: Vec::new(),
            code_norms: Vec::new(),
            dispersions: Vec::new(),
        };
        buffers.keys.try_reserve_exact(count).map_err(limit)?;
        buffers.codes.try_reserve_exact(code_len).map_err(limit)?;
        buffers.scales.try_reserve_exact(count).map_err(limit)?;
        buffers.code_norms.try_reserve_exact(count).map_err(limit)?;
        Ok(buffers)
    }

    pub(super) fn push(&mut self, key: PartitionKey, code: CodeRef<'_>, dispersion: f64) {
        push_lazy_dispersion(&mut self.dispersions, self.keys.len(), dispersion);
        self.keys.push(key);
        self.codes.extend_from_slice(code.codes);
        self.scales.push(code.scale);
        self.code_norms.push(code.code_norm_squared);
    }

    pub(super) fn finish(self, dimension: usize, child_digest: [u8; 16]) -> InternalBody {
        debug_assert_eq!(self.keys.len().saturating_mul(dimension), self.codes.len());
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
            codes: self.codes.into_boxed_slice(),
            scales: self.scales.into_boxed_slice(),
            code_norms: self.code_norms.into_boxed_slice(),
            dispersions,
            child_digest,
        }
    }
}

impl InternalBody {
    /// Creates an empty SoA internal body with zero heap allocations.
    #[must_use]
    pub(crate) fn empty(dimension: usize) -> Self {
        Self {
            dimension,
            keys: Box::new([]),
            codes: Box::new([]),
            scales: Box::new([]),
            code_norms: Box::new([]),
            dispersions: Box::new([]),
            child_digest: [0; 16],
        }
    }

    /// Validates dimension and strictly ascending child Partition Keys,
    /// converting `(child, ChildEntry)` pairs into contiguous SoA storage.
    #[cfg(test)]
    pub(crate) fn try_from_child_entries(
        entries: &[(PartitionKey, ChildEntry)],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        Self::try_from_model_iter(
            entries.len(),
            dimension,
            entries.iter().map(|(child, entry)| (*child, entry.model())),
            check,
        )
    }

    /// Validates dimension and strictly ascending child Partition Keys,
    /// converting `(PartitionKey, PartitionCentroid)` pairs directly into
    /// contiguous SoA storage without materializing `Vec<ChildEntry>`.
    pub(crate) fn try_from_centroids(
        entries: &[(PartitionKey, PartitionCentroid)],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        Self::try_from_model_iter(
            entries.len(),
            dimension,
            entries.iter().map(|(child, model)| (*child, model)),
            check,
        )
    }

    fn try_from_model_iter<'a>(
        count: usize,
        dimension: usize,
        entries: impl Iterator<Item = (PartitionKey, &'a PartitionCentroid)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        check()?;
        let mut buffers = SoaBuffers::try_with_capacity(count, dimension)?;
        let mut digest = 0_u128;
        for (index, (child, model)) in entries.enumerate() {
            if index % 64 == 0 {
                check()?;
            }
            if buffers.keys.last().is_some_and(|&prev| prev >= child)
                || model.dimension() != dimension
            {
                return Err(Error::invalid_argument());
            }
            let code = model.code().code_ref();
            digest = digest.wrapping_add(child_code_digest_u128(child, code, model.dispersion()));
            buffers.push(child, code, model.dispersion());
        }
        Ok(buffers.finish(dimension, digest.to_be_bytes()))
    }

    /// Returns the canonical 16-byte homomorphic `child_digest` over all
    /// entries in this internal body.
    #[must_use]
    pub(crate) const fn child_digest(&self) -> [u8; 16] {
        self.child_digest
    }

    /// Applies strictly ascending, disjoint `(net_removed, fetched_added)`
    /// delta sets, failing closed with `Corruption` on count, membership, or
    /// digest disagreement with the expected snapshot membership.
    ///
    /// Returns `Arc::clone(self)` without allocating when the delta is empty.
    pub(crate) fn apply_delta(
        self: &Arc<Self>,
        net_removed: &[PartitionKey],
        fetched_added: &Self,
        expected_count: usize,
        expected_digest: [u8; 16],
    ) -> Result<Arc<Self>> {
        if net_removed.is_empty() && fetched_added.is_empty() {
            self.check_membership(expected_count, expected_digest)?;
            return Ok(Arc::clone(self));
        }
        let merged = Self::merge_delta(
            self.dimension,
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
    /// dimension or count disagrees; callers compare the result against the
    /// snapshot Header.
    pub(crate) fn merge_delta<'a>(
        dimension: usize,
        live: impl IntoIterator<Item = (PartitionKey, CodeRef<'a>, f64)>,
        live_len: usize,
        live_digest: [u8; 16],
        removed: &[PartitionKey],
        added: &Self,
    ) -> Result<Self> {
        if added.dimension != dimension {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let out_len = live_len
            .checked_sub(removed.len())
            .and_then(|n| n.checked_add(added.len()))
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let mut out = SoaBuffers::try_with_capacity(out_len, dimension)?;
        let mut digest =
            u128::from_be_bytes(live_digest).wrapping_add(u128::from_be_bytes(added.child_digest));
        let mut removed = removed.iter().copied().peekable();
        let add_keys = added.keys();
        let mut ai = 0_usize;
        for (key, code, dispersion) in live {
            while ai < add_keys.len() && add_keys[ai] < key {
                out.push(add_keys[ai], added.centroid(ai), added.dispersion(ai));
                ai += 1;
            }
            if add_keys.get(ai) == Some(&key) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            if removed.next_if_eq(&key).is_some() {
                digest = digest.wrapping_sub(child_code_digest_u128(key, code, dispersion));
            } else {
                out.push(key, code, dispersion);
            }
        }
        for (idx, &key) in add_keys.iter().enumerate().skip(ai) {
            out.push(key, added.centroid(idx), added.dispersion(idx));
        }
        if removed.next().is_some() || out.keys.len() != out_len {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(out.finish(dimension, digest.to_be_bytes()))
    }

    /// Fails closed with `Corruption` unless this body holds exactly
    /// `expected_count` children with homomorphic digest `expected_digest`.
    pub(crate) fn check_membership(
        &self,
        expected_count: usize,
        expected_digest: [u8; 16],
    ) -> Result<()> {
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

    /// Returns the contiguous packed `i8` centroid codes (`len() * dimension()`).
    #[inline]
    #[must_use]
    pub(crate) fn codes(&self) -> &[i8] {
        &self.codes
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
        let start = index * self.dimension;
        CodeRef {
            scale: self.scales[index],
            code_norm_squared: self.code_norms[index],
            codes: &self.codes[start..start + self.dimension],
        }
    }

    /// Appends the dequantized centroids (`len() * dimension()` floats, in
    /// canonical ascending child Partition Key order) to `out`, for training
    /// over persisted children.
    pub(crate) fn dequantize_into(&self, out: &mut Vec<f32>) -> Result<()> {
        out.try_reserve(self.codes.len())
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
    /// of `dimension` (including worst-case dispersion storage for admission).
    pub(crate) fn checked_bytes(count: usize, dimension: usize) -> Option<usize> {
        let per_entry = size_of::<PartitionKey>()
            .checked_add(size_of::<f64>())?
            .checked_add(size_of::<f32>() + size_of::<u32>())?
            .checked_add(dimension)?;
        count.checked_mul(per_entry)?.checked_add(size_of::<Self>())
    }

    /// Exact accounted heap bytes owned by this SoA body.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.keys.len().saturating_mul(size_of::<PartitionKey>()))
            .saturating_add(self.codes.len())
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
///
/// Shared by ordinary internal body scans (`BodyDecoder`) and pipelined cold
/// graph loads (`cache::graph::GraphBatch`).
pub(crate) struct InternalBodyBuilder {
    dimension: usize,
    buffers: SoaBuffers,
    digest_sum: u128,
}

impl InternalBodyBuilder {
    pub(crate) fn new(dimension: usize, initial_items: usize) -> Self {
        Self {
            dimension,
            buffers: SoaBuffers {
                keys: Vec::with_capacity(initial_items),
                codes: Vec::with_capacity(initial_items.saturating_mul(dimension)),
                scales: Vec::with_capacity(initial_items),
                code_norms: Vec::with_capacity(initial_items),
                dispersions: Vec::new(),
            },
            digest_sum: 0,
        }
    }

    /// Reserves exact SoA buffers for an already-admitted child count so
    /// multi-page cold graph loads avoid code reallocations and shrink
    /// copies in [`Self::finish`].
    pub(crate) fn try_with_exact_capacity(dimension: usize, exact_items: usize) -> Result<Self> {
        Ok(Self {
            dimension,
            buffers: SoaBuffers::try_with_capacity(exact_items, dimension)?,
            digest_sum: 0,
        })
    }

    pub(crate) fn push_raw_page(
        &mut self,
        prefix: &[u8],
        codec: ValueCodec<'_>,
        expected_count: usize,
        items: Vec<(Bytes, Bytes)>,
    ) -> Result<()> {
        let buffers = &mut self.buffers;
        for (raw_key, raw_value) in items {
            if buffers.keys.len() >= expected_count {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let child = parse_raw_child_key(prefix, &raw_key)?;
            if buffers.keys.last().is_some_and(|&prev| prev >= child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let (scale, code_norm, dispersion) =
                codec.decode_child_entry_into(&raw_value, &mut buffers.codes)?;
            self.digest_sum = self
                .digest_sum
                .wrapping_add(child_entry_digest_from_raw(child, &raw_value));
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
    /// A complete internal graph body; graph and projections have one owner.
    InternalGraph(Box<crate::search::local_hnsw::body::InternalGraphBody>),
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
    /// envelope and owned Tree Key bytes).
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

    /// Wraps an [`crate::search::local_hnsw::body::InternalGraphBody`] into a cached entry.
    pub(crate) fn from_internal_graph_body(
        graph: crate::search::local_hnsw::body::InternalGraphBody,
    ) -> Self {
        let epoch = graph.cache_epoch();
        let bytes = (size_of::<Self>() as u64).saturating_add(graph.heap_bytes() as u64);
        Self {
            epoch,
            bytes,
            entries: BodyEntries::InternalGraph(Box::new(graph)),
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
            BodyEntries::InternalGraph(graph) => Some(graph.level()),
            BodyEntries::Leaf { .. } => None,
        }
    }

    /// Returns whether this cached internal body exactly matches `header`'s
    /// live membership (`level`, `cache_epoch`, `entry_count`, `child_digest`).
    #[must_use]
    pub(crate) fn matches_internal_header(&self, header: PartitionHeader) -> bool {
        // A graph body's own `cache_epoch` is this entry's epoch by construction.
        if self.epoch != header.cache_epoch() {
            return false;
        }
        match &self.entries {
            BodyEntries::Internal { level, body } => {
                *level == header.level()
                    && body.len() == header.entry_count() as usize
                    && body.child_digest() == header.child_digest()
            }
            BodyEntries::InternalGraph(graph) => {
                graph.level() == header.level()
                    && graph.live_len() == header.entry_count() as usize
                    && graph.child_digest() == header.child_digest()
            }
            BodyEntries::Leaf { .. } => false,
        }
    }

    /// Returns whether this cached internal body can catch up to `header` via
    /// the bounded `ChildDelta` window (`0 < snap_epoch - cached_epoch <= CHILD_DELTA_WINDOW`
    /// at the same tree level).
    #[must_use]
    pub(crate) fn can_catch_up_internal(&self, header: PartitionHeader) -> bool {
        self.epoch < header.cache_epoch()
            && header.cache_epoch() - self.epoch <= CHILD_DELTA_WINDOW
            && self.internal_level() == Some(header.level())
    }

    /// Returns a contiguous `Arc<InternalBody>` of all live children, zero-copy
    /// for plain `Internal` and clean `InternalGraph` entries and compacting
    /// overlaid `InternalGraph` entries on demand.
    pub(crate) fn compact_internal_body(&self) -> Result<Arc<InternalBody>> {
        match &self.entries {
            BodyEntries::Internal { body, .. } => Ok(Arc::clone(body)),
            BodyEntries::InternalGraph(graph) => match graph.clean_anchor() {
                Some(anchor) => Ok(anchor),
                None => Ok(Arc::new(graph.compact_internal_body()?)),
            },
            BodyEntries::Leaf { .. } => Err(Error::new(ErrorKind::Corruption)),
        }
    }

    /// Returns a validated live-child view: contiguous SoA storage for plain
    /// `Internal` bodies and clean `InternalGraph` anchors (enabling tiled SIMD
    /// batch scoring), or a zero-allocation iterator for overlaid graph bodies.
    pub(crate) fn internal_live_view(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<InternalLiveView<'_>> {
        if !self.matches_internal_header(header) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match &self.entries {
            BodyEntries::Internal { body, .. } => {
                if body.dimension() != dimension {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                Ok(InternalLiveView::Contiguous(body))
            }
            BodyEntries::InternalGraph(graph) => {
                if graph.dimension() != dimension {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                match graph.clean_anchor_ref() {
                    Some(anchor) => Ok(InternalLiveView::Contiguous(anchor)),
                    None => Ok(InternalLiveView::Iter {
                        len: graph.live_len(),
                        iter: graph.live_children(),
                    }),
                }
            }
            BodyEntries::Leaf { .. } => Err(Error::new(ErrorKind::Corruption)),
        }
    }

    /// Returns a zero-allocation iterator over every live child
    /// `(PartitionKey, centroid, dispersion)` in strictly ascending
    /// `PartitionKey` order after validating `header` and `dimension`.
    pub(crate) fn internal_live_iter(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<(usize, InternalLiveIter<'_>)> {
        if !self.matches_internal_header(header) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match &self.entries {
            BodyEntries::Internal { body, .. } => {
                if body.dimension() != dimension {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                Ok((body.len(), InternalLiveIter::Flat { body, idx: 0 }))
            }
            BodyEntries::InternalGraph(graph) => {
                if graph.dimension() != dimension {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                Ok((
                    graph.live_len(),
                    InternalLiveIter::Graph(graph.live_children()),
                ))
            }
            BodyEntries::Leaf { .. } => Err(Error::new(ErrorKind::Corruption)),
        }
    }
}

/// Live-child view of a validated cached internal body: contiguous SoA storage
/// whenever un-overlaid, or a zero-allocation merge iterator when a cached
/// `InternalGraphBody` carries tombstones or overlay additions.
pub(crate) enum InternalLiveView<'a> {
    Contiguous(&'a InternalBody),
    Iter {
        len: usize,
        iter: crate::search::local_hnsw::body::LiveChildIter<'a>,
    },
}

impl InternalLiveView<'_> {
    /// Returns the exact count of live children in this view.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Contiguous(body) => body.len(),
            Self::Iter { len, .. } => *len,
        }
    }
}

/// Zero-allocation iterator over all live children of a cached internal body
/// (`Internal` or `InternalGraph`) in strictly ascending `PartitionKey` order.
pub(crate) enum InternalLiveIter<'a> {
    Flat { body: &'a InternalBody, idx: usize },
    Graph(crate::search::local_hnsw::body::LiveChildIter<'a>),
}

impl<'a> Iterator for InternalLiveIter<'a> {
    type Item = (PartitionKey, CodeRef<'a>, f64);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Flat { body, idx } => {
                let i = *idx;
                if i >= body.len() {
                    return None;
                }
                *idx = i + 1;
                Some((body.keys()[i], body.centroid(i), body.dispersion(i)))
            }
            Self::Graph(iter) => iter.next(),
        }
    }
}
