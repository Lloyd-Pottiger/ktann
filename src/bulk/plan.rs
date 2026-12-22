//! Deterministic coarse-shard and Record-ID-bucket planning from a bounded sample.
//!
//! Samples record streams deterministically ([`SHARD_PLAN_SAMPLES_PER_SHARD`] rows per
//! desired Coarse Shard, bounded only by `memory_bytes / 2`) to build quantile Record-ID
//! buckets and up to [`MAX_TOTAL_SHARDS`] Coarse Shards (`HeavyTreePlan` trained via
//! deterministic uniform seeding + fixed-order eight-chain `f32` Lloyd with donor-split
//! revival of empty/starved clusters, then quantized to `i8` [`PackedI8Centers`] with an
//! optional two-level `super_index` when `k >= SUPER_INDEX_MIN_CENTERS`, plus contiguous
//! quantile light Tree Key bounds).

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fmt;

use bytes::Bytes;
use xxhash_rust::xxh3::{xxh3_64_with_seed, xxh3_128_with_seed};

use crate::api::{Error, ErrorKind, IndexConfig, Metric, Record, Result};
use crate::search::numeric::{VectorKernel, compare_finite};
use crate::search::rabitq::{
    self, CentroidDot, CentroidFormat, CentroidQuery, CodeData, CodeRef, I8CodeRef,
};
use crate::storage::keys::{MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{IndexManifest, source};

use super::clustering::{assign_rows_parallel, train_centers_hierarchical_flat};

pub(super) const SAMPLE_SEED: u64 = 0x6b74_616e_6e62_756c;
pub(super) const SHARD_PLAN_SAMPLES_PER_SHARD: usize = 128;
/// Cap on the row-targeted Record-ID bucket count; the memory floor of
/// [`id_bucket_target`] may exceed it so one Records unit stays within `memory_bytes`.
const MAX_ID_BUCKETS: u64 = 4_096;
const TARGET_ID_BUCKET_ROWS: u64 = 16_384;
/// Records-unit bytes per bucket entry beyond `4 x` its Record ID: the decoded
/// `(id, frame)` reference and `(id, Tree ID, Partition Key, record fingerprint)` location
/// plus both input encodings, each of which holds one copy of the ID.
pub(crate) const ID_BUCKET_ENTRY_OVERHEAD: u64 = 176;
const DEFAULT_SHARD_TARGET_ROWS: u64 = 16_384;
pub(crate) const MAX_TOTAL_SHARDS: usize = 65_536;
pub(super) const SUPER_INDEX_MIN_CENTERS: usize = 256;
/// Multiple of average sample rows per shard (`4x`) above which an `i8` center is split
/// (geometrically when splittable, or via deterministic Record-ID salting when collapsed).
const SALT_OVERLOAD_FACTOR: usize = 4;
/// Minimum sample rows in one `i8` center before overload splitting/salting triggers.
const SALT_MIN_OVERLOAD_ROWS: usize = 64;
/// Domain-separated hash seed for deterministic Record-ID salting across collapsed centers.
const SHARD_SALT_SEED: u64 = 0x7361_6c74_6b74_616e;

type TreeSampleMap = BTreeMap<Bytes, (TreeKey, Vec<usize>)>;
type SuperIndex = (PackedI8Centers, Vec<Vec<u32>>);

/// Contiguous Structure-of-Arrays `i8` centroid codes (`CentroidFormat::I8`)
/// owned by a [`HeavyTreePlan`] for coarse shard routing, super-index lookup,
/// and underfull-shard remapping.
///
/// Invariant: `scales.len() == code_norms.len() == norm_sqs.len()`,
/// `codes.len() == scales.len() * dim`, and every code lies in `[-127, 127]`.
#[derive(Clone, Default)]
pub(crate) struct PackedI8Centers {
    dim: usize,
    scales: Vec<f32>,
    code_norms: Vec<u32>,
    /// Precomputed exact `f64::from(scale)^2 * f64::from(code_norm_squared)` per center.
    norm_sqs: Vec<f64>,
    /// Contiguous row-major signed `i8` codes (`len() * dim`).
    codes: Vec<i8>,
}

impl PackedI8Centers {
    /// Creates an empty center table for `dim`.
    #[must_use]
    pub(crate) const fn empty(dim: usize) -> Self {
        Self {
            dim,
            scales: Vec::new(),
            code_norms: Vec::new(),
            norm_sqs: Vec::new(),
            codes: Vec::new(),
        }
    }

    /// Quantizes flat row-major `f32` centroids (`count * dim`) directly into a
    /// contiguous `PackedI8Centers` table without per-center allocations.
    pub(crate) fn from_flat_f32(dim: usize, flat_f32: &[f32]) -> Result<Self> {
        CentroidFormat::I8.encoded_len(dim)?;
        if !flat_f32.len().is_multiple_of(dim) {
            return Err(Error::invalid_argument());
        }
        let count = flat_f32.len() / dim;
        let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
        let mut scales = Vec::new();
        let mut code_norms = Vec::new();
        let mut norm_sqs = Vec::new();
        let mut codes = Vec::new();
        scales.try_reserve_exact(count).map_err(limit)?;
        code_norms.try_reserve_exact(count).map_err(limit)?;
        norm_sqs.try_reserve_exact(count).map_err(limit)?;
        codes.try_reserve_exact(flat_f32.len()).map_err(limit)?;
        codes.resize(flat_f32.len(), 0);

        for (i, row) in flat_f32.chunks_exact(dim).enumerate() {
            let dst = &mut codes[i * dim..(i + 1) * dim];
            let (scale, norm) = rabitq::quantize_i8_code_into(row, dst)?;
            let s = f64::from(scale);
            scales.push(scale);
            code_norms.push(norm);
            norm_sqs.push(s * s * f64::from(norm));
        }

        Ok(Self {
            dim,
            scales,
            code_norms,
            norm_sqs,
            codes,
        })
    }

    /// Wraps pre-validated SoA components decoded from canonical wire bytes.
    pub(crate) fn from_validated_parts(
        dim: usize,
        scales: Vec<f32>,
        code_norms: Vec<u32>,
        codes: Vec<i8>,
    ) -> Result<Self> {
        let count = scales.len();
        if code_norms.len() != count || Some(codes.len()) != count.checked_mul(dim) {
            return Err(Error::corruption());
        }
        let mut norm_sqs = Vec::new();
        norm_sqs
            .try_reserve_exact(count)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        for (&scale, &norm) in scales.iter().zip(&code_norms) {
            let s = f64::from(scale);
            norm_sqs.push(s * s * f64::from(norm));
        }
        Ok(Self {
            dim,
            scales,
            code_norms,
            norm_sqs,
            codes,
        })
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.scales.len()
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }

    #[must_use]
    pub(crate) fn codes(&self) -> &[i8] {
        &self.codes
    }

    #[must_use]
    pub(crate) fn scales(&self) -> &[f32] {
        &self.scales
    }

    #[must_use]
    pub(crate) fn norm_sqs(&self) -> &[f64] {
        &self.norm_sqs
    }

    /// Borrows the canonical `i8` code view for center `index`.
    #[inline]
    #[must_use]
    pub(crate) fn code_ref(&self, index: usize) -> I8CodeRef<'_> {
        let start = index * self.dim;
        I8CodeRef {
            scale: self.scales[index],
            code_norm_squared: self.code_norms[index],
            codes: &self.codes[start..start + self.dim],
        }
    }

    /// Appends one canonical `i8` code into this table.
    pub(crate) fn push_code_ref(&mut self, code: I8CodeRef<'_>) -> Result<()> {
        if code.codes.len() != self.dim {
            return Err(Error::corruption());
        }
        let s = f64::from(code.scale);
        self.scales.push(code.scale);
        self.code_norms.push(code.code_norm_squared);
        self.norm_sqs
            .push(s * s * f64::from(code.code_norm_squared));
        self.codes.extend_from_slice(code.codes);
        Ok(())
    }

    /// Appends every center from `other` into `self`.
    pub(crate) fn extend_from(&mut self, other: &Self) -> Result<()> {
        if self.dim != other.dim {
            return Err(Error::corruption());
        }
        let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
        self.scales.try_reserve(other.len()).map_err(limit)?;
        self.code_norms.try_reserve(other.len()).map_err(limit)?;
        self.norm_sqs.try_reserve(other.len()).map_err(limit)?;
        self.codes.try_reserve(other.codes.len()).map_err(limit)?;
        self.scales.extend_from_slice(&other.scales);
        self.code_norms.extend_from_slice(&other.code_norms);
        self.norm_sqs.extend_from_slice(&other.norm_sqs);
        self.codes.extend_from_slice(&other.codes);
        Ok(())
    }

    /// Returns a compact copy containing only `indices` in the given order.
    pub(crate) fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        let count = indices.len();
        let total_codes = count
            .checked_mul(self.dim)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let limit = |error| Error::with_source(ErrorKind::LimitExceeded, error);
        let mut scales = Vec::new();
        let mut code_norms = Vec::new();
        let mut norm_sqs = Vec::new();
        let mut codes = Vec::new();
        scales.try_reserve_exact(count).map_err(limit)?;
        code_norms.try_reserve_exact(count).map_err(limit)?;
        norm_sqs.try_reserve_exact(count).map_err(limit)?;
        codes.try_reserve_exact(total_codes).map_err(limit)?;
        for &idx in indices {
            let start = idx * self.dim;
            scales.push(self.scales[idx]);
            code_norms.push(self.code_norms[idx]);
            norm_sqs.push(self.norm_sqs[idx]);
            codes.extend_from_slice(&self.codes[start..start + self.dim]);
        }
        Ok(Self {
            dim: self.dim,
            scales,
            code_norms,
            norm_sqs,
            codes,
        })
    }

    /// Deduplicates exact identical canonical `i8` codes in deterministic ascending order,
    /// returning `(unique_centers, kept_original_indices)`.
    pub(crate) fn dedup_exact(&self) -> Result<(Self, Vec<usize>)> {
        let (unique, kept, _) = self.dedup_exact_impl(None)?;
        Ok((unique, kept))
    }

    /// Deduplicates identical `i8` centers while summing their shard spans, keeping ascending order.
    pub(crate) fn dedup_with_spans(&self, spans: &[u32]) -> Result<(Self, Vec<u32>)> {
        debug_assert_eq!(self.len(), spans.len());
        let (unique, _, out_spans) = self.dedup_exact_impl(Some(spans))?;
        Ok((unique, out_spans))
    }

    fn dedup_exact_impl(&self, spans: Option<&[u32]>) -> Result<(Self, Vec<usize>, Vec<u32>)> {
        let mut seen: HashMap<(u32, u32, &[i8]), usize> = HashMap::with_capacity(self.len());
        let mut kept = Vec::with_capacity(self.len());
        let mut out_spans: Vec<u32> = Vec::with_capacity(spans.map_or(0, <[u32]>::len));
        for i in 0..self.len() {
            let key = (
                self.scales[i].to_bits(),
                self.code_norms[i],
                &self.codes[i * self.dim..(i + 1) * self.dim],
            );
            if let Some(&slot) = seen.get(&key) {
                if let Some(spans) = spans {
                    out_spans[slot] = out_spans[slot]
                        .checked_add(spans[i])
                        .ok_or_else(Error::corruption)?;
                }
            } else {
                let slot = kept.len();
                seen.insert(key, slot);
                kept.push(i);
                if let Some(spans) = spans {
                    out_spans.push(spans[i]);
                }
            }
        }
        let unique = if kept.len() == self.len() {
            self.clone()
        } else {
            self.select_indices(&kept)?
        };
        Ok((unique, kept, out_spans))
    }

    /// Dequantizes every stored `i8` center into a contiguous row-major `f32` matrix.
    pub(crate) fn dequantize_flat(&self) -> Result<Vec<f32>> {
        let total = self
            .len()
            .checked_mul(self.dim)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        for i in 0..self.len() {
            self.code_ref(i).as_code_ref().dequantize_into(&mut out);
        }
        Ok(out)
    }

    /// Resident heap bytes held by packed `i8` codes and per-center metadata.
    #[must_use]
    pub(crate) fn memory_footprint_bytes(&self) -> usize {
        let per_center =
            std::mem::size_of::<f32>() + std::mem::size_of::<u32>() + std::mem::size_of::<f64>();
        self.codes
            .len()
            .saturating_add(self.scales.len().saturating_mul(per_center))
    }
}

/// Reusable zero-allocation scratch buffers for batched heavy-tree routing.
pub(crate) struct RouteScratch {
    query: CentroidQuery,
    dots: Vec<i32>,
    super_dots: Vec<i32>,
    candidates: Vec<u32>,
}

impl RouteScratch {
    /// Allocates reusable scatter-routing buffers for `dim` and detects the
    /// integer SIMD kernel once.
    pub(crate) fn new(dim: usize) -> Result<Self> {
        Ok(Self {
            query: CentroidQuery::new_reusable(dim)?,
            dots: Vec::new(),
            super_dots: Vec::new(),
            candidates: Vec::new(),
        })
    }
}

/// Coarse routing centroids owned by one large Tree Key.
///
/// Invariants:
/// - `1 <= centers.len() <= shard_count as usize`.
/// - When `shard_offsets.is_empty()`, every center owns exactly one shard
///   (`centers.len() == shard_count as usize`).
/// - Otherwise `shard_offsets.len() == centers.len() + 1`, `shard_offsets[0] == 0`,
///   strictly ascending, `*shard_offsets.last() == shard_count`, and at least one
///   center spans `> 1` shard (routed deterministically by Record-ID hash salting).
#[derive(Clone)]
pub(crate) struct HeavyTreePlan {
    pub tree_key: TreeKey,
    pub shard_start: u32,
    pub shard_count: u32,
    /// Quantized `i8` coarse routing centroids (`1 <= centers.len() <= shard_count`).
    pub centers: PackedI8Centers,
    /// Optional prefix-sum shard offsets for centers spanning `> 1` shard (`len == centers.len() + 1`,
    /// or empty when every center owns exactly one shard).
    pub shard_offsets: Vec<u32>,
    /// Optional first-stage quantized `i8` coarse centroids when
    /// `centers.len() >= SUPER_INDEX_MIN_CENTERS`.
    pub super_centers: PackedI8Centers,
    /// Strictly ascending coarse center indices owned by each super-center
    /// (`super_children.len() == super_centers.len()`).
    pub super_children: Vec<Vec<u32>>,
}

impl HeavyTreePlan {
    /// Returns whether any center in this tree spans more than one coarse shard.
    #[inline]
    #[must_use]
    pub(crate) fn has_salted_spans(&self) -> bool {
        !self.shard_offsets.is_empty()
    }

    /// Returns `(local_shard_start, span)` for center `center_idx`.
    #[inline]
    #[must_use]
    pub(crate) fn center_span(&self, center_idx: usize) -> (u32, u32) {
        if self.shard_offsets.is_empty() {
            (center_idx as u32, 1)
        } else {
            let start = self.shard_offsets[center_idx];
            (start, self.shard_offsets[center_idx + 1] - start)
        }
    }
}

/// Converts per-center shard spans (each `>= 1`, summing to `shard_count`) into canonical
/// `HeavyTreePlan::shard_offsets` (empty when every span is `1`, else `len == spans.len() + 1`).
pub(super) fn spans_to_offsets(spans: &[u32], shard_count: u32) -> Result<Vec<u32>> {
    if spans.is_empty() || spans.len() > shard_count as usize {
        return Err(Error::corruption());
    }
    let mut sum = 0_u32;
    let mut any_salted = false;
    for &span in spans {
        if span == 0 {
            return Err(Error::corruption());
        }
        any_salted |= span > 1;
        sum = sum.checked_add(span).ok_or_else(Error::corruption)?;
    }
    if sum != shard_count {
        return Err(Error::corruption());
    }
    if !any_salted {
        return Ok(Vec::new());
    }
    let mut offsets = Vec::with_capacity(spans.len() + 1);
    offsets.push(0);
    let mut acc = 0_u32;
    for &span in spans {
        acc += span;
        offsets.push(acc);
    }
    Ok(offsets)
}

/// Allocates `total_shards >= counts.len()` positive shard spans proportionally to `counts`
/// so every center gets `>= 1` shard and `sum(spans) == total_shards`, in `O(K log K)` time.
pub(super) fn allocate_spans(counts: &[usize], total_shards: usize) -> Vec<u32> {
    debug_assert!(!counts.is_empty() && counts.len() <= total_shards);
    if counts.len() == total_shards {
        return vec![1_u32; counts.len()];
    }
    let total_count: u128 = counts.iter().map(|&c| c as u128).sum();
    let mut spans: Vec<usize> = if total_count == 0 {
        vec![1_usize; counts.len()]
    } else {
        counts
            .iter()
            .map(|&c| ((c as u128 * total_shards as u128) / total_count).max(1) as usize)
            .collect()
    };
    let mut current: usize = spans.iter().sum();

    if current != total_shards {
        let shrink = current > total_shards;
        #[derive(Clone, Copy, Eq, PartialEq)]
        struct SpanKey {
            idx: usize,
            count: usize,
            span: usize,
            shrink: bool,
        }

        impl Ord for SpanKey {
            fn cmp(&self, other: &Self) -> Ordering {
                let adj = usize::from(!self.shrink);
                let lhs = (self.count as u128) * ((other.span + adj) as u128);
                let rhs = (other.count as u128) * ((self.span + adj) as u128);
                if self.shrink {
                    rhs.cmp(&lhs)
                        .then_with(|| self.span.cmp(&other.span))
                        .then_with(|| self.idx.cmp(&other.idx))
                } else {
                    lhs.cmp(&rhs)
                        .then_with(|| self.count.cmp(&other.count))
                        .then_with(|| other.idx.cmp(&self.idx))
                }
            }
        }

        impl PartialOrd for SpanKey {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut heap: BinaryHeap<SpanKey> = spans
            .iter()
            .enumerate()
            .filter(|&(_, &s)| !shrink || s > 1)
            .map(|(idx, &span)| SpanKey {
                idx,
                count: counts[idx],
                span,
                shrink,
            })
            .collect();
        while current != total_shards {
            let Some(mut entry) = heap.pop() else {
                break;
            };
            if shrink {
                entry.span -= 1;
                current -= 1;
            } else {
                entry.span += 1;
                current += 1;
            }
            spans[entry.idx] = entry.span;
            if !shrink || entry.span > 1 {
                heap.push(entry);
            }
        }
    }
    spans.into_iter().map(|s| s as u32).collect()
}

/// Half-open `[lo, hi)` Tree Key byte interval owned by one light shard
/// (`None` means unbounded on that side).
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct LightShardBounds<'a> {
    pub lo: Option<&'a [u8]>,
    pub hi: Option<&'a [u8]>,
}

impl fmt::Debug for LightShardBounds<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LightShardBounds")
            .field("lo", &self.lo.map(|_| "[REDACTED]"))
            .field("hi", &self.hi.map(|_| "[REDACTED]"))
            .finish()
    }
}

impl LightShardBounds<'_> {
    /// Returns whether raw `tree_key` bytes lie in `[lo, hi)`.
    #[must_use]
    pub(crate) fn contains(self, tree_key: &[u8]) -> bool {
        self.lo.is_none_or(|lo| tree_key >= lo) && self.hi.is_none_or(|hi| tree_key < hi)
    }
}

/// Contiguous light-tree shard pool `[shard_start, shard_start + shard_count())`
/// partitioned by strictly ascending non-empty encoded Tree Key splitters.
///
/// Invariant: `shard_count() == splitters.len() + 1 >= 1`, so an absent light pool is
/// represented as `Option<LightPool>::None` and count/splitter mismatches are unrepresentable.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct LightPool {
    shard_start: u32,
    splitters: Vec<Bytes>,
}

impl fmt::Debug for LightPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LightPool")
            .field("shard_start", &self.shard_start)
            .field("shard_count", &self.shard_count())
            .finish_non_exhaustive()
    }
}

impl LightPool {
    /// Constructs a validated `LightPool`, enforcing strictly ascending non-empty splitters
    /// within `MAX_TREE_KEY_BYTES` and `shard_start + splitters.len() + 1 <= MAX_TOTAL_SHARDS`.
    pub(crate) fn new(shard_start: u32, splitters: Vec<Bytes>) -> Result<Self> {
        let shard_count =
            u32::try_from(splitters.len().saturating_add(1)).map_err(|_| Error::corruption())?;
        let end = shard_start
            .checked_add(shard_count)
            .ok_or_else(Error::corruption)?;
        if (end as usize) > MAX_TOTAL_SHARDS
            || splitters
                .iter()
                .any(|b| b.is_empty() || b.len() > MAX_TREE_KEY_BYTES)
            || splitters.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::corruption());
        }
        Ok(Self {
            shard_start,
            splitters,
        })
    }

    /// Returns whether every splitter in `self` is absent from strictly ascending `sorted_keys`.
    #[must_use]
    pub(crate) fn is_disjoint_from<'a>(
        &self,
        sorted_keys: impl IntoIterator<Item = &'a [u8]>,
    ) -> bool {
        let mut keys = sorted_keys.into_iter().peekable();
        for splitter in &self.splitters {
            while keys.peek().is_some_and(|&k| k < splitter.as_ref()) {
                keys.next();
            }
            if keys.peek().is_some_and(|&k| k == splitter.as_ref()) {
                return false;
            }
        }
        true
    }

    /// Validates `pool` against `manifest`: every splitter decodes under the index's
    /// `TreeKey` schema, every non-empty multi-tree build reserves at least one light shard,
    /// and every non-empty zero-Tree-Key build has a light shard iff it has no heavy tree.
    pub(crate) fn validate_for_manifest(
        pool: Option<&Self>,
        manifest: &IndexManifest,
        has_heavy_trees: bool,
    ) -> Result<()> {
        if pool.is_none() && !has_heavy_trees {
            return Ok(());
        }
        if let Some(pool) = pool {
            let (types, count) = manifest.tree_key_types();
            for bound in &pool.splitters {
                TreeKey::validate_encoded(&types[..count], bound)
                    .map_err(|_| Error::corruption())?;
            }
        }
        let light_count = pool.map_or(0, Self::shard_count);
        let valid = if manifest.is_zero_tree_key() {
            light_count == u32::from(!has_heavy_trees)
        } else {
            light_count >= 1
        };
        if !valid {
            return Err(Error::corruption());
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn shard_count(&self) -> u32 {
        (self.splitters.len() + 1) as u32
    }

    #[must_use]
    pub(crate) fn splitters(&self) -> &[Bytes] {
        &self.splitters
    }

    /// Routes raw `tree_key` bytes deterministically to its owning light shard ordinal.
    #[must_use]
    pub(crate) fn route(&self, tree_key: &[u8]) -> u32 {
        let local = self
            .splitters
            .partition_point(|bound| bound.as_ref() <= tree_key) as u32;
        self.shard_start + local
    }

    /// Returns the half-open `[lo, hi)` Tree Key byte interval owned by light shard `shard`.
    pub(crate) fn bounds_for_shard(&self, shard: u32) -> Result<LightShardBounds<'_>> {
        let local = shard
            .checked_sub(self.shard_start)
            .ok_or_else(Error::corruption)? as usize;
        if local > self.splitters.len() {
            return Err(Error::corruption());
        }
        let lo = local.checked_sub(1).map(|i| self.splitters[i].as_ref());
        let hi = self.splitters.get(local).map(Bytes::as_ref);
        Ok(LightShardBounds { lo, hi })
    }

    #[must_use]
    pub(crate) fn memory_footprint_bytes(&self) -> usize {
        bytes_vec_footprint(&self.splitters)
    }
}

fn bytes_vec_footprint(xs: &[Bytes]) -> usize {
    xs.iter().fold(0_usize, |acc, b| {
        acc.saturating_add(b.len().saturating_add(std::mem::size_of::<Bytes>()))
    })
}

/// Complete deterministic shard layout for one Bulk Build.
#[derive(Clone, Default)]
pub(crate) struct ShardPlan {
    /// Strict ascending Record ID splitters defining `id_bounds.len() + 1` buckets.
    pub id_bounds: Vec<Bytes>,
    /// Heavy trees sorted by `tree_key.as_bytes()` for binary search.
    pub heavy_trees: Vec<HeavyTreePlan>,
    /// Optional contiguous light-tree shard pool following all heavy-tree shards.
    pub light_pool: Option<LightPool>,
    pub total_shards: u32,
}

/// Controls whether [`ShardPlan::build_from_sample`] computes local-driver per-record byte
/// footprints alongside the serialized [`ShardPlan`].
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum FootprintMode {
    /// Skip `mean_meta_bytes` / `mean_record_bytes` accounting (stateless stage primitives).
    Skip,
    /// Measure `mean_meta_bytes` and `mean_record_bytes` for local-driver residency sizing.
    LocalDriver,
}

/// Local-driver sizing hints derived from the retained Pass 1 sample (not serialized in
/// [`BuildPlan`](super::BuildPlan)).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SampleFootprint {
    pub seen: u64,
    pub mean_id_bytes: u64,
    pub mean_meta_bytes: u64,
    pub mean_record_bytes: u64,
}

/// Record-ID bucket count before the sample's distinct-ID limit: about `16,384` rows per
/// bucket up to [`MAX_ID_BUCKETS`], raised so one bucket's Records-unit working set
/// (estimated from the mean sampled ID length) fits `memory_bytes / 4` at any `N`.
fn id_bucket_target(total_items: u64, mean_id_bytes: u64, memory_bytes: usize) -> u64 {
    let by_rows = total_items
        .div_ceil(TARGET_ID_BUCKET_ROWS)
        .clamp(1, MAX_ID_BUCKETS);
    let entry_bytes = u128::from(mean_id_bytes.saturating_mul(4) + ID_BUCKET_ENTRY_OVERHEAD);
    let share = (memory_bytes as u128 / 4).max(1);
    let by_memory = (u128::from(total_items) * entry_bytes).div_ceil(share);
    by_rows.max(u64::try_from(by_memory).unwrap_or(u64::MAX))
}

/// Coarse Shard row target for a heavy tree of about `est_rows` rows above the 3-level row
/// threshold, starting from the memory-bounded `base_rows`.
///
/// Each such shard emits one shard-local level-2 node while its leaves fit `max_internal`, so
/// the tree has three levels only while its shard count fits under one root. Shards grow
/// (up to `mem_cap_rows`) until at most `3/4 * max_internal` remain, leaving root headroom
/// for sampling error and skewed shards that split into two level-2 nodes. Trees too large
/// for three levels even with one full level-2 node per shard, or whose memory cap stops
/// growth while more than `max_internal` shards remain, keep `base_rows`, since larger shards
/// would only cost memory and parallelism without removing a level.
fn three_level_shard_rows(
    est_rows: u64,
    base_rows: usize,
    mem_cap_rows: usize,
    config: &IndexConfig,
) -> usize {
    let max_internal = u64::from(config.max_internal_partition_entries());
    let root_children = (max_internal * 3 / 4).max(1);
    let fit = est_rows.div_ceil(root_children);
    if fit > super::stage::three_level_row_threshold(config) {
        return base_rows;
    }
    let grown = usize::try_from(fit).map_or(mem_cap_rows, |fit| fit.min(mem_cap_rows));
    // Growth that memory caps short of one root still leaves four levels: keep the smaller
    // shards rather than paying larger units for no query benefit.
    if grown <= base_rows || est_rows.div_ceil(grown as u64) > max_internal {
        return base_rows;
    }
    grown
}

/// Shared shard and sample sizing math derived from index capacities and worker memory.
///
/// Used by both single-driver [`ShardPlan::build_from_sample`] and two-stage distributed
/// planning ([`super::plan_two_stage`]) so both paths agree on shard targets and budgets.
#[derive(Clone, Copy)]
pub(super) struct ShardSizing {
    pub row_bytes: usize,
    pub base_target_shard_rows: usize,
    pub mem_sample_cap: usize,
    pub l2_floor: usize,
    pub mem_3l_cap: usize,
    pub three_level_threshold: u64,
    pub zero_tree_key: bool,
}

impl ShardSizing {
    pub(super) fn new(config: &IndexConfig, worker_memory_bytes: usize) -> Result<Self> {
        let row_bytes = config.dimension().saturating_mul(4).saturating_add(128);
        if worker_memory_bytes < row_bytes.saturating_mul(16) {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let min_shard_rows = (config.max_leaf_partition_entries() as usize)
            .saturating_mul(4)
            .max(64);
        let mem_shard_rows = (worker_memory_bytes / 4 / row_bytes.max(1)).max(min_shard_rows);
        let base_target_shard_rows = mem_shard_rows
            .min(DEFAULT_SHARD_TARGET_ROWS as usize)
            .max(min_shard_rows);
        let mem_sample_cap = (worker_memory_bytes / 2 / row_bytes.max(1)).max(2);
        let three_level_threshold = super::stage::three_level_row_threshold(config);
        let l2_floor = (config.min_internal_partition_entries() as usize)
            .saturating_mul(config.max_leaf_partition_entries() as usize);
        let mem_3l_cap = mem_shard_rows.max(l2_floor);
        Ok(Self {
            row_bytes,
            base_target_shard_rows,
            mem_sample_cap,
            l2_floor,
            mem_3l_cap,
            three_level_threshold,
            zero_tree_key: config.tree_key_fields().is_empty(),
        })
    }

    #[inline]
    pub(super) fn scale_floor(&self, total_items: u64) -> usize {
        usize::try_from(total_items.div_ceil(MAX_TOTAL_SHARDS as u64)).unwrap_or(usize::MAX)
    }

    #[inline]
    pub(super) fn target_shard_rows(&self, total_items: u64) -> usize {
        self.base_target_shard_rows
            .max(self.scale_floor(total_items))
    }

    #[inline]
    pub(super) fn heavy_3l_target(&self, total_items: u64) -> usize {
        let scale_floor = self.scale_floor(total_items);
        let target_shard_rows = self.base_target_shard_rows.max(scale_floor);
        // Three-level heavy trees emit shard-local level-2 nodes in Wave 0, so each shard
        // needs at least `l2_floor` rows (`>= min_internal` leaves) and targets `4 * l2_floor`
        // for healthy L2 fanout without exceeding working memory.
        self.l2_floor
            .saturating_mul(4)
            .max(target_shard_rows)
            .min(self.mem_3l_cap)
            .max(scale_floor)
    }

    /// Coarse shard row target for one tree estimated at `est_rows` inside a `total_items` build.
    pub(super) fn tree_target_for(
        &self,
        est_rows: u64,
        total_items: u64,
        config: &IndexConfig,
    ) -> usize {
        if est_rows > self.three_level_threshold {
            three_level_shard_rows(
                est_rows,
                self.heavy_3l_target(total_items),
                self.mem_3l_cap,
                config,
            )
        } else {
            self.target_shard_rows(total_items)
        }
    }

    /// Expected per-shard row target used to size the single-driver reservoir sample cap.
    ///
    /// Zero-Tree-Key indexes have at most one tree, so their sample cap uses the same
    /// 3-level shard target as planning (avoiding multi-GiB over-buffering at 1B).
    pub(super) fn sample_cap_for(
        &self,
        items: u64,
        sample_items: usize,
        config: &IndexConfig,
    ) -> usize {
        let target = if self.zero_tree_key {
            self.tree_target_for(items, items, config)
        } else {
            self.target_shard_rows(items)
        };
        let desired_shards = items
            .div_ceil(target as u64)
            .clamp(1, MAX_TOTAL_SHARDS as u64) as usize;
        sample_items
            .max(desired_shards.saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD))
            .min(self.mem_sample_cap)
    }
}

/// Computes strictly ascending quantile Record-ID bucket splitters from sorted sample IDs.
pub(super) fn compute_id_bounds<'a>(
    sorted_ids: impl Iterator<Item = &'a Bytes>,
    total_items: u64,
    mean_id_bytes: u64,
    worker_memory_bytes: usize,
) -> Vec<Bytes> {
    let desired_buckets = id_bucket_target(total_items, mean_id_bytes, worker_memory_bytes);
    let mut unique_ids: Vec<&Bytes> = sorted_ids.collect();
    unique_ids.dedup();
    let bucket_count = desired_buckets.min(unique_ids.len().max(1) as u64) as usize;
    let mut id_bounds = Vec::with_capacity(bucket_count.saturating_sub(1));
    for b in 1..bucket_count {
        let candidate = unique_ids[(b * unique_ids.len()) / bucket_count].clone();
        if id_bounds.last().is_none_or(|prev| prev < &candidate) {
            id_bounds.push(candidate);
        }
    }
    id_bounds
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct SampleKey(pub u128, pub Bytes, pub usize);

/// Returns the target uniform sample size that [`ShardPlan::build_from_sample`]
/// retains for `estimated_items` records under `(config, sample_items, worker_memory_bytes)`.
pub(crate) fn recommended_sample_items(
    config: &IndexConfig,
    estimated_items: u64,
    sample_items: usize,
    worker_memory_bytes: usize,
) -> Result<usize> {
    let sizing = ShardSizing::new(config, worker_memory_bytes)?;
    if estimated_items == 0 {
        return Ok(0);
    }
    let cap = sizing.sample_cap_for(estimated_items, sample_items, config);
    Ok(usize::try_from(estimated_items).map_or(cap, |n| cap.min(n)))
}

/// Whether heavy-tree shard budgets are clamped by the retained sample row count.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum ShardClamp {
    /// Single-driver planning: a heavy tree cannot train more shards than its retained samples.
    ClampToSamples,
    /// Distributed Stage 0a planning: Stage 0b supplies a larger sample, so keep the full budget.
    Unclamped,
}

/// Shared intermediate layout derived from sorted sample rows for single-driver and Stage 0a
/// planning.
pub(super) struct PreparedPlanLayout {
    pub id_bounds: Vec<Bytes>,
    pub mean_id_bytes: u64,
    pub heavy_candidates: Vec<HeavyCandidate<Vec<usize>>>,
    pub light_tree_key_bounds: Vec<Bytes>,
    pub light_shard_count: u32,
}

/// Computes `id_bounds`, groups sample slab indices by Tree Key, qualifies heavy candidates,
/// and allocates the light-pool budget and quantile splitters.
///
/// `samples` must already be sorted in ascending Record-ID order.
pub(super) fn prepare_plan_layout(
    samples: Vec<(Bytes, TreeKey, usize)>,
    total_items: u64,
    sizing: ShardSizing,
    config: &IndexConfig,
    worker_memory_bytes: usize,
    clamp: ShardClamp,
) -> PreparedPlanLayout {
    let sample_len = samples.len().max(1);
    let sample_id_bytes: u64 = samples.iter().map(|(id, _, _)| id.len() as u64).sum();
    let mean_id_bytes = sample_id_bytes / sample_len as u64;
    let id_bounds = compute_id_bounds(
        samples.iter().map(|(id, _, _)| id),
        total_items,
        mean_id_bytes,
        worker_memory_bytes,
    );

    let mut by_tree: TreeSampleMap = BTreeMap::new();
    for (_, tree_key, slot) in samples {
        by_tree
            .entry(tree_key.to_bytes())
            .or_insert_with(|| (tree_key, Vec::new()))
            .1
            .push(slot);
    }

    let has_tree_fields = !config.tree_key_fields().is_empty();
    let initial_heavy_cap = MAX_TOTAL_SHARDS - usize::from(has_tree_fields);

    let mut sampled_tree_counts: Vec<(Bytes, usize)> = Vec::with_capacity(by_tree.len());
    let mut heavy_candidates = Vec::new();
    for (tk_bytes, (tree_key, tree_samples)) in by_tree {
        sampled_tree_counts.push((tk_bytes, tree_samples.len()));
        let est_rows =
            ((tree_samples.len() as u128 * total_items as u128) / sample_len as u128) as u64;
        let tree_target = sizing.tree_target_for(est_rows, total_items, config);
        if est_rows > tree_target as u64 && tree_samples.len() >= 2 {
            let desired = est_rows
                .div_ceil(tree_target as u64)
                .clamp(2, initial_heavy_cap as u64) as usize;
            let shards = match clamp {
                ShardClamp::ClampToSamples => desired.min(tree_samples.len()).max(2),
                ShardClamp::Unclamped => desired,
            };
            heavy_candidates.push(HeavyCandidate {
                tree_key,
                samples: tree_samples,
                est_rows,
                shards,
            });
        }
    }

    let target_shard_rows = sizing.target_shard_rows(total_items);
    let max_light_splitter_bytes = worker_memory_bytes / 16;
    let (light_tree_key_bounds, light_shard_count) = allocate_light_pool(
        &mut heavy_candidates,
        sampled_tree_counts,
        total_items,
        target_shard_rows,
        has_tree_fields,
        max_light_splitter_bytes,
    );

    PreparedPlanLayout {
        id_bounds,
        mean_id_bytes,
        heavy_candidates,
        light_tree_key_bounds,
        light_shard_count,
    }
}

/// Gathers up to `train_cap` rows of `vec_slab`, evenly spaced over the Record-ID-ordered
/// `sample_slots` so training covers the whole ID range, trains one heavy tree's quantized `i8`
/// centers + optional `super_index`, and builds its [`HeavyTreePlan`].
#[expect(
    clippy::too_many_arguments,
    reason = "shared single-driver / Stage 0a heavy-tree trainer binds kernel, tree metadata, sample slab, training cap, parallelism, and cancellation"
)]
pub(super) fn train_ready_heavy_tree(
    kernel: &VectorKernel,
    tree_key: TreeKey,
    shard_start: u32,
    shard_count: u32,
    vec_slab: &[f32],
    sample_slots: &[usize],
    train_cap: usize,
    plan_parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<HeavyTreePlan> {
    let dim = kernel.dimension();
    let retained = sample_slots.len();
    let cap = train_cap.min(retained);
    let mut flat_train = Vec::with_capacity(cap.saturating_mul(dim));
    for i in 0..cap {
        let slot = sample_slots[(i as u128 * retained as u128 / cap as u128) as usize];
        flat_train.extend_from_slice(&vec_slab[slot * dim..(slot + 1) * dim]);
    }
    let trained = train_and_finalize_heavy_tree(
        kernel,
        &flat_train,
        shard_count as usize,
        8,
        plan_parallelism,
        check,
    )?;
    Ok(HeavyTreePlan {
        tree_key,
        shard_start,
        shard_count,
        centers: trained.centers,
        shard_offsets: trained.shard_offsets,
        super_centers: trained.super_centers,
        super_children: trained.super_children,
    })
}

/// Constructs the optional [`LightPool`] and checked `total_shards` following `next_shard`.
pub(super) fn finish_light_pool(
    next_shard: u32,
    light_tree_key_bounds: Vec<Bytes>,
    light_shard_count: u32,
) -> Result<(Option<LightPool>, u32)> {
    let light_pool = (light_shard_count > 0)
        .then(|| LightPool::new(next_shard, light_tree_key_bounds))
        .transpose()?;
    let total_shards = next_shard
        .checked_add(light_shard_count)
        .ok_or_else(Error::corruption)?;
    Ok((light_pool, total_shards))
}

pub(super) fn hash_threshold(numer: u128, denom: u128) -> u128 {
    let denom = denom.max(1);
    if numer >= denom {
        u128::MAX
    } else {
        (u128::MAX / denom).saturating_mul(numer)
    }
}

pub(super) struct SampleReservoir {
    pub seen: u64,
    pub samples: Vec<(Bytes, TreeKey, usize)>,
    pub vec_slab: Vec<f32>,
    pub sample_meta_bytes: u64,
    pub sample_record_bytes: u64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared deterministic sample reservoir binds stream, manifest, kernel, cap/threshold policy, footprint flag, and cancellation"
)]
pub(super) fn collect_sample_reservoir(
    sample: impl IntoIterator<Item = Result<Record>>,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    floor_cap: usize,
    max_sample_cap: usize,
    admit_threshold: Option<u128>,
    final_cap_for: impl FnOnce(u64) -> usize,
    collect_local: bool,
    check: &dyn Fn() -> Result<()>,
) -> Result<SampleReservoir> {
    let config = manifest.config();
    let dim = config.dimension();
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let mut heap: BinaryHeap<SampleKey> = BinaryHeap::new();
    let mut tree_keys: Vec<Option<TreeKey>> = Vec::new();
    let mut vec_slab: Vec<f32> = Vec::new();
    let mut row_footprints: Vec<(u64, u64)> = Vec::new();
    let mut below_threshold = 0_usize;
    let mut seen = 0_u64;

    for item in sample {
        if seen.is_multiple_of(256) {
            check()?;
        }
        let mut record = item?;
        record.validate(dim, config.fields())?;
        seen = seen
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let id = record.id();
        let hash = xxh3_128_with_seed(id, SAMPLE_SEED);

        let under_threshold = admit_threshold.is_some_and(|threshold| hash <= threshold);
        let evict_for_insert = if heap.len() < floor_cap {
            false
        } else if admit_threshold.is_none() {
            if heap.peek().is_some_and(|max| (hash, id) < (max.0, &max.1)) {
                true
            } else {
                continue;
            }
        } else if under_threshold {
            if below_threshold < floor_cap {
                // At least one heap entry has `hash > threshold`, so `peek()` is strictly
                // larger than this sub-threshold record; replace it in place.
                true
            } else if heap.len() < max_sample_cap {
                false
            } else if heap.peek().is_some_and(|max| (hash, id) < (max.0, &max.1)) {
                true
            } else {
                continue;
            }
        } else if below_threshold < floor_cap
            && heap.peek().is_some_and(|max| (hash, id) < (max.0, &max.1))
        {
            true
        } else {
            continue;
        };

        let tree_key = source::project_tree_key(manifest, record.fields())?;
        let fp = if collect_local {
            let leaf_fields_len = if has_leaf_fields {
                source::encoded_leaf_row_fields_len(manifest, record.fields())? as u64
            } else {
                0
            };
            let meta_len = (tree_key.as_bytes().len() as u64)
                .saturating_add(id.len() as u64)
                .saturating_add(leaf_fields_len);
            let rec_len = source::estimated_record_bytes(config, &record)? as u64;
            (meta_len, rec_len)
        } else {
            (0, 0)
        };
        let id_owned = id.clone();
        let slot = if evict_for_insert {
            let evicted = heap.pop().expect("non-empty heap").2;
            kernel.preprocess_for_precision_into(
                config.vector_precision(),
                record.vector(),
                &mut vec_slab[evicted * dim..(evicted + 1) * dim],
            )?;
            tree_keys[evicted] = Some(tree_key);
            if collect_local {
                row_footprints[evicted] = fp;
            }
            evicted
        } else {
            let slot = tree_keys.len();
            let vec_start = vec_slab.len();
            vec_slab.resize(vec_start + dim, 0.0);
            kernel.preprocess_for_precision_into(
                config.vector_precision(),
                record.vector(),
                &mut vec_slab[vec_start..vec_start + dim],
            )?;
            tree_keys.push(Some(tree_key));
            if collect_local {
                row_footprints.push(fp);
            }
            slot
        };
        if under_threshold {
            below_threshold = below_threshold.saturating_add(1);
        }
        heap.push(SampleKey(hash, id_owned, slot));
    }

    if seen == 0 {
        return Ok(SampleReservoir {
            seen: 0,
            samples: Vec::new(),
            vec_slab,
            sample_meta_bytes: 0,
            sample_record_bytes: 0,
        });
    }

    let final_cap = final_cap_for(seen);
    while heap.len() > final_cap {
        let evicted = heap.pop().expect("non-empty heap").2;
        tree_keys[evicted] = None;
    }

    let mut sample_meta_bytes = 0_u64;
    let mut sample_record_bytes = 0_u64;
    let mut samples: Vec<(Bytes, TreeKey, usize)> = heap
        .into_vec()
        .into_iter()
        .map(|SampleKey(_, id, slot)| {
            let tk = tree_keys[slot].take().expect("occupied slot");
            if collect_local {
                let (meta_len, rec_len) = row_footprints[slot];
                sample_meta_bytes = sample_meta_bytes.saturating_add(meta_len);
                sample_record_bytes = sample_record_bytes.saturating_add(rec_len);
            }
            (id, tk, slot)
        })
        .collect();
    samples.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    Ok(SampleReservoir {
        seen,
        samples,
        vec_slab,
        sample_meta_bytes,
        sample_record_bytes,
    })
}

impl ShardPlan {
    /// Builds a deterministic coarse shard and Record-ID-bucket plan from a caller-provided
    /// sample stream of source records, returning `(plan, footprint)`.
    ///
    /// Keeps the `sample_cap` records with smallest `(xxh3_128(id, SAMPLE_SEED), id)`, so
    /// feeding either a pre-drawn sample or the full dataset is deterministic and bounded by
    /// `worker_memory_bytes / 2`.
    ///
    /// When `estimated_items` is `Some(est)`, sizing uses `est.max(seen)` (allowing a
    /// bounded sample of a much larger dataset to scale shard and bucket counts properly,
    /// while never failing if `seen > est`). When `None`, the streaming reservoir retains
    /// every row below the `2 * SHARD_PLAN_SAMPLES_PER_SHARD / base_target_shard_rows`
    /// hash threshold (plus at least `max(sample_items, 2 * SHARD_PLAN_SAMPLES_PER_SHARD)`
    /// smallest hashes), then trims to exact `sample_cap(seen)` once `seen` is known.
    #[expect(
        clippy::too_many_arguments,
        reason = "single-driver shard planner binds sample stream, estimate, manifest, sample/memory/thread limits, footprint mode, and cancellation"
    )]
    pub(crate) fn build_from_sample(
        sample: impl IntoIterator<Item = Result<Record>>,
        estimated_items: Option<u64>,
        manifest: &IndexManifest,
        sample_items: usize,
        worker_memory_bytes: usize,
        parallelism: usize,
        footprint_mode: FootprintMode,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(Self, SampleFootprint)> {
        check()?;
        let config = manifest.config();
        let sizing = ShardSizing::new(config, worker_memory_bytes)?;
        let kernel = manifest.vector_kernel()?;

        // Admit at least `floor_cap` smallest hashes and grow up to `max_sample_cap` for
        // every hash `<= 2 * 128 / base_target_shard_rows`, keeping the exact
        // `max(floor_cap, min(below_threshold, max_sample_cap))` smallest hashes without
        // rotating the entire stream; trim to `sample_cap_for(est.max(seen))` at EOF.
        // Applying threshold admission unconditionally also lets underestimated `Some(est)`
        // hints grow seamlessly to `sample_cap_for(seen)` instead of starving coarse centers.
        let max_sample_cap = sizing.sample_cap_for(u64::MAX, sample_items, config);
        let floor_cap = match estimated_items {
            Some(est) => sizing.sample_cap_for(est.max(1), sample_items, config),
            None => sample_items
                .max(SHARD_PLAN_SAMPLES_PER_SHARD.saturating_mul(2))
                .min(max_sample_cap),
        };
        let admit_threshold = hash_threshold(
            (SHARD_PLAN_SAMPLES_PER_SHARD as u128).saturating_mul(2),
            sizing.base_target_shard_rows as u128,
        );
        let collect_local = footprint_mode == FootprintMode::LocalDriver;
        let reservoir = collect_sample_reservoir(
            sample,
            manifest,
            kernel,
            floor_cap,
            max_sample_cap,
            Some(admit_threshold),
            |seen| {
                let total = estimated_items.map_or(seen, |est| est.max(seen));
                sizing.sample_cap_for(total, sample_items, config)
            },
            collect_local,
            check,
        )?;
        if reservoir.seen == 0 {
            return Ok((Self::default(), SampleFootprint::default()));
        }

        let SampleReservoir {
            seen,
            samples,
            vec_slab,
            sample_meta_bytes,
            sample_record_bytes,
        } = reservoir;
        let total_items = estimated_items.map_or(seen, |est| est.max(seen));
        let sample_len = samples.len().max(1) as u64;

        let layout = prepare_plan_layout(
            samples,
            total_items,
            sizing,
            config,
            worker_memory_bytes,
            ShardClamp::ClampToSamples,
        );

        let plan_parallelism = parallelism.clamp(1, 8);
        let mut heavy_trees = Vec::with_capacity(layout.heavy_candidates.len());
        let mut next_shard = 0_u32;
        for cand in layout.heavy_candidates {
            check()?;
            let k = cand.shards;
            let shard_count = u32::try_from(k).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            let shard_start = next_shard;
            next_shard = next_shard
                .checked_add(shard_count)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let train_cap = sample_items.max(k.saturating_mul(SHARD_PLAN_SAMPLES_PER_SHARD));
            heavy_trees.push(train_ready_heavy_tree(
                kernel,
                cand.tree_key,
                shard_start,
                shard_count,
                &vec_slab,
                &cand.samples,
                train_cap,
                plan_parallelism,
                check,
            )?);
        }

        let (light_pool, total_shards) = finish_light_pool(
            next_shard,
            layout.light_tree_key_bounds,
            layout.light_shard_count,
        )?;

        Ok((
            Self {
                id_bounds: layout.id_bounds,
                heavy_trees,
                light_pool,
                total_shards,
            },
            SampleFootprint {
                seen,
                mean_id_bytes: layout.mean_id_bytes,
                mean_meta_bytes: sample_meta_bytes / sample_len,
                mean_record_bytes: sample_record_bytes / sample_len,
            },
        ))
    }

    /// Resident heap bytes held by `id_bounds`, `light_pool` splitters, and heavy Tree Keys.
    fn key_footprint_bytes(&self) -> usize {
        let light_bounds = self
            .light_pool
            .as_ref()
            .map_or(0, LightPool::memory_footprint_bytes);
        let heavy_keys = self.heavy_trees.iter().fold(0_usize, |acc, h| {
            acc.saturating_add(
                h.tree_key
                    .as_bytes()
                    .len()
                    .saturating_add(std::mem::size_of::<Bytes>()),
            )
        });
        bytes_vec_footprint(&self.id_bounds)
            .saturating_add(light_bounds)
            .saturating_add(heavy_keys)
    }

    /// Conservative resident heap footprint of the `ShardMap` built from this plan.
    #[must_use]
    pub(crate) fn est_shard_map_footprint_bytes(&self) -> usize {
        let slots = (self.total_shards as usize)
            .saturating_add(self.id_bucket_count() as usize)
            .saturating_add(self.heavy_trees.len());
        self.key_footprint_bytes()
            .saturating_add(slots.saturating_mul(64))
    }

    /// Resident heap bytes held by decoded coarse centers, super-centers, and splitters.
    #[must_use]
    pub(crate) fn memory_footprint_bytes(&self) -> usize {
        let centers = self.heavy_trees.iter().fold(0_usize, |acc, h| {
            let children = h.super_children.iter().fold(0_usize, |c_acc, c| {
                c_acc.saturating_add(c.len().saturating_mul(std::mem::size_of::<u32>()))
            });
            let offsets = h
                .shard_offsets
                .len()
                .saturating_mul(std::mem::size_of::<u32>());
            acc.saturating_add(
                h.centers
                    .memory_footprint_bytes()
                    .saturating_add(h.super_centers.memory_footprint_bytes())
                    .saturating_add(children)
                    .saturating_add(offsets),
            )
        });
        self.key_footprint_bytes().saturating_add(centers)
    }

    #[must_use]
    pub(crate) fn id_bucket_count(&self) -> u32 {
        if self.total_shards == 0 {
            0
        } else {
            (self.id_bounds.len() + 1) as u32
        }
    }

    #[must_use]
    pub(crate) fn id_bucket(&self, id: &[u8]) -> u32 {
        self.id_bounds.partition_point(|bound| bound.as_ref() <= id) as u32
    }

    /// Looks up the heavy-tree plan ordinal for `tree_key`, if any.
    #[must_use]
    pub(crate) fn heavy_tree_index(&self, tree_key: &TreeKey) -> Option<usize> {
        self.heavy_trees
            .binary_search_by(|h| h.tree_key.as_bytes().cmp(tree_key.as_bytes()))
            .ok()
    }

    /// Routes one light-tree key deterministically into its contiguous light shard,
    /// failing closed with `Corruption` if this plan has no light shard pool.
    pub(crate) fn route_light_shard(&self, tree_key: &TreeKey) -> Result<u32> {
        self.light_pool
            .as_ref()
            .map(|pool| pool.route(tree_key.as_bytes()))
            .ok_or_else(Error::corruption)
    }

    /// Routes one preprocessed vector belonging to `heavy_idx` into its global coarse
    /// shard ID using exact integer `i8` centroid dot kernels under
    /// [`VectorKernel::clustering_metric`].
    ///
    /// For `centers.len() < SUPER_INDEX_MIN_CENTERS (256)` this scores all coarse centers
    /// directly; for `centers.len() >= 256` it probes the top two nearest super-centers,
    /// merge-deduplicates their sorted candidate lists, and scores the candidates with
    /// the 4-way indexed `i8` dot kernel. Centers spanning `> 1` shard (from collapsed or
    /// duplicate vector modes) deterministically hash-salt across their contiguous shard
    /// slice using `id`.
    pub(crate) fn route_heavy_one(
        &self,
        kernel: &VectorKernel,
        heavy_idx: usize,
        rot_vec: &[f32],
        id: &[u8],
        scratch: &mut RouteScratch,
    ) -> Result<u32> {
        let heavy = &self.heavy_trees[heavy_idx];
        debug_assert_eq!(rot_vec.len(), kernel.dimension());
        let l2 = matches!(kernel.clustering_metric(), Metric::L2);
        let center = route_i8_center_one(
            l2,
            rot_vec,
            &heavy.centers,
            &heavy.super_centers,
            &heavy.super_children,
            scratch,
        )?;
        if !heavy.has_salted_spans() {
            Ok(heavy.shard_start + center)
        } else {
            let (start, span) = heavy.center_span(center as usize);
            let local = if span == 1 {
                start
            } else {
                let salt = (xxh3_64_with_seed(id, SHARD_SALT_SEED) % u64::from(span)) as u32;
                start + salt
            };
            Ok(heavy.shard_start + local)
        }
    }

    #[cfg(test)]
    #[must_use]
    fn route_shard(&self, kernel: &VectorKernel, tree_key: &TreeKey, rot_vec: &[f32]) -> u32 {
        if let Some(idx) = self.heavy_tree_index(tree_key) {
            let mut scratch = RouteScratch::new(kernel.dimension()).unwrap();
            return self
                .route_heavy_one(kernel, idx, rot_vec, b"test", &mut scratch)
                .unwrap();
        }
        self.route_light_shard(tree_key).unwrap()
    }
}

/// Routes one preprocessed `f32` vector to its nearest `i8` center ordinal
/// (`0..centers.len()`) under `l2` (`Metric::L2` / `InnerProduct`) or `-dot` (`Cosine`),
/// using `super_centers`/`super_children` when non-empty.
pub(super) fn route_i8_center_one(
    l2: bool,
    vec: &[f32],
    centers: &PackedI8Centers,
    super_centers: &PackedI8Centers,
    super_children: &[Vec<u32>],
    scratch: &mut RouteScratch,
) -> Result<u32> {
    scratch.query.reload_for_argmin(vec)?;
    if super_centers.is_empty() {
        let k = centers.len();
        scratch.dots.resize(k, 0);
        scratch
            .query
            .dot_batch_i8(centers.codes(), &mut scratch.dots);
        let scales = centers.scales();
        let norm_sqs = centers.norm_sqs();
        let mut best_d = f64::INFINITY;
        let mut best_c = 0_usize;
        for (c, &dot) in scratch.dots.iter().enumerate() {
            let d = scratch.query.argmin_score(l2, scales[c], norm_sqs[c], dot);
            if compare_finite(d, best_d).is_lt() {
                best_d = d;
                best_c = c;
            }
        }
        Ok(best_c as u32)
    } else {
        let super_k = super_centers.len();
        scratch.super_dots.resize(super_k, 0);
        scratch
            .query
            .dot_batch_i8(super_centers.codes(), &mut scratch.super_dots);
        let super_scales = super_centers.scales();
        let super_norm_sqs = super_centers.norm_sqs();
        let (mut b1d, mut b1i) = (f64::INFINITY, usize::MAX);
        let (mut b2d, mut b2i) = (f64::INFINITY, usize::MAX);
        for (sc, &dot) in scratch.super_dots.iter().enumerate() {
            let d = scratch
                .query
                .argmin_score(l2, super_scales[sc], super_norm_sqs[sc], dot);
            if compare_finite(d, b1d).is_lt() {
                b2d = b1d;
                b2i = b1i;
                b1d = d;
                b1i = sc;
            } else if compare_finite(d, b2d).is_lt() {
                b2d = d;
                b2i = sc;
            }
        }
        let list0 = &super_children[b1i];
        let list1: &[u32] = if b2i < super_children.len() && b2i != b1i {
            &super_children[b2i]
        } else {
            &[]
        };
        let cands: &[u32] = if list1.is_empty() {
            list0
        } else {
            merge_sorted_dedup(list0, list1, &mut scratch.candidates);
            &scratch.candidates
        };
        scratch.dots.resize(cands.len(), 0);
        scratch
            .query
            .dot_batch_i8_indexed(centers.codes(), cands, &mut scratch.dots);
        let center_scales = centers.scales();
        let center_norm_sqs = centers.norm_sqs();
        let mut best_d = f64::INFINITY;
        let mut best_c = 0_u32;
        for (&c, &dot) in cands.iter().zip(&scratch.dots) {
            let cu = c as usize;
            let d = scratch
                .query
                .argmin_score(l2, center_scales[cu], center_norm_sqs[cu], dot);
            if compare_finite(d, best_d).is_lt() {
                best_d = d;
                best_c = c;
            }
        }
        Ok(best_c)
    }
}

/// Assigns every row in `flat_vecs` to its nearest quantized `i8` center in parallel,
/// matching [`ShardPlan::route_heavy_one`] bit-for-bit.
pub(super) fn assign_nearest_i8_parallel(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    centers: &PackedI8Centers,
    super_index: Option<(&PackedI8Centers, &[Vec<u32>])>,
    parallelism: usize,
    labels: &mut [usize],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let dim = kernel.dimension();
    let l2 = matches!(kernel.clustering_metric(), Metric::L2);
    let empty_sc = PackedI8Centers::empty(dim);
    let (super_centers, super_children) = super_index.unwrap_or((&empty_sc, &[]));
    let cand_ops = if super_centers.is_empty() {
        centers.len()
    } else {
        super_centers.len().saturating_mul(2)
    };
    let assign_slice = |row_base: usize, dst_slice: &mut [usize]| -> Result<()> {
        let mut scratch = RouteScratch::new(dim)?;
        for (offset, dst) in dst_slice.iter_mut().enumerate() {
            if offset.is_multiple_of(256) {
                check()?;
            }
            let g_row = row_base + offset;
            *dst = route_i8_center_one(
                l2,
                &flat_vecs[g_row * dim..(g_row + 1) * dim],
                centers,
                super_centers,
                super_children,
                &mut scratch,
            )? as usize;
        }
        Ok(())
    };
    assign_rows_parallel(labels, cand_ops, dim, parallelism, assign_slice)
}

/// Result of quantizing flat `f32` centers to unique `i8` codes and assigning training rows.
struct QuantizedAssignment {
    centers: PackedI8Centers,
    labels: Vec<usize>,
    counts: Vec<usize>,
    super_index: Option<SuperIndex>,
}

/// Quantizes `centers_f32` to deduplicated `i8` centers, optionally builds a `super_index`
/// directly from the deduplicated `f32` subset (avoiding dequantization), and assigns every
/// row in `flat_vecs` to its nearest `i8` center when `centers.len() > 1`.
fn quantize_and_assign_i8(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    centers_f32: &[f32],
    allow_super_index: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<QuantizedAssignment> {
    let dim = kernel.dimension();
    let n = flat_vecs.len() / dim;
    let raw_i8 = PackedI8Centers::from_flat_f32(dim, centers_f32)?;
    let (centers, kept_raw) = raw_i8.dedup_exact()?;
    if centers.len() <= 1 {
        return Ok(QuantizedAssignment {
            centers,
            labels: Vec::new(),
            counts: vec![n],
            super_index: None,
        });
    }

    let super_index = if allow_super_index && centers.len() >= SUPER_INDEX_MIN_CENTERS {
        let owned_sub;
        let unique_f32: &[f32] = if kept_raw.len() == raw_i8.len() {
            centers_f32
        } else {
            let mut sub = Vec::with_capacity(kept_raw.len().saturating_mul(dim));
            for &idx in &kept_raw {
                sub.extend_from_slice(&centers_f32[idx * dim..(idx + 1) * dim]);
            }
            owned_sub = sub;
            &owned_sub
        };
        Some(build_super_index(
            kernel,
            &centers,
            unique_f32,
            parallelism,
            check,
        )?)
    } else {
        None
    };

    let mut labels = vec![0_usize; n];
    assign_nearest_i8_parallel(
        kernel,
        flat_vecs,
        &centers,
        super_index.as_ref().map(|(sc, ch)| (sc, ch.as_slice())),
        parallelism,
        &mut labels,
        check,
    )?;
    let mut counts = vec![0_usize; centers.len()];
    for &label in &labels {
        counts[label] += 1;
    }
    Ok(QuantizedAssignment {
        centers,
        labels,
        counts,
        super_index,
    })
}

/// Filters `centers` to those with `count >= min_keep` (falling back to `count > 0` if none
/// meet `min_keep`) and allocates proportional shard spans summing to `k_budget`.
fn select_live_and_allocate_spans(
    centers: PackedI8Centers,
    counts: &[usize],
    k_budget: usize,
    min_keep: usize,
) -> Result<(PackedI8Centers, Vec<u32>)> {
    let mut live_indices = Vec::with_capacity(centers.len());
    let mut live_counts = Vec::with_capacity(centers.len());
    for (c, &count) in counts.iter().enumerate() {
        if count >= min_keep {
            live_indices.push(c);
            live_counts.push(count);
        }
    }
    if live_indices.is_empty() && min_keep > 1 {
        for (c, &count) in counts.iter().enumerate() {
            if count > 0 {
                live_indices.push(c);
                live_counts.push(count);
            }
        }
    }
    let live_centers = if live_indices.len() == centers.len() {
        centers
    } else {
        centers.select_indices(&live_indices)?
    };
    let spans = allocate_spans(&live_counts, k_budget);
    Ok((live_centers, spans))
}

/// Quantizes `centers_f32` to unique `i8` codes, counts nearest assignments over `flat_vecs`,
/// drops centers below `min_keep`, and allocates spans summing to `k_budget`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared quantize-assign-span pipeline binds kernel, training matrix, f32 centers, budget, keep floor, super-index policy, parallelism, and cancellation"
)]
pub(super) fn quantize_count_and_allocate_spans(
    kernel: &VectorKernel,
    flat_vecs: &[f32],
    centers_f32: &[f32],
    k_budget: usize,
    min_keep: usize,
    allow_super_index: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(PackedI8Centers, Vec<u32>)> {
    let qa = quantize_and_assign_i8(
        kernel,
        flat_vecs,
        centers_f32,
        allow_super_index,
        parallelism,
        check,
    )?;
    if qa.centers.len() == 1 {
        return Ok((qa.centers, vec![k_budget as u32]));
    }
    select_live_and_allocate_spans(qa.centers, &qa.counts, k_budget, min_keep)
}

/// Trains `k_budget` coarse centers on `flat_train`, quantizes them to `i8`, and handles
/// post-quantization collapse (exact or epsilon-near duplicate clusters collapsing onto one
/// `i8` code) and severe overload (`>= 4x` mean sample rows) by either splitting distinct
/// overloaded clusters geometrically or assigning deterministic Record-ID salted spans
/// (`sum(spans) == k_budget`).
///
/// Returns `(centers, spans)` where `1 <= centers.len() <= k_budget`, every `i8` code is
/// distinct, every span is `>= 1`, and `sum(spans) == k_budget`.
pub(super) fn train_and_finalize_i8_spans(
    kernel: &VectorKernel,
    flat_train: &[f32],
    k_budget: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(PackedI8Centers, Vec<u32>, Option<SuperIndex>)> {
    let dim = kernel.dimension();
    let n = flat_train.len() / dim;
    debug_assert!(n > 0 && k_budget > 0);

    // Fast path: 100% identical training rows collapse to one `i8` center spanning all
    // `k_budget` shards in `O(n * dim)` without invoking hierarchical K-means.
    let first = &flat_train[..dim];
    if flat_train[dim..].chunks_exact(dim).all(|row| row == first) {
        let centroid = kernel.centroid_mean(std::iter::once(first), 2)?;
        let one = PackedI8Centers::from_flat_f32(dim, centroid.components())?;
        return Ok((one, vec![k_budget as u32], None));
    }

    let train_k = k_budget.min(n);
    let centers_f32 = if train_k == 1 {
        let centroid = kernel.centroid_mean(flat_train.chunks_exact(dim), 2)?;
        centroid.components().to_vec()
    } else {
        train_centers_hierarchical_flat(kernel, flat_train, train_k, max_iters, parallelism, check)?
    };
    let QuantizedAssignment {
        centers,
        labels,
        counts,
        super_index: initial_super,
    } = quantize_and_assign_i8(kernel, flat_train, &centers_f32, true, parallelism, check)?;
    if centers.len() == 1 {
        return Ok((centers, vec![k_budget as u32], None));
    }

    let overload_thresh =
        (n.saturating_mul(SALT_OVERLOAD_FACTOR) / k_budget.max(1)).max(SALT_MIN_OVERLOAD_ROWS);
    let can_check_overload = k_budget >= 2 && n >= k_budget.saturating_mul(8);
    let has_overload = can_check_overload && counts.iter().any(|&c| c >= overload_thresh);

    // Fast path: every requested shard got a distinct, non-empty, balanced `i8` center.
    if centers.len() == k_budget && !has_overload && counts.iter().all(|&c| c > 0) {
        return Ok((centers, vec![1_u32; k_budget], initial_super));
    }

    if !has_overload {
        let (live_centers, spans) = select_live_and_allocate_spans(centers, &counts, k_budget, 1)?;
        return Ok((live_centers, spans, None));
    }

    // Overload path: split each overloaded center (`>= 4x` average) geometrically when its
    // members separate in `i8`, or salt across its allocated shard budget when collapsed /
    // identical; give the remaining rows a fresh fit so healthy shards stay balanced.
    let mut heavy_indices: Vec<usize> = Vec::new();
    let mut group_counts: Vec<usize> = Vec::new();
    for (c, &count) in counts.iter().enumerate() {
        if count >= overload_thresh {
            heavy_indices.push(c);
            group_counts.push(count);
        }
    }
    let heavy_row_total: usize = group_counts.iter().sum();
    let normal_row_total = n.saturating_sub(heavy_row_total);
    let has_normal_rows = normal_row_total > 0;
    if has_normal_rows {
        group_counts.push(normal_row_total);
    }
    // Allocate budgets proportionally via `allocate_spans` so every group gets `>= 1` shard
    // and the total always equals `k_budget` exactly (both with and without normal rows).
    let group_budgets = allocate_spans(&group_counts, k_budget);
    let heavy_budgets = &group_budgets[..heavy_indices.len()];
    let normal_budget = if has_normal_rows {
        group_budgets[heavy_indices.len()] as usize
    } else {
        0
    };

    // Index rows per group via compact CSR offsets so overloaded clusters and normal rows
    // stream one-by-one into a single reusable `subset_buf` instead of duplicating `flat_train`.
    let num_groups = group_counts.len();
    let mut heavy_slot = vec![usize::MAX; centers.len()];
    for (slot, &c) in heavy_indices.iter().enumerate() {
        heavy_slot[c] = slot;
    }
    let mut group_offsets = Vec::with_capacity(num_groups + 1);
    let mut acc = 0_usize;
    for &ct in &group_counts {
        group_offsets.push(acc);
        acc += ct;
    }
    group_offsets.push(acc);
    let mut write_pos = group_offsets[..num_groups].to_vec();
    let mut group_order = vec![0_usize; n];
    let normal_group = heavy_indices.len();
    for (i, &label) in labels.iter().enumerate() {
        let g = match heavy_slot[label] {
            usize::MAX => normal_group,
            slot => slot,
        };
        let pos = write_pos[g];
        group_order[pos] = i;
        write_pos[g] = pos + 1;
    }

    let mut out_centers = PackedI8Centers::empty(dim);
    let mut out_spans: Vec<u32> = Vec::new();
    let mut subset_buf: Vec<f32> = Vec::new();
    let mut push_subset =
        |subset_vecs: &[f32], fallback_code: Option<I8CodeRef<'_>>, budget: usize| -> Result<()> {
            let sub_n = subset_vecs.len() / dim;
            if sub_n == 0 || budget == 0 {
                return Ok(());
            }
            let first = &subset_vecs[..dim];
            let all_identical = subset_vecs[dim..].chunks_exact(dim).all(|row| row == first);
            if all_identical || budget == 1 {
                if let Some(code) = fallback_code {
                    out_centers.push_code_ref(code)?;
                } else {
                    let centroid = if all_identical {
                        kernel.centroid_mean(std::iter::once(first), 2)?
                    } else {
                        kernel.centroid_mean(subset_vecs.chunks_exact(dim), 2)?
                    };
                    let one = PackedI8Centers::from_flat_f32(dim, centroid.components())?;
                    out_centers.extend_from(&one)?;
                }
                out_spans.push(budget as u32);
                return Ok(());
            }
            let sub_k = budget.min(sub_n);
            let sub_f32 = train_centers_hierarchical_flat(
                kernel,
                subset_vecs,
                sub_k,
                max_iters,
                parallelism,
                check,
            )?;
            // Drop stray sub-centers holding `< 25%` of one shard's share so a few non-duplicate
            // boundary points inside a collapsed duplicate cell cannot steal shard slots from the
            // collapsed spike.
            let min_keep = (sub_n / budget.saturating_mul(4).max(1)).max(1);
            let (live_i8, spans) = quantize_count_and_allocate_spans(
                kernel,
                subset_vecs,
                &sub_f32,
                budget,
                min_keep,
                true,
                parallelism,
                check,
            )?;
            out_centers.extend_from(&live_i8)?;
            out_spans.extend(spans);
            Ok(())
        };

    let mut gather_and_push =
        |group: usize, fallback: Option<I8CodeRef<'_>>, want: usize| -> Result<()> {
            let members = &group_order[group_offsets[group]..group_offsets[group + 1]];
            subset_buf.clear();
            subset_buf.reserve(members.len().saturating_mul(dim));
            for &row_idx in members {
                subset_buf.extend_from_slice(&flat_train[row_idx * dim..(row_idx + 1) * dim]);
            }
            push_subset(&subset_buf, fallback, want)
        };
    for (slot, (&orig_c, &want)) in heavy_indices.iter().zip(heavy_budgets).enumerate() {
        check()?;
        gather_and_push(slot, Some(centers.code_ref(orig_c)), want as usize)?;
    }
    if has_normal_rows {
        gather_and_push(normal_group, None, normal_budget)?;
    }

    let (final_centers, final_spans) = out_centers.dedup_with_spans(&out_spans)?;
    Ok((final_centers, final_spans, None))
}

/// Quantized coarse centers, optional salted shard offsets, and optional `super_index`
/// returned by [`train_and_finalize_heavy_tree`].
pub(super) struct TrainedHeavyCenters {
    pub centers: PackedI8Centers,
    pub shard_offsets: Vec<u32>,
    pub super_centers: PackedI8Centers,
    pub super_children: Vec<Vec<u32>>,
}

/// Single-driver heavy-tree trainer: trains `k` centers, applies post-`i8` collapse/overload
/// salting, and attaches a `super_index` when `centers.len() >= SUPER_INDEX_MIN_CENTERS`.
pub(super) fn train_and_finalize_heavy_tree(
    kernel: &VectorKernel,
    flat_train: &[f32],
    k_budget: usize,
    max_iters: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<TrainedHeavyCenters> {
    let (centers, spans, cached_super) =
        train_and_finalize_i8_spans(kernel, flat_train, k_budget, max_iters, parallelism, check)?;
    let shard_offsets = spans_to_offsets(&spans, k_budget as u32)?;
    let (super_centers, super_children) = if let Some(cached) = cached_super {
        cached
    } else if centers.len() >= SUPER_INDEX_MIN_CENTERS {
        let deq = centers.dequantize_flat()?;
        build_super_index(kernel, &centers, &deq, parallelism, check)?
    } else {
        (PackedI8Centers::empty(kernel.dimension()), Vec::new())
    };
    Ok(TrainedHeavyCenters {
        centers,
        shard_offsets,
        super_centers,
        super_children,
    })
}

/// Tracks active super-center populations during [`compute_shard_remap`] so cross-center
/// merges narrow candidates via `heavy.super_centers` in `O(sqrt(K) * D)` instead of `O(K * D)`.
struct SuperRemapState {
    query: CentroidQuery,
    super_active: Vec<u32>,
    center_super_offsets: Vec<u32>,
    center_super_ids: Vec<u32>,
    super_dots: Vec<i32>,
    cands: Vec<u32>,
}

impl SuperRemapState {
    fn new(heavy: &HeavyTreePlan, center_first_active: &[u32]) -> Option<Self> {
        let num_centers = heavy.centers.len();
        let super_k = heavy.super_centers.len();
        if num_centers == 0 || super_k == 0 || heavy.super_children.len() != super_k {
            return None;
        }
        let mut super_active = vec![0_u32; super_k];
        let mut counts = vec![0_u32; num_centers];
        for (sc, list) in heavy.super_children.iter().enumerate() {
            for &c in list {
                let cu = c as usize;
                if cu < num_centers {
                    counts[cu] += 1;
                    if center_first_active[cu] != u32::MAX {
                        super_active[sc] += 1;
                    }
                }
            }
        }
        let mut offsets = Vec::with_capacity(num_centers + 1);
        offsets.push(0);
        let mut total = 0_u32;
        for &cnt in &counts {
            total += cnt;
            offsets.push(total);
        }
        let mut write_pos = offsets[..num_centers].to_vec();
        let mut ids = vec![0_u32; total as usize];
        for (sc, list) in heavy.super_children.iter().enumerate() {
            for &c in list {
                let cu = c as usize;
                if cu < num_centers {
                    let pos = write_pos[cu] as usize;
                    ids[pos] = sc as u32;
                    write_pos[cu] += 1;
                }
            }
        }
        let query = CentroidQuery::from_i8_center(heavy.centers.code_ref(0));
        Some(Self {
            query,
            super_active,
            center_super_offsets: offsets,
            center_super_ids: ids,
            super_dots: vec![0_i32; super_k],
            cands: Vec::new(),
        })
    }

    fn deactivate_center(&mut self, center: usize) {
        let start = self.center_super_offsets[center] as usize;
        let end = self.center_super_offsets[center + 1] as usize;
        for &sc in &self.center_super_ids[start..end] {
            self.super_active[sc as usize] = self.super_active[sc as usize].saturating_sub(1);
        }
    }

    fn nearest_active_center(
        &mut self,
        l2: bool,
        heavy: &HeavyTreePlan,
        origin_c: usize,
        center_first_active: &[u32],
        dots: &mut Vec<i32>,
    ) -> Option<usize> {
        let origin = heavy.centers.code_ref(origin_c);
        self.query
            .reload_code(CodeRef {
                dimension: origin.codes.len(),
                scale: origin.scale,
                code_norm_squared: origin.code_norm_squared,
                data: CodeData::I8(origin.codes),
            })
            .ok()?;

        let super_k = heavy.super_centers.len();
        self.query
            .dot_batch_i8(heavy.super_centers.codes(), &mut self.super_dots);
        let super_scales = heavy.super_centers.scales();
        let super_norm_sqs = heavy.super_centers.norm_sqs();
        let (mut b1d, mut b1i) = (f64::INFINITY, usize::MAX);
        let (mut b2d, mut b2i) = (f64::INFINITY, usize::MAX);
        for (sc, &dot) in self.super_dots.iter().enumerate() {
            if self.super_active[sc] == 0 {
                continue;
            }
            let d = self
                .query
                .argmin_score(l2, super_scales[sc], super_norm_sqs[sc], dot);
            if compare_finite(d, b1d).is_lt() {
                b2d = b1d;
                b2i = b1i;
                b1d = d;
                b1i = sc;
            } else if compare_finite(d, b2d).is_lt() {
                b2d = d;
                b2i = sc;
            }
        }
        if b1i >= super_k {
            return None;
        }
        let list0 = &heavy.super_children[b1i];
        let list1: &[u32] = if b2i < super_k && b2i != b1i {
            &heavy.super_children[b2i]
        } else {
            &[]
        };
        merge_active_sorted_dedup(list0, list1, center_first_active, &mut self.cands);
        if self.cands.is_empty() {
            return None;
        }
        dots.resize(self.cands.len(), 0);
        self.query
            .dot_batch_i8_indexed(heavy.centers.codes(), &self.cands, dots);
        let scales = heavy.centers.scales();
        let norm_sqs = heavy.centers.norm_sqs();
        let mut best_c = None;
        let mut best_d = f64::INFINITY;
        for (&c, &dot) in self.cands.iter().zip(dots.iter()) {
            let cu = c as usize;
            let d = self.query.argmin_score(l2, scales[cu], norm_sqs[cu], dot);
            if best_c.is_none() || compare_finite(d, best_d).is_lt() {
                best_d = d;
                best_c = Some(cu);
            }
        }
        best_c
    }
}

/// Merges two strictly ascending center index slices into `out`, deduplicating and retaining
/// only centers that currently have an active shard in `center_first_active`.
fn merge_active_sorted_dedup(
    a: &[u32],
    b: &[u32],
    center_first_active: &[u32],
    out: &mut Vec<u32>,
) {
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0_usize, 0_usize);
    let mut push_if_active = |c: u32| {
        if center_first_active
            .get(c as usize)
            .is_some_and(|&s| s != u32::MAX)
        {
            out.push(c);
        }
    };
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                push_if_active(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                push_if_active(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                push_if_active(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    for &c in &a[i..] {
        push_if_active(c);
    }
    for &c in &b[j..] {
        push_if_active(c);
    }
}

fn find_nearest_active_center(
    l2: bool,
    dot_kernel: CentroidDot,
    heavy: &HeavyTreePlan,
    origin_c: usize,
    center_first_active: &[u32],
    super_state: Option<&mut SuperRemapState>,
    dots: &mut Vec<i32>,
) -> Option<usize> {
    if let Some(st) = super_state
        && let Some(best_c) =
            st.nearest_active_center(l2, heavy, origin_c, center_first_active, dots)
    {
        return Some(best_c);
    }
    let codes = heavy.centers.codes();
    let scales = heavy.centers.scales();
    let norm_sqs = heavy.centers.norm_sqs();
    dots.resize(heavy.centers.len(), 0);
    let origin = heavy.centers.code_ref(origin_c);
    dot_kernel.dot_i8_ref_batch(origin, codes, dots);
    let mut best_c = None;
    let mut best_d = f64::INFINITY;
    for (other_c, &first_active) in center_first_active.iter().enumerate() {
        if first_active == u32::MAX {
            continue;
        }
        let d = CentroidDot::argmin_score_with_scales(
            l2,
            origin.scale,
            scales[other_c],
            norm_sqs[other_c],
            dots[other_c],
        );
        if best_c.is_none() || compare_finite(d, best_d).is_lt() {
            best_d = d;
            best_c = Some(other_c);
        }
    }
    best_c
}

/// Remaps underfull heavy-tree coarse shards into their nearest sibling shard.
///
/// For 2-level heavy trees (`tree_total <= three_level_threshold`), remaps shards below
/// `min_leaf` so every non-root shard emits valid leaves. For 3+-level heavy trees
/// (`tree_total > three_level_threshold`), remaps shards below `min_internal * max_leaf` so
/// every surviving multi-shard heavy shard emits at least `min_internal` leaves and its
/// shard-local level-2 node(s) never underflow.
pub(crate) fn compute_shard_remap(
    kernel: &VectorKernel,
    plan: &ShardPlan,
    counts: &[u64],
    min_leaf: u64,
    max_leaf: u64,
    min_internal: u64,
    three_level_threshold: u64,
) -> Vec<u32> {
    let mut remap: Vec<u32> = (0..plan.total_shards).collect();
    let l2 = matches!(kernel.clustering_metric(), Metric::L2);
    let dot_kernel = CentroidDot::detect();
    let mut dots = Vec::new();
    let mut sibling_heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for heavy in &plan.heavy_trees {
        let start = heavy.shard_start as usize;
        let shard_count = heavy.shard_count as usize;
        let end = start + shard_count;
        let mut active: Vec<u64> = counts[start..end].to_vec();
        let tree_total: u64 = active.iter().sum();
        if tree_total == 0 {
            continue;
        }
        if tree_total <= max_leaf {
            let target = active.iter().position(|&c| c > 0).unwrap_or(0);
            for local in 0..shard_count {
                remap[start + local] = (start + target) as u32;
            }
            continue;
        }
        let floor = if tree_total > three_level_threshold {
            min_internal.saturating_mul(max_leaf)
        } else {
            min_leaf
        };
        if !active.iter().any(|&c| c > 0 && c < floor) {
            continue;
        }

        let num_centers = heavy.centers.len();
        // Lowest active local shard ordinal per center (`u32::MAX` when inactive). Because
        // centers and their salted spans are processed strictly ascending and surviving shards
        // never become underfull after being passed, every `other_c != origin_c` keeps its
        // exact lowest active shard throughout the pass.
        let mut center_first_active = vec![u32::MAX; num_centers];
        let mut active_center_count = 0_usize;
        for (c, slot) in center_first_active.iter_mut().enumerate() {
            let (s_start, span) = heavy.center_span(c);
            let s_start = s_start as usize;
            let s_end = s_start + span as usize;
            if let Some(offset) = active[s_start..s_end].iter().position(|&cnt| cnt > 0) {
                *slot = (s_start + offset) as u32;
                active_center_count += 1;
            }
        }
        let mut super_state = SuperRemapState::new(heavy, &center_first_active);
        // Acyclic merge parent pointers flattened with path compression at the end (`O(K)` total).
        let mut parent: Vec<u32> = (0..shard_count as u32).collect();

        for origin_c in 0..num_centers {
            if center_first_active[origin_c] == u32::MAX {
                continue;
            }
            let (s_start_u32, span_u32) = heavy.center_span(origin_c);
            let s_start = s_start_u32 as usize;
            let s_end = s_start + span_u32 as usize;
            let cross_under = if span_u32 > 1 {
                if !active[s_start..s_end].iter().any(|&c| c > 0 && c < floor) {
                    continue;
                }
                // Sibling shards sharing one salted center coalesce with each other first,
                // always choosing the lightest active sibling `(count, shard)` so underfull
                // salted shards pack into balanced `~[floor, 2*floor)` groups in `O(span log span)`.
                sibling_heap.clear();
                for (offset, &cnt) in active[s_start..s_end].iter().enumerate() {
                    if cnt > 0 {
                        sibling_heap.push(Reverse((cnt, s_start + offset)));
                    }
                }
                let mut last_under = None;
                for under in s_start..s_end {
                    let under_cnt = active[under];
                    if under_cnt == 0 || under_cnt >= floor {
                        continue;
                    }
                    let mut best_sibling = None;
                    while let Some(Reverse((cnt, other))) = sibling_heap.pop() {
                        if other == under || active[other] != cnt || cnt == 0 {
                            continue;
                        }
                        best_sibling = Some(other);
                        break;
                    }
                    if let Some(sibling) = best_sibling {
                        active[sibling] += under_cnt;
                        active[under] = 0;
                        parent[under] = sibling as u32;
                        sibling_heap.push(Reverse((active[sibling], sibling)));
                    } else {
                        last_under = Some(under);
                        break;
                    }
                }
                if last_under.is_none() {
                    center_first_active[origin_c] = (s_start..s_end)
                        .find(|&s| active[s] > 0)
                        .map_or(u32::MAX, |s| s as u32);
                }
                last_under
            } else {
                let under_cnt = active[s_start];
                (under_cnt > 0 && under_cnt < floor).then_some(s_start)
            };

            let Some(under) = cross_under else {
                continue;
            };
            if active_center_count <= 1 {
                break;
            }
            center_first_active[origin_c] = u32::MAX;
            active_center_count -= 1;
            if let Some(st) = super_state.as_mut() {
                st.deactivate_center(origin_c);
            }
            let Some(target_c) = find_nearest_active_center(
                l2,
                dot_kernel,
                heavy,
                origin_c,
                &center_first_active,
                super_state.as_mut(),
                &mut dots,
            ) else {
                break;
            };
            let target = center_first_active[target_c] as usize;
            active[target] += active[under];
            active[under] = 0;
            parent[under] = target as u32;
        }

        for local in 0..shard_count {
            let mut root = local;
            while parent[root] as usize != root {
                root = parent[root] as usize;
            }
            let mut cur = local;
            while parent[cur] as usize != root {
                let next = parent[cur] as usize;
                parent[cur] = root as u32;
                cur = next;
            }
            remap[start + local] = (start + root) as u32;
        }
    }
    remap
}

/// Merges two strictly ascending candidate index slices into `out`,
/// eliminating overlap while keeping strictly ascending order.
fn merge_sorted_dedup(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

pub(super) fn build_super_index(
    kernel: &VectorKernel,
    centers: &PackedI8Centers,
    centers_f32: &[f32],
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<SuperIndex> {
    let dim = kernel.dimension();
    let k = centers.len();
    if k < SUPER_INDEX_MIN_CENTERS {
        return Ok((PackedI8Centers::empty(dim), Vec::new()));
    }
    let super_k = (k as f64).sqrt().ceil() as usize;
    let super_centers_f32 =
        train_centers_hierarchical_flat(kernel, centers_f32, super_k, 8, parallelism, check)?;
    let super_centers = PackedI8Centers::from_flat_f32(dim, &super_centers_f32)?;
    let super_children = assign_super_children(kernel, centers, &super_centers, check)?;
    Ok((super_centers, super_children))
}

/// Assigns each quantized coarse center to its 3 nearest quantized super-centers
/// under [`VectorKernel::clustering_metric`], emitting strictly ascending non-empty lists
/// (when `centers` is non-empty, any unassigned super-center falls back to `[0]`).
pub(super) fn assign_super_children(
    kernel: &VectorKernel,
    centers: &PackedI8Centers,
    super_centers: &PackedI8Centers,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Vec<u32>>> {
    let k = centers.len();
    let actual_super_k = super_centers.len();
    let mut super_children = vec![Vec::new(); actual_super_k];
    if k == 0 || actual_super_k == 0 {
        return Ok(super_children);
    }
    let l2 = matches!(kernel.clustering_metric(), Metric::L2);
    let dot_kernel = CentroidDot::detect();
    let mut dots = vec![0_i32; actual_super_k];
    let super_codes = super_centers.codes();
    let super_scales = super_centers.scales();
    let super_norm_sqs = super_centers.norm_sqs();

    for idx in 0..k {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let left = centers.code_ref(idx);
        dot_kernel.dot_i8_ref_batch(left, super_codes, &mut dots);
        // Assign each coarse center to its 3 nearest super-centers to mitigate Voronoi boundary loss.
        let mut best = [(f64::INFINITY, usize::MAX); 3];
        for (sc_idx, &dot) in dots.iter().enumerate() {
            let d = CentroidDot::argmin_score_with_scales(
                l2,
                left.scale,
                super_scales[sc_idx],
                super_norm_sqs[sc_idx],
                dot,
            );
            if compare_finite(d, best[2].0).is_lt() {
                let pos = best.partition_point(|&(bd, _)| compare_finite(bd, d).is_le());
                if pos < 3 {
                    best.copy_within(pos..2, pos + 1);
                    best[pos] = (d, sc_idx);
                }
            }
        }
        for &(_, sc_idx) in &best {
            if sc_idx < actual_super_k {
                super_children[sc_idx].push(idx as u32);
            }
        }
    }
    for list in &mut super_children {
        if list.is_empty() {
            list.push(0);
        }
    }
    Ok(super_children)
}

pub(super) struct HeavyCandidate<T> {
    pub tree_key: TreeKey,
    pub samples: T,
    pub est_rows: u64,
    pub shards: usize,
}

fn desired_shards(rows: u64, target_rows: u64) -> usize {
    rows.max(1)
        .div_ceil(target_rows.max(1))
        .clamp(1, MAX_TOTAL_SHARDS as u64) as usize
}

/// Encoded wire + `Bytes`-header footprint of one light-pool splitter key.
const fn splitter_entry_bytes(key_len: usize) -> usize {
    key_len.saturating_add(4 + std::mem::size_of::<Bytes>())
}

/// Allocates coarse shard budgets across heavy trees and the shared light pool in one pass,
/// guaranteeing `sum(heavy.shards) + light_shards <= MAX_TOTAL_SHARDS`, capping light-pool
/// demand by distinct remaining sampled trees, and preserving at least one light shard
/// whenever `has_tree_fields || heavy.is_empty()`.
fn allocate_shard_budgets<T>(
    heavy: &mut Vec<HeavyCandidate<T>>,
    sampled_tree_count: usize,
    total_items: u64,
    target_shard_rows: usize,
    has_tree_fields: bool,
) -> usize {
    let target = target_shard_rows as u64;
    if !has_tree_fields {
        return if heavy.is_empty() {
            1
        } else {
            // Zero-Tree-Key indexes have at most one tree; clamp its heavy shard budget directly.
            heavy.truncate(1);
            heavy[0].shards = heavy[0].shards.min(MAX_TOTAL_SHARDS);
            0
        };
    }
    let light_want = |kept_trees: usize, kept_rows: u64, row_target: u64| {
        let rem_rows = total_items.saturating_sub(kept_rows);
        let tree_cap = sampled_tree_count
            .saturating_sub(kept_trees)
            .clamp(1, MAX_TOTAL_SHARDS);
        desired_shards(rem_rows, row_target).min(tree_cap)
    };
    if heavy.is_empty() {
        return light_want(0, 0, target);
    }

    let raw_heavy_est = heavy
        .iter()
        .fold(0_u64, |acc, c| acc.saturating_add(c.est_rows));
    let raw_light_want = light_want(heavy.len(), raw_heavy_est, target);
    let heavy_want = heavy
        .iter()
        .fold(0_usize, |acc, c| acc.saturating_add(c.shards));
    if heavy_want.saturating_add(raw_light_want) <= MAX_TOTAL_SHARDS {
        return raw_light_want;
    }

    // Reserve proportional fair shares for the largest heavy trees and the light pool
    // (original + demoted rows), leaving room for at least 1 light shard (`MAX_TOTAL_SHARDS - 1`).
    heavy.sort_by(|a, b| {
        b.est_rows
            .cmp(&a.est_rows)
            .then_with(|| a.tree_key.as_bytes().cmp(b.tree_key.as_bytes()))
    });
    let eff_target = target
        .max(total_items.div_ceil((MAX_TOTAL_SHARDS - 1) as u64))
        .max(1);
    let fair_of = |c: &HeavyCandidate<T>| -> usize {
        let max_fair = c.shards.clamp(2, MAX_TOTAL_SHARDS - 1) as u64;
        (c.est_rows / eff_target).clamp(2, max_fair) as usize
    };
    let mut kept_est = 0_u64;
    let mut kept_shards = 0_usize;
    let mut best_keep = 0_usize;
    let mut best_light = MAX_TOTAL_SHARDS;
    for (k, cand) in heavy.iter().enumerate() {
        kept_est = kept_est.saturating_add(cand.est_rows);
        kept_shards = kept_shards.saturating_add(fair_of(cand));
        let light_need = light_want(k + 1, kept_est, eff_target);
        if kept_shards.saturating_add(light_need) <= MAX_TOTAL_SHARDS {
            best_keep = k + 1;
            best_light = light_need;
        }
    }
    heavy.truncate(best_keep);
    if heavy.is_empty() {
        return light_want(0, 0, target);
    }
    let heavy_budget = MAX_TOTAL_SHARDS - best_light;
    heavy.sort_by(|a, b| a.tree_key.as_bytes().cmp(b.tree_key.as_bytes()));

    let remaining_want = heavy
        .iter()
        .fold(0_usize, |acc, c| acc.saturating_add(c.shards));
    if remaining_want > heavy_budget {
        // Preserve every kept tree's fair-share floor and distribute only surplus above it.
        let base_fair = heavy
            .iter()
            .fold(0_usize, |acc, c| acc.saturating_add(fair_of(c)));
        let extra_budget = heavy_budget.saturating_sub(base_fair) as u128;
        let extra_want = remaining_want.saturating_sub(base_fair).max(1) as u128;
        for cand in heavy.iter_mut() {
            let fair = fair_of(cand);
            let over = cand.shards.saturating_sub(fair) as u128;
            cand.shards = fair + ((over * extra_budget) / extra_want) as usize;
        }
    }
    let used_heavy = heavy
        .iter()
        .fold(0_usize, |acc, c| acc.saturating_add(c.shards));
    let kept_heavy_est = heavy
        .iter()
        .fold(0_u64, |acc, c| acc.saturating_add(c.est_rows));
    light_want(heavy.len(), kept_heavy_est, target).min(MAX_TOTAL_SHARDS - used_heavy)
}

/// Allocates heavy/light shard budgets, returns any demoted heavy candidates into the light
/// pool in canonical ascending Tree Key order, and computes row-weighted quantile splitters
/// strictly bounded by `max_splitter_bytes`.
pub(super) fn allocate_light_pool<T>(
    heavy: &mut Vec<HeavyCandidate<T>>,
    mut sampled_tree_counts: Vec<(Bytes, usize)>,
    total_items: u64,
    target_shard_rows: usize,
    has_tree_fields: bool,
    max_splitter_bytes: usize,
) -> (Vec<Bytes>, u32) {
    let desired_light_shards = allocate_shard_budgets(
        heavy,
        sampled_tree_counts.len(),
        total_items,
        target_shard_rows,
        has_tree_fields,
    );
    if desired_light_shards <= 1 {
        return (Vec::new(), desired_light_shards as u32);
    }
    if !heavy.is_empty() {
        let mut hi = 0_usize;
        sampled_tree_counts.retain(|(tk, _)| {
            while hi < heavy.len() && heavy[hi].tree_key.as_bytes() < tk.as_ref() {
                hi += 1;
            }
            hi >= heavy.len() || heavy[hi].tree_key.as_bytes() != tk.as_ref()
        });
    }
    compute_light_tree_key_bounds(
        &sampled_tree_counts,
        desired_light_shards,
        max_splitter_bytes,
    )
}

/// Selects strictly ascending row-weighted quantile Tree Key splitters for `target >= 2`
/// light shards, clamping away from index `0` so a large leading tree never leaves shard `0`
/// empty.
fn select_quantile_bounds(
    light_tree_counts: &[(Bytes, usize)],
    total_rows: u128,
    target: usize,
) -> Vec<Bytes> {
    let mut bounds: Vec<Bytes> = Vec::with_capacity(target - 1);
    let mut idx = 0_usize;
    let mut prev_cum = 0_u128;
    let mut cum = light_tree_counts[0].1 as u128;
    for s in 1..target {
        let q = (s as u128 * total_rows) / (target as u128);
        while idx + 1 < light_tree_counts.len() && cum <= q {
            prev_cum = cum;
            idx += 1;
            cum += light_tree_counts[idx].1 as u128;
        }
        let split = if idx == 0 {
            1
        } else if idx + 1 < light_tree_counts.len() && (cum - q) < (q - prev_cum) {
            idx + 1
        } else {
            idx
        };
        let candidate = &light_tree_counts[split].0;
        if bounds.last().is_none_or(|prev| prev < candidate) {
            bounds.push(candidate.clone());
        }
    }
    bounds
}

/// Builds strictly ascending row-weighted quantile Tree Key splitters over sorted distinct
/// sampled light trees `(tree_key, sample_count)`, returning `(bounds, light_shard_count)`
/// whose total encoded + `Bytes`-header footprint is guaranteed `<= max_splitter_bytes`.
///
/// Returns `([], 0)` when `desired_light_shards == 0` (a zero-Tree-Key index with a heavy
/// tree). Otherwise returns `light_shard_count = bounds.len() + 1` in
/// `1..=desired_light_shards`.
fn compute_light_tree_key_bounds(
    light_tree_counts: &[(Bytes, usize)],
    desired_light_shards: usize,
    max_splitter_bytes: usize,
) -> (Vec<Bytes>, u32) {
    if desired_light_shards == 0 {
        return (Vec::new(), 0);
    }
    let target = desired_light_shards.min(light_tree_counts.len());
    if target <= 1 {
        return (Vec::new(), 1);
    }
    let total_rows: u128 = light_tree_counts
        .iter()
        .map(|(_, count)| *count as u128)
        .sum();
    if total_rows == 0 {
        return (Vec::new(), 1);
    }
    let measure = |bounds: &[Bytes]| -> usize {
        bounds.iter().fold(0_usize, |acc, b| {
            acc.saturating_add(splitter_entry_bytes(b.len()))
        })
    };
    let bounds = select_quantile_bounds(light_tree_counts, total_rows, target);
    if measure(&bounds) <= max_splitter_bytes {
        let light_shard_count = (bounds.len() + 1) as u32;
        return (bounds, light_shard_count);
    }
    // Binary-search `target` so dominant skewed trees (where `bounds.len() << target`) do not
    // over-collapse when fitting selected splitters inside `max_splitter_bytes`.
    let mut lo = 2_usize;
    let mut hi = target - 1;
    let mut best: Vec<Bytes> = Vec::new();
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand = select_quantile_bounds(light_tree_counts, total_rows, mid);
        if measure(&cand) <= max_splitter_bytes {
            best = cand;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    let light_shard_count = (best.len() + 1) as u32;
    (best, light_shard_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, Metric, Value};
    use crate::bulk::test_support::building_manifest;

    /// Plan math at `10^8..10^10` rows with the default `64..512` leaves and
    /// `64..4,096` internal capacities at `768` dimensions: a 3-level-capable heavy tree
    /// gets at most `3/4 * max_internal` shards (one shard-local level-2 node each) once
    /// memory allows, instead of `4 * min_internal * max_leaf = 131,072`-row shards whose
    /// `> max_internal` level-2 nodes force a fourth level.
    #[test]
    fn three_level_shard_rows_keep_level2_nodes_under_one_root() {
        let config = IndexConfig::new(768, Metric::Cosine).unwrap();
        let max_internal = u64::from(config.max_internal_partition_entries());
        let threshold = super::super::stage::three_level_row_threshold(&config);
        let row_bytes = 768 * 4 + 128;
        let mem_cap = |memory: usize| memory / 4 / row_bytes;
        let base = 131_072_usize;
        let shards = |rows: u64, target: usize| rows.div_ceil(target as u64);

        // 1B rows: the base 131,072-row target yields 7,630 level-2 nodes (> 4,096, so 4 levels).
        let n = 1_000_000_000_u64;
        assert!(shards(n, base) > max_internal);
        let target = three_level_shard_rows(n, base, mem_cap(8 << 30), &config);
        assert_eq!(target, 325_521);
        assert!(target as u64 <= threshold);
        assert!(shards(n, target) <= max_internal * 3 / 4);

        // Up to ~3.2B rows still fit three levels.
        let n = 3_000_000_000_u64;
        let target = three_level_shard_rows(n, base, usize::MAX, &config);
        assert!(target as u64 <= threshold);
        assert!(shards(n, target) <= max_internal * 3 / 4);

        // Too little memory keeps the memory-bounded target (a 4-level tree).
        let small = mem_cap(512 << 20);
        assert_eq!(
            three_level_shard_rows(1_000_000_000, small, small, &config),
            small
        );
        // Growth capped by memory is kept while it still fits one root: 1.2B @ 4 GiB gives
        // 3,577 shards of the 335,544-row memory cap.
        assert_eq!(
            three_level_shard_rows(1_200_000_000, base, mem_cap(4 << 30), &config),
            mem_cap(4 << 30)
        );
        // Growth capped by memory short of one root would leave four levels with larger
        // units, so it keeps the base target: 1B @ 2 GiB (5,961 shards) and 3B @ 8 GiB
        // (4,471 shards of 671k rows).
        assert_eq!(
            three_level_shard_rows(1_000_000_000, base, mem_cap(2 << 30), &config),
            base
        );
        assert_eq!(
            three_level_shard_rows(3_000_000_000, base, mem_cap(8 << 30), &config),
            base
        );
        // Any grown target fits every level-2 node under one root.
        for n in [500_000_000_u64, 1_000_000_000, 2_000_000_000, 3_000_000_000] {
            for memory in [1_usize << 30, 2 << 30, 4 << 30, 8 << 30, 16 << 30, 64 << 30] {
                let target = three_level_shard_rows(n, base, mem_cap(memory), &config);
                assert!(target == base || shards(n, target) <= max_internal);
            }
        }

        // 10B rows need four levels regardless; small trees already fit.
        assert_eq!(
            three_level_shard_rows(10_000_000_000, 152_588, usize::MAX, &config),
            152_588
        );
        assert_eq!(
            three_level_shard_rows(10_000_000, base, usize::MAX, &config),
            base
        );

        // End to end through `build_from_sample` with a small internal fan-out: the old
        // `max(4 * min_internal * max_leaf, 16,384)`-row target would give a 3-level heavy tree
        // more shards (one level-2 node each) than one root's `3/4 * max_internal`, while the
        // grown target keeps them under it.
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(4, 128)
            .unwrap();
        let max_internal = u64::from(config.max_internal_partition_entries());
        let manifest = building_manifest(config.clone(), 3);
        // The sample stands for `total` rows, so the plan sizes a 2M-row tree from it.
        let total = 2_000_000_u64;
        assert!(total > super::super::stage::three_level_row_threshold(&config));
        let old_target = 16_384_u64;
        assert!(total.div_ceil(old_target) > max_internal * 3 / 4);
        let sample = (0..16_384_u32).map(|i| {
            let x = (i.wrapping_mul(2_654_435_761) % 10_007) as f32;
            let y = (i.wrapping_mul(40_503) % 9_973) as f32;
            Record::new(Bytes::copy_from_slice(&i.to_be_bytes()), vec![x, y], vec![])
        });
        let (plan, fp) = ShardPlan::build_from_sample(
            sample,
            Some(total),
            &manifest,
            1_024,
            64 << 20,
            2,
            FootprintMode::Skip,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(fp.seen, 16_384);
        assert_eq!(plan.heavy_trees.len(), 1);
        let shards = u64::from(plan.heavy_trees[0].shard_count);
        assert!(
            shards >= 2 && shards <= max_internal * 3 / 4,
            "{shards} shards"
        );
    }

    fn heavy_plan(
        centers: PackedI8Centers,
        super_centers: PackedI8Centers,
        super_children: Vec<Vec<u32>>,
    ) -> ShardPlan {
        let n = centers.len() as u32;
        ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: n,
                centers,
                shard_offsets: Vec::new(),
                super_centers,
                super_children,
            }],
            light_pool: None,
            total_shards: n,
        }
    }

    /// Plan-only sizing: one Records unit's references and locations fit `memory_bytes / 4`
    /// at `10^10` rows, while small inputs keep `~16,384`-row buckets.
    #[test]
    fn id_bucket_target_bounds_records_unit_memory() {
        let mib = 1_usize << 20;
        assert_eq!(id_bucket_target(1_000_000, 16, 512 * mib), 62);
        assert_eq!(id_bucket_target(10_000_000_000, 16, 64 * 1024 * mib), 4_096);
        for (n, id_bytes, memory) in [
            (10_000_000_000_u64, 16_u64, 512 * mib),
            (10_000_000_000, 64, 2 * 1024 * mib),
        ] {
            let buckets = id_bucket_target(n, id_bytes, memory);
            let entry = 4 * id_bytes + ID_BUCKET_ENTRY_OVERHEAD;
            assert!(buckets > 4_096);
            assert!(n.div_ceil(buckets) * entry <= (memory / 4) as u64);
        }
    }

    #[test]
    fn allocate_shard_budgets_respects_ceiling_and_light_pool_invariants() {
        let mut empty: Vec<HeavyCandidate<()>> = Vec::new();
        assert_eq!(allocate_shard_budgets(&mut empty, 1, 1_000, 100, false), 1);
        assert_eq!(
            allocate_shard_budgets(&mut empty, 100, 1_000, 100, true),
            10
        );

        let mut single = vec![HeavyCandidate {
            tree_key: TreeKey::encode(&[], &[]).unwrap(),
            samples: (),
            est_rows: 10_000,
            shards: 10,
        }];
        assert_eq!(
            allocate_shard_budgets(&mut single, 1, 10_000, 1_000, false),
            0
        );
        assert_eq!(single[0].shards, 10);

        for (n_trees, est_rows, shards, total) in [
            (40_000_i64, 100_u64, 2_usize, 1_000_000_000_u64),
            (10, 10_000_000, 10_000, 100_000_000),
        ] {
            let mut cands: Vec<HeavyCandidate<()>> = (0..n_trees)
                .map(|i| HeavyCandidate {
                    tree_key: TreeKey::encode(&[DataType::I64], &[Value::I64(i)]).unwrap(),
                    samples: (),
                    est_rows: est_rows.saturating_mul(i as u64 + 1),
                    shards,
                })
                .collect();
            let light =
                allocate_shard_budgets(&mut cands, (n_trees as usize) + 1_000, total, 1_000, true);
            let heavy_sum: usize = cands.iter().map(|c| c.shards).sum();
            assert!(light >= 1 && heavy_sum + light <= MAX_TOTAL_SHARDS);
            assert!(cands.iter().all(|c| c.shards >= 2));
            assert!(
                cands
                    .windows(2)
                    .all(|w| w[0].tree_key.as_bytes() < w[1].tree_key.as_bytes())
            );
        }
    }

    #[test]
    fn super_index_routing_matches_single_row_routing_at_any_magnitude() {
        let manifest4 = building_manifest(IndexConfig::new(4, Metric::L2).unwrap(), 5);
        let kernel = manifest4.vector_kernel().unwrap();
        let below_count = SUPER_INDEX_MIN_CENTERS - 1;
        let below_f32: Vec<f32> = (0..below_count)
            .flat_map(|i| [i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0])
            .collect();
        let below_centers = PackedI8Centers::from_flat_f32(4, &below_f32).unwrap();
        let (below_sc, below_ch) =
            build_super_index(kernel, &below_centers, &below_f32, 2, &|| Ok(())).unwrap();
        assert!(below_sc.is_empty() && below_ch.is_empty());

        let n_super_centers = SUPER_INDEX_MIN_CENTERS + 8;
        let centers_f32: Vec<f32> = (0..n_super_centers)
            .flat_map(|i| [i as f32, (i * 3 % 11) as f32, (i % 5) as f32, 1.0])
            .collect();
        let centers = PackedI8Centers::from_flat_f32(4, &centers_f32).unwrap();
        let (sc, children) =
            build_super_index(kernel, &centers, &centers_f32, 2, &|| Ok(())).unwrap();
        assert!(!sc.is_empty() && sc.len() == children.len());
        assert!(
            children
                .iter()
                .all(|list| !list.is_empty() && list.windows(2).all(|w| w[0] < w[1]))
        );

        let tk = TreeKey::encode(&[], &[]).unwrap();
        let queries: Vec<f32> = (0..70_usize)
            .flat_map(|i| [(i * 5) as f32, (i % 7) as f32, (i % 3) as f32, 1.0])
            .collect();
        let mut scratch = RouteScratch::new(4).unwrap();
        for p in [
            heavy_plan(below_centers, PackedI8Centers::empty(4), Vec::new()),
            heavy_plan(centers, sc, children),
        ] {
            for i in 0..70 {
                let row = &queries[i * 4..(i + 1) * 4];
                let routed = p
                    .route_heavy_one(kernel, 0, row, b"test", &mut scratch)
                    .unwrap();
                assert_eq!(routed, p.route_shard(kernel, &tk, row));
            }
        }

        // Extreme `1e19` magnitudes route through super-children without overflow.
        let dim = 4;
        let kernel = VectorKernel::new(dim, Metric::L2, [0x42; 32]).unwrap();
        let super_centers: Vec<f32> = vec![
            1.0e19, 0.0, 0.0, 0.0, // bucket 0
            -1.0e19, 0.0, 0.0, 0.0, // bucket 1
        ];
        let flat_centers: Vec<f32> = vec![
            1.0e19, 1.0e18, 0.0, 0.0, // center 0 (bucket 0)
            1.0e19, -1.0e18, 0.0, 0.0, // center 1 (bucket 0)
            -1.0e19, 1.0e18, 0.0, 0.0, // center 2 (bucket 1)
            -1.0e19, -1.0e18, 0.0, 0.0, // center 3 (bucket 1)
        ];
        let mut flat_vecs = Vec::new();
        for c in 0..4 {
            let base = &flat_centers[c * dim..(c + 1) * dim];
            for j in 0..9 {
                let jitter = (j as f32 - 4.0) * 1.0e16;
                flat_vecs.extend_from_slice(&[base[0], base[1] + jitter, base[2], base[3]]);
            }
        }
        let packed_centers = PackedI8Centers::from_flat_f32(dim, &flat_centers).unwrap();
        let packed_super = PackedI8Centers::from_flat_f32(dim, &super_centers).unwrap();
        let children =
            assign_super_children(&kernel, &packed_centers, &packed_super, &|| Ok(())).unwrap();
        assert_eq!(children.len(), 2);
        assert!(children.iter().all(|list| list.len() == 4));
        let plan = heavy_plan(packed_centers, packed_super, children);
        let mut scratch = RouteScratch::new(dim).unwrap();
        for (i, row) in flat_vecs.chunks_exact(dim).enumerate() {
            let shard = plan
                .route_heavy_one(&kernel, 0, row, b"test", &mut scratch)
                .unwrap();
            assert_eq!(shard, (i / 9) as u32);
        }
    }

    #[test]
    fn light_tree_key_bounds_partition_row_weighted_and_route_contiguously() {
        let tk = |s: &'static [u8]| Bytes::from_static(s);
        // Zero desired light shards -> no light pool.
        assert_eq!(
            compute_light_tree_key_bounds(&[(tk(b"a"), 10), (tk(b"b"), 10)], 0, usize::MAX),
            (Vec::new(), 0)
        );
        // Empty or single sampled light tree -> one unbounded light shard.
        assert_eq!(
            compute_light_tree_key_bounds(&[], 4, usize::MAX),
            (Vec::new(), 1)
        );
        assert_eq!(
            compute_light_tree_key_bounds(&[(tk(b"a"), 100)], 4, usize::MAX),
            (Vec::new(), 1)
        );
        // Uniform row weights split evenly.
        assert_eq!(
            compute_light_tree_key_bounds(
                &[
                    (tk(b"a"), 100),
                    (tk(b"b"), 100),
                    (tk(b"c"), 100),
                    (tk(b"d"), 100),
                ],
                2,
                usize::MAX,
            ),
            (vec![tk(b"c")], 2)
        );
        // Dominant leading tree avoids leaving shard 0 empty.
        assert_eq!(
            compute_light_tree_key_bounds(&[(tk(b"a"), 900), (tk(b"b"), 100)], 2, usize::MAX),
            (vec![tk(b"b")], 2)
        );
        // Dominant middle tree isolates itself cleanly across three shards.
        assert_eq!(
            compute_light_tree_key_bounds(
                &[(tk(b"a"), 100), (tk(b"b"), 800), (tk(b"c"), 100)],
                3,
                usize::MAX,
            ),
            (vec![tk(b"b"), tk(b"c")], 3)
        );

        // End-to-end `build_from_sample` with one heavy tree (`"t-0200"`) sitting strictly
        // inside a multi-shard light pool: bounds stay strictly ascending, exclude the heavy
        // key, match `light_shard_count - 1`, and route unseen light keys monotonically.
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![
                crate::api::FieldSchema::new("tenant", DataType::String).unwrap(),
            ])
            .unwrap()
            .with_tree_key_fields(vec![crate::api::FieldId(0)])
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let manifest = building_manifest(config, 7);
        let mut records = Vec::new();
        let mut next_id = 0_u32;
        for i in 0..400_u32 {
            let name = format!("t-{i:04}");
            records.push(
                Record::new(
                    Bytes::copy_from_slice(&next_id.to_be_bytes()),
                    vec![i as f32, 1.0],
                    vec![Value::string(name).unwrap()],
                )
                .unwrap(),
            );
            next_id += 1;
        }
        // Heavy tree `"t-0200"` with 200 extra rows so it splits into >= 2 heavy shards.
        for j in 0..200_u32 {
            records.push(
                Record::new(
                    Bytes::copy_from_slice(&next_id.to_be_bytes()),
                    vec![(j % 17) as f32, (j / 17) as f32],
                    vec![Value::string("t-0200").unwrap()],
                )
                .unwrap(),
            );
            next_id += 1;
        }
        // Tight worker memory forces target_shard_rows = min_shard_rows = 64 -> multiple light
        // shards and one heavy tree.
        let (plan, fp) = ShardPlan::build_from_sample(
            records.into_iter().map(Ok),
            Some(next_id as u64),
            &manifest,
            1_024,
            24 * 1024,
            2,
            FootprintMode::Skip,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(fp.seen, next_id as u64);
        assert_eq!(plan.heavy_trees.len(), 1);
        let pool = plan.light_pool.as_ref().expect("light pool");
        assert!(pool.shard_count() >= 2);
        assert!(pool.splitters().windows(2).all(|w| w[0] < w[1]));
        let heavy_tk = plan.heavy_trees[0].tree_key.as_bytes();
        assert!(pool.splitters().iter().all(|b| b.as_ref() != heavy_tk));
        // Unseen light keys route monotonically in Tree Key order across all light shards.
        let mut prev_shard = pool.shard_start;
        for probe in [
            "t-0000-a", "t-0050-z", "t-0199-z", "t-0200-z", "t-0399-z", "z-unseen",
        ] {
            let key =
                TreeKey::encode(&[DataType::String], &[Value::string(probe).unwrap()]).unwrap();
            let shard = plan.route_light_shard(&key).unwrap();
            assert!(shard >= prev_shard && shard < plan.total_shards);
            prev_shard = shard;
        }

        // More than `MAX_TOTAL_SHARDS / 2` heavy candidates force `allocate_shard_budgets`
        // to demote the smallest heavy candidates back into the light pool.
        let total_candidates = (MAX_TOTAL_SHARDS / 2) + 20;
        let mut heavy = Vec::with_capacity(total_candidates);
        let mut sampled_tree_counts = Vec::with_capacity(total_candidates);
        let mut total_items = 0_u64;
        for i in 0..total_candidates {
            let tk = TreeKey::encode(&[DataType::I64], &[Value::I64(i as i64)]).unwrap();
            let tk_bytes = tk.to_bytes();
            // Make the last 24 candidates smallest so they are demoted, with varied weights so
            // multiple demoted candidates are split across light shards.
            let est_rows = if i + 24 >= total_candidates {
                1_000 + ((i % 7) as u64) * 50
            } else {
                100_000 + (i as u64)
            };
            total_items += est_rows;
            sampled_tree_counts.push((tk_bytes, (est_rows / 10) as usize));
            heavy.push(HeavyCandidate {
                tree_key: tk,
                samples: (),
                est_rows,
                shards: 2,
            });
        }
        let all_sampled = sampled_tree_counts.clone();
        let (bounds, light_shards) = allocate_light_pool(
            &mut heavy,
            sampled_tree_counts,
            total_items,
            2_000,
            true,
            usize::MAX,
        );
        let heavy_shards: usize = heavy.iter().map(|h| h.shards).sum();
        assert!(heavy.len() < total_candidates);
        assert!(heavy_shards + light_shards as usize <= MAX_TOTAL_SHARDS);
        assert!(
            light_shards >= 2,
            "demoted candidates must split across light shards, got {light_shards}"
        );
        assert_eq!(bounds.len() + 1, light_shards as usize);
        assert!(bounds.windows(2).all(|w| w[0] < w[1]));
        // Every splitter belongs to a demoted candidate, never a surviving heavy tree.
        for bound in &bounds {
            assert!(
                heavy
                    .binary_search_by(|h| h.tree_key.as_bytes().cmp(bound.as_ref()))
                    .is_err()
            );
            assert!(
                all_sampled
                    .binary_search_by(|(tk, _)| tk.as_ref().cmp(bound.as_ref()))
                    .is_ok()
            );
        }

        // Skewed heavy contention preserves a giant tree's proportional share alongside the light
        // pool while keeping total shards within `MAX_TOTAL_SHARDS`.
        let mut skewed_heavy: Vec<HeavyCandidate<()>> = Vec::with_capacity(35_001);
        skewed_heavy.push(HeavyCandidate {
            tree_key: TreeKey::encode(&[DataType::I64], &[Value::I64(0)]).unwrap(),
            samples: (),
            est_rows: 1_000_000_000,
            shards: 50_000,
        });
        for i in 1..=35_000_i64 {
            skewed_heavy.push(HeavyCandidate {
                tree_key: TreeKey::encode(&[DataType::I64], &[Value::I64(i)]).unwrap(),
                samples: (),
                est_rows: 25_000,
                shards: 2,
            });
        }
        let skewed_light =
            allocate_shard_budgets(&mut skewed_heavy, 100_000, 2_000_000_000, 20_000, true);
        let giant = skewed_heavy
            .iter()
            .find(|h| h.est_rows == 1_000_000_000)
            .unwrap();
        let skewed_heavy_sum: usize = skewed_heavy.iter().map(|h| h.shards).sum();
        assert!(giant.shards >= 30_000 && skewed_light >= 30_000);
        assert!(skewed_heavy_sum + skewed_light <= MAX_TOTAL_SHARDS);

        // Skewed 90%-dominant light tree under a tight splitter budget fits `max_splitter_bytes`
        // via `allocate_light_pool` without over-collapsing the tail.
        let mut skewed_light_counts: Vec<(Bytes, usize)> = Vec::with_capacity(1_001);
        skewed_light_counts.push((Bytes::from(vec![b'a'; 100]), 9_000));
        for i in 0..1_000_u32 {
            let mut key = vec![b'b'; 100];
            key[1..5].copy_from_slice(&i.to_be_bytes());
            skewed_light_counts.push((Bytes::from(key), 1));
        }
        let skew_budget = 60 * splitter_entry_bytes(100);
        let mut no_heavy: Vec<HeavyCandidate<()>> = Vec::new();
        let (skew_bounds, skew_shards) = allocate_light_pool(
            &mut no_heavy,
            skewed_light_counts,
            10_000_000,
            10_000,
            true,
            skew_budget,
        );
        assert!((55..=60).contains(&skew_bounds.len()));
        assert_eq!(skew_shards as usize, skew_bounds.len() + 1);

        // Variable-length light keys strictly respect `max_splitter_bytes`.
        let mut var_counts: Vec<(Bytes, usize)> = Vec::with_capacity(500);
        for i in 0..400_u32 {
            var_counts.push((Bytes::from(format!("a-{i:04}")), 1));
        }
        for i in 0..100_u32 {
            let mut key = vec![b'b'; 4096];
            key[1..5].copy_from_slice(&i.to_be_bytes());
            var_counts.push((Bytes::from(key), 100));
        }
        let budget = 24 * 1024;
        let (capped_bounds, capped_shards) =
            allocate_light_pool(&mut no_heavy, var_counts, 1_000_000, 10_000, true, budget);
        let actual_bytes: usize = capped_bounds
            .iter()
            .map(|b| splitter_entry_bytes(b.len()))
            .sum();
        assert!(actual_bytes <= budget);
        assert!((2..=8).contains(&capped_shards));
        assert_eq!(capped_bounds.len() + 1, capped_shards as usize);
    }

    #[test]
    fn light_pool_validates_bounds_disjointness_and_manifest() {
        use crate::api::{FieldId, FieldSchema};
        use crate::storage::test_support::test_manifest;

        let b_a = Bytes::from_static(b"a");
        let b_b = Bytes::from_static(b"b");
        let huge = Bytes::from(vec![b'x'; MAX_TREE_KEY_BYTES + 1]);

        assert_eq!(
            LightPool::new(MAX_TOTAL_SHARDS as u32, Vec::new())
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        for bad in [
            vec![Bytes::new(), b_b.clone()],
            vec![b_a.clone(), huge],
            vec![b_b.clone(), b_a.clone()],
            vec![b_a.clone(), b_a.clone()],
        ] {
            assert_eq!(
                LightPool::new(0, bad).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        let pool = LightPool::new(0, vec![b_a.clone(), b_b.clone()]).unwrap();
        assert!(pool.is_disjoint_from([&b"0"[..], &b"ab"[..], &b"z"[..]]));
        assert!(!pool.is_disjoint_from([&b"0"[..], &b"b"[..], &b"z"[..]]));

        let zero_manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [1; 32]);
        let multi_manifest = test_manifest(
            1,
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_fields(vec![FieldSchema::new("t", DataType::String).unwrap()])
                .unwrap()
                .with_tree_key_fields(vec![FieldId(0)])
                .unwrap(),
            [1; 32],
        );
        let single = LightPool::new(0, Vec::new()).unwrap();
        for (p, m, has_heavy) in [
            (Some(&pool), &zero_manifest, false),
            (Some(&single), &zero_manifest, true),
            (None, &multi_manifest, true),
            (Some(&pool), &multi_manifest, false),
        ] {
            assert_eq!(
                LightPool::validate_for_manifest(p, m, has_heavy)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn route_heavy_one_respects_clustering_metric_tie_breaks_and_super_dedup() {
        // 1. InnerProduct must route by L2 clustering geometry (norm shells), NOT `-dot`.
        //    Center 0 = [1, 0, 0, 0], Center 1 = [10, 0, 0, 0]. A query at [1.1, 0, 0, 0]
        //    has a larger inner product with Center 1, but is closer in L2 to Center 0.
        let ip_manifest = building_manifest(IndexConfig::new(4, Metric::InnerProduct).unwrap(), 13);
        let ip_kernel = ip_manifest.vector_kernel().unwrap();
        let ip_centers =
            PackedI8Centers::from_flat_f32(4, &[1.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]).unwrap();
        let ip_plan = heavy_plan(ip_centers, PackedI8Centers::empty(4), Vec::new());
        let mut scratch = RouteScratch::new(4).unwrap();
        let ip_queries = [[1.1, 0.0, 0.0, 0.0], [9.5, 0.0, 0.0, 0.0], [0.0; 4]];
        let out: Vec<u32> = ip_queries
            .iter()
            .map(|q| {
                ip_plan
                    .route_heavy_one(ip_kernel, 0, q, b"test", &mut scratch)
                    .unwrap()
            })
            .collect();
        assert_eq!(out, [0, 1, 0]);

        // 2. Cosine routes by `-dot`, and duplicate centers tie-break to lowest shard index.
        let cos_manifest = building_manifest(IndexConfig::new(4, Metric::Cosine).unwrap(), 17);
        let cos_kernel = cos_manifest.vector_kernel().unwrap();
        let cos_centers = PackedI8Centers::from_flat_f32(
            4,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
        .unwrap();
        let cos_plan = heavy_plan(cos_centers, PackedI8Centers::empty(4), Vec::new());
        let cos_queries = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        let cos_out: Vec<u32> = cos_queries
            .iter()
            .map(|q| {
                cos_plan
                    .route_heavy_one(cos_kernel, 0, q, b"test", &mut scratch)
                    .unwrap()
            })
            .collect();
        assert_eq!(cos_out, [0, 2]);

        // 3. Super-index routing with overlapping sorted candidate lists matches exhaustive
        //    scoring over their union and breaks ties by lowest center index.
        let l2_manifest = building_manifest(IndexConfig::new(4, Metric::L2).unwrap(), 19);
        let l2_kernel = l2_manifest.vector_kernel().unwrap();
        let centers_f32 = vec![
            0.0, 0.0, 0.0, 0.0, // 0
            1.0, 0.0, 0.0, 0.0, // 1
            1.0, 0.0, 0.0, 0.0, // 2 (duplicate of 1)
            10.0, 0.0, 0.0, 0.0, // 3
        ];
        let centers = PackedI8Centers::from_flat_f32(4, &centers_f32).unwrap();
        let super_centers =
            PackedI8Centers::from_flat_f32(4, &[0.5, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0]).unwrap();
        let super_children = vec![vec![0, 1, 2], vec![1, 2, 3]];
        let super_plan = heavy_plan(centers, super_centers, super_children);
        let super_queries = [
            [0.1, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [9.8, 0.0, 0.0, 0.0],
        ];
        let super_out: Vec<u32> = super_queries
            .iter()
            .map(|q| {
                super_plan
                    .route_heavy_one(l2_kernel, 0, q, b"test", &mut scratch)
                    .unwrap()
            })
            .collect();
        assert_eq!(super_out, [0, 1, 3]);

        // 4. `merge_sorted_dedup` produces a strictly ascending union.
        let mut merged = Vec::new();
        merge_sorted_dedup(&[0, 2, 5, 8], &[1, 2, 5, 9], &mut merged);
        assert_eq!(merged, vec![0, 1, 2, 5, 8, 9]);
    }

    /// `estimated_items = None` must match `Some(N)` byte-for-byte on full datasets across
    /// both default `sample_items` and small `sample_items` across the `div_ceil` shard-jump
    /// boundary (`N = 16,385`), and underestimated `Some(est < seen)` must match `Some(N)` via
    /// threshold admission.
    #[test]
    fn build_from_sample_unknown_estimate_matches_exact_estimate_and_tolerates_underestimate() {
        use crate::storage::test_support::test_manifest;

        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(4, 16)
            .unwrap();
        let manifest = test_manifest(1, config, [5; 32]);
        let n = 16_385_u32;
        let records: Vec<Record> = (0..n)
            .map(|i| {
                let x = (i.wrapping_mul(2_654_435_761) % 10_007) as f32;
                let y = (i.wrapping_mul(40_503) % 9_973) as f32;
                Record::new(Bytes::copy_from_slice(&i.to_be_bytes()), vec![x, y], vec![]).unwrap()
            })
            .collect();

        let build_plan = |est: Option<u64>| {
            ShardPlan::build_from_sample(
                records.iter().cloned().map(Ok),
                est,
                &manifest,
                16,
                64 << 20,
                2,
                FootprintMode::Skip,
                &|| Ok(()),
            )
            .unwrap()
        };
        let (plan_exact, fp_exact) = build_plan(Some(u64::from(n)));
        assert_eq!(fp_exact.seen, u64::from(n));

        // `None` and underestimated `Some(est < seen)` (including `Some(0)`) match `Some(N)`
        // byte-identically on the full stream.
        for est in [None, Some(0_u64), Some(5), Some(100)] {
            let (plan, fp) = build_plan(est);
            assert_eq!(fp.seen, u64::from(n));
            assert_eq!(plan.total_shards, plan_exact.total_shards);
            assert_eq!(plan.id_bounds, plan_exact.id_bounds);
            assert_eq!(plan.heavy_trees.len(), plan_exact.heavy_trees.len());
            for (a, b) in plan.heavy_trees.iter().zip(&plan_exact.heavy_trees) {
                assert_eq!(a.shard_count, b.shard_count);
                assert_eq!(a.centers.scales, b.centers.scales);
                assert_eq!(a.centers.code_norms, b.centers.code_norms);
                assert_eq!(a.centers.codes, b.centers.codes);
            }
        }
    }

    /// Zero-Tree-Key `sample_cap_for` scales with `three_level_shard_rows` at 1B instead of
    /// over-buffering for `base_target_shard_rows = 16,384`, keeping 1B single-tree sampling
    /// within `4 GiB` worker memory (`~393k` rows = `~1.26 GiB`).
    #[test]
    fn zero_tree_key_sample_cap_tracks_three_level_shard_target() {
        let gib = 1_usize << 30;
        let cfg = IndexConfig::new(768, Metric::Cosine).unwrap();
        let s_8g = ShardSizing::new(&cfg, 8 * gib).unwrap();
        let cap_8g = s_8g.sample_cap_for(1_000_000_000, 1_024, &cfg);
        assert_eq!(cap_8g, 3_072 * SHARD_PLAN_SAMPLES_PER_SHARD);
        assert!(cap_8g * s_8g.row_bytes < 2 * gib);

        let s_4g = ShardSizing::new(&cfg, 4 * gib).unwrap();
        let cap_4g = s_4g.sample_cap_for(1_000_000_000, 1_024, &cfg);
        assert_eq!(cap_4g, 3_072 * SHARD_PLAN_SAMPLES_PER_SHARD);
        assert!(cap_4g <= s_4g.mem_sample_cap);
    }

    /// A heavy tree can retain more samples than it trains on. When vectors follow Record ID
    /// order, training must still see the whole ID range, or every row past the covered part
    /// piles into one shard.
    #[test]
    fn thinned_heavy_tree_training_balances_id_ordered_vectors() {
        let manifest = building_manifest(IndexConfig::new(2, Metric::L2).unwrap(), 7);
        let kernel = manifest.vector_kernel().unwrap();
        let (retained, train_cap, shards) = (1_920_usize, 1_024, 8_u32);
        let rows: Vec<f32> = (0..retained).flat_map(|i| [i as f32, 0.0]).collect();
        let slots: Vec<usize> = (0..retained).collect();
        let heavy = train_ready_heavy_tree(
            kernel,
            TreeKey::encode(&[], &[]).unwrap(),
            0,
            shards,
            &rows,
            &slots,
            train_cap,
            2,
            &|| Ok(()),
        )
        .unwrap();
        let plan = ShardPlan {
            heavy_trees: vec![heavy],
            total_shards: shards,
            ..ShardPlan::default()
        };

        let mut scratch = RouteScratch::new(2).unwrap();
        let mut counts = vec![0_usize; shards as usize];
        for (i, row) in rows.as_chunks::<2>().0.iter().enumerate() {
            let shard = plan
                .route_heavy_one(kernel, 0, row, &i.to_be_bytes(), &mut scratch)
                .unwrap();
            counts[shard as usize] += 1;
        }
        let mean = retained / shards as usize;
        assert!(
            counts.iter().all(|&count| count <= 2 * mean),
            "mean {mean}, shards {counts:?}"
        );
    }

    /// Post-`i8` collapse/overload salting splits 100% exact duplicates, 50% exact duplicates,
    /// and 50% epsilon-near duplicates (`< 1/127` collapsing to one `i8` code) evenly across
    /// shards, and `compute_shard_remap` coalesces underfull salted siblings with each other first.
    #[test]
    fn salted_i8_centers_handle_exact_and_near_duplicate_spikes_and_remap() {
        let dim = 8_usize;
        let manifest = building_manifest(IndexConfig::new(dim, Metric::L2).unwrap(), 23);
        let kernel = manifest.vector_kernel().unwrap();

        let n = 1_024_usize;
        let k = 16_usize;
        let ids: Vec<[u8; 8]> = (0..n as u64).map(u64::to_be_bytes).collect();
        let mut scratch = RouteScratch::new(dim).unwrap();
        let mut route_counts = |trained: TrainedHeavyCenters, rows: &[f32]| -> Vec<usize> {
            let plan = ShardPlan {
                id_bounds: vec![Bytes::from_static(b"m")],
                heavy_trees: vec![HeavyTreePlan {
                    tree_key: TreeKey::encode(&[], &[]).unwrap(),
                    shard_start: 0,
                    shard_count: k as u32,
                    centers: trained.centers,
                    shard_offsets: trained.shard_offsets,
                    super_centers: trained.super_centers,
                    super_children: trained.super_children,
                }],
                light_pool: None,
                total_shards: k as u32,
            };
            let mut counts = vec![0_usize; k];
            for (i, row) in rows.chunks_exact(dim).enumerate() {
                counts[plan
                    .route_heavy_one(kernel, 0, row, &ids[i], &mut scratch)
                    .unwrap() as usize] += 1;
            }
            counts
        };

        // 1. 100% exact duplicates collapse to 1 `i8` center with `span == k` and scatter evenly.
        let all_zero = vec![0.0_f32; n * dim];
        let trained =
            train_and_finalize_heavy_tree(kernel, &all_zero, k, 8, 2, &|| Ok(())).unwrap();
        assert_eq!(trained.centers.len(), 1);
        assert_eq!(trained.shard_offsets, vec![0, k as u32]);
        assert!(trained.super_centers.is_empty() && trained.super_children.is_empty());
        let counts = route_counts(trained, &all_zero);
        assert!(counts.iter().all(|c| (32..=128).contains(c)), "{counts:?}");

        // 2-3. 50% exact duplicates and 50% near-duplicates (`1e-5` tangential) both stay balanced.
        let mut mixed = Vec::with_capacity(n * dim);
        let mut near_dup = Vec::with_capacity(n * dim);
        for i in 0..n {
            if i < n / 2 {
                mixed.extend(std::iter::repeat_n(0.0_f32, dim));
                let eps = ((i % 73) as f32) * 1e-5;
                near_dup.push(100.0);
                near_dup.extend(std::iter::repeat_n(eps, dim - 1));
            } else {
                for d in 0..dim {
                    mixed.push((((i * 2654435761 + d * 40503) % 1000) as f32) - 500.0);
                    near_dup.push((((i * 1103515245 + d * 12345) % 1000) as f32) - 500.0);
                }
            }
        }
        for (label, rows) in [("skewed", &mixed), ("near-dup", &near_dup)] {
            let t = train_and_finalize_heavy_tree(kernel, rows, k, 8, 2, &|| Ok(())).unwrap();
            assert!(!t.shard_offsets.is_empty());
            assert_eq!(*t.shard_offsets.last().unwrap(), k as u32);
            let c = route_counts(t, rows);
            assert!(
                *c.iter().max().unwrap() <= (n / k) * 3,
                "{label} counts={c:?}"
            );
        }

        // 4. `compute_shard_remap` merges an underfull salted shard into its same-center sibling
        //    even when a distant center has a lower shard index.
        let remap_centers = PackedI8Centers::from_flat_f32(
            4,
            &[
                100.0, 0.0, 0.0, 0.0, // center 0 -> shard 0
                0.0, 0.0, 0.0, 0.0, // center 1 -> shards 1, 2 (salted span = 2)
            ],
        )
        .unwrap();
        let remap_plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 3,
                centers: remap_centers,
                shard_offsets: vec![0, 1, 3],
                super_centers: PackedI8Centers::empty(4),
                super_children: Vec::new(),
            }],
            light_pool: None,
            total_shards: 3,
        };
        // Shard 1 (center 1) is under `min_leaf = 10` and must coalesce into sibling shard 2
        // (same center 1), NOT shard 0 (center 0).
        let remap = compute_shard_remap(
            building_manifest(IndexConfig::new(4, Metric::L2).unwrap(), 29)
                .vector_kernel()
                .unwrap(),
            &remap_plan,
            &[50, 3, 50],
            10,
            64,
            4,
            10_000,
        );
        assert_eq!(remap, vec![0, 2, 2]);

        // Many underfull salted siblings of the same center pack into balanced `~[floor, 2*floor)`
        // groups (lightest-sibling-first) rather than piling into a single shard.
        let pack_centers = PackedI8Centers::from_flat_f32(4, &[0.0, 0.0, 0.0, 0.0]).unwrap();
        let pack_plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 10,
                centers: pack_centers,
                shard_offsets: vec![0, 10],
                super_centers: PackedI8Centers::empty(4),
                super_children: Vec::new(),
            }],
            light_pool: None,
            total_shards: 10,
        };
        let pack_remap = compute_shard_remap(
            building_manifest(IndexConfig::new(4, Metric::L2).unwrap(), 29)
                .vector_kernel()
                .unwrap(),
            &pack_plan,
            &[13; 10],
            30,
            64,
            4,
            10_000,
        );
        let mut packed_totals = [0_u64; 10];
        for &dst in &pack_remap {
            packed_totals[dst as usize] += 13;
        }
        let surviving: Vec<u64> = packed_totals.into_iter().filter(|&c| c > 0).collect();
        assert!(
            surviving.len() >= 3,
            "expected balanced groups, got {surviving:?}"
        );
        assert!(
            surviving.iter().all(|&c| (30..=65).contains(&c)),
            "expected each surviving salted group in 30..=65, got {surviving:?}"
        );

        // 5. All-overloaded clusters (`!has_normal_rows`) whose rounded proportional shares fall
        //    below `k_budget` still allocate exact spans summing to `k_budget` (regression for
        //    under-allocation Corruption on 4x544 / k=17 and [433,433,434] / k=13).
        for &(k_case, cluster_sizes) in &[
            (17_usize, &[544_usize, 544, 544, 544][..]),
            (13_usize, &[433_usize, 433, 434][..]),
        ] {
            let mut multi_spike = Vec::new();
            for (ci, &ct) in cluster_sizes.iter().enumerate() {
                let mut v = vec![0.0_f32; dim];
                v[ci % dim] = ((ci + 1) as f32) * 1000.0;
                for _ in 0..ct {
                    multi_spike.extend_from_slice(&v);
                }
            }
            let tr = train_and_finalize_heavy_tree(kernel, &multi_spike, k_case, 8, 2, &|| Ok(()))
                .unwrap();
            assert_eq!(tr.centers.len(), cluster_sizes.len());
            assert_eq!(tr.shard_offsets.len(), cluster_sizes.len() + 1);
            assert_eq!(*tr.shard_offsets.last().unwrap(), k_case as u32);
        }

        // 6. Large duplicate spike at high `k` (`k = 4_096`) finishes rapidly without `O(N * K * D)`
        //    flat K-means blowup, and `allocate_spans` handles `65,536` skewed shards in O(K log K).
        let big_k = 4_096_usize;
        let big_n = 8_192_usize;
        let mut spike_half = Vec::with_capacity(big_n * dim);
        for i in 0..big_n {
            if i < big_n / 2 {
                spike_half.extend(std::iter::repeat_n(0.0_f32, dim));
            } else {
                for d in 0..dim {
                    spike_half.push(((i * 2654435761 + d * 40503) % 1000) as f32 - 500.0);
                }
            }
        }
        let big_tr =
            train_and_finalize_heavy_tree(kernel, &spike_half, big_k, 4, 2, &|| Ok(())).unwrap();
        assert!(!big_tr.shard_offsets.is_empty());
        assert_eq!(*big_tr.shard_offsets.last().unwrap(), big_k as u32);

        // 85% exact duplicates + 15% distinct rows (`n <= k` after Boyer-Moore peel with
        // `rest_n = 300 > 64`): completes in `O(n * dim)` with exact total shard span.
        let peel_n = 2_000_usize;
        let peel_k = 512_usize;
        let mut peel_vecs = Vec::with_capacity(peel_n * dim);
        for i in 0..peel_n {
            if i < 1_700 {
                peel_vecs.extend(std::iter::repeat_n(0.0_f32, dim));
            } else {
                for d in 0..dim {
                    peel_vecs.push(((i * 1103515245 + d * 12345) % 997) as f32 - 498.0);
                }
            }
        }
        let peel_tr =
            train_and_finalize_heavy_tree(kernel, &peel_vecs, peel_k, 4, 2, &|| Ok(())).unwrap();
        assert!(!peel_tr.shard_offsets.is_empty());
        assert_eq!(*peel_tr.shard_offsets.last().unwrap(), peel_k as u32);

        let mut skewed_counts = vec![1_usize; 32_768];
        skewed_counts[0] = 1_000_000;
        skewed_counts[1] = 500_000;
        let spans_65k = allocate_spans(&skewed_counts, MAX_TOTAL_SHARDS);
        assert_eq!(spans_65k.len(), 32_768);
        assert_eq!(
            spans_65k.iter().map(|&s| s as usize).sum::<usize>(),
            MAX_TOTAL_SHARDS
        );
        assert!(spans_65k[0] > spans_65k[1] && spans_65k[1] > spans_65k[2]);
    }

    #[test]
    fn compute_shard_remap_matches_naive_reference_and_uses_super_index() {
        fn naive_remap(
            kernel: &VectorKernel,
            heavy: &HeavyTreePlan,
            counts: &[u64],
            floor: u64,
        ) -> Vec<u32> {
            let start = heavy.shard_start as usize;
            let n = heavy.shard_count as usize;
            let mut active = counts[start..start + n].to_vec();
            let mut remap: Vec<u32> = (0..counts.len() as u32).collect();
            let l2 = matches!(kernel.clustering_metric(), Metric::L2);
            let dot_kernel = CentroidDot::detect();
            let codes = heavy.centers.codes();
            let scales = heavy.centers.scales();
            let norm_sqs = heavy.centers.norm_sqs();
            let mut center_of = vec![0_usize; n];
            for c in 0..heavy.centers.len() {
                let (cs, span) = heavy.center_span(c);
                for slot in &mut center_of[cs as usize..(cs + span) as usize] {
                    *slot = c;
                }
            }
            let mut dots = vec![0_i32; heavy.centers.len()];
            while let Some(under) = active.iter().position(|&c| c > 0 && c < floor) {
                let origin_c = center_of[under];
                let best_sibling = active
                    .iter()
                    .enumerate()
                    .filter(|&(other, &c)| other != under && c > 0 && center_of[other] == origin_c)
                    .min_by_key(|&(other, &c)| (c, other))
                    .map(|(other, _)| other);
                let best_target = if let Some(s) = best_sibling {
                    Some(s)
                } else {
                    let origin = heavy.centers.code_ref(origin_c);
                    dot_kernel.dot_i8_ref_batch(origin, codes, &mut dots);
                    let mut best = None;
                    let mut best_d = f64::INFINITY;
                    for (other, &c) in active.iter().enumerate() {
                        if other == under || c == 0 {
                            continue;
                        }
                        let oc = center_of[other];
                        let d = CentroidDot::argmin_score_with_scales(
                            l2,
                            origin.scale,
                            scales[oc],
                            norm_sqs[oc],
                            dots[oc],
                        );
                        if best.is_none() || compare_finite(d, best_d).is_lt() {
                            best_d = d;
                            best = Some(other);
                        }
                    }
                    best
                };
                let Some(target) = best_target else {
                    break;
                };
                active[target] += active[under];
                active[under] = 0;
                let src = (start + under) as u32;
                let dst = (start + target) as u32;
                for e in &mut remap[start..start + n] {
                    if *e == src {
                        *e = dst;
                    }
                }
            }
            remap
        }

        // 1. Exact parity against naive reference across salted spans, chained merges,
        //    initially-empty shards, and both L2 and Cosine metrics.
        for metric in [Metric::L2, Metric::Cosine] {
            let dim = 8_usize;
            let manifest = building_manifest(IndexConfig::new(dim, metric).unwrap(), 31);
            let kernel = manifest.vector_kernel().unwrap();
            let mut flat = Vec::new();
            for c in 0..12_usize {
                for d in 0..dim {
                    flat.push((((c * 37 + d * 19) % 23) as f32) - 11.0);
                }
            }
            let centers = PackedI8Centers::from_flat_f32(dim, &flat).unwrap();
            // Mixed salted spans (`1, 3, 1, 4, 2, 1, ...`) summing to 20 shards.
            let offsets = vec![0, 1, 4, 5, 9, 11, 12, 14, 15, 16, 18, 19, 20];
            let heavy = HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 20,
                centers,
                shard_offsets: offsets,
                super_centers: PackedI8Centers::empty(dim),
                super_children: Vec::new(),
            };
            let counts = vec![
                0, 4, 3, 5, // c0 empty, c1 all underfull -> cross-center merge
                2, 7, 0, 8, 9, // c2 underfull, c3 salted w/ empty
                6, 6, 40, // c4 salted packs to 12 (< floor 20) -> merges out, c5 full
                5, 19, 0, 3, // c6 salted packs to 24 (>= floor), c7 empty, c8 underfull
                1, 1, 2, 50, // c9..c11 chain merges into full c11
            ];
            let plan = ShardPlan {
                id_bounds: vec![Bytes::from_static(b"m")],
                heavy_trees: vec![heavy.clone()],
                light_pool: None,
                total_shards: 20,
            };
            let got = compute_shard_remap(kernel, &plan, &counts, 20, 64, 4, 100_000);
            let expected = naive_remap(kernel, &heavy, &counts, 20);
            assert_eq!(got, expected, "parity mismatch for {metric:?}");
        }

        // 2. Large `super_centers`-indexed heavy tree (`K = 512`, all shards underfull):
        //    deterministic, idempotent, conserves all rows, and leaves every surviving shard >= floor.
        let dim = 16_usize;
        let k = 512_usize;
        let manifest = building_manifest(IndexConfig::new(dim, Metric::L2).unwrap(), 37);
        let kernel = manifest.vector_kernel().unwrap();
        let mut flat = Vec::with_capacity(k * dim);
        for i in 0..k {
            for d in 0..dim {
                flat.push((((i * 2654435761 + d * 40503) % 1000) as f32) / 100.0 - 5.0);
            }
        }
        let centers = PackedI8Centers::from_flat_f32(dim, &flat).unwrap();
        let (super_centers, super_children) =
            build_super_index(kernel, &centers, &flat, 2, &|| Ok(())).unwrap();
        assert!(!super_centers.is_empty());
        let plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: k as u32,
                centers,
                shard_offsets: Vec::new(),
                super_centers,
                super_children,
            }],
            light_pool: None,
            total_shards: k as u32,
        };
        let counts: Vec<u64> = (0..k).map(|i| ((i % 7) + 1) as u64).collect();
        let floor = 30_u64;
        let remap_a = compute_shard_remap(kernel, &plan, &counts, floor, 64, 4, 1_000_000);
        let remap_b = compute_shard_remap(kernel, &plan, &counts, floor, 64, 4, 1_000_000);
        assert_eq!(
            remap_a, remap_b,
            "super-indexed remap must be deterministic"
        );

        let mut dst_rows = vec![0_u64; k];
        for (src, &dst) in remap_a.iter().enumerate() {
            let du = dst as usize;
            assert!(du < k);
            assert_eq!(remap_a[du], dst, "remap must be idempotent");
            dst_rows[du] += counts[src];
        }
        assert_eq!(
            dst_rows.iter().sum::<u64>(),
            counts.iter().sum::<u64>(),
            "remap must conserve total rows"
        );
        for (s, &r) in dst_rows.iter().enumerate() {
            if r > 0 {
                assert!(
                    r >= floor,
                    "surviving shard {s} has {r} rows < floor {floor}"
                );
            } else {
                assert_ne!(
                    remap_a[s], s as u32,
                    "non-empty source shard {s} must redirect to surviving destination"
                );
            }
        }
    }
}
