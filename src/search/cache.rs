//! Byte-bounded sharded cache of snapshot-validated, immutable Partition search
//! bodies, persisted Partition Synopses, and `Ready`-leaf canonical record
//! vectors.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Explicit graph-index reads can attach a restored graph sharing the Child
//! Entries (`Arc<InternalBody>`). Persisted Partition Synopses for non-draining
//! leaves are cached under [`PartitionKind::Synopsis`] and are never
//! synthesized from cached `LeafEntry`s (ADR 0010). Validated canonical `f32`
//! vectors from `Ready` leaves are cached under [`PartitionKind::Record`] keyed
//! by `(index, tree_key, partition, record_id)` and validated against the
//! leaf's monotonic `Ready` `cache_epoch`; `OpaquePayload` and filter fields
//! are never cached.
//!
//! An entry is reusable only when its kind and epoch match the snapshot Header.
//! Older cached epochs are reported as stale misses under the shard read lock
//! and superseded naturally by installation or S3-FIFO eviction; newer epochs
//! survive historical reads. Misses load and validate complete bodies in the
//! same transaction. Corrupt bodies are never cached; oversized entries are
//! served without installation.
//!
//! Concurrent misses may load independently. Cache warmth does not change
//! logical budget accounting. Foreground preparation may reuse committed
//! internal bodies; write transactions must never publish read-your-writes
//! bodies (ADR 0023).

pub(crate) mod graph;
mod leaf;

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{self, LogicalKey, MAX_RECORD_ID_BYTES, TreeKey};
#[cfg(test)]
use crate::storage::values::ChildEntry;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildDelta, IndexManifest, PartitionCentroid, PartitionHeader,
    PartitionSynopsis, ValueCodec, child_entry_digest_from_raw, child_entry_digest_u128,
    compute_child_digest, expect_child_entry,
};
use crate::storage::{LogicalRange, LogicalReader, LogicalScanCursor, ReadLogicalTxn};

use leaf::LeafBodyBuilder;
pub(crate) use leaf::{LeafBody, LeafColumn, LeafColumns, LeafColumnsBuilder};

/// One bounded page of a complete body scan.
///
/// A body is decoded page by page so one huge partition cannot force one
/// unbounded backend read; the decoded body itself is exactly what the cache
/// accounts and bounds.
const BODY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1024,
};

/// Number of cache-line-aligned shards partitioning `PartitionCache`.
const NUM_SHARDS: usize = 16;

/// Stack-allocated link buffer limit for multi-item shard grouping, avoiding
/// heap allocation for common search/rerank batch waves without inflating stack
/// frames when [`BODY_PREFETCH_BATCH`] is larger.
const INLINE_SHARD_BATCH: usize = 64;

/// Sentinel for an absent intrusive queue link, hash bucket chain, or free list
/// inside a shard arena.
const NONE_IDX: u32 = u32::MAX;

/// Sentinel for an absent item link during multi-item shard grouping.
const GROUP_NONE: usize = usize::MAX;

/// Minimum arena length before sparse-shard compaction runs (`live * 4 < arena.len()`).
const COMPACT_MIN_ARENA: usize = 256;

/// The small queue's divisor of the byte capacity.
const SMALL_QUEUE_DIVISOR: u64 = 10;

/// The maximum value of a slot's 2-bit S3-FIFO frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Maximum cache misses batched together in one lockstep `batch_scan` wave.
pub(super) const BODY_PREFETCH_BATCH: usize = 256;

/// Soft decoded-byte cap for multi-miss lockstep prefetch batches; a single
/// larger partition always makes progress on its own.
pub(super) const BODY_PREFETCH_MAX_BYTES: usize = 16 * 1024 * 1024;

/// The cached entry kind of a partition, derived from its Header level or
/// metadata role.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum PartitionKind {
    /// A level-one partition holding Leaf Entries.
    Leaf = 0,
    /// A partition above level one holding Child Entries (or an attached graph).
    Internal = 1,
    /// A persisted `PartitionSynopsis` for a non-draining leaf partition.
    Synopsis = 2,
    /// Validated canonical `f32` vector for one `VectorRecord` belonging to a
    /// `Ready` leaf epoch.
    Record = 3,
}

impl PartitionKind {
    /// All [`PartitionKind`] variants in discriminant order.
    pub(crate) const ALL: [Self; 4] = [Self::Leaf, Self::Internal, Self::Synopsis, Self::Record];

    /// Derives the body kind from the snapshot Header level; leaves are level
    /// one.
    #[must_use]
    pub(super) const fn from_level(level: u32) -> Self {
        if level == 1 {
            Self::Leaf
        } else {
            Self::Internal
        }
    }

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// Borrowed identity key for zero-allocation `PartitionCache` lookups.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct CacheKeyRef<'a> {
    index: LogicalIndexId,
    tree_key: &'a TreeKey,
    partition: PartitionKey,
    kind: PartitionKind,
    record_id: &'a [u8],
}

impl<'a> CacheKeyRef<'a> {
    /// Creates a borrowed cache key for a partition body or synopsis without
    /// cloning `tree_key`.
    #[must_use]
    pub(crate) const fn new(
        index: LogicalIndexId,
        tree_key: &'a TreeKey,
        partition: PartitionKey,
        kind: PartitionKind,
    ) -> Self {
        Self {
            index,
            tree_key,
            partition,
            kind,
            record_id: &[],
        }
    }

    /// Creates a borrowed cache key for a `Ready`-leaf record vector without
    /// cloning `tree_key` or `record_id`.
    #[must_use]
    pub(crate) const fn record(
        index: LogicalIndexId,
        tree_key: &'a TreeKey,
        partition: PartitionKey,
        record_id: &'a [u8],
    ) -> Self {
        Self {
            index,
            tree_key,
            partition,
            kind: PartitionKind::Record,
            record_id,
        }
    }

    /// Converts this borrowed key into an owned key when installing on a miss.
    #[must_use]
    pub(crate) fn to_owned(self) -> CacheKey {
        CacheKey {
            index: self.index,
            tree_key: self.tree_key.clone(),
            partition: self.partition,
            kind: self.kind,
            record_id: Bytes::copy_from_slice(self.record_id),
        }
    }

    /// Computes the fast XXH3-64 hash of this borrowed key.
    #[inline]
    fn hash_u64(self) -> u64 {
        hash_cache_key(
            self.index,
            self.tree_key.as_bytes(),
            self.partition,
            self.kind,
            self.record_id,
        )
    }
}

/// The identity of one cached partition artifact: one partition of one tree of
/// one Logical Index, discriminated by [`PartitionKind`] (plus `record_id` for
/// [`PartitionKind::Record`]).
///
/// The kind is part of the key, so a partition whose level changed can never
/// serve a body of the wrong kind, and synopses or record vectors never collide
/// with bodies.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct CacheKey {
    index: LogicalIndexId,
    tree_key: TreeKey,
    partition: PartitionKey,
    kind: PartitionKind,
    record_id: Bytes,
}

impl CacheKey {
    /// Creates the cache key for one partition body or synopsis.
    #[must_use]
    pub(crate) const fn new(
        index: LogicalIndexId,
        tree_key: TreeKey,
        partition: PartitionKey,
        kind: PartitionKind,
    ) -> Self {
        Self {
            index,
            tree_key,
            partition,
            kind,
            record_id: Bytes::new(),
        }
    }

    /// Creates the cache key for one `Ready`-leaf record vector.
    #[must_use]
    pub(crate) const fn record(
        index: LogicalIndexId,
        tree_key: TreeKey,
        partition: PartitionKey,
        record_id: Bytes,
    ) -> Self {
        Self {
            index,
            tree_key,
            partition,
            kind: PartitionKind::Record,
            record_id,
        }
    }

    /// Borrows this key for zero-allocation lookups.
    #[must_use]
    pub(crate) fn as_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            index: self.index,
            tree_key: &self.tree_key,
            partition: self.partition,
            kind: self.kind,
            record_id: self.record_id.as_ref(),
        }
    }

    /// Computes the fast XXH3-64 hash of this owned key.
    #[inline]
    fn hash_u64(&self) -> u64 {
        self.as_ref().hash_u64()
    }
}

/// Fast non-cryptographic XXH3-64 hash over cache key components.
///
/// Hashes directly from a stack buffer for the common empty-Tree-Key and short
/// key paths without initializing streaming `Xxh3` state, length-prefixing
/// `tree_key` so variable-length `(tree_key, record_id)` pairs never collide.
#[inline]
fn hash_cache_key(
    index: LogicalIndexId,
    tree_key: &[u8],
    partition: PartitionKey,
    kind: PartitionKind,
    record_id: &[u8],
) -> u64 {
    let mut buf = [0_u8; 64];
    buf[..8].copy_from_slice(&index.get().to_le_bytes());
    buf[8..16].copy_from_slice(&partition.get().to_le_bytes());
    buf[16] = kind as u8;
    if tree_key.is_empty() && record_id.is_empty() {
        return xxh3_64(&buf[..17]);
    }
    let tree_len_bytes = (tree_key.len() as u32).to_le_bytes();
    let total = 21_usize
        .saturating_add(tree_key.len())
        .saturating_add(record_id.len());
    if total <= buf.len() {
        buf[17..21].copy_from_slice(&tree_len_bytes);
        let id_start = 21 + tree_key.len();
        buf[21..id_start].copy_from_slice(tree_key);
        buf[id_start..total].copy_from_slice(record_id);
        xxh3_64(&buf[..total])
    } else {
        let mut hasher = Xxh3::new();
        hasher.update(&buf[..17]);
        hasher.update(&tree_len_bytes);
        hasher.update(tree_key);
        hasher.update(record_id);
        hasher.digest()
    }
}

/// Selects one of [`NUM_SHARDS`] shards from the upper bits of an XXH3-64 hash,
/// keeping the lower bits independent for per-shard hash-bucket indexing.
#[inline]
const fn shard_index(hash: u64) -> usize {
    ((hash >> 32) as usize) & (NUM_SHARDS - 1)
}

/// Single-word pass-through `Hasher` for pre-hashed `u64` ghost digests.
#[derive(Default)]
struct PassThroughHasher(u64);

impl Hasher for PassThroughHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.wrapping_mul(31).wrapping_add(u64::from(byte));
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// Contiguous Structure-of-Arrays representation of one internal partition's
/// validated Child Entries.
///
/// Stores child Partition Keys, tightly packed `f32` centroids
/// (`keys.len() * dimension`), and optional exact `f64` training-time cosine
/// dispersions in contiguous allocations instead of per-child `Arc<[f32]>` heap
/// allocations. When every child's dispersion is `0.0`, `dispersions` is empty
/// (`Box::new([])`, 0 heap bytes).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InternalBody {
    dimension: usize,
    keys: Box<[PartitionKey]>,
    centroids: Box<[f32]>,
    dispersions: Box<[f64]>,
    child_digest: [u8; 16],
}

impl InternalBody {
    /// Creates an empty SoA internal body with zero heap allocations.
    #[must_use]
    pub(crate) fn empty(dimension: usize) -> Self {
        Self {
            dimension,
            keys: Box::new([]),
            centroids: Box::new([]),
            dispersions: Box::new([]),
            child_digest: [0; 16],
        }
    }

    /// Wraps validated SoA arrays together with an already-computed homomorphic
    /// `child_digest`.
    pub(crate) fn from_parts_with_digest(
        dimension: usize,
        keys: Vec<PartitionKey>,
        centroids: Vec<f32>,
        dispersions: Vec<f64>,
        child_digest: [u8; 16],
    ) -> Self {
        debug_assert!(dispersions.is_empty() || keys.len() == dispersions.len());
        debug_assert_eq!(keys.len().saturating_mul(dimension), centroids.len());
        debug_assert!(
            keys.windows(2).all(|pair| pair[0] < pair[1]),
            "InternalBody keys must be strictly ascending"
        );
        let dispersions = if dispersions.iter().all(|&d| d == 0.0) {
            Box::new([])
        } else {
            dispersions.into_boxed_slice()
        };
        Self {
            dimension,
            keys: keys.into_boxed_slice(),
            centroids: centroids.into_boxed_slice(),
            dispersions,
            child_digest,
        }
    }

    /// Wraps validated SoA arrays produced by raw-scan decoding and computes
    /// their canonical homomorphic `child_digest`.
    ///
    /// Callers must supply strictly ascending child `PartitionKey`s.
    /// `dispersions` may be empty (all `0.0`) or aligned with `keys`. All-zero
    /// dispersions are canonicalized to an empty slice to avoid retaining unused
    /// memory.
    pub(crate) fn from_parts(
        dimension: usize,
        keys: Vec<PartitionKey>,
        centroids: Vec<f32>,
        dispersions: Vec<f64>,
    ) -> Self {
        let child_digest = compute_child_digest(keys.iter().enumerate().map(|(i, &k)| {
            let start = i * dimension;
            let disp = if dispersions.is_empty() {
                0.0
            } else {
                dispersions[i]
            };
            (k, &centroids[start..start + dimension], disp)
        }));
        Self::from_parts_with_digest(dimension, keys, centroids, dispersions, child_digest)
    }

    /// Validates dimension, strictly ascending child Partition Keys, and finite
    /// centroid coordinates, converting `(child, ChildEntry)` pairs into
    /// contiguous SoA storage.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg(test)]
    pub(crate) fn try_from_child_entries(
        entries: &[(PartitionKey, ChildEntry)],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        Self::try_from_centroid_iter(
            entries.len(),
            dimension,
            entries
                .iter()
                .map(|(child, entry)| (*child, entry.centroid(), entry.model().dispersion())),
            check,
        )
    }

    /// Validates dimension, strictly ascending child Partition Keys, and finite
    /// centroid coordinates, converting `(PartitionKey, PartitionCentroid)` pairs
    /// directly into contiguous SoA storage without materializing `Vec<ChildEntry>`.
    pub(crate) fn try_from_centroids(
        entries: &[(PartitionKey, PartitionCentroid)],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        Self::try_from_centroid_iter(
            entries.len(),
            dimension,
            entries
                .iter()
                .map(|(child, centroid)| (*child, centroid.components(), centroid.dispersion())),
            check,
        )
    }

    fn try_from_centroid_iter<'a>(
        count: usize,
        dimension: usize,
        entries: impl Iterator<Item = (PartitionKey, &'a [f32], f64)>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        check()?;
        let (mut keys, mut centroids) = try_alloc_soa_buffers(count, dimension)?;
        let mut dispersions = Vec::new();
        let mut previous: Option<PartitionKey> = None;
        for (index, (child, coords, dispersion)) in entries.enumerate() {
            if index % 64 == 0 {
                check()?;
            }
            if previous.is_some_and(|prev| prev >= child)
                || coords.len() != dimension
                || !coords.iter().all(|v| v.is_finite())
            {
                return Err(Error::invalid_argument());
            }
            previous = Some(child);
            keys.push(child);
            centroids.extend_from_slice(coords);
            push_lazy_dispersion(&mut dispersions, index, dispersion);
        }
        Ok(Self::from_parts(dimension, keys, centroids, dispersions))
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
        live: impl IntoIterator<Item = (PartitionKey, &'a [f32], f64)>,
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
        let (mut keys, mut centroids) = try_alloc_soa_buffers(out_len, dimension)?;
        let mut dispersions = Vec::new();
        let mut push = |key: PartitionKey, centroid: &[f32], dispersion: f64| {
            push_lazy_dispersion(&mut dispersions, keys.len(), dispersion);
            keys.push(key);
            centroids.extend_from_slice(centroid);
        };
        let mut digest =
            u128::from_be_bytes(live_digest).wrapping_add(u128::from_be_bytes(added.child_digest));
        let mut removed = removed.iter().copied().peekable();
        let add_keys = added.keys();
        let mut ai = 0_usize;
        for (key, centroid, dispersion) in live {
            while ai < add_keys.len() && add_keys[ai] < key {
                push(add_keys[ai], added.centroid(ai), added.dispersion(ai));
                ai += 1;
            }
            if add_keys.get(ai) == Some(&key) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            if removed.next_if_eq(&key).is_some() {
                digest = digest.wrapping_sub(child_entry_digest_u128(key, centroid, dispersion));
            } else {
                push(key, centroid, dispersion);
            }
        }
        for (idx, &key) in add_keys.iter().enumerate().skip(ai) {
            push(key, added.centroid(idx), added.dispersion(idx));
        }
        if removed.next().is_some() || keys.len() != out_len {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(Self::from_parts_with_digest(
            dimension,
            keys,
            centroids,
            dispersions,
            digest.to_be_bytes(),
        ))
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

    /// Iterates every `(PartitionKey, centroid, dispersion)` in strictly
    /// ascending `PartitionKey` order.
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = (PartitionKey, &[f32], f64)> + '_ {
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

    /// Returns the flat row-major centroids (`len() * dimension()` floats) in
    /// canonical ascending child Partition Key order.
    #[must_use]
    pub(crate) fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// Returns the contiguous centroid slice for child ordinal `index`.
    #[inline]
    #[must_use]
    pub(crate) fn centroid(&self, index: usize) -> &[f32] {
        let start = index * self.dimension;
        &self.centroids[start..start + self.dimension]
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
        let centroid_bytes = dimension.checked_mul(size_of::<f32>())?;
        let per_entry = size_of::<PartitionKey>()
            .checked_add(size_of::<f64>())?
            .checked_add(centroid_bytes)?;
        count.checked_mul(per_entry)?.checked_add(size_of::<Self>())
    }

    /// Exact accounted heap bytes owned by this SoA body.
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.keys.len().saturating_mul(size_of::<PartitionKey>()))
            .saturating_add(self.centroids.len().saturating_mul(size_of::<f32>()))
            .saturating_add(self.dispersions.len().saturating_mul(size_of::<f64>()))
    }
}

/// Reserves exact uninitialized-length SoA buffers (`keys`, `centroids`) for
/// `count` children of `dimension`, failing closed with `LimitExceeded` on
/// overflow or allocation failure.
fn try_alloc_soa_buffers(count: usize, dimension: usize) -> Result<(Vec<PartitionKey>, Vec<f32>)> {
    let centroid_len = count
        .checked_mul(dimension)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let mut keys = Vec::new();
    keys.try_reserve_exact(count)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let mut centroids = Vec::new();
    centroids
        .try_reserve_exact(centroid_len)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    Ok((keys, centroids))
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
    keys: Vec<PartitionKey>,
    centroids: Vec<f32>,
    dispersions: Vec<f64>,
    digest_sum: u128,
}

impl InternalBodyBuilder {
    pub(crate) fn new(dimension: usize, initial_items: usize) -> Self {
        Self {
            dimension,
            keys: Vec::with_capacity(initial_items),
            centroids: Vec::with_capacity(initial_items.saturating_mul(dimension)),
            dispersions: Vec::new(),
            digest_sum: 0,
        }
    }

    /// Reserves exact SoA buffers for an already-admitted child count so
    /// multi-page cold graph loads avoid centroid reallocations and shrink
    /// copies in [`Self::finish`].
    pub(crate) fn try_with_exact_capacity(dimension: usize, exact_items: usize) -> Result<Self> {
        let (keys, centroids) = try_alloc_soa_buffers(exact_items, dimension)?;
        Ok(Self {
            dimension,
            keys,
            centroids,
            dispersions: Vec::new(),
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
        for (raw_key, raw_value) in items {
            if self.keys.len() >= expected_count {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let child = parse_raw_child_key(prefix, &raw_key)?;
            if self.keys.last().is_some_and(|&prev| prev >= child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let dispersion = codec.decode_child_entry_into(&raw_value, &mut self.centroids)?;
            self.digest_sum = self
                .digest_sum
                .wrapping_add(child_entry_digest_from_raw(child, &raw_value));
            let index = self.keys.len();
            self.keys.push(child);
            push_lazy_dispersion(&mut self.dispersions, index, dispersion);
        }
        Ok(())
    }

    pub(crate) fn finish(
        self,
        expected_count: usize,
        expected_digest: [u8; 16],
    ) -> Result<InternalBody> {
        let digest = self.digest_sum.to_be_bytes();
        if self.keys.len() != expected_count || digest != expected_digest {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(InternalBody::from_parts_with_digest(
            self.dimension,
            self.keys,
            self.centroids,
            self.dispersions,
            digest,
        ))
    }
}

/// The decoded search body of one partition.
pub(crate) enum BodyEntries {
    /// Validated compact Structure-of-Arrays Leaf Partition body.
    Leaf { body: LeafBody },
    /// Shared contiguous SoA Child Entries of an internal partition at `level`.
    Internal { level: u32, body: Arc<InternalBody> },
    /// A complete internal graph body; graph and projections have one owner.
    InternalGraph(Box<super::local_hnsw::body::InternalGraphBody>),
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

    /// Wraps an [`super::local_hnsw::body::InternalGraphBody`] into a cached entry.
    pub(crate) fn from_internal_graph_body(
        graph: super::local_hnsw::body::InternalGraphBody,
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
                    && graph.cache_epoch() == header.cache_epoch()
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

/// Zero-allocation iterator over all live children of a cached internal body
/// (`Internal` or `InternalGraph`) in strictly ascending `PartitionKey` order.
pub(crate) enum InternalLiveIter<'a> {
    Flat { body: &'a InternalBody, idx: usize },
    Graph(super::local_hnsw::body::LiveChildIter<'a>),
}

impl<'a> Iterator for InternalLiveIter<'a> {
    type Item = (PartitionKey, &'a [f32], f64);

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

/// One snapshot-validated persisted `PartitionSynopsis` ready for batch
/// installation into [`PartitionCache`].
pub(crate) struct CachedSynopsisInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_key: TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) epoch: u64,
    pub(crate) synopsis: Arc<PartitionSynopsis>,
}

/// One snapshot-validated canonical `f32` vector from a `Ready` leaf, ready for
/// batch installation into [`PartitionCache`].
///
/// Carries only the validated vector components (`dimension * 4` bytes) — never
/// `OpaquePayload` or filter fields.
pub(crate) struct CachedRecordInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_key: TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) record_id: Bytes,
    pub(crate) epoch: u64,
    pub(crate) vector: Arc<[f32]>,
}

/// Accounted byte footprint of one cached slot envelope (`ArenaSlot` + owned key bytes).
#[inline]
const fn slot_envelope_bytes(tree_key_bytes: usize, record_id_bytes: usize) -> u64 {
    (size_of::<ArenaSlot>() as u64)
        .saturating_add(tree_key_bytes as u64)
        .saturating_add(record_id_bytes as u64)
}

/// Accounted byte footprint of one cached partition body or persisted synopsis
/// entry, covering its decoded heap bytes, owned Tree Key bytes, and slot
/// envelope.
#[inline]
pub(crate) const fn body_entry_bytes(tree_key_bytes: usize, body_bytes: u64) -> u64 {
    slot_envelope_bytes(tree_key_bytes, 0).saturating_add(body_bytes)
}

/// Accounted byte footprint of one cached canonical `f32` record vector entry,
/// covering the `Arc<[f32]>` vector, `Arc` control block, owned key bytes, and
/// slot envelope.
#[must_use]
pub(crate) const fn record_entry_bytes(
    tree_key_bytes: usize,
    record_id_bytes: usize,
    dimension: usize,
) -> u64 {
    slot_envelope_bytes(tree_key_bytes, record_id_bytes)
        .saturating_add(16)
        .saturating_add((dimension as u64).saturating_mul(size_of::<f32>() as u64))
}

/// Private payload stored in a `PartitionCache` slot without expanding
/// `BodyEntries`.
enum CachePayload {
    Body(Arc<CachedBody>),
    Synopsis(Arc<PartitionSynopsis>),
    Record(Arc<[f32]>),
}

impl CachePayload {
    #[inline]
    fn as_body(&self) -> Option<Arc<CachedBody>> {
        match self {
            Self::Body(body) => Some(Arc::clone(body)),
            _ => None,
        }
    }

    #[inline]
    fn as_synopsis(&self) -> Option<Arc<PartitionSynopsis>> {
        match self {
            Self::Synopsis(syn) => Some(Arc::clone(syn)),
            _ => None,
        }
    }

    #[inline]
    fn as_record(&self) -> Option<Arc<[f32]>> {
        match self {
            Self::Record(vec) => Some(Arc::clone(vec)),
            _ => None,
        }
    }
}

/// Cache-line-aligned wrapper around one shard's `RwLock<CacheShard>` to prevent
/// false sharing across concurrent search threads.
#[repr(align(64))]
struct ShardLock(RwLock<CacheShard>);

/// A byte-bounded, 16-way sharded, runtime-owned shared cache of decoded
/// partition search bodies and persisted Partition Synopses.
///
/// Shards share one global `capacity_bytes`, `total_bytes: AtomicU64`,
/// `small_bytes: AtomicU64`, and `internal_bytes: AtomicU64`, so a single large
/// `InternalGraph` (`> capacity_bytes / NUM_SHARDS`) is never rejected by a
/// per-shard cap and S3-FIFO admission and eviction use one consistent global
/// small-queue target (`(capacity_bytes - internal_bytes) / SMALL_QUEUE_DIVISOR`)
/// across all shards. Each shard runs O(1) S3-FIFO over intrusive doubly linked
/// `Small`, `Main`, and `Internal` queues, an intrusive XXH3 hash table (zero
/// SipHash or vtable dispatch), and compact `u64` ghost-history digests.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    total_bytes: AtomicU64,
    /// Globally accounted bytes resident in `Small` queues across all shards.
    small_bytes: AtomicU64,
    /// Globally accounted bytes resident in `Internal` queues across all shards.
    internal_bytes: AtomicU64,
    evict_cursor: AtomicUsize,
    shards: [ShardLock; NUM_SHARDS],
}

/// Doubly linked FIFO queue threaded through [`CacheShard::arena`] by slot index.
#[derive(Clone, Copy)]
struct IntrusiveQueue {
    head: u32,
    tail: u32,
    len: usize,
    bytes: u64,
}

impl IntrusiveQueue {
    const fn new() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
            len: 0,
            bytes: 0,
        }
    }
}

/// One slot in a shard's intrusive S3-FIFO arena.
enum ArenaSlot {
    Occupied(CacheSlot),
    Vacant { next_free: u32 },
}

/// One shard's lock-protected entries, intrusive XXH3 bucket table, and O(1)
/// S3-FIFO queues (`Small`, `Main`, and `Internal` indexed by [`QueueKind`]).
struct CacheShard {
    buckets: Vec<u32>,
    len: usize,
    arena: Vec<ArenaSlot>,
    free_head: u32,
    queues: [IntrusiveQueue; 3],
    /// Recent small-queue eviction history as compact 64-bit XXH3 key digests.
    ghost_set: HashSet<u64, BuildHasherDefault<PassThroughHasher>>,
    ghost_order: VecDeque<u64>,
}

impl CacheShard {
    fn new() -> Self {
        Self {
            buckets: Vec::new(),
            len: 0,
            arena: Vec::new(),
            free_head: NONE_IDX,
            queues: [IntrusiveQueue::new(); 3],
            ghost_set: HashSet::with_hasher(BuildHasherDefault::default()),
            ghost_order: VecDeque::new(),
        }
    }
}

/// Packed 1-byte `(PartitionKind, QueueKind)` descriptor keeping [`CacheSlot`]
/// and [`ArenaSlot`] at 96 bytes.
#[derive(Clone, Copy)]
struct SlotFlags(u8);

impl SlotFlags {
    #[inline]
    const fn new(kind: PartitionKind, queue: QueueKind) -> Self {
        Self((kind as u8) | ((queue as u8) << 2))
    }

    #[inline]
    const fn kind(self) -> PartitionKind {
        PartitionKind::ALL[(self.0 & 0b11) as usize]
    }

    #[inline]
    const fn queue(self) -> QueueKind {
        match self.0 >> 2 {
            0 => QueueKind::Small,
            1 => QueueKind::Main,
            _ => QueueKind::Internal,
        }
    }

    #[inline]
    fn set_queue(&mut self, queue: QueueKind) {
        self.0 = (self.0 & 0b11) | ((queue as u8) << 2);
    }
}

/// One cached artifact with compact packed key bytes (`[tree_key || record_id]`)
/// and `u32` intrusive queue and hash-bucket links.
struct CacheSlot {
    hash: u64,
    index: LogicalIndexId,
    partition: PartitionKey,
    epoch: u64,
    bytes: u64,
    payload: CachePayload,
    key_bytes: Box<[u8]>,
    prev: u32,
    next: u32,
    bucket_next: u32,
    tree_key_len: u16,
    flags: SlotFlags,
    frequency: AtomicU8,
}

const _: () = {
    assert!(crate::storage::keys::MAX_TREE_KEY_BYTES <= u16::MAX as usize);
    assert!(size_of::<CacheSlot>() <= 96);
    assert!(size_of::<ArenaSlot>() <= 96);
};

impl CacheSlot {
    /// Compares this slot's compact key against a borrowed lookup key.
    #[inline]
    fn matches_key(&self, key: CacheKeyRef<'_>) -> bool {
        let tree_len = usize::from(self.tree_key_len);
        self.partition == key.partition
            && self.index == key.index
            && self.flags.kind() == key.kind
            && &self.key_bytes[..tree_len] == key.tree_key.as_bytes()
            && &self.key_bytes[tree_len..] == key.record_id
    }
}

/// Packs `(tree_key, record_id)` into one compact `Box<[u8]>` with zero heap
/// allocations when both slices are empty.
fn pack_key_bytes(tree_key: &[u8], record_id: &[u8]) -> Option<(Box<[u8]>, u16)> {
    let tree_len = u16::try_from(tree_key.len()).ok()?;
    let bytes = match (tree_key, record_id) {
        ([], []) => Box::default(),
        (only, []) | ([], only) => Box::from(only),
        _ => [tree_key, record_id].concat().into_boxed_slice(),
    };
    Some((bytes, tree_len))
}

/// Distinguishes probationary non-internal entries, graduated main entries,
/// and dedicated internal routing entries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum QueueKind {
    Small = 0,
    Main = 1,
    Internal = 2,
}

impl QueueKind {
    const ALL: [Self; 3] = [Self::Small, Self::Main, Self::Internal];
}

/// Iterator over `(item_index, precomputed_hash)` entries grouped into one shard.
struct ShardGroupIter<'a> {
    idx: usize,
    links: &'a [(u64, usize)],
}

impl Iterator for ShardGroupIter<'_> {
    type Item = (usize, u64);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx == GROUP_NONE {
            return None;
        }
        let idx = self.idx;
        let (hash, next) = self.links[idx];
        self.idx = next;
        Some((idx, hash))
    }
}

/// Groups `0..len` by `shard_index(hash)` so each touched shard is locked at
/// most once per batch, bypassing the 1 KiB inline stack link table when
/// `len <= 1`. Threads `state` through the grouping phase and then the shard
/// visit phase so callers can share mutable buffers without split borrows.
fn for_each_shard_group<S>(
    len: usize,
    state: &mut S,
    mut hash_at: impl FnMut(&mut S, usize) -> Option<u64>,
    mut visit_shard: impl FnMut(&mut S, usize, ShardGroupIter<'_>),
) {
    match len {
        0 => {}
        1 => {
            if let Some(hash) = hash_at(state, 0) {
                let single = [(hash, GROUP_NONE)];
                visit_shard(
                    state,
                    shard_index(hash),
                    ShardGroupIter {
                        idx: 0,
                        links: &single,
                    },
                );
            }
        }
        _ => for_each_shard_group_multi(len, state, hash_at, visit_shard),
    }
}

/// Multi-item shard grouping kept out of line so 1-item callers never reserve
/// or zero the [`INLINE_SHARD_BATCH`] stack buffer.
#[inline(never)]
fn for_each_shard_group_multi<S>(
    len: usize,
    state: &mut S,
    mut hash_at: impl FnMut(&mut S, usize) -> Option<u64>,
    mut visit_shard: impl FnMut(&mut S, usize, ShardGroupIter<'_>),
) {
    let mut heads = [GROUP_NONE; NUM_SHARDS];
    let mut inline = [(0_u64, GROUP_NONE); INLINE_SHARD_BATCH];
    let mut heap = Vec::new();
    let slice = if len <= INLINE_SHARD_BATCH {
        &mut inline[..len]
    } else {
        heap.resize(len, (0, GROUP_NONE));
        heap.as_mut_slice()
    };
    for (i, slot) in slice.iter_mut().enumerate() {
        if let Some(hash) = hash_at(state, i) {
            let s = shard_index(hash);
            *slot = (hash, heads[s]);
            heads[s] = i;
        }
    }
    let links: &[(u64, usize)] = slice;
    for (s, &head) in heads.iter().enumerate() {
        if head != GROUP_NONE {
            visit_shard(state, s, ShardGroupIter { idx: head, links });
        }
    }
}

/// Outcome of one O(1) S3-FIFO eviction step inside a shard.
#[derive(Clone, Copy)]
enum EvictStep {
    /// Evicted one unreferenced slot, freeing its exact byte charge.
    Evicted { bytes: u64, queue: QueueKind },
    /// Graduated a referenced Small entry to Main (`graduated_small_bytes > 0`)
    /// or decremented a referenced Main/Internal entry (`graduated_small_bytes == 0`),
    /// recording the active queue's pre-step length so callers never cycle back
    /// onto the same slot in one lock hold.
    Demoted {
        graduated_small_bytes: u64,
        queue_len: usize,
    },
    /// No eligible unprotected slot remained in this shard for the active tier.
    Empty,
}

/// One validated entry ready for shard-local cache installation.
struct InstallItem {
    key: CacheKey,
    epoch: u64,
    bytes: u64,
    payload: CachePayload,
}

/// Per-queue byte additions and removals accumulated during one shard lock hold.
#[derive(Clone, Copy, Default)]
struct QueueDeltas {
    added: [u64; 3],
    removed: [u64; 3],
}

impl QueueDeltas {
    #[inline]
    fn record(&mut self, queue: QueueKind, added: u64, removed: u64) {
        let idx = queue as usize;
        self.added[idx] = self.added[idx].saturating_add(added);
        self.removed[idx] = self.removed[idx].saturating_add(removed);
    }

    #[inline]
    const fn totals(&self) -> (u64, u64) {
        (
            self.added[0]
                .saturating_add(self.added[1])
                .saturating_add(self.added[2]),
            self.removed[0]
                .saturating_add(self.removed[1])
                .saturating_add(self.removed[2]),
        )
    }
}

/// Identity of one entry freshly installed during the current install call,
/// independent of arena slot indices so protection stays exact across both
/// concurrent slot recycling and sparse-arena compaction.
#[derive(Clone, Copy)]
struct ProtectedSlot {
    partition: PartitionKey,
    hash: u64,
    epoch: u64,
}

impl ProtectedSlot {
    #[inline]
    fn matches(self, slot: &CacheSlot) -> bool {
        self.partition == slot.partition && self.hash == slot.hash && self.epoch == slot.epoch
    }
}

/// Tracks freshly installed entries across one [`PartitionCache::install_slots`]
/// call so eviction does not discard peers installed by the same batch while
/// older entries remain elsewhere.
///
/// Single-item installs stay in `Single` with zero heap allocation and no
/// per-shard range table initialization. Multi-item batches visit each shard
/// contiguously, recording each shard's installed slots as one slice range.
enum ProtectedSet {
    None,
    Single {
        shard: usize,
        slot: ProtectedSlot,
    },
    Batch {
        ranges: [(u32, u32); NUM_SHARDS],
        slots: Vec<ProtectedSlot>,
    },
}

impl ProtectedSet {
    /// Records one freshly installed slot in `shard`. Callers must visit all
    /// items for a given `shard` contiguously.
    fn record(&mut self, shard: usize, entry: ProtectedSlot, batch_len: usize) {
        match self {
            Self::None => *self = Self::Single { shard, slot: entry },
            Self::Single {
                shard: first_shard,
                slot: first,
            } => {
                let mut ranges = [(0_u32, 0_u32); NUM_SHARDS];
                let mut slots = Vec::with_capacity(batch_len);
                slots.push(*first);
                ranges[*first_shard] = (0, 1);
                slots.push(entry);
                if *first_shard == shard {
                    ranges[shard].1 = 2;
                } else {
                    ranges[shard] = (1, 2);
                }
                *self = Self::Batch { ranges, slots };
            }
            Self::Batch { ranges, slots } => {
                let Ok(idx) = u32::try_from(slots.len()) else {
                    return;
                };
                slots.push(entry);
                let (start, end) = &mut ranges[shard];
                if *start == *end {
                    *start = idx;
                }
                *end = idx.saturating_add(1);
            }
        }
    }

    #[inline]
    fn is_protected(&self, shard_idx: usize, slot: &CacheSlot) -> bool {
        match self {
            Self::None => false,
            Self::Single { shard, slot: entry } => *shard == shard_idx && entry.matches(slot),
            Self::Batch { ranges, slots } => {
                let (start, end) = ranges[shard_idx];
                slots[start as usize..end as usize]
                    .iter()
                    .any(|entry| entry.matches(slot))
            }
        }
    }
}

/// Queue selection tier for one shard eviction step.
///
/// Eviction drains non-internal S3-FIFO queues (`Small` and `Main`) before
/// touching `Internal` routing entries so leaf/record churn never evicts hot
/// internal graphs while non-internal space exists, yet cold internal entries
/// still evict via S3-FIFO when capacity requires it.
#[derive(Clone, Copy, Eq, PartialEq)]
enum EvictTier {
    /// Drain only the globally preferred non-internal S3-FIFO queue.
    PrimaryNonInternal,
    /// Drain either non-internal queue (`Small` or `Main`, preferred first).
    AnyNonInternal,
    /// Drain the `Internal` queue once non-internal queues have no victim.
    Internal,
}

/// Applies a net atomic update to `counter` while holding the owning shard's
/// write lock (guaranteeing `removed <= counter` so subtraction cannot underflow
/// and same-size replacements perform zero atomic RMWs). Returns `Some(after)`
/// when `counter` changed, or `None` when `added == removed`.
#[inline]
fn apply_atomic_delta(counter: &AtomicU64, added: u64, removed: u64) -> Option<u64> {
    if added > removed {
        let delta = added - removed;
        Some(counter.fetch_add(delta, Ordering::AcqRel) + delta)
    } else if removed > added {
        let delta = removed - added;
        Some(counter.fetch_sub(delta, Ordering::AcqRel) - delta)
    } else {
        None
    }
}

/// Emits batched `SkippedOversized` install metrics for a disabled-cache batch.
fn emit_oversized_metrics(kinds: impl IntoIterator<Item = PartitionKind>) {
    let mut oversized = [0_u64; PartitionKind::ALL.len()];
    for kind in kinds {
        oversized[kind.index()] += 1;
    }
    for kind in PartitionKind::ALL {
        metrics::cache_install_batch(
            kind,
            CacheInstallResult::SkippedOversized,
            oversized[kind.index()],
        );
    }
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` of decoded bodies and
    /// synopses across all shards combined.
    ///
    /// A zero capacity disables caching: lookups and installs skip locking and
    /// hashing completely.
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            total_bytes: AtomicU64::new(0),
            small_bytes: AtomicU64::new(0),
            internal_bytes: AtomicU64::new(0),
            evict_cursor: AtomicUsize::new(0),
            shards: std::array::from_fn(|_| ShardLock(RwLock::new(CacheShard::new()))),
        }
    }

    /// Returns the configured global byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Global S3-FIFO small-queue byte target relative to non-internal capacity,
    /// shared consistently by admission and eviction across all shards.
    #[inline]
    fn small_target_bytes(&self) -> u64 {
        let internal = self.internal_bytes.load(Ordering::Acquire);
        self.capacity_bytes.saturating_sub(internal) / SMALL_QUEUE_DIVISOR
    }

    /// Loads global queue sizes and computes whether non-internal eviction
    /// should target `Small` before `Main`.
    #[inline]
    fn non_internal_evict_state(&self, total: u64) -> (bool, u64, u64) {
        let global_small = self.small_bytes.load(Ordering::Acquire);
        let global_internal = self.internal_bytes.load(Ordering::Acquire);
        let non_internal_main = total
            .saturating_sub(global_small)
            .saturating_sub(global_internal);
        let small_target =
            self.capacity_bytes.saturating_sub(global_internal) / SMALL_QUEUE_DIVISOR;
        let prefer_small = global_small > small_target || non_internal_main == 0;
        (prefer_small, global_small, non_internal_main)
    }

    /// Applies aggregated shard byte deltas to global atomic counters under the
    /// shard write lock, returning the resulting `total_bytes`.
    #[inline]
    fn apply_deltas(&self, deltas: QueueDeltas, added_total: u64, removed_total: u64) -> u64 {
        let s = QueueKind::Small as usize;
        apply_atomic_delta(&self.small_bytes, deltas.added[s], deltas.removed[s]);
        let i = QueueKind::Internal as usize;
        apply_atomic_delta(&self.internal_bytes, deltas.added[i], deltas.removed[i]);
        apply_atomic_delta(&self.total_bytes, added_total, removed_total)
            .unwrap_or_else(|| self.total_bytes.load(Ordering::Acquire))
    }

    /// Looks up a single typed payload under its shard's read lock and emits
    /// its `ktann.cache.lookup` metric outside the lock.
    fn lookup_one<T>(
        &self,
        key: CacheKeyRef<'_>,
        epoch: u64,
        extract: fn(&CachePayload) -> Option<T>,
    ) -> Option<T> {
        if self.capacity_bytes == 0 {
            metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
            return None;
        }
        let hash = key.hash_u64();
        let (hit, result) = self
            .read_shard(shard_index(hash))
            .lookup_payload(hash, key, epoch, extract);
        metrics::cache_lookup(key.kind, result);
        hit
    }

    /// Looks up a batch of bodies, locking each touched shard at most once and
    /// emitting one batched `ktann.cache.lookup` counter increment per observed
    /// `(level, result)` pair.
    ///
    /// An equal epoch is a hit. A cached older epoch reports `StaleMiss` under
    /// the shard read lock without taking the write lock; installation of the
    /// newer body or natural S3-FIFO eviction replaces it. A cached newer epoch
    /// means the caller holds a historical snapshot and reports `Miss`.
    #[must_use]
    pub(crate) fn lookup_batch(
        &self,
        requests: &[(CacheKeyRef<'_>, u64)],
    ) -> Vec<Option<Arc<CachedBody>>> {
        self.lookup_payload_batch(requests.len(), |i| requests[i], CachePayload::as_body)
    }

    /// Peeks one internal partition body at any `cached_epoch <= snap_epoch`
    /// without recording a second `ktann.cache.lookup` metric, used by
    /// `load_bodies_lockstep` after the caller's batch probe already recorded
    /// `StaleMiss` / `Miss`.
    #[must_use]
    pub(crate) fn peek_latest_internal(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        partition: PartitionKey,
        snap_epoch: u64,
    ) -> Option<Arc<CachedBody>> {
        if self.capacity_bytes == 0 {
            return None;
        }
        let key = CacheKeyRef::new(index, tree_key, partition, PartitionKind::Internal);
        let hash = key.hash_u64();
        self.read_shard(shard_index(hash))
            .lookup_latest_payload(hash, key, snap_epoch, CachePayload::as_body)
            .0
    }

    /// Looks up one internal partition body at any `cached_epoch <= snap_epoch`
    /// so callers can either reuse an exact epoch hit or catch up via the
    /// bounded `ChildDelta` window without scanning `ChildEntry`s.
    #[must_use]
    pub(crate) fn lookup_latest_internal(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        partition: PartitionKey,
        snap_epoch: u64,
    ) -> Option<Arc<CachedBody>> {
        let key = CacheKeyRef::new(index, tree_key, partition, PartitionKind::Internal);
        if self.capacity_bytes == 0 {
            metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
            return None;
        }
        let hash = key.hash_u64();
        let (hit, result) = self.read_shard(shard_index(hash)).lookup_latest_payload(
            hash,
            key,
            snap_epoch,
            CachePayload::as_body,
        );
        metrics::cache_lookup(key.kind, result);
        hit
    }

    /// Batched variant of [`Self::lookup_latest_internal`], locking each
    /// touched shard at most once.
    #[must_use]
    pub(crate) fn lookup_latest_internal_batch<'a>(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (CacheKeyRef<'a>, u64),
    ) -> Vec<Option<Arc<CachedBody>>> {
        match len {
            0 => return Vec::new(),
            1 => {
                let (key, snap_epoch) = req_at(0);
                if self.capacity_bytes == 0 {
                    metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
                    return vec![None];
                }
                let hash = key.hash_u64();
                let (hit, result) = self.read_shard(shard_index(hash)).lookup_latest_payload(
                    hash,
                    key,
                    snap_epoch,
                    CachePayload::as_body,
                );
                metrics::cache_lookup(key.kind, result);
                return vec![hit];
            }
            _ => {}
        }
        let mut out: Vec<Option<Arc<CachedBody>>> =
            std::iter::repeat_with(|| None).take(len).collect();
        if self.capacity_bytes == 0 {
            metrics::cache_lookup_batch(
                PartitionKind::Internal,
                CacheLookupResult::Miss,
                len as u64,
            );
            return out;
        }
        let mut counts = [0_u64; CacheLookupResult::ALL.len()];
        for_each_shard_group(
            len,
            &mut (),
            |_, i| Some(req_at(i).0.hash_u64()),
            |_, s, group| {
                let shard = self.read_shard(s);
                for (idx, hash) in group {
                    let (key, snap_epoch) = req_at(idx);
                    let (value, result) =
                        shard.lookup_latest_payload(hash, key, snap_epoch, CachePayload::as_body);
                    out[idx] = value;
                    counts[result.index()] += 1;
                }
            },
        );
        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Internal, result, counts[result.index()]);
        }
        out
    }

    /// Publishes one decoded body.
    ///
    /// A zero-capacity cache or a body larger than global capacity is skipped
    /// without acquiring any lock. An existing entry with a strictly newer epoch
    /// is never downgraded by a racing fill; an equal or newer epoch replaces
    /// it. A complete graph body retains its projections against a racing
    /// projections-only fill at the same epoch.
    pub(crate) fn install(&self, key: CacheKey, body: Arc<CachedBody>) {
        self.install_batch([(key, body)]);
    }

    /// Publishes a batch of decoded bodies, locking each touched shard once per
    /// wave and emitting batched install and cache-byte metrics.
    pub(crate) fn install_batch(
        &self,
        items: impl IntoIterator<Item = (CacheKey, Arc<CachedBody>), IntoIter: ExactSizeIterator>,
    ) {
        self.install_payload_batch(items.into_iter().map(|(key, body)| {
            let epoch = body.epoch;
            let bytes = body_entry_bytes(key.tree_key.as_bytes().len(), body.bytes);
            InstallItem {
                key,
                epoch,
                bytes,
                payload: CachePayload::Body(body),
            }
        }));
    }

    /// Reports which `(tree_key, partition)` pairs currently have a cached
    /// `PartitionSynopsis` entry, without recording lookup metrics or cloning
    /// payloads. Traversal uses this hint before issuing `batch_get_raw` so
    /// likely-warm leaves fetch only `Header` while cold leaves keep
    /// `(Header, Synopsis)` adjacent for FDB consecutive-key coalescing.
    #[must_use]
    pub(crate) fn has_synopsis_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey)],
    ) -> Vec<bool> {
        let len = requests.len();
        let mut out = vec![false; len];
        if len == 0 || self.capacity_bytes == 0 {
            return out;
        }
        let key_at = |i: usize| {
            let (tree_key, partition) = requests[i];
            CacheKeyRef::new(index, tree_key, partition, PartitionKind::Synopsis)
        };
        for_each_shard_group(
            len,
            &mut (),
            |_, i| Some(key_at(i).hash_u64()),
            |_, s, group| {
                let shard = self.read_shard(s);
                for (idx, hash) in group {
                    out[idx] = shard.find_slot(hash, key_at(idx)).is_some();
                }
            },
        );
        out
    }

    /// Looks up a batch of epoch-validated persisted `PartitionSynopsis` values.
    ///
    /// Callers MUST supply the snapshot `PartitionHeader::cache_epoch()` for
    /// non-`ReceivingSplit` leaves (`ReceivingSplit` leaves bypass synopsis
    /// caching and are evaluated conservatively on search).
    #[must_use]
    pub(crate) fn peek_synopsis_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, u64)],
    ) -> Vec<Option<Arc<PartitionSynopsis>>> {
        self.lookup_payload_batch(
            requests.len(),
            |i| {
                let (tree_key, partition, epoch) = requests[i];
                (
                    CacheKeyRef::new(index, tree_key, partition, PartitionKind::Synopsis),
                    epoch,
                )
            },
            CachePayload::as_synopsis,
        )
    }

    /// Publishes a batch of persisted `PartitionSynopsis` entries validated
    /// against their snapshot Header epochs.
    pub(crate) fn install_synopsis_batch(&self, items: Vec<CachedSynopsisInstall>) {
        self.install_payload_batch(items.into_iter().map(|item| {
            let bytes =
                body_entry_bytes(item.tree_key.as_bytes().len(), item.synopsis.heap_bytes());
            InstallItem {
                key: CacheKey::new(
                    item.index,
                    item.tree_key,
                    item.partition,
                    PartitionKind::Synopsis,
                ),
                epoch: item.epoch,
                bytes,
                payload: CachePayload::Synopsis(item.synopsis),
            }
        }));
    }

    /// Looks up a batch of epoch-validated canonical `f32` `VectorRecord`
    /// vectors for `Ready` leaf candidates, locking each touched shard at most
    /// once and emitting batched `ktann.cache.lookup{level="record", ...}`
    /// metrics.
    ///
    /// Callers MUST supply the `Ready` leaf's snapshot `PartitionHeader::cache_epoch()`.
    /// Any Foreground Mutation touching that `Ready` leaf strictly increments its
    /// monotonic `cache_epoch`, so `(index, tree_key, partition, record_id, epoch)`
    /// uniquely identifies the exact validated vector across all snapshots and
    /// processes.
    #[must_use]
    pub(crate) fn lookup_record_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, &[u8], u64)],
    ) -> Vec<Option<Arc<[f32]>>> {
        self.lookup_payload_batch(
            requests.len(),
            |i| {
                let (tree_key, partition, record_id, epoch) = requests[i];
                (
                    CacheKeyRef::record(index, tree_key, partition, record_id),
                    epoch,
                )
            },
            CachePayload::as_record,
        )
    }

    /// Publishes a batch of snapshot-validated canonical `f32` record vectors
    /// from `Ready` leaves, sharing the global byte capacity and 16-way S3-FIFO
    /// shards with partition bodies and synopses.
    pub(crate) fn install_record_batch(&self, items: Vec<CachedRecordInstall>) {
        self.install_payload_batch(items.into_iter().map(|item| {
            let bytes = record_entry_bytes(
                item.tree_key.as_bytes().len(),
                item.record_id.len(),
                item.vector.len(),
            );
            InstallItem {
                key: CacheKey::record(item.index, item.tree_key, item.partition, item.record_id),
                epoch: item.epoch,
                bytes,
                payload: CachePayload::Record(item.vector),
            }
        }));
    }

    /// Shared batched lookup core locking each touched shard once and emitting
    /// batched `ktann.cache.lookup` metrics outside locks.
    fn lookup_payload_batch<'a, T>(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (CacheKeyRef<'a>, u64),
        extract: fn(&CachePayload) -> Option<T>,
    ) -> Vec<Option<T>> {
        match len {
            0 => return Vec::new(),
            1 => {
                let (key, epoch) = req_at(0);
                return vec![self.lookup_one(key, epoch, extract)];
            }
            _ => {}
        }
        let mut out: Vec<Option<T>> = std::iter::repeat_with(|| None).take(len).collect();
        if self.capacity_bytes == 0 {
            let mut misses = [0_u64; PartitionKind::ALL.len()];
            for i in 0..len {
                misses[req_at(i).0.kind.index()] += 1;
            }
            for kind in PartitionKind::ALL {
                metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[kind.index()]);
            }
            return out;
        }

        let mut counts = [[0_u64; CacheLookupResult::ALL.len()]; PartitionKind::ALL.len()];
        for_each_shard_group(
            len,
            &mut (),
            |_, i| Some(req_at(i).0.hash_u64()),
            |_, s, group| {
                let shard = self.read_shard(s);
                for (idx, hash) in group {
                    let (key, epoch) = req_at(idx);
                    let (value, result) = shard.lookup_payload(hash, key, epoch, extract);
                    out[idx] = value;
                    counts[key.kind.index()][result.index()] += 1;
                }
            },
        );
        for kind in PartitionKind::ALL {
            for &result in CacheLookupResult::ALL {
                metrics::cache_lookup_batch(kind, result, counts[kind.index()][result.index()]);
            }
        }
        out
    }

    /// Shared batched install entrypoint avoiding heap allocation on empty,
    /// single-item, and zero-capacity batches.
    fn install_payload_batch(&self, mut items: impl ExactSizeIterator<Item = InstallItem>) {
        if items.len() == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(items.map(|item| item.key.kind));
            return;
        }
        if items.len() == 1 {
            self.install_slots(&mut [items.next()]);
            return;
        }
        let mut slots: Vec<_> = items.map(Some).collect();
        self.install_slots(&mut slots);
    }

    /// Unified shard-batched install core for single-item and multi-item
    /// installs.
    ///
    /// Oversized items (and all items when `capacity_bytes == 0`) are dropped
    /// before hashing or acquiring any shard lock. Single-item installs bypass
    /// multi-item shard grouping and per-shard protection tables via
    /// [`for_each_shard_group`] and [`ProtectedSet::Single`]. Locks each
    /// touched shard once, runs bounded local eviction protecting newly
    /// installed slots, resolves any remaining global excess round-robin across
    /// shards, and drops evicted payloads and emits metrics outside every lock.
    fn install_slots(&self, slots: &mut [Option<InstallItem>]) {
        let batch_len = slots.len();
        if batch_len == 0 {
            return;
        }
        let mut counts = [[0_u64; CacheInstallResult::ALL.len()]; PartitionKind::ALL.len()];
        let mut evicted = Vec::new();
        let mut protected = ProtectedSet::None;
        let mut any_installed = false;
        let mut touched_shards = 0_usize;
        let mut last_shard = 0_usize;
        let mut total_after = 0_u64;

        for_each_shard_group(
            batch_len,
            &mut (slots, &mut counts),
            |(slots, counts), i| {
                let item = slots[i].as_ref()?;
                if item.bytes > self.capacity_bytes {
                    counts[item.key.kind.index()][CacheInstallResult::SkippedOversized.index()] +=
                        1;
                    slots[i] = None;
                    return None;
                }
                Some(item.key.hash_u64())
            },
            |(slots, counts), s, group| {
                touched_shards += 1;
                last_shard = s;
                let small_target_bytes = self.small_target_bytes();
                let mut shard = self.write_shard(s);
                let mut deltas = QueueDeltas::default();
                for (idx, hash) in group {
                    let Some(item) = slots[idx].take() else {
                        continue;
                    };
                    let kind_idx = item.key.kind.index();
                    if let Some(entry) = shard.insert_entry(
                        hash,
                        item,
                        small_target_bytes,
                        &mut deltas,
                        &mut evicted,
                    ) {
                        protected.record(s, entry, batch_len);
                        counts[kind_idx][CacheInstallResult::Installed.index()] += 1;
                        any_installed = true;
                    } else {
                        counts[kind_idx][CacheInstallResult::SkippedStale.index()] += 1;
                    }
                }
                let (added, removed) = deltas.totals();
                if added > 0 || removed > 0 {
                    total_after = self.apply_deltas(deltas, added, removed);
                    total_after = self.evict_local_shard(
                        &mut shard,
                        total_after,
                        added.saturating_sub(removed),
                        &|slot| protected.is_protected(s, slot),
                        &mut evicted,
                    );
                }
            },
        );

        if any_installed {
            if touched_shards > 1 {
                total_after = self.total_bytes.load(Ordering::Acquire);
            }
            if total_after > self.capacity_bytes {
                let defer = (touched_shards == 1).then_some(last_shard);
                total_after = self.evict_global_excess(defer, &protected, &mut evicted);
            }
        }
        // Drop evicted payloads outside every lock.
        drop(evicted);

        for kind in PartitionKind::ALL {
            for &result in CacheInstallResult::ALL {
                metrics::cache_install_batch(kind, result, counts[kind.index()][result.index()]);
            }
        }
        if any_installed {
            metrics::cache_bytes(total_after);
        }
    }

    /// Updates global byte counters after one shard eviction or graduation step.
    ///
    /// Returns `Some(freed_bytes)` on eviction (updating `*total`), or `None`
    /// on demotion/graduation without byte removal.
    fn apply_evict_step(&self, step: EvictStep, total: &mut u64) -> Option<u64> {
        match step {
            EvictStep::Evicted { bytes, queue } => {
                if queue == QueueKind::Small {
                    self.small_bytes.fetch_sub(bytes, Ordering::AcqRel);
                } else if queue == QueueKind::Internal {
                    self.internal_bytes.fetch_sub(bytes, Ordering::AcqRel);
                }
                *total = self.total_bytes.fetch_sub(bytes, Ordering::AcqRel) - bytes;
                Some(bytes)
            }
            EvictStep::Demoted {
                graduated_small_bytes,
                ..
            } if graduated_small_bytes > 0 => {
                self.small_bytes
                    .fetch_sub(graduated_small_bytes, Ordering::AcqRel);
                None
            }
            EvictStep::Demoted { .. } | EvictStep::Empty => None,
        }
    }

    /// Evicts cold unprotected non-internal entries locally while holding
    /// `shard`'s write lock.
    ///
    /// Bounds local work to `net_added` when peer shards also hold entries so
    /// concurrent multi-shard installs do not drain shard 0 for peer excess,
    /// and leaves rare `Internal` eviction to round-robin
    /// [`Self::evict_global_excess`].
    fn evict_local_shard(
        &self,
        shard: &mut CacheShard,
        mut total: u64,
        net_added: u64,
        is_protected: &impl Fn(&CacheSlot) -> bool,
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        let mut freed = 0_u64;
        while total > self.capacity_bytes {
            let single_shard = shard.total_bytes() >= total;
            if !single_shard && freed >= net_added {
                break;
            }
            let (prefer_small, global_small, non_internal_main) =
                self.non_internal_evict_state(total);
            let other_shards_have_primary = if prefer_small {
                global_small > shard.queue(QueueKind::Small).bytes
            } else {
                non_internal_main > shard.queue(QueueKind::Main).bytes
            };
            let tier = if other_shards_have_primary {
                EvictTier::PrimaryNonInternal
            } else {
                EvictTier::AnyNonInternal
            };
            let step = shard.evict_step(prefer_small, tier, is_protected, evicted);
            if matches!(step, EvictStep::Empty) {
                break;
            }
            if let Some(bytes) = self.apply_evict_step(step, &mut total) {
                freed = freed.saturating_add(bytes);
            } else if !single_shard {
                // When peer shards also hold entries, stop stepping locally to
                // avoid repeatedly demoting hot entries in one shard.
                break;
            }
        }
        if freed > 0 {
            shard.maybe_compact();
        }
        total
    }

    /// Evicts global excess across shards round-robin without ever holding more
    /// than one shard lock at a time.
    ///
    /// Protects entries installed by the current batch across shards and drains
    /// non-internal queues (`Small` and `Main`) before touching `Internal`
    /// routing entries, lifting batch protection only when a batch itself
    /// exceeds `capacity_bytes`.
    fn evict_global_excess(
        &self,
        defer_shard: Option<usize>,
        protected: &ProtectedSet,
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        let mut shard_idx = self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (NUM_SHARDS - 1);
        if defer_shard == Some(shard_idx) {
            shard_idx = (shard_idx + 1) & (NUM_SHARDS - 1);
        }
        let mut visited = 0_usize;
        let mut empty_streak = 0_usize;
        let mut tier = EvictTier::PrimaryNonInternal;
        let mut respect_protected = true;

        let result = loop {
            let current = self.total_bytes.load(Ordering::Acquire);
            if current <= self.capacity_bytes {
                break current;
            }
            let current_shard = shard_idx;
            shard_idx = (shard_idx + 1) & (NUM_SHARDS - 1);
            visited = visited.saturating_add(1);

            let mut shard = self.write_shard(current_shard);
            let mut total = self.total_bytes.load(Ordering::Acquire);
            if total <= self.capacity_bytes {
                break total;
            }
            let target = ((total - self.capacity_bytes) / (NUM_SHARDS as u64)).max(1);
            let mut freed = 0_u64;
            let mut demotions = 0_usize;
            let mut progressed = false;

            while freed < target && total > self.capacity_bytes {
                let (prefer_small, _, _) = self.non_internal_evict_state(total);
                let step = shard.evict_step(
                    prefer_small,
                    tier,
                    &|slot| respect_protected && protected.is_protected(current_shard, slot),
                    evicted,
                );
                if matches!(step, EvictStep::Empty) {
                    break;
                }
                progressed = true;
                if let Some(bytes) = self.apply_evict_step(step, &mut total) {
                    freed = freed.saturating_add(bytes);
                } else if let EvictStep::Demoted { queue_len, .. } = step {
                    demotions += 1;
                    // Give peer shards a chance to yield cold entries before
                    // repeatedly demoting hot entries or cycling back onto
                    // an entry just demoted in a small active queue.
                    if (demotions >= 2 || demotions >= queue_len) && shard.total_bytes() < total {
                        break;
                    }
                }
            }
            if freed > 0 {
                shard.maybe_compact();
            }
            drop(shard);
            if progressed {
                empty_streak = 0;
            } else {
                empty_streak += 1;
                if empty_streak >= NUM_SHARDS {
                    match tier {
                        EvictTier::PrimaryNonInternal => tier = EvictTier::AnyNonInternal,
                        EvictTier::AnyNonInternal => tier = EvictTier::Internal,
                        EvictTier::Internal if respect_protected => {
                            respect_protected = false;
                            tier = EvictTier::PrimaryNonInternal;
                        }
                        EvictTier::Internal => break self.total_bytes.load(Ordering::Acquire),
                    }
                    empty_streak = 0;
                }
            }
        };
        if visited > 1 {
            self.evict_cursor.fetch_add(visited - 1, Ordering::Relaxed);
        }
        result
    }

    #[inline]
    fn read_shard(&self, idx: usize) -> RwLockReadGuard<'_, CacheShard> {
        self.shards[idx]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[inline]
    fn write_shard(&self, idx: usize) -> RwLockWriteGuard<'_, CacheShard> {
        self.shards[idx]
            .0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Returns the total number of cached entries across all shards.
    #[cfg(test)]
    fn len(&self) -> usize {
        (0..NUM_SHARDS).map(|s| self.read_shard(s).len).sum()
    }

    /// Returns the globally accounted bytes of all cached entries.
    #[cfg(test)]
    fn total_bytes(&self) -> u64 {
        self.total_bytes.load(Ordering::Acquire)
    }

    /// Verifies every shard's intrusive links, hash table, free list, ghost
    /// history, and global total/small/internal byte accounting in tests.
    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut sum_bytes = 0_u64;
        let mut sum_small_bytes = 0_u64;
        let mut sum_internal_bytes = 0_u64;
        for s in 0..NUM_SHARDS {
            let guard = self.write_shard(s);
            guard.assert_invariants();
            sum_bytes += guard.total_bytes();
            sum_small_bytes += guard.queue(QueueKind::Small).bytes;
            sum_internal_bytes += guard.queue(QueueKind::Internal).bytes;
        }
        assert_eq!(sum_bytes, self.total_bytes.load(Ordering::Acquire));
        assert_eq!(sum_small_bytes, self.small_bytes.load(Ordering::Acquire));
        assert_eq!(
            sum_internal_bytes,
            self.internal_bytes.load(Ordering::Acquire)
        );
        assert!(sum_bytes <= self.capacity_bytes);
    }
}

impl CacheShard {
    #[inline]
    const fn total_bytes(&self) -> u64 {
        self.queues[0].bytes + self.queues[1].bytes + self.queues[2].bytes
    }

    #[inline]
    fn slot(&self, idx: u32) -> Option<&CacheSlot> {
        match self.arena.get(idx as usize) {
            Some(ArenaSlot::Occupied(slot)) => Some(slot),
            _ => None,
        }
    }

    #[inline]
    fn slot_mut(&mut self, idx: u32) -> Option<&mut CacheSlot> {
        match self.arena.get_mut(idx as usize) {
            Some(ArenaSlot::Occupied(slot)) => Some(slot),
            _ => None,
        }
    }

    #[inline]
    const fn queue(&self, kind: QueueKind) -> &IntrusiveQueue {
        &self.queues[kind as usize]
    }

    #[inline]
    const fn queue_mut(&mut self, kind: QueueKind) -> &mut IntrusiveQueue {
        &mut self.queues[kind as usize]
    }

    /// Finds the occupied slot matching `(hash, key)` via intrusive chaining.
    #[inline]
    fn find_slot(&self, hash: u64, key: CacheKeyRef<'_>) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.buckets[(hash as usize) & mask];
        while idx != NONE_IDX {
            let slot = self.slot(idx)?;
            if slot.hash == hash && slot.matches_key(key) {
                return Some(idx);
            }
            idx = slot.bucket_next;
        }
        None
    }

    /// Performs a read-locked typed payload lookup returning any cached entry
    /// with `slot.epoch <= snap_epoch` (reporting `Hit` on equality and
    /// `StaleMiss` when older so callers can catch up via `ChildDelta`).
    fn lookup_latest_payload<T>(
        &self,
        hash: u64,
        key: CacheKeyRef<'_>,
        snap_epoch: u64,
        extract: impl FnOnce(&CachePayload) -> Option<T>,
    ) -> (Option<T>, CacheLookupResult) {
        let Some(slot) = self.find_slot(hash, key).and_then(|idx| self.slot(idx)) else {
            return (None, CacheLookupResult::Miss);
        };
        if slot.epoch == snap_epoch {
            if let Some(value) = extract(&slot.payload) {
                bump_frequency(&slot.frequency);
                return (Some(value), CacheLookupResult::Hit);
            }
            return (None, CacheLookupResult::Miss);
        }
        if slot.epoch < snap_epoch {
            if let Some(value) = extract(&slot.payload) {
                return (Some(value), CacheLookupResult::StaleMiss);
            }
            return (None, CacheLookupResult::StaleMiss);
        }
        (None, CacheLookupResult::Miss)
    }

    /// Performs a read-locked typed payload lookup with saturating 2-bit
    /// frequency bump on epoch match.
    fn lookup_payload<T>(
        &self,
        hash: u64,
        key: CacheKeyRef<'_>,
        epoch: u64,
        extract: impl FnOnce(&CachePayload) -> Option<T>,
    ) -> (Option<T>, CacheLookupResult) {
        let Some(slot) = self.find_slot(hash, key).and_then(|idx| self.slot(idx)) else {
            return (None, CacheLookupResult::Miss);
        };
        if slot.epoch == epoch {
            if let Some(value) = extract(&slot.payload) {
                bump_frequency(&slot.frequency);
                return (Some(value), CacheLookupResult::Hit);
            }
            return (None, CacheLookupResult::Miss);
        }
        let result = if slot.epoch < epoch {
            CacheLookupResult::StaleMiss
        } else {
            CacheLookupResult::Miss
        };
        (None, result)
    }

    /// Ensures the hash bucket table stays below 0.75 load factor.
    fn maybe_grow_buckets(&mut self) {
        if self.buckets.len() * 3 >= self.len.saturating_add(1) * 4 && !self.buckets.is_empty() {
            return;
        }
        let new_cap = (self.buckets.len() * 2).max(16);
        self.buckets.clear();
        self.buckets.resize(new_cap, NONE_IDX);
        for idx in 0..self.arena.len() {
            let Ok(idx_u32) = u32::try_from(idx) else {
                break;
            };
            if let Some(hash) = self.slot(idx_u32).map(|slot| slot.hash) {
                self.link_bucket(idx_u32, hash);
            }
        }
    }

    /// Links an occupied slot into its hash bucket chain in O(1).
    fn link_bucket(&mut self, idx: u32, hash: u64) {
        let bucket = (hash as usize) & (self.buckets.len() - 1);
        let prev_head = self.buckets[bucket];
        if let Some(slot) = self.slot_mut(idx) {
            slot.bucket_next = prev_head;
        }
        self.buckets[bucket] = idx;
    }

    /// Unlinks an occupied slot from its hash bucket chain.
    fn unlink_bucket(&mut self, hash: u64, target_idx: u32) {
        if self.buckets.is_empty() {
            return;
        }
        let mask = self.buckets.len() - 1;
        let bucket = (hash as usize) & mask;
        let mut cur = self.buckets[bucket];
        let mut prev = NONE_IDX;
        while cur != NONE_IDX {
            let next = match self.slot(cur) {
                Some(slot) => slot.bucket_next,
                None => return,
            };
            if cur == target_idx {
                if prev == NONE_IDX {
                    self.buckets[bucket] = next;
                } else if let Some(prev_slot) = self.slot_mut(prev) {
                    prev_slot.bucket_next = next;
                }
                if let Some(target_slot) = self.slot_mut(target_idx) {
                    target_slot.bucket_next = NONE_IDX;
                }
                return;
            }
            prev = cur;
            cur = next;
        }
    }

    /// Appends an unlinked occupied slot to the tail of `kind` in O(1).
    fn link_back(&mut self, kind: QueueKind, idx: u32) {
        let Some(bytes) = self.slot(idx).map(|slot| slot.bytes) else {
            return;
        };
        let old_tail = self.queue_mut(kind).tail;
        if let Some(slot) = self.slot_mut(idx) {
            slot.flags.set_queue(kind);
            slot.prev = old_tail;
            slot.next = NONE_IDX;
        }
        if old_tail != NONE_IDX {
            if let Some(prev_slot) = self.slot_mut(old_tail) {
                prev_slot.next = idx;
            }
        } else {
            self.queue_mut(kind).head = idx;
        }
        let queue = self.queue_mut(kind);
        queue.tail = idx;
        queue.len += 1;
        queue.bytes = queue.bytes.saturating_add(bytes);
    }

    /// Unlinks an occupied slot from its current queue in O(1), returning that queue.
    fn unlink(&mut self, idx: u32) -> Option<QueueKind> {
        let (kind, prev, next, bytes) = {
            let slot = self.slot_mut(idx)?;
            let info = (slot.flags.queue(), slot.prev, slot.next, slot.bytes);
            slot.prev = NONE_IDX;
            slot.next = NONE_IDX;
            info
        };
        if prev != NONE_IDX {
            if let Some(prev_slot) = self.slot_mut(prev) {
                prev_slot.next = next;
            }
        } else {
            self.queue_mut(kind).head = next;
        }
        if next != NONE_IDX {
            if let Some(next_slot) = self.slot_mut(next) {
                next_slot.prev = prev;
            }
        } else {
            self.queue_mut(kind).tail = prev;
        }
        let queue = self.queue_mut(kind);
        queue.len = queue.len.saturating_sub(1);
        queue.bytes = queue.bytes.saturating_sub(bytes);
        Some(kind)
    }

    /// Allocates a slot from the free list or grows the arena by one entry.
    fn alloc_slot(&mut self, slot: CacheSlot) -> Option<u32> {
        if self.free_head != NONE_IDX
            && let Some(ArenaSlot::Vacant { next_free }) = self.arena.get(self.free_head as usize)
        {
            let idx = self.free_head;
            self.free_head = *next_free;
            self.arena[idx as usize] = ArenaSlot::Occupied(slot);
            return Some(idx);
        }
        let idx = u32::try_from(self.arena.len()).ok()?;
        if idx == NONE_IDX {
            return None;
        }
        self.arena.push(ArenaSlot::Occupied(slot));
        Some(idx)
    }

    /// Replaces `arena[idx]` with a free-list node and returns the removed slot.
    fn recycle_slot(&mut self, idx: u32) -> Option<CacheSlot> {
        let entry = self.arena.get_mut(idx as usize)?;
        let prev = std::mem::replace(
            entry,
            ArenaSlot::Vacant {
                next_free: self.free_head,
            },
        );
        match prev {
            ArenaSlot::Occupied(slot) => {
                self.free_head = idx;
                Some(slot)
            }
            vacant @ ArenaSlot::Vacant { .. } => {
                *entry = vacant;
                None
            }
        }
    }

    /// Unlinks, deindexes, and recycles `idx` in O(1), returning
    /// `(hash, bytes, queue, payload)`.
    fn remove_slot(&mut self, idx: u32) -> Option<(u64, u64, QueueKind, CachePayload)> {
        let hash = self.slot(idx)?.hash;
        let queue = self.unlink(idx)?;
        self.unlink_bucket(hash, idx);
        let slot = self.recycle_slot(idx)?;
        self.len = self.len.saturating_sub(1);
        Some((slot.hash, slot.bytes, queue, slot.payload))
    }

    /// Compacts `arena` and `buckets` once more than 75% of a large arena is
    /// vacant (or an arena over 64 slots drains completely empty), rebuilding
    /// dense FIFO queues without an auxiliary remap table and releasing RSS.
    fn maybe_compact(&mut self) {
        let sparse =
            self.arena.len() > COMPACT_MIN_ARENA && self.len.saturating_mul(4) < self.arena.len();
        if !sparse && !(self.len == 0 && self.arena.len() > 64) {
            return;
        }
        let mut old_arena = std::mem::take(&mut self.arena);
        let old_queues = std::mem::replace(&mut self.queues, [IntrusiveQueue::new(); 3]);
        self.free_head = NONE_IDX;
        if self.len == 0 {
            self.buckets = Vec::new();
            self.trim_ghost(true);
            return;
        }
        self.arena = Vec::with_capacity(self.len);
        self.buckets = vec![NONE_IDX; self.len.saturating_mul(2).next_power_of_two().max(16)];
        for kind in QueueKind::ALL {
            let mut cur = old_queues[kind as usize].head;
            while cur != NONE_IDX {
                let Some(entry) = old_arena.get_mut(cur as usize) else {
                    break;
                };
                let ArenaSlot::Occupied(slot) = std::mem::replace(
                    entry,
                    ArenaSlot::Vacant {
                        next_free: NONE_IDX,
                    },
                ) else {
                    break;
                };
                cur = slot.next;
                let hash = slot.hash;
                let new_idx = self.arena.len() as u32;
                self.arena.push(ArenaSlot::Occupied(slot));
                self.link_bucket(new_idx, hash);
                self.link_back(kind, new_idx);
            }
        }
        self.len = self.arena.len();
        self.trim_ghost(true);
    }

    /// Inserts or replaces an entry while enforcing epoch monotonicity and
    /// same-epoch `InternalGraph` preservation, returning its [`ProtectedSlot`]
    /// on install or `None` when skipped as stale.
    fn insert_entry(
        &mut self,
        hash: u64,
        item: InstallItem,
        small_target_bytes: u64,
        deltas: &mut QueueDeltas,
        evicted: &mut Vec<CachePayload>,
    ) -> Option<ProtectedSlot> {
        let InstallItem {
            key,
            epoch,
            bytes,
            payload,
        } = item;
        let existing_idx = self.find_slot(hash, key.as_ref());
        if existing_idx.is_none()
            && self.free_head == NONE_IDX
            && self.arena.len() >= NONE_IDX as usize
        {
            evicted.push(payload);
            return None;
        }
        let mut preserved_freq = 0_u8;
        if let Some(existing_idx) = existing_idx
            && let Some(existing) = self.slot(existing_idx)
        {
            let stale_same_epoch = existing.epoch == epoch
                && matches!(
                    (&existing.payload, &payload),
                    (CachePayload::Body(old), CachePayload::Body(new))
                        if match (&old.entries, &new.entries) {
                            (BodyEntries::InternalGraph(_), BodyEntries::Internal { .. }) => true,
                            (BodyEntries::InternalGraph(old_g), BodyEntries::InternalGraph(new_g)) => {
                                old_g.graph_epoch() > new_g.graph_epoch()
                            }
                            _ => false,
                        }
                );
            if existing.epoch > epoch || stale_same_epoch {
                evicted.push(payload);
                return None;
            }
            if existing.epoch == epoch {
                preserved_freq = existing.frequency.load(Ordering::Relaxed);
            }
        }
        let Some((key_bytes, tree_key_len)) =
            pack_key_bytes(key.tree_key.as_bytes(), key.record_id.as_ref())
        else {
            evicted.push(payload);
            return None;
        };
        if let Some(existing_idx) = existing_idx
            && let Some((_, old_bytes, old_queue, old_payload)) = self.remove_slot(existing_idx)
        {
            deltas.record(old_queue, 0, old_bytes);
            evicted.push(old_payload);
        }

        self.maybe_grow_buckets();
        // Internal routing bodies and graphs (high miss cost, reused across
        // every query) enter the dedicated Internal queue at freq 0 so
        // non-internal churn evicts Small/Main first while hot internals earn
        // higher S3-FIFO frequency than cold one-hit internals when capacity
        // requires evicting internals. Ghost hits and large non-internal
        // entries enter Main; ordinary leaves, synopses, and records enter
        // Small for 1-touch warm-cache reuse.
        let queue = if key.kind == PartitionKind::Internal {
            QueueKind::Internal
        } else if self.ghost_set.contains(&hash) || bytes > small_target_bytes {
            QueueKind::Main
        } else {
            QueueKind::Small
        };
        let partition = key.partition;
        let slot = CacheSlot {
            hash,
            index: key.index,
            partition,
            epoch,
            bytes,
            payload,
            key_bytes,
            prev: NONE_IDX,
            next: NONE_IDX,
            bucket_next: NONE_IDX,
            tree_key_len,
            flags: SlotFlags::new(key.kind, queue),
            frequency: AtomicU8::new(preserved_freq),
        };
        let slot_idx = self.alloc_slot(slot)?;
        self.len += 1;
        self.link_bucket(slot_idx, hash);
        self.link_back(queue, slot_idx);
        deltas.record(queue, bytes, 0);
        Some(ProtectedSlot {
            partition,
            hash,
            epoch,
        })
    }

    /// Rotates past any protected entries in `kind` and returns the first
    /// unprotected head, or `None` if every entry in `kind` is protected.
    fn pick_unprotected_head(
        &mut self,
        kind: QueueKind,
        is_protected: &impl Fn(&CacheSlot) -> bool,
    ) -> Option<u32> {
        let len = self.queue(kind).len;
        for _ in 0..len {
            let head = self.queue(kind).head;
            if !self.slot(head).is_some_and(is_protected) {
                return Some(head);
            }
            self.unlink(head);
            self.link_back(kind, head);
        }
        None
    }

    /// Performs one O(1) S3-FIFO eviction or demotion step on an unprotected
    /// slot in the requested [`EvictTier`].
    fn evict_step(
        &mut self,
        prefer_small: bool,
        tier: EvictTier,
        is_protected: &impl Fn(&CacheSlot) -> bool,
        evicted: &mut Vec<CachePayload>,
    ) -> EvictStep {
        let (primary, secondary) = if prefer_small {
            (QueueKind::Small, QueueKind::Main)
        } else {
            (QueueKind::Main, QueueKind::Small)
        };
        let candidate = match tier {
            EvictTier::PrimaryNonInternal => self.pick_unprotected_head(primary, is_protected),
            EvictTier::AnyNonInternal => self
                .pick_unprotected_head(primary, is_protected)
                .or_else(|| self.pick_unprotected_head(secondary, is_protected)),
            EvictTier::Internal => self.pick_unprotected_head(QueueKind::Internal, is_protected),
        };
        let Some(idx) = candidate else {
            return EvictStep::Empty;
        };
        let Some(slot) = self.slot_mut(idx) else {
            return EvictStep::Empty;
        };
        let queue = slot.flags.queue();
        let slot_bytes = slot.bytes;
        let freq = slot.frequency.get_mut();
        if *freq == 0 {
            let Some((hash, freed, removed_queue, payload)) = self.remove_slot(idx) else {
                return EvictStep::Empty;
            };
            evicted.push(payload);
            if removed_queue == QueueKind::Small {
                self.ghost_insert(hash);
            }
            return EvictStep::Evicted {
                bytes: freed,
                queue: removed_queue,
            };
        }
        *freq = if queue == QueueKind::Small {
            0
        } else {
            *freq - 1
        };
        let queue_len = self.queue(queue).len;
        let dest = if queue == QueueKind::Internal {
            QueueKind::Internal
        } else {
            QueueKind::Main
        };
        self.unlink(idx);
        self.link_back(dest, idx);
        EvictStep::Demoted {
            graduated_small_bytes: if queue == QueueKind::Small {
                slot_bytes
            } else {
                0
            },
            queue_len,
        }
    }

    /// Remembers a compact 64-bit key digest evicted from the small queue,
    /// bounded relative to the shard's live count.
    fn ghost_insert(&mut self, hash: u64) {
        if self.ghost_set.insert(hash) {
            self.ghost_order.push_back(hash);
        }
        self.trim_ghost(false);
    }

    /// Bounds ghost history relative to `self.len`, optionally shrinking
    /// oversized tables during arena compaction.
    fn trim_ghost(&mut self, shrink: bool) {
        let limit = self.len.saturating_mul(2).saturating_add(64);
        while self.ghost_set.len() > limit {
            let Some(front) = self.ghost_order.pop_front() else {
                break;
            };
            self.ghost_set.remove(&front);
        }
        if shrink && self.ghost_set.capacity() > limit.saturating_mul(4) {
            self.ghost_set.shrink_to(limit);
        }
        if shrink && self.ghost_order.capacity() > limit.saturating_mul(4) {
            self.ghost_order.shrink_to(limit);
        }
    }

    /// Verifies every intrusive list, hash bucket chain, free-list, and
    /// byte-accounting invariant inside this shard.
    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut visited = vec![false; self.arena.len()];
        for kind in QueueKind::ALL {
            let queue = self.queues[kind as usize];
            let mut count = 0_usize;
            let mut bytes = 0_u64;
            let mut prev = NONE_IDX;
            let mut cur = queue.head;
            while cur != NONE_IDX {
                let cur_usize = cur as usize;
                assert!(!visited[cur_usize], "cycle or duplicate link at slot {cur}");
                visited[cur_usize] = true;
                let slot = self.slot(cur).expect("queue points to occupied slot");
                assert_eq!(slot.flags.queue(), kind);
                assert_eq!(
                    slot.flags.kind() == PartitionKind::Internal,
                    kind == QueueKind::Internal
                );
                assert_eq!(slot.prev, prev);
                let tree_len = usize::from(slot.tree_key_len);
                assert_eq!(
                    slot.hash,
                    hash_cache_key(
                        slot.index,
                        &slot.key_bytes[..tree_len],
                        slot.partition,
                        slot.flags.kind(),
                        &slot.key_bytes[tree_len..],
                    )
                );
                bytes += slot.bytes;
                count += 1;
                prev = cur;
                cur = slot.next;
            }
            assert_eq!(prev, queue.tail);
            assert_eq!(count, queue.len);
            assert_eq!(bytes, queue.bytes);
            if count == 0 {
                assert_eq!(queue.head, NONE_IDX);
                assert_eq!(queue.tail, NONE_IDX);
            }
        }
        assert_eq!(self.queues.iter().map(|q| q.len).sum::<usize>(), self.len);

        // Verify bucket table contains every live slot exactly once.
        let mut bucket_seen = 0_usize;
        for (bucket_idx, &head) in self.buckets.iter().enumerate() {
            let mut cur = head;
            while cur != NONE_IDX {
                let slot = self.slot(cur).expect("bucket points to occupied slot");
                assert_eq!((slot.hash as usize) & (self.buckets.len() - 1), bucket_idx);
                bucket_seen += 1;
                assert!(bucket_seen <= self.len, "cycle in hash bucket chain");
                cur = slot.bucket_next;
            }
        }
        assert_eq!(bucket_seen, self.len);

        let mut free_count = 0_usize;
        let mut cur = self.free_head;
        while cur != NONE_IDX {
            let cur_usize = cur as usize;
            assert!(
                !visited[cur_usize],
                "free list overlaps live or cycles at {cur}"
            );
            visited[cur_usize] = true;
            let ArenaSlot::Vacant { next_free } = self.arena[cur_usize] else {
                panic!("free list points to occupied slot {cur}");
            };
            free_count += 1;
            cur = next_free;
        }
        assert_eq!(self.len + free_count, self.arena.len());
        assert_eq!(self.ghost_set.len(), self.ghost_order.len());
    }
}

/// Increments a slot's 2-bit S3-FIFO frequency counter under a shared read lock.
///
/// Frequency is purely an eviction hint; relaxed atomics coordinate concurrent
/// readers without publishing body data.
#[inline]
fn bump_frequency(frequency: &AtomicU8) {
    let _ = frequency.try_update(Ordering::Relaxed, Ordering::Relaxed, |freq| {
        (freq < MAX_FREQUENCY).then_some(freq + 1)
    });
}

/// Conservative decoded-size estimate used to bound in-flight prefetch waves.
pub(super) fn estimated_body_bytes(header: &PartitionHeader, dimension: usize) -> usize {
    if header.level() > 1 {
        InternalBody::checked_bytes(header.entry_count() as usize, dimension)
            .map_or(usize::MAX, |bytes| {
                bytes.saturating_add(size_of::<CachedBody>())
            })
    } else {
        // Sign words, factors, and ID overhead per entry plus the center.
        (header.entry_count() as usize)
            .saturating_mul((dimension / 8).saturating_add(64))
            .saturating_add(dimension.saturating_mul(2))
    }
}

/// The snapshot authority for a body read.
pub(crate) struct BodyRequest<'a> {
    pub(crate) tree_key: &'a TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) header: &'a PartitionHeader,
}

/// Cold-read descriptor carrying only the cache key, snapshot Header, and raw scan range.
pub(super) struct BodyScan {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    body: BodyKind,
}

/// The partition body kinds a [`BodyScan`] can decode.
#[derive(Clone, Copy)]
pub(super) enum BodyKind {
    Leaf,
    Internal,
}

impl BodyKind {
    pub(super) const fn from_level(level: u32) -> Self {
        if level > 1 {
            Self::Internal
        } else {
            Self::Leaf
        }
    }

    const fn partition_kind(self) -> PartitionKind {
        match self {
            Self::Leaf => PartitionKind::Leaf,
            Self::Internal => PartitionKind::Internal,
        }
    }
}

impl BodyScan {
    /// Builds a cold scan descriptor for a known cache miss without re-probing `PartitionCache`.
    pub(super) fn new(
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
        body: BodyKind,
    ) -> Result<Self> {
        let range = match body {
            BodyKind::Leaf => {
                LogicalRange::leaf_body(manifest, request.tree_key, request.partition)?
            }
            BodyKind::Internal => {
                LogicalRange::child_entries(manifest, request.tree_key, request.partition)?
            }
        };
        Ok(Self {
            key: CacheKey::new(
                manifest.logical_index_id(),
                request.tree_key.clone(),
                request.partition,
                body.partition_kind(),
            ),
            header: *request.header,
            range,
            body,
        })
    }
}

/// Validates one raw Leaf Entry key of a leaf-body range starting at the
/// leaf's `LeafCenter` key, returning the terminal Record ID bytes.
fn parse_raw_leaf_entry_key<'a>(center_key: &[u8], raw_key: &'a [u8]) -> Result<&'a [u8]> {
    let (subkind, partition_prefix) = center_key
        .split_last()
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let rest = raw_key
        .strip_prefix(partition_prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    match rest.split_first() {
        Some((&entry, id)) if entry == subkind + 1 => parse_raw_leaf_key(&[], id),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Validates one raw Leaf Entry key against its range prefix, returning the
/// terminal Record ID bytes without allocating a `LogicalKey`.
fn parse_raw_leaf_key<'a>(prefix: &[u8], raw_key: &'a [u8]) -> Result<&'a [u8]> {
    let suffix = raw_key
        .strip_prefix(prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if suffix.is_empty() || suffix.len() > MAX_RECORD_ID_BYTES {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(suffix)
}

/// Validates one raw Child Entry key against its range prefix, returning the
/// child `PartitionKey` without allocating a `LogicalKey`.
fn parse_raw_child_key(prefix: &[u8], raw_key: &[u8]) -> Result<PartitionKey> {
    let suffix = raw_key
        .strip_prefix(prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let bytes: [u8; 8] = suffix
        .try_into()
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    PartitionKey::new(u64::from_be_bytes(bytes)).map_err(|_| Error::new(ErrorKind::Corruption))
}

/// Typed incremental body accumulator owned by [`BodyDecoder`].
enum DecoderBody {
    Leaf(LeafBodyBuilder),
    Internal(InternalBodyBuilder),
}

/// Incremental raw-scan decoder shared by search miss batches and maintenance
/// internal-body scans.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    body: DecoderBody,
}

impl BodyDecoder {
    fn new(scan: BodyScan, manifest: &IndexManifest, limits: ScanLimits) -> Self {
        let dimension = manifest.config().dimension();
        // Do not trust an unchecked Header to request an unbounded allocation.
        // Multi-page bodies grow only as actual validated entries arrive.
        let initial_items = (scan.header.entry_count() as usize).min(limits.item_limit);
        let body = match scan.body {
            BodyKind::Leaf => DecoderBody::Leaf(LeafBodyBuilder::new(manifest, initial_items)),
            BodyKind::Internal => {
                DecoderBody::Internal(InternalBodyBuilder::new(dimension, initial_items))
            }
        };
        Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            body,
        }
    }

    fn finish(self) -> Result<(CacheKey, Arc<CachedBody>)> {
        let expected = self.header.entry_count() as usize;
        let epoch = self.header.cache_epoch();
        let body = match self.body {
            DecoderBody::Leaf(builder) => {
                if builder.len() != expected {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                CachedBody::from_leaf_body(epoch, builder.finish()?)
            }
            DecoderBody::Internal(builder) => CachedBody::from_internal_body(
                epoch,
                self.header.level(),
                builder.finish(expected, self.header.child_digest())?,
            ),
        };
        Ok((self.key, Arc::new(body)))
    }
}

impl LockstepDecoder for BodyDecoder {
    fn next_leg(&self) -> Option<(&LogicalRange, Option<&LogicalScanCursor>)> {
        (!self.done).then_some((&self.range, self.cursor.as_ref()))
    }

    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.done = next_cursor.is_none();
        self.cursor = next_cursor;
        let codec = ValueCodec::for_index(manifest);
        let prefix = self.range.prefix();
        let expected_count = self.header.entry_count() as usize;
        match &mut self.body {
            DecoderBody::Leaf(builder) => {
                // The range starts at the exact `LeafCenter` key; Leaf Entry
                // keys replace its final subkind byte with `LeafEntry`.
                let center_key = prefix;
                for (raw_key, raw_value) in items {
                    if !builder.has_center() {
                        if raw_key.as_ref() != center_key {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        builder.set_center(codec.decode_leaf_center(raw_value)?)?;
                        continue;
                    }
                    if builder.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let id = parse_raw_leaf_entry_key(center_key, &raw_key)?;
                    builder.push_raw(id, raw_value, codec)?;
                }
            }
            DecoderBody::Internal(builder) => {
                builder.push_raw_page(prefix, codec, expected_count, items)?;
            }
        }
        Ok(())
    }
}

/// Awaits `future` and reports whether it resolved synchronously on its first
/// poll (ready-only storage) without ever yielding to the async executor.
async fn await_observing_readiness<F: std::future::Future>(future: F) -> (F::Output, bool) {
    let mut future = std::pin::pin!(future);
    let mut polls = 0usize;
    std::future::poll_fn(|cx| {
        polls += 1;
        future.as_mut().poll(cx).map(|output| (output, polls == 1))
    })
    .await
}

/// One raw range leg decoded incrementally by [`scan_lockstep`].
trait LockstepDecoder {
    /// The range and resume cursor of the next page; `None` once complete.
    fn next_leg(&self) -> Option<(&LogicalRange, Option<&LogicalScanCursor>)>;

    /// Decodes one page of the current leg and records its continuation.
    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()>;
}

/// Shared lockstep raw-scan loop for every body kind: each round issues one
/// `batch_scan_raw_validated` over the next page of every unfinished decoder.
///
/// Real async I/O yields naturally on `Poll::Pending`, so cooperative yields
/// are inserted only when a multi-page scan resolves synchronously on
/// ready-only storage.
async fn scan_lockstep<R, D, C>(
    reader: &mut R,
    manifest: &IndexManifest,
    decoders: &mut [D],
    limits: ScanLimits,
    check: &C,
) -> Result<()>
where
    R: LogicalReader,
    D: LockstepDecoder,
    C: Fn() -> Result<()> + ?Sized,
{
    let mut active = Vec::with_capacity(decoders.len());
    loop {
        active.clear();
        let legs: Vec<_> = decoders
            .iter()
            .enumerate()
            .filter_map(|(idx, decoder)| {
                let leg = decoder.next_leg()?;
                active.push(idx);
                Some(leg)
            })
            .collect();
        if legs.is_empty() {
            return Ok(());
        }
        check()?;
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&legs, limits)).await;
        let pages = pages?;
        drop(legs);
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut any_remaining = false;
        for (&idx, (items, next_cursor)) in active.iter().zip(pages) {
            any_remaining |= next_cursor.is_some();
            decoders[idx].push_page(items, next_cursor, manifest)?;
        }
        if resolved_immediately && any_remaining {
            tokio::task::yield_now().await;
            check()?;
        }
    }
}

/// Scans `scans` in lockstep, validating every body's exact entry count
/// against its snapshot Header before returning any completed body.
async fn scan_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<(CacheKey, Arc<CachedBody>)>> {
    let mut decoders: Vec<BodyDecoder> = scans
        .into_iter()
        .map(|scan| BodyDecoder::new(scan, manifest, limits))
        .collect();
    scan_lockstep(reader, manifest, &mut decoders, limits, check).await?;
    decoders.into_iter().map(BodyDecoder::finish).collect()
}

/// Per-page byte bound for `ChildDelta` window scans; one window holds at most
/// `CHILD_DELTA_WINDOW` key-only deltas.
const CHILD_DELTA_SCAN_BYTES: usize = 1 << 20;

/// Net membership change folded from one contiguous `ChildDelta` epoch window.
///
/// Owns the replay rules shared by search catch-up and `Index::verify`:
/// epochs are folded contiguously from the window start through its end,
/// Partition Keys are never reused (a key is added at most once, removed at
/// most once, and never re-added after removal), and a key added then removed
/// inside the window cancels out. Every violation is `Corruption`.
pub(crate) struct ChildDeltaFold {
    next_epoch: u64,
    end_epoch: u64,
    added: BTreeSet<PartitionKey>,
    removed: BTreeSet<PartitionKey>,
}

impl ChildDeltaFold {
    /// Starts a fold over `ChildDelta(from_epoch..=end_epoch)`.
    pub(crate) const fn new(from_epoch: u64, end_epoch: u64) -> Self {
        Self {
            next_epoch: from_epoch,
            end_epoch,
            added: BTreeSet::new(),
            removed: BTreeSet::new(),
        }
    }

    /// Folds the delta committed at `epoch`, which must be the next epoch of
    /// the window.
    pub(crate) fn push(&mut self, epoch: u64, delta: &ChildDelta) -> Result<()> {
        if epoch != self.next_epoch || epoch > self.end_epoch {
            return Err(Error::new(ErrorKind::Corruption));
        }
        self.next_epoch = epoch
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        for &child in delta.added() {
            if self.removed.contains(&child) || !self.added.insert(child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        for &child in delta.removed() {
            if !self.added.remove(&child) && !self.removed.insert(child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        Ok(())
    }

    /// Verifies every epoch through the window end was folded and returns the
    /// disjoint `(net_added, net_removed)` key sets.
    pub(crate) fn finish(self) -> Result<(BTreeSet<PartitionKey>, BTreeSet<PartitionKey>)> {
        if self.end_epoch.checked_add(1) != Some(self.next_epoch) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok((self.added, self.removed))
    }
}

/// One stale cached internal body to advance to `header` through its
/// `ChildDelta` window.
pub(super) struct CatchUp<'a> {
    pub(super) tree_key: &'a TreeKey,
    pub(super) partition: PartitionKey,
    pub(super) header: PartitionHeader,
    pub(super) cached: Arc<CachedBody>,
}

/// Net strictly-ascending, pairwise-disjoint changes replayed from a contiguous
/// `ChildDelta` epoch window together with fetched added `ChildEntry` projections.
struct ReplayedDelta {
    net_removed: Vec<PartitionKey>,
    fetched_added: InternalBody,
}

/// Advances every stale cached body in `items` to its snapshot Header in one
/// batched `ChildDelta` wave, returning the advanced bodies in request order.
///
/// Callers own cache installation, which differs between search waves and
/// maintenance loads.
pub(super) async fn catch_up_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp<'_>],
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> Result<Vec<Arc<CachedBody>>> {
    let deltas = fetch_child_deltas_batch(reader, manifest, items, check).await?;
    items
        .iter()
        .zip(deltas)
        .map(|(item, delta)| apply_cached_internal_delta(&item.cached, &delta, item.header))
        .collect()
}

/// Scans `ChildDelta(cached_epoch + 1 ..= snap_epoch)` across `items` in
/// lockstep raw scan waves, folds each window with [`ChildDeltaFold`], and
/// fetches all net-added `ChildEntry`s in bounded batched point reads.
async fn fetch_child_deltas_batch<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp<'_>],
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> Result<Vec<ReplayedDelta>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let limits = ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: CHILD_DELTA_SCAN_BYTES,
    };

    struct DeltaLeg {
        range: LogicalRange,
        prefix: Vec<u8>,
        cursor: Option<LogicalScanCursor>,
        fold: ChildDeltaFold,
    }

    let mut legs = Vec::with_capacity(items.len());
    for item in items {
        let cached_epoch = item.cached.epoch();
        let snap_epoch = item.header.cache_epoch();
        if cached_epoch >= snap_epoch || snap_epoch - cached_epoch > CHILD_DELTA_WINDOW {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let from_epoch = cached_epoch + 1;
        legs.push(DeltaLeg {
            range: LogicalRange::child_deltas_window(
                manifest,
                item.tree_key,
                item.partition,
                from_epoch,
                snap_epoch,
            )?,
            prefix: keys::child_delta_prefix(index, item.tree_key, item.partition),
            cursor: None,
            fold: ChildDeltaFold::new(from_epoch, snap_epoch),
        });
    }

    let mut active: Vec<usize> = (0..legs.len()).collect();
    let mut next_active = Vec::new();
    while !active.is_empty() {
        check()?;
        let scan_legs: Vec<_> = active
            .iter()
            .map(|&idx| (&legs[idx].range, legs[idx].cursor.as_ref()))
            .collect();
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&scan_legs, limits)).await;
        let pages = pages?;
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        next_active.clear();
        for (&idx, (page, next_cursor)) in active.iter().zip(pages) {
            let leg = &mut legs[idx];
            for (raw_key, raw_value) in page {
                let epoch = keys::parse_raw_child_delta_key(&leg.prefix, &raw_key)?;
                leg.fold.push(epoch, &ChildDelta::decode_raw(&raw_value)?)?;
            }
            leg.cursor = next_cursor;
            if leg.cursor.is_some() {
                next_active.push(idx);
            }
        }
        std::mem::swap(&mut active, &mut next_active);
        if resolved_immediately && !active.is_empty() {
            super::cooperate(check).await?;
        }
    }

    // Collect every net-added ChildEntry key to fetch in one batched wave.
    let mut net_removed = Vec::with_capacity(legs.len());
    let mut flat_keys: Vec<(usize, PartitionKey, LogicalKey)> = Vec::new();
    let mut builders = Vec::with_capacity(legs.len());
    for (idx, leg) in legs.into_iter().enumerate() {
        let (added, removed) = leg.fold.finish()?;
        builders.push(AddedChildren::new(added.len(), dim)?);
        for child in added {
            flat_keys.push((
                idx,
                child,
                LogicalKey::ChildEntry {
                    index,
                    tree_key: items[idx].tree_key.clone(),
                    partition: items[idx].partition,
                    child,
                },
            ));
        }
        net_removed.push(removed.into_iter().collect::<Vec<_>>());
    }

    const FETCH_CHUNK: usize = 256;
    for chunk in flat_keys.chunks(FETCH_CHUNK) {
        check()?;
        let keys: Vec<LogicalKey> = chunk.iter().map(|(_, _, k)| k.clone()).collect();
        let values = reader.batch_get(keys).await?;
        for ((idx, child, _), value) in chunk.iter().zip(values) {
            let entry =
                expect_child_entry(value)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            if entry.centroid().len() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            builders[*idx].push(*child, entry.centroid(), entry.model().dispersion());
        }
    }

    Ok(net_removed
        .into_iter()
        .zip(builders)
        .map(|(net_removed, added)| ReplayedDelta {
            net_removed,
            fetched_added: added.finish(dim),
        })
        .collect())
}

/// Ascending SoA accumulator for one window's fetched net-added children.
struct AddedChildren {
    keys: Vec<PartitionKey>,
    centroids: Vec<f32>,
    dispersions: Vec<f64>,
    digest: u128,
}

impl AddedChildren {
    fn new(count: usize, dimension: usize) -> Result<Self> {
        let (keys, centroids) = try_alloc_soa_buffers(count, dimension)?;
        Ok(Self {
            keys,
            centroids,
            dispersions: Vec::new(),
            digest: 0,
        })
    }

    fn push(&mut self, child: PartitionKey, centroid: &[f32], dispersion: f64) {
        push_lazy_dispersion(&mut self.dispersions, self.keys.len(), dispersion);
        self.keys.push(child);
        self.centroids.extend_from_slice(centroid);
        self.digest = self
            .digest
            .wrapping_add(child_entry_digest_u128(child, centroid, dispersion));
    }

    fn finish(self, dimension: usize) -> InternalBody {
        InternalBody::from_parts_with_digest(
            dimension,
            self.keys,
            self.centroids,
            self.dispersions,
            self.digest.to_be_bytes(),
        )
    }
}

/// Applies one replayed delta to a cached internal body (`Internal` or
/// `InternalGraph`), preserving `Arc<Base>` + `Arc<Graph>` zero-copy when
/// `header.graph_epoch()` matches the cached graph and compacting otherwise.
fn apply_cached_internal_delta(
    cached: &CachedBody,
    delta: &ReplayedDelta,
    header: PartitionHeader,
) -> Result<Arc<CachedBody>> {
    match cached.entries() {
        BodyEntries::InternalGraph(graph)
            if header.graph_epoch() > 0 && graph.graph_epoch() == header.graph_epoch() =>
        {
            let next = graph.apply_delta(&delta.net_removed, &delta.fetched_added, header)?;
            Ok(Arc::new(CachedBody::from_internal_graph_body(next)))
        }
        BodyEntries::InternalGraph(graph) => {
            let compacted =
                graph.compact_with_delta(&delta.net_removed, &delta.fetched_added, header)?;
            Ok(Arc::new(CachedBody::from_internal_body(
                header.cache_epoch(),
                header.level(),
                compacted,
            )))
        }
        BodyEntries::Internal { level, body } if *level == header.level() => {
            let next = body.apply_delta(
                &delta.net_removed,
                &delta.fetched_added,
                header.entry_count() as usize,
                header.child_digest(),
            )?;
            Ok(Arc::new(CachedBody::from_internal_body(
                header.cache_epoch(),
                header.level(),
                next,
            )))
        }
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// How a probed cached internal body serves one snapshot Header.
enum InternalProbe {
    /// The cached body exactly matches the Header.
    Hit(Arc<CachedBody>),
    /// The cached body can be advanced through the `ChildDelta` window.
    Stale(Arc<CachedBody>),
    /// No usable cached body; a full `ChildEntry` scan is required.
    Miss,
}

impl InternalProbe {
    fn classify(cached: Option<Arc<CachedBody>>, header: PartitionHeader) -> Self {
        match cached {
            Some(body) if body.matches_internal_header(header) => Self::Hit(body),
            Some(body) if body.can_catch_up_internal(header) => Self::Stale(body),
            _ => Self::Miss,
        }
    }
}

/// Loads up to [`BODY_PREFETCH_BATCH`] cache misses in lockstep `batch_scan`
/// rounds, catching up any warm-stale internal misses via `ChildDelta` when
/// within `CHILD_DELTA_WINDOW`, and validating every body before batch-installing
/// completed entries into `cache`.
pub(super) async fn load_bodies_lockstep<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    if scans.is_empty() {
        return Ok(Vec::new());
    }
    let total = scans.len();
    let mut results: Vec<Option<Arc<CachedBody>>> = vec![None; total];
    let mut to_install: Vec<(CacheKey, Arc<CachedBody>)> = Vec::new();
    let mut stale_scans: Vec<(usize, BodyScan)> = Vec::new();
    let mut stale_bodies: Vec<Arc<CachedBody>> = Vec::new();
    let mut cold_indices: Vec<usize> = Vec::new();
    let mut cold_scans: Vec<BodyScan> = Vec::new();

    for (idx, scan) in scans.into_iter().enumerate() {
        let cached = (matches!(scan.body, BodyKind::Internal) && cache.capacity_bytes() > 0)
            .then(|| {
                cache.peek_latest_internal(
                    scan.key.index,
                    &scan.key.tree_key,
                    scan.key.partition,
                    scan.header.cache_epoch(),
                )
            })
            .flatten();
        match InternalProbe::classify(cached, scan.header) {
            InternalProbe::Hit(body) => results[idx] = Some(body),
            InternalProbe::Stale(body) => {
                stale_bodies.push(body);
                stale_scans.push((idx, scan));
            }
            InternalProbe::Miss => {
                cold_indices.push(idx);
                cold_scans.push(scan);
            }
        }
    }

    if !stale_scans.is_empty() {
        let items: Vec<CatchUp<'_>> = stale_scans
            .iter()
            .zip(stale_bodies)
            .map(|((_, scan), cached)| CatchUp {
                tree_key: &scan.key.tree_key,
                partition: scan.key.partition,
                header: scan.header,
                cached,
            })
            .collect();
        let updated = catch_up_bodies(txn, manifest, &items, check).await?;
        drop(items);
        for ((idx, scan), body) in stale_scans.into_iter().zip(updated) {
            results[idx] = Some(Arc::clone(&body));
            to_install.push((scan.key, body));
        }
    }

    if !cold_scans.is_empty() {
        let completed =
            scan_bodies_lockstep(txn, manifest, cold_scans, BODY_SCAN_LIMITS, check).await?;
        for (idx, (key, body)) in cold_indices.into_iter().zip(completed) {
            results[idx] = Some(Arc::clone(&body));
            to_install.push((key, body));
        }
    }

    if !to_install.is_empty() {
        cache.install_batch(to_install);
    }
    results
        .into_iter()
        .map(|slot| slot.ok_or_else(|| Error::new(ErrorKind::Backend)))
        .collect()
}

/// Loads one internal partition's contiguous `Arc<InternalBody>` for
/// maintenance (training or asynchronous graph builds), reusing exact cache
/// hits, catching up via `ChildDelta` when within `CHILD_DELTA_WINDOW`, and
/// falling back to a full raw `ChildEntry` scan only on cold misses.
///
/// Every path validates the exact count and homomorphic `child_digest`
/// against `header`; caught-up and scanned bodies are installed into `cache`
/// when it is enabled.
#[expect(
    clippy::too_many_arguments,
    reason = "shared single-partition internal body loader with cache catch-up and scan limits"
)]
pub(crate) async fn load_internal_body<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Arc<InternalBody>> {
    if header.level() <= 1 {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let cache = cache.filter(|c| c.capacity_bytes() > 0);
    let cached = cache.and_then(|cache| {
        cache.lookup_latest_internal(
            manifest.logical_index_id(),
            tree_key,
            partition,
            header.cache_epoch(),
        )
    });
    let (key, loaded) = match InternalProbe::classify(cached, header) {
        InternalProbe::Hit(cached) => return cached.compact_internal_body(),
        InternalProbe::Stale(cached) => {
            let item = [CatchUp {
                tree_key,
                partition,
                header,
                cached,
            }];
            let updated = catch_up_bodies(reader, manifest, &item, check)
                .await?
                .pop()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let key = CacheKey::new(
                manifest.logical_index_id(),
                tree_key.clone(),
                partition,
                PartitionKind::Internal,
            );
            (key, updated)
        }
        InternalProbe::Miss => {
            let request = BodyRequest {
                tree_key,
                partition,
                header: &header,
            };
            let scan = BodyScan::new(manifest, &request, BodyKind::Internal)?;
            scan_bodies_lockstep(reader, manifest, vec![scan], limits, check)
                .await?
                .pop()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?
        }
    };
    let body = loaded.compact_internal_body()?;
    if let Some(cache) = cache {
        cache.install(key, loaded);
    }
    Ok(body)
}

/// Loads a wave of internal partition bodies in lockstep raw-scan rounds,
/// reusing cached `Internal` or `InternalGraph` bodies on epoch match, catching
/// up stale cached entries via `ChildDelta`, and batch-installing newly scanned
/// bodies when `cache` is enabled (ADR 0023).
#[expect(
    clippy::too_many_arguments,
    reason = "wave reader binds logical reader, manifest, tree key, body headers, optional cache, scan limits, control check, and visitor callback"
)]
pub(crate) async fn visit_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
    visit: &mut impl FnMut(usize, PartitionKey, &[f32]) -> Result<()>,
) -> Result<()> {
    if bodies.is_empty() {
        return Ok(());
    }
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    let cached = match cache {
        Some(cache) => cache.lookup_latest_internal_batch(bodies.len(), |i| {
            let (partition, header) = bodies[i];
            (
                CacheKeyRef::new(
                    manifest.logical_index_id(),
                    tree_key,
                    partition,
                    PartitionKind::Internal,
                ),
                header.cache_epoch(),
            )
        }),
        None => vec![None; bodies.len()],
    };

    let mut stale_indices = Vec::new();
    let mut stale: Vec<CatchUp<'_>> = Vec::new();
    let mut miss_indices = Vec::new();
    let mut miss_scans = Vec::new();
    for (index, (&(partition, header), hit)) in bodies.iter().zip(cached).enumerate() {
        match InternalProbe::classify(hit, header) {
            InternalProbe::Hit(body) => {
                visit_cached_internal_body(index, header, &body, check, visit)?
            }
            InternalProbe::Stale(cached) => {
                stale_indices.push(index);
                stale.push(CatchUp {
                    tree_key,
                    partition,
                    header,
                    cached,
                });
            }
            InternalProbe::Miss => {
                let request = BodyRequest {
                    tree_key,
                    partition,
                    header: &header,
                };
                miss_indices.push(index);
                miss_scans.push(BodyScan::new(manifest, &request, BodyKind::Internal)?);
            }
        }
    }

    let mut to_install: Vec<(CacheKey, Arc<CachedBody>)> = Vec::new();
    if !stale.is_empty() {
        let updated = catch_up_bodies(reader, manifest, &stale, check).await?;
        for ((index, item), body) in stale_indices.into_iter().zip(&stale).zip(updated) {
            visit_cached_internal_body(index, item.header, &body, check, visit)?;
            to_install.push((
                CacheKey::new(
                    manifest.logical_index_id(),
                    tree_key.clone(),
                    item.partition,
                    PartitionKind::Internal,
                ),
                body,
            ));
        }
    }

    if !miss_scans.is_empty() {
        let completed = scan_bodies_lockstep(reader, manifest, miss_scans, limits, check).await?;
        for (index, (key, body)) in miss_indices.into_iter().zip(completed) {
            visit_cached_internal_body(index, bodies[index].1, &body, check, visit)?;
            to_install.push((key, body));
        }
    }
    if let Some(cache) = cache
        && !to_install.is_empty()
    {
        cache.install_batch(to_install);
    }
    Ok(())
}

/// Validates and visits every live child entry of an internal `CachedBody`,
/// polling `check` every 64 entries so warm-cache and post-scan loops stay
/// cooperatively cancellable.
fn visit_cached_internal_body(
    index: usize,
    header: PartitionHeader,
    body: &CachedBody,
    check: &(impl Fn() -> Result<()> + Sync),
    visit: &mut impl FnMut(usize, PartitionKey, &[f32]) -> Result<()>,
) -> Result<()> {
    if !body.matches_internal_header(header) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    check()?;
    match body.entries() {
        BodyEntries::Internal { body: internal, .. } => {
            for (ordinal, &child) in internal.keys().iter().enumerate() {
                if ordinal > 0 && ordinal % 64 == 0 {
                    check()?;
                }
                visit(index, child, internal.centroid(ordinal))?;
            }
        }
        BodyEntries::InternalGraph(graph) => {
            for (ordinal, (child, centroid, _)) in graph.live_children().enumerate() {
                if ordinal > 0 && ordinal % 64 == 0 {
                    check()?;
                }
                visit(index, child, centroid)?;
            }
        }
        BodyEntries::Leaf { .. } => return Err(Error::new(ErrorKind::Corruption)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use metrics_util::debugging::DebuggingRecorder;

    use crate::api::{
        DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        PartitionKey, Result, SynopsisConfig, Value,
    };
    use crate::observe::test_support::{counter_sum, snapshot_counters};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, LogicalKey, TreeKey};
    use crate::storage::test_support::{
        MockReadTxn, TestRng, empty_tree_key, id, pk, test_manifest,
    };
    use crate::storage::values::{
        ChildEntry, DrainHeader, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid,
        PartitionHeader, PartitionSynopsis, PartitionTransition, PersistentValue, ValueCodec,
        expect_header,
    };

    use super::super::rabitq::{LeafCenter, ValidatedRaBitQ};
    use super::{
        BodyEntries, BodyKind, BodyRequest, BodyScan, CacheKey, CacheKeyRef, CachedBody,
        CachedRecordInstall, CachedSynopsisInstall, InternalBody, InternalBodyBuilder, LeafBody,
        NUM_SHARDS, PartitionCache, PartitionKind, body_entry_bytes, load_bodies_lockstep,
        record_entry_bytes,
    };

    fn index() -> LogicalIndexId {
        id(7)
    }

    /// Looks up one body through the production batch path.
    fn lookup(cache: &PartitionCache, key: CacheKeyRef<'_>, epoch: u64) -> Option<Arc<CachedBody>> {
        cache.lookup_batch(&[(key, epoch)]).pop().flatten()
    }

    fn manifest() -> IndexManifest {
        test_manifest(
            7,
            IndexConfig::new(1, Metric::L2).expect("valid config"),
            [7; 32],
        )
    }

    fn tree_key() -> TreeKey {
        empty_tree_key()
    }

    fn key(partition: u64, kind: PartitionKind) -> CacheKey {
        CacheKey::new(index(), tree_key(), pk(partition), kind)
    }

    fn leaf_entry() -> LeafEntry {
        LeafEntry::new(
            Vec::new(),
            ValidatedRaBitQ::encode_origin(&[1.0])
                .map(ValidatedRaBitQ::into_bytes)
                .expect("valid vector"),
        )
    }

    fn child_entry() -> ChildEntry {
        ChildEntry::new(vec![1.0])
    }

    fn cached_leaf_body(epoch: u64, ids: &[&[u8]]) -> Arc<CachedBody> {
        let entries: Vec<(Bytes, LeafEntry)> = ids
            .iter()
            .map(|id| (Bytes::copy_from_slice(id), leaf_entry()))
            .collect();
        let leaf = LeafBody::from_test_entries(LeafCenter::origin(1).unwrap(), &[], entries);
        Arc::new(CachedBody::from_leaf_body(epoch, leaf))
    }

    fn cached_internal_body(epoch: u64, children: &[u64]) -> Arc<CachedBody> {
        let entries: Vec<(PartitionKey, ChildEntry)> = children
            .iter()
            .map(|child| (pk(*child), child_entry()))
            .collect();
        Arc::new(CachedBody::from_internal_body(
            epoch,
            2,
            InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap(),
        ))
    }

    fn empty_tree_body_bytes(body: &CachedBody) -> u64 {
        body_entry_bytes(0, body.bytes)
    }

    fn leaf_ids(body: &CachedBody) -> Vec<Bytes> {
        match body.entries() {
            BodyEntries::Leaf { body } => (0..body.len())
                .map(|row| Bytes::copy_from_slice(body.record_id(row)))
                .collect(),
            BodyEntries::Internal { .. } | BodyEntries::InternalGraph(_) => {
                panic!("expected a leaf body")
            }
        }
    }

    fn record_install(
        tree: &TreeKey,
        partition: u64,
        id: &[u8],
        epoch: u64,
        vector: &Arc<[f32]>,
    ) -> CachedRecordInstall {
        CachedRecordInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(partition),
            record_id: Bytes::copy_from_slice(id),
            epoch,
            vector: Arc::clone(vector),
        }
    }

    fn leaf_scans(manifest: &IndexManifest, counts: &[u32], epoch: u64) -> Vec<BodyScan> {
        let tree = tree_key();
        counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let part = i as u64 + 1;
                let parent_hint = (part != 1).then_some(pk(1));
                let header =
                    PartitionHeader::new(1, count, epoch, parent_hint, PartitionTransition::Ready)
                        .expect("header");
                let req = BodyRequest {
                    tree_key: &tree,
                    partition: pk(part),
                    header: &header,
                };
                BodyScan::new(manifest, &req, BodyKind::Leaf).expect("scan")
            })
            .collect()
    }

    #[test]
    fn expanded_leaf_body_does_not_retain_the_packed_wire_buffer_and_packs_ids() {
        let packed = ValidatedRaBitQ::encode_origin(&[1.0; 768])
            .map(ValidatedRaBitQ::into_bytes)
            .expect("valid code");
        let mut wire = vec![b'i', b'd'];
        wire.extend_from_slice(&packed);
        let wire = Bytes::from(wire);
        let entry = (wire.slice(..2), LeafEntry::new(Vec::new(), wire.slice(2..)));
        assert!(!wire.is_unique());
        let leaf = LeafBody::from_test_entries(LeafCenter::origin(768).unwrap(), &[], vec![entry]);
        assert!(
            wire.is_unique(),
            "compact LeafBody must not retain the packed wire buffer"
        );
        assert_eq!(leaf.len(), 1);
        assert_eq!(leaf.record_id(0), b"id");
        assert_eq!(leaf.bits(0).len(), 12);
        assert_eq!(leaf.columns().len(), 0);
        assert_eq!(leaf.columns().heap_bytes(), 0);
    }

    #[test]
    fn leaf_body_stores_non_tree_key_synopsis_none_columns_and_nulls() {
        let config = IndexConfig::new(2, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("tenant", DataType::String).expect("tenant"),
                FieldSchema::new("unindexed", DataType::I64)
                    .expect("unindexed")
                    .nullable()
                    .with_synopsis(SynopsisConfig::None)
                    .expect("none synopsis"),
                FieldSchema::new("tag", DataType::String)
                    .expect("tag")
                    .nullable()
                    .with_synopsis(SynopsisConfig::MinMax)
                    .expect("minmax synopsis"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree keys");
        let m = test_manifest(7, config, [7; 32]);
        assert_eq!(m.leaf_field_schemas().len(), 2);
        assert_eq!(m.synopsis_field_indices(), &[2]);

        let code = ValidatedRaBitQ::encode_origin(&[1.0, 2.0])
            .map(ValidatedRaBitQ::into_bytes)
            .expect("code");
        let e0 = (
            Bytes::from_static(b"r0"),
            LeafEntry::new(
                vec![Value::I64(42), Value::String("alpha".to_owned())],
                code.clone(),
            ),
        );
        let e1 = (
            Bytes::from_static(b"r1"),
            LeafEntry::new(vec![Value::Null, Value::Null], code),
        );

        let leaf = LeafBody::from_test_entries(
            LeafCenter::origin(2).unwrap(),
            m.leaf_field_schemas(),
            vec![e0, e1],
        );
        assert_eq!(leaf.len(), 2);
        assert_eq!(leaf.record_id(0), b"r0");
        assert_eq!(leaf.record_id(1), b"r1");
        assert_eq!(leaf.columns().len(), 2);
        assert!(!leaf.columns().column(0).is_null(0));
        assert!(leaf.columns().column(0).is_null(1));
        assert!(!leaf.columns().column(1).is_null(0));
        assert!(leaf.columns().column(1).is_null(1));
    }

    #[test]
    fn internal_body_omits_dispersions_when_all_zero_and_merges_edits() {
        let zero = InternalBody::try_from_child_entries(
            &[
                (pk(10), child_entry()),
                (pk(20), child_entry()),
                (pk(30), child_entry()),
            ],
            1,
            &|| Ok(()),
        )
        .unwrap();
        assert!(!zero.has_dispersions());
        assert_eq!(zero.dispersion(0), 0.0);
        assert_eq!(
            zero.heap_bytes(),
            size_of::<InternalBody>() + 3 * (size_of::<PartitionKey>() + size_of::<f32>())
        );

        let shared = Arc::new(zero);
        let body = |entries: &[(u64, f32, f64)]| {
            let centroids: Vec<_> = entries
                .iter()
                .map(|&(child, x, dispersion)| {
                    let centroid = PartitionCentroid::with_dispersion(vec![x], dispersion);
                    (pk(child), centroid.expect("centroid"))
                })
                .collect();
            InternalBody::try_from_centroids(&centroids, 1, &|| Ok(())).expect("body")
        };
        let empty = InternalBody::empty(1);
        let unchanged = shared
            .apply_delta(&[], &empty, 3, shared.child_digest())
            .expect("unchanged");
        assert!(Arc::ptr_eq(&shared, &unchanged));

        let added = body(&[(25, 2.5, 0.25)]);
        let expected = body(&[(10, 1.0, 0.0), (25, 2.5, 0.25), (30, 1.0, 0.0)]);
        let edited = shared
            .apply_delta(&[pk(20)], &added, 3, expected.child_digest())
            .expect("edited");
        assert_eq!(*edited, expected);
        assert!(edited.has_dispersions());
        assert_eq!(edited.dispersion(0), 0.0);
        assert_eq!(edited.dispersion(1), 0.25);
        assert_eq!(edited.dispersion(2), 0.0);

        // Removing the sole nonzero dispersion collapses dispersions back to empty.
        let remaining = body(&[(10, 1.0, 0.0), (30, 1.0, 0.0)]);
        let collapsed = edited
            .apply_delta(&[pk(25)], &empty, 2, remaining.child_digest())
            .expect("collapsed");
        assert_eq!(*collapsed, remaining);
        assert!(!collapsed.has_dispersions());

        // Absent removals, colliding additions, and digest disagreement fail closed.
        for (removed, added, digest) in [
            (vec![pk(15)], &empty, remaining.child_digest()),
            (vec![], &body(&[(30, 3.0, 0.0)]), remaining.child_digest()),
            (vec![pk(25)], &empty, expected.child_digest()),
        ] {
            let error = edited.apply_delta(&removed, added, 2, digest).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Corruption);
        }
    }

    #[test]
    fn single_large_entry_exceeding_per_shard_share_is_cached() {
        // Capacity holds the large entry plus a few small entries, while
        // `large_bytes > capacity / NUM_SHARDS` proves there is no per-shard cap.
        let small = cached_leaf_body(1, &[b"a"]);
        let large_children: Vec<u64> = (1..=512).collect();
        let large = cached_internal_body(1, &large_children);
        let small_bytes = empty_tree_body_bytes(&small);
        let large_bytes = empty_tree_body_bytes(&large);
        let capacity = large_bytes + 4 * small_bytes;
        assert!(large_bytes > capacity / (NUM_SHARDS as u64));

        let cache = PartitionCache::new(capacity);
        for p in 1..=64 {
            cache.install(key(p, PartitionKind::Leaf), Arc::clone(&small));
        }
        let big_key = key(9_999, PartitionKind::Internal);
        cache.install(big_key.clone(), Arc::clone(&large));

        assert!(lookup(&cache, big_key.as_ref(), 1).is_some());
        assert!(cache.total_bytes() <= capacity);
        cache.assert_invariants();
    }

    #[test]
    fn batched_lookup_and_install_preserve_order_and_metrics() {
        let cache = PartitionCache::new(1 << 20);
        let k1 = key(1, PartitionKind::Leaf);
        let k2 = key(2, PartitionKind::Leaf);
        let k3 = key(3, PartitionKind::Internal);
        cache.install_batch(vec![
            (k1.clone(), cached_leaf_body(5, &[b"a"])),
            (k3.clone(), cached_internal_body(7, &[10, 11])),
        ]);

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let results = metrics::with_local_recorder(&recorder, || {
            cache.lookup_batch(&[
                (k1.as_ref(), 5), // hit
                (k1.as_ref(), 6), // stale miss
                (k2.as_ref(), 1), // miss
                (k3.as_ref(), 7), // internal hit
            ])
        });
        assert!(results[0].is_some());
        assert!(results[1].is_none());
        assert!(results[2].is_none());
        assert!(results[3].is_some());
        assert_eq!(cache.len(), 2);
        cache.assert_invariants();

        let counters = snapshot_counters(&snapshotter);
        assert_eq!(counter_sum(&counters, "ktann.cache.lookup", &[]), 4);
    }

    #[test]
    fn persisted_synopsis_cache_validates_ready_and_receiving_split_epochs() {
        let config = IndexConfig::new(2, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("score", DataType::I64)
                    .expect("score")
                    .with_synopsis(SynopsisConfig::MinMax)
                    .expect("minmax synopsis"),
            ])
            .expect("fields");
        let m = test_manifest(7, config, [7; 32]);
        let tree = tree_key();
        let cache = PartitionCache::new(1 << 20);
        let syn_install = |epoch: u64, synopsis: PartitionSynopsis| CachedSynopsisInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            epoch,
            synopsis: Arc::new(synopsis),
        };

        let mut base = PartitionSynopsis::empty(&m);
        base.expand(&m, &[Value::I64(10)]).expect("expand base");
        let ready = PartitionHeader::new(1, 1, 5, None, PartitionTransition::Ready).expect("ready");

        // Install Ready synopsis at epoch 5.
        cache.install_synopsis_batch(vec![syn_install(ready.cache_epoch(), base.clone())]);

        // Hit at epoch 5, miss at historical epoch 4, stale miss at epoch 6.
        let probed = cache.peek_synopsis_batch(
            index(),
            &[(&tree, pk(1), 5), (&tree, pk(1), 4), (&tree, pk(1), 6)],
        );
        assert_eq!(probed[0].as_deref(), Some(&base));
        assert!(probed[1].is_none());
        assert!(probed[2].is_none());

        // ReceivingSplit uses effective combined epoch `header.with_drain(drain_header).cache_epoch()`.
        let receiving = PartitionHeader::new(
            1,
            1,
            5,
            Some(pk(2)),
            PartitionTransition::ReceivingSplit { source: pk(9) },
        )
        .expect("receiving");
        let drain_header = DrainHeader::new(pk(9), 2, 3);
        let combined = receiving.with_drain(drain_header).expect("combined");
        assert_eq!(combined.cache_epoch(), 8);

        let mut merged = base.clone();
        let mut drain_syn = PartitionSynopsis::empty(&m);
        drain_syn
            .expand(&m, &[Value::I64(50)])
            .expect("expand drain");
        merged.merge(&m, &drain_syn).expect("merge");

        cache.install_synopsis_batch(vec![syn_install(combined.cache_epoch(), merged.clone())]);
        // Newer epoch 8 is not downgraded by racing install of epoch 5.
        cache.install_synopsis_batch(vec![syn_install(ready.cache_epoch(), base)]);

        let hit = cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 8)]);
        assert_eq!(hit[0].as_deref(), Some(&merged));
        assert!(cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 5)])[0].is_none());

        // Cached synopsis never collides with cached leaf body of same partition & epoch.
        cache.install(key(1, PartitionKind::Leaf), cached_leaf_body(8, &[b"x"]));
        assert!(lookup(&cache, key(1, PartitionKind::Leaf).as_ref(), 8).is_some());
        assert_eq!(
            cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 8)])[0].as_deref(),
            Some(&merged)
        );
        assert_eq!(cache.len(), 2);
        cache.assert_invariants();
    }

    #[test]
    fn epoch_validation_kind_isolation_and_zero_capacity() {
        let cache = PartitionCache::new(1 << 20);
        let leaf = key(1, PartitionKind::Leaf);
        let internal = key(1, PartitionKind::Internal);

        // Equal epoch hits; borrowed TreeKey lookup matches owned key.
        cache.install(leaf.clone(), cached_leaf_body(5, &[b"a"]));
        let hit = lookup(&cache, leaf.as_ref(), 5).expect("equal epoch hit");
        assert_eq!(hit.epoch, 5);
        assert_eq!(leaf_ids(&hit), vec![Bytes::from_static(b"a")]);

        let tenant_tree = TreeKey::encode(
            &[DataType::String],
            &[Value::String("tenant-alpha".to_owned())],
        )
        .expect("valid tree key");
        cache.install(
            CacheKey::new(index(), tenant_tree.clone(), pk(4), PartitionKind::Leaf),
            cached_leaf_body(9, &[b"t"]),
        );
        let borrowed = CacheKeyRef::new(index(), &tenant_tree, pk(4), PartitionKind::Leaf);
        assert_eq!(lookup(&cache, borrowed, 9).expect("borrowed hit").epoch, 9);
        assert!(lookup(&cache, borrowed, 8).is_none());
        assert!(lookup(&cache, borrowed, 10).is_none());

        // Newer requested epoch reports stale_miss without evicting historical reader.
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            assert!(lookup(&cache, leaf.as_ref(), 6).is_none());
        });
        assert_eq!(
            counter_sum(
                &snapshot_counters(&snapshotter),
                "ktann.cache.lookup",
                &[("result", "stale_miss")]
            ),
            1
        );
        assert!(lookup(&cache, leaf.as_ref(), 5).is_some());

        // Installing epoch 6 replaces epoch 5; historical lookups miss without
        // evicting epoch 6, and older installs never downgrade epoch 6.
        cache.install(leaf.clone(), cached_leaf_body(6, &[b"new"]));
        assert!(lookup(&cache, leaf.as_ref(), 5).is_none());
        cache.install(leaf.clone(), cached_leaf_body(5, &[b"old"]));
        assert_eq!(
            leaf_ids(&lookup(&cache, leaf.as_ref(), 6).expect("epoch 6 stays")),
            vec![Bytes::from_static(b"new")]
        );
        // Racing equal-epoch install may replace cleanly.
        cache.install(leaf.clone(), cached_leaf_body(6, &[b"other"]));
        assert_eq!(
            leaf_ids(&lookup(&cache, leaf.as_ref(), 6).expect("equal replace")),
            vec![Bytes::from_static(b"other")]
        );

        // Leaf and Internal entries on the same PartitionKey stay isolated.
        cache.install(internal.clone(), cached_internal_body(6, &[2, 3]));
        assert!(matches!(
            lookup(&cache, leaf.as_ref(), 6).unwrap().entries(),
            BodyEntries::Leaf { .. }
        ));
        assert!(matches!(
            lookup(&cache, internal.as_ref(), 6).unwrap().entries(),
            BodyEntries::Internal { .. }
        ));
        cache.assert_invariants();

        // Zero capacity disables caching completely.
        let disabled = PartitionCache::new(0);
        disabled.install(leaf.clone(), cached_leaf_body(1, &[]));
        assert!(
            disabled
                .lookup_batch(&[(leaf.as_ref(), 1)])
                .pop()
                .flatten()
                .is_none()
        );
        assert_eq!(disabled.len(), 0);
    }

    #[test]
    fn total_bytes_and_intrusive_links_stay_valid_under_churn() {
        let cache = PartitionCache::new(4_096);
        let mut rng = TestRng::new(0x2545_F491);
        for round in 0..200_u64 {
            let partition = rng.next_u32() % 64 + 1;
            let epoch = round + 1;
            let id = [(rng.next_u32() % 26) as u8 + b'a'];
            let key = key(u64::from(partition), PartitionKind::Leaf);
            cache.install(key.clone(), cached_leaf_body(epoch, &[&id]));
            assert!(cache.total_bytes() <= cache.capacity_bytes());
            cache.assert_invariants();
            let query_epoch = u64::from(rng.next_u32()) % (epoch + 1);
            if let Some(hit) = lookup(&cache, key.as_ref(), query_epoch) {
                assert_eq!(hit.epoch, query_epoch);
            }
        }
    }

    #[test]
    fn concurrent_fills_never_serve_a_stale_epoch() {
        let cache = Arc::new(PartitionCache::new(1 << 16));
        let mut handles = Vec::new();
        for thread in 0..8_u32 {
            let cache = Arc::clone(&cache);
            handles.push(std::thread::spawn(move || {
                let mut state = 0x9E37_79B9_u32.wrapping_mul(thread + 1) | 1;
                for _ in 0..5_000 {
                    // xorshift32: deterministic per thread, replayable.
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let partition = u64::from(state % 4 + 1);
                    let epoch = u64::from(state % 8 + 1);
                    let key = key(partition, PartitionKind::Leaf);
                    if state.is_multiple_of(2) {
                        if let Some(hit) = lookup(&cache, key.as_ref(), epoch) {
                            assert_eq!(hit.epoch, epoch);
                        }
                    } else {
                        cache.install(key, cached_leaf_body(epoch, &[b"x"]));
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("cache thread did not panic");
        }
        cache.assert_invariants();
        // Every remaining entry still validates against its own epoch.
        for partition in 1..=4_u64 {
            for epoch in 1..=8_u64 {
                let key = key(partition, PartitionKind::Leaf);
                if let Some(hit) = lookup(&cache, key.as_ref(), epoch) {
                    assert_eq!(hit.epoch, epoch);
                }
            }
        }
    }

    /// A cache fixture mock: body loads point-read and scan but never batch.
    fn mock_txn(data: BTreeMap<Vec<u8>, Vec<u8>>) -> MockReadTxn {
        MockReadTxn::new(data).with_failing_batch_gets()
    }

    fn encode(manifest: &IndexManifest, value: &PersistentValue) -> Vec<u8> {
        ValueCodec::for_index(manifest)
            .encode(value)
            .expect("encode test value")
    }

    fn header_item(
        manifest: &IndexManifest,
        partition: u64,
        level: u32,
        entry_count: u32,
        epoch: u64,
    ) -> (Vec<u8>, Vec<u8>) {
        let key = keys::header_key(index(), &tree_key(), pk(partition));
        let parent_hint = (partition != 1).then_some(pk(1));
        let header = PartitionHeader::new(
            level,
            entry_count,
            epoch,
            parent_hint,
            PartitionTransition::Ready,
        )
        .expect("valid header");
        (
            key,
            encode(manifest, &PersistentValue::PartitionHeader(header)),
        )
    }

    /// The origin `LeafCenter` every fixture leaf body starts with.
    fn center_item(manifest: &IndexManifest, partition: u64) -> (Vec<u8>, Vec<u8>) {
        let center = LeafCenter::origin(manifest.config().dimension()).expect("origin");
        (
            keys::leaf_center_key(index(), &tree_key(), pk(partition)),
            encode(
                manifest,
                &PersistentValue::LeafCenter(LeafCenterValue::new(center)),
            ),
        )
    }

    fn leaf_item(manifest: &IndexManifest, partition: u64, id: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let key = keys::leaf_entry_key(
            index(),
            &tree_key(),
            pk(partition),
            &Bytes::copy_from_slice(id),
        )
        .expect("valid leaf entry key");
        (
            key,
            encode(manifest, &PersistentValue::LeafEntry(leaf_entry())),
        )
    }

    fn child_item(manifest: &IndexManifest, partition: u64, child: u64) -> (Vec<u8>, Vec<u8>) {
        let key = keys::child_entry_key(index(), &tree_key(), pk(partition), pk(child));
        (
            key,
            encode(manifest, &PersistentValue::ChildEntry(child_entry())),
        )
    }

    fn leaf_data(
        manifest: &IndexManifest,
        ids: &[&[u8]],
        epoch: u64,
    ) -> BTreeMap<Vec<u8>, Vec<u8>> {
        let mut data = BTreeMap::new();
        let (key, value) = header_item(manifest, 1, 1, ids.len() as u32, epoch);
        data.insert(key, value);
        let (key, value) = center_item(manifest, 1);
        data.insert(key, value);
        for id in ids {
            let (key, value) = leaf_item(manifest, 1, id);
            data.insert(key, value);
        }
        data
    }

    async fn load(
        cache: &PartitionCache,
        manifest: &IndexManifest,
        mock: MockReadTxn,
        partition: u64,
    ) -> Result<(Arc<CachedBody>, MockReadTxn)> {
        let mut txn = ReadLogicalTxn::for_index(mock, manifest);
        let tree = tree_key();
        let header = expect_header(
            txn.get(LogicalKey::Header {
                index: manifest.logical_index_id(),
                tree_key: tree.clone(),
                partition: pk(partition),
            })
            .await?,
        )?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let kind = PartitionKind::from_level(header.level());
        let key_ref = CacheKeyRef::new(manifest.logical_index_id(), &tree, pk(partition), kind);
        let body = if let Some(hit) = lookup(cache, key_ref, header.cache_epoch()) {
            hit
        } else {
            let scan = BodyScan::new(
                manifest,
                &BodyRequest {
                    tree_key: &tree,
                    partition: pk(partition),
                    header: &header,
                },
                BodyKind::from_level(header.level()),
            )?;
            load_bodies_lockstep(&mut txn, cache, manifest, vec![scan], &|| Ok(()))
                .await?
                .pop()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?
        };
        Ok((body, txn.into_raw()))
    }

    /// Cancellation after a decoded page must not publish a partial cache body.
    #[tokio::test]
    async fn cancellation_between_body_pages_leaves_cache_empty() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let data = std::iter::once(center_item(&manifest, 1))
            .chain((0_u32..600).map(|id| leaf_item(&manifest, 1, &id.to_be_bytes())))
            .collect();
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let header = PartitionHeader::new(1, 600, 11, None, PartitionTransition::Ready).unwrap();
        let checks = AtomicUsize::new(0);
        let check = || {
            if checks.fetch_add(1, Ordering::Relaxed) >= 1 {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                Ok(())
            }
        };
        let tree = tree_key();
        let scan = BodyScan::new(
            &manifest,
            &BodyRequest {
                tree_key: &tree,
                partition: pk(1),
                header: &header,
            },
            BodyKind::Leaf,
        )
        .expect("scan");
        let error = load_bodies_lockstep(&mut txn, &cache, &manifest, vec![scan], &check)
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(txn.into_raw().scans, 1, "stop before the continuation read");
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn body_load_caches_reloads_on_epoch_bump_and_handles_empty_or_oversized() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mock = mock_txn(leaf_data(&manifest, &[b"a", b"b"], 11));

        // Miss scans once and caches; equal-epoch hit skips scan.
        let (first, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.gets, 1);
        assert_eq!(mock.scans, 1);
        assert_eq!(
            leaf_ids(&first),
            vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")]
        );
        let (second, mut mock) = load(&cache, &manifest, mock, 1).await.expect("hit");
        assert_eq!(mock.gets, 2);
        assert_eq!(mock.scans, 1);
        assert!(Arc::ptr_eq(&first, &second));

        // Epoch bump forces reload and replaces stale entry.
        mock.data = leaf_data(&manifest, &[b"c"], 12);
        let (reloaded, mock) = load(&cache, &manifest, mock, 1).await.expect("reload");
        assert_eq!(mock.scans, 2);
        assert_eq!(reloaded.epoch, 12);
        assert_eq!(leaf_ids(&reloaded), vec![Bytes::from_static(b"c")]);
        assert!(lookup(&cache, key(1, PartitionKind::Leaf).as_ref(), 11).is_none());
        assert_eq!(cache.len(), 1);

        // Empty body caches normally.
        let empty_cache = PartitionCache::new(1 << 20);
        let (empty_first, mock) = load(
            &empty_cache,
            &manifest,
            mock_txn(leaf_data(&manifest, &[], 3)),
            1,
        )
        .await
        .expect("empty");
        assert!(leaf_ids(&empty_first).is_empty());
        let (empty_second, mock) = load(&empty_cache, &manifest, mock, 1).await.expect("hit");
        assert_eq!(mock.scans, 1);
        assert!(Arc::ptr_eq(&empty_first, &empty_second));

        // Oversized body is served without caching and re-scans on the next load.
        let tiny = PartitionCache::new(1);
        let (served, mock) = load(
            &tiny,
            &manifest,
            mock_txn(leaf_data(&manifest, &[b"a"], 11)),
            1,
        )
        .await
        .expect("oversized served");
        assert_eq!(leaf_ids(&served), vec![Bytes::from_static(b"a")]);
        assert_eq!(tiny.len(), 0);
        let (_, mock) = load(&tiny, &manifest, mock, 1).await.expect("re-scan");
        assert_eq!(mock.scans, 2);
    }

    #[tokio::test]
    async fn internal_bodies_decode_soa_child_entries_and_preserve_dispersion() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        let mut entries = Vec::new();
        for (child, disp) in [(2, 0.0), (3, 0.375)] {
            let entry = ChildEntry::from_centroid(
                PartitionCentroid::with_dispersion(vec![child as f32], disp).expect("valid"),
            );
            let k = keys::child_entry_key(index(), &tree_key(), pk(1), pk(child));
            let v = encode(&manifest, &PersistentValue::ChildEntry(entry.clone()));
            data.insert(k, v);
            entries.push((pk(child), entry));
        }
        let expected_body = InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            2,
            7,
            None,
            PartitionTransition::Ready,
            2,
            0,
            0,
            expected_body.child_digest(),
        )
        .unwrap();
        data.insert(
            keys::header_key(index(), &tree_key(), pk(1)),
            encode(&manifest, &PersistentValue::PartitionHeader(header)),
        );

        let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
            .await
            .expect("load");
        match body.entries() {
            BodyEntries::Internal { body: entries, .. } => {
                let children: Vec<u64> = entries.keys().iter().map(|key| key.get()).collect();
                assert_eq!(children, vec![2, 3]);
                assert_eq!(entries.centroid(0), &[2.0]);
                assert_eq!(entries.centroid(1), &[3.0]);
                assert_eq!(entries.dispersion(0), 0.0);
                assert_eq!(entries.dispersion(1), 0.375);
            }
            BodyEntries::Leaf { .. } | BodyEntries::InternalGraph(_) => {
                panic!("expected an internal body")
            }
        }
    }

    #[tokio::test]
    async fn raw_body_scan_rejects_malformed_keys_and_truncated_values() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let single_entry_cases = [
            // Leaf: empty terminal Record ID (exact prefix key) fails closed.
            (
                1_u64,
                1_u32,
                keys::leaf_entry_range(index(), &tree_key(), pk(1))
                    .start()
                    .to_vec(),
                leaf_item(&manifest, 1, b"a").1,
            ),
            // Leaf: truncated value fails closed.
            {
                let (k, mut v) = leaf_item(&manifest, 1, b"a");
                v.pop();
                (1, 1, k, v)
            },
            // Internal: child key with trailing byte fails closed.
            {
                let (mut k, v) = child_item(&manifest, 2, 3);
                k.push(0x00);
                (2, 2, k, v)
            },
            // Internal: truncated child value fails closed.
            {
                let (k, mut v) = child_item(&manifest, 2, 3);
                v.pop();
                (2, 2, k, v)
            },
        ];

        for (partition, level, entry_key, entry_val) in single_entry_cases {
            let mut data = BTreeMap::new();
            let (hkey, hval) = header_item(&manifest, partition, level, 1, 1);
            data.insert(hkey, hval);
            if level == 1 {
                let (ckey, cval) = center_item(&manifest, partition);
                data.insert(ckey, cval);
            }
            data.insert(entry_key, entry_val);
            let err = load(&cache, &manifest, mock_txn(data), partition)
                .await
                .err()
                .expect("malformed entry must fail closed");
            assert_eq!(err.kind(), ErrorKind::Corruption);
        }
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn corrupt_or_mismatched_body_fails_closed_and_is_never_cached() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);

        // Missing header fails closed.
        let err = load(&cache, &manifest, mock_txn(BTreeMap::new()), 1)
            .await
            .err()
            .expect("missing header");
        assert_eq!(err.kind(), ErrorKind::Corruption);

        // Divergent Header count fails closed.
        let mut count_mismatch = BTreeMap::new();
        let (hk, hv) = header_item(&manifest, 1, 1, 2, 11);
        let (ek, ev) = leaf_item(&manifest, 1, b"a");
        count_mismatch.insert(hk, hv);
        let (ck, cv) = center_item(&manifest, 1);
        count_mismatch.insert(ck, cv);
        count_mismatch.insert(ek.clone(), ev.clone());
        let err = load(&cache, &manifest, mock_txn(count_mismatch), 1)
            .await
            .err()
            .expect("count mismatch");
        assert_eq!(err.kind(), ErrorKind::Corruption);

        // Corrupt entry bytes fail closed without caching, and a repaired snapshot loads cleanly.
        let mut corrupt = leaf_data(&manifest, &[b"a"], 11);
        corrupt.insert(ek.clone(), vec![0xFF; 3]);
        let err = load(&cache, &manifest, mock_txn(corrupt.clone()), 1)
            .await
            .err()
            .expect("corrupt entry");
        assert_eq!(err.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);

        corrupt.insert(ek, ev);
        let (_, mock) = load(&cache, &manifest, mock_txn(corrupt), 1)
            .await
            .expect("repaired load");
        assert_eq!(mock.scans, 1);
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn lockstep_batch_coalesces_continuation_pages_and_caches_in_order() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        for partition in 1..=3 {
            let (key, value) = center_item(&manifest, partition);
            data.insert(key, value);
        }
        let ids_a: Vec<_> = (0_u32..300).map(|id| id.to_be_bytes()).collect();
        let ids_b: Vec<_> = (300_u32..600).map(|id| id.to_be_bytes()).collect();
        for id in &ids_a {
            let (key, value) = leaf_item(&manifest, 1, id);
            data.insert(key, value);
        }
        for id in &ids_b {
            let (key, value) = leaf_item(&manifest, 2, id);
            data.insert(key, value);
        }
        let (key3, val3) = leaf_item(&manifest, 3, b"solo");
        data.insert(key3, val3);

        let scans = leaf_scans(&manifest, &[300, 300, 1], 11);
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let bodies = super::load_bodies_lockstep(&mut txn, &cache, &manifest, scans, &|| Ok(()))
            .await
            .expect("lockstep load");
        assert_eq!(bodies.len(), 3);
        assert_eq!(
            leaf_ids(&bodies[0]),
            ids_a
                .iter()
                .map(|id| Bytes::copy_from_slice(id))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            leaf_ids(&bodies[1]),
            ids_b
                .iter()
                .map(|id| Bytes::copy_from_slice(id))
                .collect::<Vec<_>>()
        );
        assert_eq!(leaf_ids(&bodies[2]), vec![Bytes::from_static(b"solo")]);
        assert_eq!(cache.len(), 3);
        let raw = txn.into_raw();
        assert_eq!(
            raw.batch_scan_sizes,
            vec![3, 2],
            "round 0 scans all 3 misses; round 1 locksteps the 2 multi-page continuations"
        );
        assert_eq!(raw.scans, 5);
    }

    #[tokio::test]
    async fn lockstep_corruption_in_continuation_page_fails_closed_and_caches_nothing() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        for id in 0_u32..257 {
            let (key, mut value) = leaf_item(&manifest, 1, &id.to_be_bytes());
            if id == 256 {
                value = vec![0xff];
            }
            data.insert(key, value);
        }
        let (key2, val2) = leaf_item(&manifest, 2, b"good");
        data.insert(key2, val2);

        let scans = leaf_scans(&manifest, &[257, 1], 11);
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let error = super::load_bodies_lockstep(&mut txn, &cache, &manifest, scans, &|| Ok(()))
            .await
            .err()
            .expect("corrupt continuation fails closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn record_cache_validates_ready_epochs_emits_metrics_and_shares_capacity() {
        let tree = tree_key();
        let vec_v1: Arc<[f32]> = Arc::from([1.0_f32, 2.0, 3.0, 4.0]);
        let vec_v2: Arc<[f32]> = Arc::from([9.0_f32, 8.0, 7.0, 6.0]);
        let entry_bytes = record_entry_bytes(tree.as_bytes().len(), 2, vec_v1.len());

        // Zero capacity disables record caching completely without storing anything.
        let disabled = PartitionCache::new(0);
        disabled.install_record_batch(vec![record_install(&tree, 1, b"r1", 5, &vec_v1)]);
        assert_eq!(disabled.len(), 0);
        assert_eq!(disabled.total_bytes(), 0);
        assert_eq!(
            disabled.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)]),
            vec![None]
        );

        let cache = PartitionCache::new(entry_bytes * 4);
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            // Cold lookup misses.
            assert!(cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)])[0].is_none());

            // Install epoch 5 -> hit on epoch 5.
            cache.install_record_batch(vec![record_install(&tree, 1, b"r1", 5, &vec_v1)]);
            let hit = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)]);
            assert_eq!(hit[0].as_deref(), Some(vec_v1.as_ref()));

            // Newer epoch 6 observes StaleMiss and replaces epoch 5 on install.
            assert!(cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 6)])[0].is_none());
            cache.install_record_batch(vec![record_install(&tree, 1, b"r1", 6, &vec_v2)]);

            // Historical snapshot epoch 5 observes Miss and cannot downgrade epoch 6.
            assert!(cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)])[0].is_none());
            cache.install_record_batch(vec![record_install(&tree, 1, b"r1", 5, &vec_v1)]);
            let kept = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 6)]);
            assert_eq!(kept[0].as_deref(), Some(vec_v2.as_ref()));
        });

        cache.assert_invariants();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), entry_bytes);

        let counters = snapshot_counters(&snapshotter);
        let count = |name: &str, result: &str| {
            counter_sum(&counters, name, &[("level", "record"), ("result", result)])
        };
        assert_eq!(count("ktann.cache.lookup", "hit"), 2);
        assert_eq!(count("ktann.cache.lookup", "stale_miss"), 1);
        assert_eq!(count("ktann.cache.lookup", "miss"), 2);
        assert_eq!(count("ktann.cache.install", "installed"), 2);
        assert_eq!(count("ktann.cache.install", "skipped_stale"), 1);

        // Shared byte capacity bounds records + leaf bodies combined.
        for i in 0..32_u8 {
            cache.install_record_batch(vec![record_install(&tree, 1, &[b'k', i], 6, &vec_v2)]);
        }
        cache.assert_invariants();
        assert!(cache.total_bytes() <= entry_bytes * 4);
    }

    #[test]
    fn record_cache_keys_do_not_collide_across_trees_partitions_or_kinds() {
        let tree_a = TreeKey::encode(&[DataType::String], &[Value::String("ab".to_owned())])
            .expect("tree a");
        let tree_b =
            TreeKey::encode(&[DataType::String], &[Value::String("a".to_owned())]).expect("tree b");
        let vec_a: Arc<[f32]> = Arc::from([1.0_f32]);
        let vec_b: Arc<[f32]> = Arc::from([2.0_f32]);
        let vec_c: Arc<[f32]> = Arc::from([3.0_f32]);

        let cache = PartitionCache::new(1 << 20);
        // Install a LeafBody at the same (index, tree_a, pk(1), epoch=3).
        cache.install(
            CacheKey::new(index(), tree_a.clone(), pk(1), PartitionKind::Leaf),
            cached_leaf_body(3, &[b"c"]),
        );
        // Install records with overlapping concatenated bytes `(tree="ab", id="c")` vs `(tree="a", id="bc")`,
        // plus a different partition key.
        cache.install_record_batch(vec![
            record_install(&tree_a, 1, b"c", 3, &vec_a),
            record_install(&tree_b, 1, b"bc", 3, &vec_b),
            record_install(&tree_a, 2, b"c", 3, &vec_c),
        ]);

        let hits = cache.lookup_record_batch(
            index(),
            &[
                (&tree_a, pk(1), b"c", 3),
                (&tree_b, pk(1), b"bc", 3),
                (&tree_a, pk(2), b"c", 3),
            ],
        );
        assert_eq!(hits[0].as_deref(), Some(vec_a.as_ref()));
        assert_eq!(hits[1].as_deref(), Some(vec_b.as_ref()));
        assert_eq!(hits[2].as_deref(), Some(vec_c.as_ref()));
        assert!(
            lookup(
                &cache,
                CacheKeyRef::new(index(), &tree_a, pk(1), PartitionKind::Leaf),
                3
            )
            .is_some()
        );
        cache.assert_invariants();
    }

    #[test]
    fn internal_body_builder_exact_capacity_preserves_values() {
        let manifest = manifest();
        let tree = tree_key();
        let range = crate::storage::LogicalRange::child_entries(&manifest, &tree, pk(1))
            .expect("child range");
        let codec = ValueCodec::for_index(&manifest);
        let n = 300_usize;
        let mut builder = InternalBodyBuilder::try_with_exact_capacity(1, n).expect("exact cap");

        let items: Vec<_> = (2..2 + n as u64)
            .map(|child| {
                let (k, v) = child_item(&manifest, 1, child);
                (Bytes::from(k), Bytes::from(v))
            })
            .collect();
        let expected_digest = items
            .iter()
            .enumerate()
            .fold(0_u128, |acc, (idx, (_, v))| {
                acc.wrapping_add(crate::storage::values::child_entry_digest_from_raw(
                    pk(2 + idx as u64),
                    v,
                ))
            })
            .to_be_bytes();
        builder
            .push_raw_page(range.prefix(), codec, n, items)
            .expect("push exact");

        let body = builder.finish(n, expected_digest).expect("finish");
        assert_eq!(body.len(), n);
        assert_eq!(body.centroid(0), &[1.0]);
        assert_eq!(body.centroid(n - 1), &[1.0]);
    }

    #[test]
    fn internal_body_builder_rejects_duplicate_and_unsorted_child_keys() {
        let manifest = manifest();
        let tree = tree_key();
        let range = crate::storage::LogicalRange::child_entries(&manifest, &tree, pk(1))
            .expect("child range");
        let codec = ValueCodec::for_index(&manifest);
        let pair = |child: u64| {
            let (k, v) = child_item(&manifest, 1, child);
            (Bytes::from(k), Bytes::from(v))
        };
        let (e2, e3) = (pair(2), pair(3));

        // Duplicate child key fails closed as Corruption.
        let err = InternalBodyBuilder::new(1, 2)
            .push_raw_page(range.prefix(), codec, 2, vec![e2.clone(), e2.clone()])
            .expect_err("duplicate child key must fail closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);

        // Descending child key across or within a page fails closed as Corruption.
        let mut desc = InternalBodyBuilder::new(1, 2);
        desc.push_raw_page(range.prefix(), codec, 2, vec![e3])
            .expect("first page");
        let err = desc
            .push_raw_page(range.prefix(), codec, 2, vec![e2])
            .expect_err("descending child key must fail closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
    }
}
