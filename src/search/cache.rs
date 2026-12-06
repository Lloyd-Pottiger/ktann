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

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionCentroid, PartitionHeader, PartitionSynopsis, ValueCodec,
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

/// Stack-allocated link buffer limit for [`ShardGroups`], avoiding heap
/// allocation for common search/rerank batch waves without inflating stack
/// frames when [`BODY_PREFETCH_BATCH`] is larger.
const INLINE_SHARD_BATCH: usize = 64;

/// Sentinel for an absent intrusive queue link, hash bucket chain, or free list
/// inside a shard arena.
const NONE_IDX: u32 = u32::MAX;

/// Sentinel for an absent item link inside [`ShardGroups`].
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
            record_id: if self.record_id.is_empty() {
                Bytes::new()
            } else {
                Bytes::copy_from_slice(self.record_id)
            },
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
}

impl InternalBody {
    /// Wraps validated SoA arrays produced by raw-scan decoding.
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
        }
    }

    /// Converts validated `ChildEntry` values into contiguous SoA storage.
    #[cfg(test)]
    pub(crate) fn from_child_entries(entries: &[ChildEntry], dimension: usize) -> Self {
        let count = entries.len();
        let mut keys = Vec::with_capacity(count);
        let mut centroids = Vec::with_capacity(count.saturating_mul(dimension));
        let mut dispersions = Vec::new();
        for (index, entry) in entries.iter().enumerate() {
            keys.push(entry.child());
            centroids.extend_from_slice(entry.centroid());
            push_lazy_dispersion(&mut dispersions, index, entry.model().dispersion());
        }
        Self::from_parts(dimension, keys, centroids, dispersions)
    }

    /// Validates dimension, strictly ascending child Partition Keys, and finite
    /// centroid coordinates, converting `entries` into contiguous SoA storage.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn try_from_child_entries(
        entries: &[ChildEntry],
        dimension: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        Self::try_from_centroid_iter(
            entries.len(),
            dimension,
            entries
                .iter()
                .map(|entry| (entry.child(), entry.centroid(), entry.model().dispersion())),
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

    /// Produces a new `Arc<InternalBody>` by applying canonical sorted removals
    /// and additions in a single linear merge without materializing `Vec<ChildEntry>`.
    ///
    /// Returns `Arc::clone(self)` without allocating when both edit sets are empty.
    pub(crate) fn with_edits(
        self: &Arc<Self>,
        removed: &BTreeSet<PartitionKey>,
        added: &BTreeMap<PartitionKey, PartitionCentroid>,
    ) -> Result<Arc<Self>> {
        if removed.is_empty() && added.is_empty() {
            return Ok(Arc::clone(self));
        }
        let dim = self.dimension;
        for centroid in added.values() {
            if centroid.components().len() != dim {
                return Err(Error::invalid_argument());
            }
        }
        let surviving = self
            .keys
            .len()
            .checked_sub(removed.len())
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let out_len = surviving
            .checked_add(added.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let centroid_len = out_len
            .checked_mul(dim)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(out_len)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut centroids = Vec::new();
        centroids
            .try_reserve_exact(centroid_len)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut dispersions = Vec::new();

        let mut old_idx = 0_usize;
        let mut removed_seen = 0_usize;
        let mut added_iter = added.iter().peekable();

        while old_idx < self.keys.len() || added_iter.peek().is_some() {
            if old_idx < self.keys.len() && removed.contains(&self.keys[old_idx]) {
                removed_seen += 1;
                old_idx += 1;
                continue;
            }
            let take_old = match (self.keys.get(old_idx), added_iter.peek().copied()) {
                (Some(&old_key), Some((&add_key, _))) => {
                    if old_key == add_key {
                        return Err(Error::invalid_argument());
                    }
                    old_key < add_key
                }
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            let out_idx = keys.len();
            if take_old {
                let key = self.keys[old_idx];
                if keys.last().is_some_and(|&prev| prev >= key) {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                keys.push(key);
                centroids.extend_from_slice(self.centroid(old_idx));
                push_lazy_dispersion(&mut dispersions, out_idx, self.dispersion(old_idx));
                old_idx += 1;
            } else if let Some((&add_key, add_centroid)) = added_iter.next() {
                if keys.last().is_some_and(|&prev| prev >= add_key) {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                keys.push(add_key);
                centroids.extend_from_slice(add_centroid.components());
                push_lazy_dispersion(&mut dispersions, out_idx, add_centroid.dispersion());
            }
        }
        if removed_seen != removed.len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(Arc::new(Self::from_parts(
            dim,
            keys,
            centroids,
            dispersions,
        )))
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

    /// Materializes a single `ChildEntry` at ordinal `index` (used for bounded
    /// drain moves without cloning the entire internal body).
    #[must_use]
    pub(crate) fn child_entry(&self, index: usize) -> ChildEntry {
        let key = self.keys[index];
        let centroid = self.centroid(index).to_vec();
        let dispersion = self.dispersion(index);
        if dispersion == 0.0 {
            ChildEntry::new(key, centroid)
        } else {
            let model = PartitionCentroid::with_dispersion(centroid, dispersion)
                .unwrap_or_else(|_| PartitionCentroid::new(self.centroid(index).to_vec()));
            ChildEntry::from_centroid(key, model)
        }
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

    /// Materializes all `ChildEntry` values for test and test-support callers.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn to_child_entries(&self) -> Vec<ChildEntry> {
        (0..self.keys.len())
            .map(|index| self.child_entry(index))
            .collect()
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
/// Child Entries across bounded raw-scan pages.
///
/// Shared by ordinary internal body scans (`BodyDecoder`), pipelined cold
/// graph loads (`cache::graph::read_graph`), and maintenance transitions
/// (`storage::graph_transitions`).
pub(crate) struct InternalBodyBuilder {
    dimension: usize,
    keys: Vec<PartitionKey>,
    centroids: Vec<f32>,
    dispersions: Vec<f64>,
}

impl InternalBodyBuilder {
    pub(crate) fn new(dimension: usize, initial_items: usize) -> Self {
        Self {
            dimension,
            keys: Vec::with_capacity(initial_items),
            centroids: Vec::with_capacity(initial_items.saturating_mul(dimension)),
            dispersions: Vec::new(),
        }
    }

    /// Reserves exact SoA buffers for an already-admitted child count so
    /// multi-page cold graph loads avoid centroid reallocations and shrink
    /// copies in [`Self::finish`].
    pub(crate) fn try_with_exact_capacity(dimension: usize, exact_items: usize) -> Result<Self> {
        let centroid_len = exact_items
            .checked_mul(dimension)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(exact_items)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut centroids = Vec::new();
        centroids
            .try_reserve_exact(centroid_len)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        Ok(Self {
            dimension,
            keys,
            centroids,
            dispersions: Vec::new(),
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
            let dispersion =
                codec.decode_child_entry_into(child, raw_value, &mut self.centroids)?;
            let index = self.keys.len();
            self.keys.push(child);
            push_lazy_dispersion(&mut self.dispersions, index, dispersion);
        }
        Ok(())
    }

    pub(crate) fn finish(self, expected_count: usize) -> Result<InternalBody> {
        if self.keys.len() != expected_count {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(InternalBody::from_parts(
            self.dimension,
            self.keys,
            self.centroids,
            self.dispersions,
        ))
    }
}

/// The decoded search body of one partition.
pub(crate) enum BodyEntries {
    /// Validated compact Structure-of-Arrays Leaf Partition body.
    Leaf { body: LeafBody },
    /// Shared contiguous SoA Child Entries of an internal partition.
    Internal(Arc<InternalBody>),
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
    /// Accounted decoded size already computed when the body was validated.
    pub(crate) const fn heap_bytes(&self) -> u64 {
        self.bytes
    }

    /// Conservative upper-bound accounting for an internal body of `count`
    /// children of `dimension`.
    pub(crate) fn internal_bytes(count: u32, dimension: usize) -> u64 {
        let per_entry = (size_of::<PartitionKey>() + size_of::<f64>()) as u64
            + (dimension as u64).saturating_mul(size_of::<f32>() as u64);
        (size_of::<Self>() as u64 + size_of::<InternalBody>() as u64)
            .saturating_add(u64::from(count).saturating_mul(per_entry))
    }

    /// Wraps a complete, count-validated committed SoA internal body.
    pub(crate) fn from_internal_body(epoch: u64, body: impl Into<Arc<InternalBody>>) -> Self {
        let body: Arc<InternalBody> = body.into();
        let bytes = (size_of::<Self>() as u64).saturating_add(body.heap_bytes() as u64);
        Self {
            epoch,
            bytes,
            entries: BodyEntries::Internal(body),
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

    /// Wraps a complete, count-validated committed internal body from `ChildEntry` values.
    #[cfg(test)]
    pub(crate) fn internal(epoch: u64, entries: Vec<ChildEntry>) -> Self {
        let dimension = entries.first().map_or(0, |entry| entry.centroid().len());
        Self::from_internal_body(epoch, InternalBody::from_child_entries(&entries, dimension))
    }

    /// Returns the Header cache epoch this body was decoded from.
    #[cfg(test)]
    pub(crate) const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the decoded body entries.
    #[must_use]
    pub(crate) const fn entries(&self) -> &BodyEntries {
        &self.entries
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

/// Accounted byte footprint of one cached partition body entry, covering its
/// decoded body bytes, owned Tree Key bytes, and slot envelope.
#[inline]
pub(crate) const fn body_entry_bytes(tree_key_bytes: usize, body_bytes: u64) -> u64 {
    slot_envelope_bytes(tree_key_bytes, 0).saturating_add(body_bytes)
}

/// Accounted byte footprint of one cached persisted synopsis entry, covering
/// its synopsis heap bytes, owned Tree Key bytes, and slot envelope.
#[inline]
const fn synopsis_entry_bytes(tree_key_bytes: usize, synopsis_bytes: u64) -> u64 {
    slot_envelope_bytes(tree_key_bytes, 0).saturating_add(synopsis_bytes)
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
/// S3-FIFO queues.
struct CacheShard {
    buckets: Vec<u32>,
    len: usize,
    arena: Vec<ArenaSlot>,
    free_head: u32,
    small: IntrusiveQueue,
    main: IntrusiveQueue,
    internal: IntrusiveQueue,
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
            small: IntrusiveQueue::new(),
            main: IntrusiveQueue::new(),
            internal: IntrusiveQueue::new(),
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
    const KIND_MASK: u8 = 0b11;
    const QUEUE_SHIFT: u8 = 2;
    const QUEUE_MASK: u8 = 0b11 << Self::QUEUE_SHIFT;

    #[inline]
    const fn new(kind: PartitionKind, queue: QueueKind) -> Self {
        Self((kind as u8) | ((queue as u8) << Self::QUEUE_SHIFT))
    }

    #[inline]
    const fn kind(self) -> PartitionKind {
        match self.0 & Self::KIND_MASK {
            0 => PartitionKind::Leaf,
            1 => PartitionKind::Internal,
            2 => PartitionKind::Synopsis,
            _ => PartitionKind::Record,
        }
    }

    #[inline]
    const fn queue(self) -> QueueKind {
        match (self.0 & Self::QUEUE_MASK) >> Self::QUEUE_SHIFT {
            0 => QueueKind::Small,
            1 => QueueKind::Main,
            _ => QueueKind::Internal,
        }
    }

    #[inline]
    const fn with_queue(self, queue: QueueKind) -> Self {
        Self::new(self.kind(), queue)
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
    /// Compares this slot's compact key against raw key components.
    #[inline]
    fn matches_parts(
        &self,
        index: LogicalIndexId,
        tree_key: &[u8],
        partition: PartitionKey,
        kind: PartitionKind,
        record_id: &[u8],
    ) -> bool {
        let tree_len = usize::from(self.tree_key_len);
        self.partition == partition
            && self.index == index
            && self.flags.kind() == kind
            && &self.key_bytes[..tree_len] == tree_key
            && &self.key_bytes[tree_len..] == record_id
    }

    #[inline]
    const fn queue(&self) -> QueueKind {
        self.flags.queue()
    }

    #[inline]
    fn set_queue(&mut self, queue: QueueKind) {
        self.flags = self.flags.with_queue(queue);
    }
}

/// Packs `(tree_key, record_id)` into one compact `Box<[u8]>` with zero heap
/// allocations when both slices are empty.
fn pack_key_bytes(tree_key: &[u8], record_id: &[u8]) -> Option<(Box<[u8]>, u16)> {
    let tree_len = u16::try_from(tree_key.len()).ok()?;
    if tree_key.is_empty() && record_id.is_empty() {
        return Some((Box::from([]), 0));
    }
    if record_id.is_empty() {
        return Some((Box::from(tree_key), tree_len));
    }
    if tree_key.is_empty() {
        return Some((Box::from(record_id), 0));
    }
    let mut packed = Vec::with_capacity(tree_key.len().saturating_add(record_id.len()));
    packed.extend_from_slice(tree_key);
    packed.extend_from_slice(record_id);
    Some((packed.into_boxed_slice(), tree_len))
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
    #[inline]
    const fn other_non_internal(self) -> Self {
        match self {
            Self::Small => Self::Main,
            Self::Main | Self::Internal => Self::Small,
        }
    }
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

/// Groups `0..len` by `shard_index(hash)` using one flat link table so each
/// touched shard is locked at most once per batch. Uses stack storage up to
/// [`INLINE_SHARD_BATCH`] items to avoid per-wave heap allocations on hot paths.
struct ShardGroups {
    heads: [usize; NUM_SHARDS],
    inline: [(u64, usize); INLINE_SHARD_BATCH],
    heap: Vec<(u64, usize)>,
}

impl ShardGroups {
    fn build(len: usize, mut hash_at: impl FnMut(usize) -> Option<u64>) -> Self {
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
            if let Some(hash) = hash_at(i) {
                let s = shard_index(hash);
                *slot = (hash, heads[s]);
                heads[s] = i;
            }
        }
        Self {
            heads,
            inline,
            heap,
        }
    }

    fn for_each(&self, mut visit_shard: impl FnMut(usize, ShardGroupIter<'_>)) {
        let links = if self.heap.is_empty() {
            self.inline.as_slice()
        } else {
            self.heap.as_slice()
        };
        for (s, &head) in self.heads.iter().enumerate() {
            if head != GROUP_NONE {
                visit_shard(s, ShardGroupIter { idx: head, links });
            }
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

    #[inline]
    const fn is_non_empty(&self) -> bool {
        let (added, removed) = self.totals();
        added > 0 || removed > 0
    }

    #[inline]
    const fn net_added(&self) -> u64 {
        let (added, removed) = self.totals();
        added.saturating_sub(removed)
    }
}

/// Identity of one entry freshly installed during the current batch, matched
/// across shard lock boundaries and arena compactions in
/// [`PartitionCache::evict_global_excess`].
///
/// Matching `(partition, hash, epoch)` is independent of arena slot indices,
/// remaining exact across both concurrent slot recycling and sparse-arena
/// compaction.
#[derive(Clone, Copy)]
struct ProtectedSlot {
    partition: Option<PartitionKey>,
    hash: u64,
    epoch: u64,
}

impl ProtectedSlot {
    const NONE: Self = Self {
        partition: None,
        hash: 0,
        epoch: 0,
    };

    #[inline]
    const fn new(partition: PartitionKey, hash: u64, epoch: u64) -> Self {
        Self {
            partition: Some(partition),
            hash,
            epoch,
        }
    }

    #[inline]
    const fn is_present(self) -> bool {
        self.partition.is_some()
    }

    #[inline]
    fn matches(self, slot: &CacheSlot) -> bool {
        self.partition == Some(slot.partition) && self.hash == slot.hash && self.epoch == slot.epoch
    }
}

/// Tracks freshly installed entries per shard across one
/// [`PartitionCache::install_slots`] call so neither local eviction nor
/// cross-shard [`PartitionCache::evict_global_excess`] evicts peers installed
/// by the same batch while older entries remain elsewhere.
///
/// Stores each shard's first installed slot inline on the stack (zero heap
/// allocation when each touched shard receives at most one install) and
/// appends overflow slots into one shared `Vec` indexed by per-shard ranges.
struct BatchProtected {
    first: [ProtectedSlot; NUM_SHARDS],
    extra_ranges: [(usize, usize); NUM_SHARDS],
    extra: Vec<ProtectedSlot>,
}

impl BatchProtected {
    fn new() -> Self {
        Self {
            first: [ProtectedSlot::NONE; NUM_SHARDS],
            extra_ranges: [(0, 0); NUM_SHARDS],
            extra: Vec::new(),
        }
    }

    /// Initializes the overflow slice range for `shard_idx`. Must be called
    /// once per touched shard before recording installs for that shard.
    fn begin_shard(&mut self, shard_idx: usize) {
        let start = self.extra.len();
        self.extra_ranges[shard_idx] = (start, start);
    }

    /// Records one freshly installed slot in `shard_idx`.
    fn record(&mut self, shard_idx: usize, entry: ProtectedSlot) {
        if !self.first[shard_idx].is_present() {
            self.first[shard_idx] = entry;
        } else {
            self.extra.push(entry);
            self.extra_ranges[shard_idx].1 = self.extra.len();
        }
    }

    /// Returns whether `slot` in `shard_idx` was installed by this batch.
    #[inline]
    fn is_protected(&self, shard_idx: usize, slot: &CacheSlot) -> bool {
        let first = self.first[shard_idx];
        if !first.is_present() {
            return false;
        }
        if first.matches(slot) {
            return true;
        }
        let (start, end) = self.extra_ranges[shard_idx];
        self.extra[start..end]
            .iter()
            .any(|entry| entry.matches(slot))
    }
}

/// Protection filter passed to [`PartitionCache::evict_global_excess`],
/// avoiding a [`BatchProtected`] stack buffer on single-item installs.
enum EvictProtection<'a> {
    Single { shard: usize, slot: ProtectedSlot },
    Batch(&'a BatchProtected),
}

impl EvictProtection<'_> {
    #[inline]
    fn is_protected(&self, shard_idx: usize, slot: &CacheSlot) -> bool {
        match self {
            Self::Single {
                shard,
                slot: protected,
            } => *shard == shard_idx && protected.matches(slot),
            Self::Batch(batch) => batch.is_protected(shard_idx, slot),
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

impl EvictTier {
    #[inline]
    const fn next(self) -> Option<Self> {
        match self {
            Self::PrimaryNonInternal => Some(Self::AnyNonInternal),
            Self::AnyNonInternal => Some(Self::Internal),
            Self::Internal => None,
        }
    }
}

/// Applies a net atomic update to `counter` while holding the owning shard's
/// write lock (guaranteeing `removed <= counter` so subtraction cannot underflow
/// and same-size replacements perform zero atomic RMWs).
#[inline]
fn apply_atomic_delta(counter: &AtomicU64, added: u64, removed: u64) -> u64 {
    if added > removed {
        let delta = added - removed;
        counter.fetch_add(delta, Ordering::AcqRel) + delta
    } else if removed > added {
        let delta = removed - added;
        counter.fetch_sub(delta, Ordering::AcqRel) - delta
    } else {
        counter.load(Ordering::Acquire)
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
    fn apply_deltas(&self, deltas: QueueDeltas) -> u64 {
        let s = QueueKind::Small as usize;
        if deltas.added[s] != deltas.removed[s] {
            apply_atomic_delta(&self.small_bytes, deltas.added[s], deltas.removed[s]);
        }
        let i = QueueKind::Internal as usize;
        if deltas.added[i] != deltas.removed[i] {
            apply_atomic_delta(&self.internal_bytes, deltas.added[i], deltas.removed[i]);
        }
        let (added_total, removed_total) = deltas.totals();
        apply_atomic_delta(&self.total_bytes, added_total, removed_total)
    }

    /// Looks up a body using a borrowed key without cloning `TreeKey`.
    ///
    /// An equal epoch is a hit. A cached older epoch reports `StaleMiss` under
    /// the shard read lock without taking the write lock; installation of the
    /// newer body or natural S3-FIFO eviction replaces it. A cached newer epoch
    /// means the caller holds a historical snapshot and reports `Miss`.
    #[must_use]
    pub(crate) fn lookup_ref(&self, key: CacheKeyRef<'_>, epoch: u64) -> Option<Arc<CachedBody>> {
        if self.capacity_bytes == 0 {
            metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
            return None;
        }
        let hash = key.hash_u64();
        let shard = self.read_shard(shard_index(hash));
        let (hit, result) = shard.lookup_payload(hash, key, epoch, CachePayload::as_body);
        drop(shard);
        metrics::cache_lookup(key.kind, result);
        hit
    }

    /// Looks up a batch of bodies, locking each touched shard at most once and
    /// emitting one batched `ktann.cache.lookup` counter increment per observed
    /// `(level, result)` pair.
    #[must_use]
    pub(crate) fn lookup_batch(
        &self,
        requests: &[(CacheKeyRef<'_>, u64)],
    ) -> Vec<Option<Arc<CachedBody>>> {
        self.lookup_payload_batch(requests.len(), |i| requests[i], CachePayload::as_body)
    }

    /// Looks up a body for the snapshot-visible Header epoch.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn lookup(&self, key: &CacheKey, epoch: u64) -> Option<Arc<CachedBody>> {
        self.lookup_ref(key.as_ref(), epoch)
    }

    /// Publishes one decoded body.
    ///
    /// A zero-capacity cache or a body larger than global capacity is skipped
    /// without acquiring any lock. An existing entry with a strictly newer epoch
    /// is never downgraded by a racing fill; an equal or newer epoch replaces
    /// it. A complete graph body retains its projections against a racing
    /// projections-only fill at the same epoch.
    pub(crate) fn install(&self, key: CacheKey, body: Arc<CachedBody>) {
        let epoch = body.epoch;
        let bytes = body_entry_bytes(key.tree_key.as_bytes().len(), body.bytes);
        self.install_single(InstallItem {
            key,
            epoch,
            bytes,
            payload: CachePayload::Body(body),
        });
    }

    /// Publishes a batch of decoded bodies, locking each touched shard once per
    /// wave and emitting batched install and cache-byte metrics.
    pub(crate) fn install_batch(&self, items: Vec<(CacheKey, Arc<CachedBody>)>) {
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
        if len == 1 {
            let key = key_at(0);
            let hash = key.hash_u64();
            let shard = self.read_shard(shard_index(hash));
            out[0] = shard.find_slot(hash, key).is_some();
            return out;
        }
        ShardGroups::build(len, |i| Some(key_at(i).hash_u64())).for_each(|s, group| {
            let shard = self.read_shard(s);
            for (idx, hash) in group {
                out[idx] = shard.find_slot(hash, key_at(idx)).is_some();
            }
        });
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
                synopsis_entry_bytes(item.tree_key.as_bytes().len(), item.synopsis.heap_bytes());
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
        if len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(len);
        out.resize_with(len, || None);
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
        if len == 1 {
            let (key, epoch) = req_at(0);
            let hash = key.hash_u64();
            let shard = self.read_shard(shard_index(hash));
            let (value, result) = shard.lookup_payload(hash, key, epoch, extract);
            drop(shard);
            metrics::cache_lookup(key.kind, result);
            out[0] = value;
            return out;
        }

        let mut hits = [0_u64; PartitionKind::ALL.len()];
        let mut stale_misses = [0_u64; PartitionKind::ALL.len()];
        let mut misses = [0_u64; PartitionKind::ALL.len()];

        ShardGroups::build(len, |i| Some(req_at(i).0.hash_u64())).for_each(|s, group| {
            let shard = self.read_shard(s);
            for (idx, hash) in group {
                let (key, epoch) = req_at(idx);
                let (value, result) = shard.lookup_payload(hash, key, epoch, extract);
                out[idx] = value;
                let k = key.kind.index();
                match result {
                    CacheLookupResult::Hit => hits[k] += 1,
                    CacheLookupResult::StaleMiss => stale_misses[k] += 1,
                    CacheLookupResult::Miss => misses[k] += 1,
                }
            }
        });

        for kind in PartitionKind::ALL {
            let k = kind.index();
            metrics::cache_lookup_batch(kind, CacheLookupResult::Hit, hits[k]);
            metrics::cache_lookup_batch(kind, CacheLookupResult::StaleMiss, stale_misses[k]);
            metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[k]);
        }
        out
    }

    /// Shared batched install entrypoint avoiding heap allocation on empty,
    /// single-item, and zero-capacity batches.
    fn install_payload_batch(&self, mut items: impl ExactSizeIterator<Item = InstallItem>) {
        match items.len() {
            0 => return,
            1 => {
                if let Some(item) = items.next() {
                    self.install_single(item);
                }
                return;
            }
            _ => {}
        }
        if self.capacity_bytes == 0 {
            let mut oversized = [0_u64; PartitionKind::ALL.len()];
            for item in items {
                oversized[item.key.kind.index()] += 1;
            }
            for kind in PartitionKind::ALL {
                metrics::cache_install_batch(
                    kind,
                    CacheInstallResult::SkippedOversized,
                    oversized[kind.index()],
                );
            }
            return;
        }
        let mut slots: Vec<_> = items.map(Some).collect();
        self.install_slots(&mut slots);
    }

    /// Fast path for single-item installs, bypassing [`ShardGroups`] stack
    /// zeroing, the 16-shard scan, and [`BatchProtected`].
    fn install_single(&self, item: InstallItem) {
        let kind = item.key.kind;
        if self.capacity_bytes == 0 || item.bytes > self.capacity_bytes {
            metrics::cache_install(kind, CacheInstallResult::SkippedOversized);
            return;
        }
        let hash = item.key.hash_u64();
        let s = shard_index(hash);
        let small_target_bytes = self.small_target_bytes();
        let mut evicted = Vec::new();
        let mut deltas = QueueDeltas::default();
        let mut shard = self.write_shard(s);
        let Some(protected) =
            shard.insert_entry(hash, item, small_target_bytes, &mut deltas, &mut evicted)
        else {
            drop(shard);
            drop(evicted);
            metrics::cache_install(kind, CacheInstallResult::SkippedStale);
            return;
        };
        let total_after = self.apply_deltas(deltas);
        let mut total_after = self.evict_local_shard(
            &mut shard,
            total_after,
            deltas.net_added(),
            &|slot| protected.matches(slot),
            &mut evicted,
        );
        drop(shard);
        if total_after > self.capacity_bytes {
            total_after = self.evict_global_excess(
                Some(s),
                EvictProtection::Single {
                    shard: s,
                    slot: protected,
                },
                &mut evicted,
            );
        }
        drop(evicted);
        metrics::cache_install(kind, CacheInstallResult::Installed);
        metrics::cache_bytes(total_after);
    }

    /// Unified shard-batched install core for multi-item installs.
    ///
    /// Oversized items (and all items when `capacity_bytes == 0`) are dropped
    /// before hashing or acquiring any shard lock. Locks each touched shard
    /// once, runs bounded local eviction protecting newly installed slots,
    /// resolves any remaining global excess round-robin across shards, and
    /// drops evicted payloads and emits metrics outside every lock.
    fn install_slots(&self, slots: &mut [Option<InstallItem>]) {
        let mut oversized = [0_u64; PartitionKind::ALL.len()];
        let mut installed = [0_u64; PartitionKind::ALL.len()];
        let mut skipped_stale = [0_u64; PartitionKind::ALL.len()];

        let small_target_bytes = self.small_target_bytes();
        let mut evicted = Vec::new();
        let mut protected = BatchProtected::new();
        let mut any_installed = false;
        let mut touched_shards = 0_usize;
        let mut last_shard = 0_usize;

        let groups = ShardGroups::build(slots.len(), |i| {
            let item = slots[i].as_ref()?;
            if item.bytes > self.capacity_bytes {
                oversized[item.key.kind.index()] += 1;
                slots[i] = None;
                return None;
            }
            Some(item.key.hash_u64())
        });
        groups.for_each(|s, group| {
            touched_shards += 1;
            last_shard = s;
            protected.begin_shard(s);
            let mut shard = self.write_shard(s);
            let mut deltas = QueueDeltas::default();
            for (idx, hash) in group {
                let Some(item) = slots[idx].take() else {
                    continue;
                };
                let kind_idx = item.key.kind.index();
                if let Some(entry) =
                    shard.insert_entry(hash, item, small_target_bytes, &mut deltas, &mut evicted)
                {
                    protected.record(s, entry);
                    installed[kind_idx] += 1;
                    any_installed = true;
                } else {
                    skipped_stale[kind_idx] += 1;
                }
            }
            if deltas.is_non_empty() {
                let total_after = self.apply_deltas(deltas);
                let _ = self.evict_local_shard(
                    &mut shard,
                    total_after,
                    deltas.net_added(),
                    &|slot| protected.is_protected(s, slot),
                    &mut evicted,
                );
            }
        });

        let mut total_after = if any_installed {
            self.total_bytes.load(Ordering::Acquire)
        } else {
            0
        };
        if any_installed && total_after > self.capacity_bytes {
            let defer = (touched_shards == 1).then_some(last_shard);
            total_after =
                self.evict_global_excess(defer, EvictProtection::Batch(&protected), &mut evicted);
        }
        // Drop evicted payloads outside every lock.
        drop(evicted);

        for kind in PartitionKind::ALL {
            let k = kind.index();
            metrics::cache_install_batch(kind, CacheInstallResult::Installed, installed[k]);
            metrics::cache_install_batch(kind, CacheInstallResult::SkippedOversized, oversized[k]);
            metrics::cache_install_batch(kind, CacheInstallResult::SkippedStale, skipped_stale[k]);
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
                match queue {
                    QueueKind::Small => {
                        self.small_bytes.fetch_sub(bytes, Ordering::AcqRel);
                    }
                    QueueKind::Internal => {
                        self.internal_bytes.fetch_sub(bytes, Ordering::AcqRel);
                    }
                    QueueKind::Main => {}
                }
                *total = self.total_bytes.fetch_sub(bytes, Ordering::AcqRel) - bytes;
                Some(bytes)
            }
            EvictStep::Demoted {
                graduated_small_bytes,
                ..
            } => {
                if graduated_small_bytes > 0 {
                    self.small_bytes
                        .fetch_sub(graduated_small_bytes, Ordering::AcqRel);
                }
                None
            }
            EvictStep::Empty => None,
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
        let mut evicted_any = false;
        while total > self.capacity_bytes {
            let single_shard = shard.total_bytes() >= total;
            if !single_shard && freed >= net_added {
                break;
            }
            let (prefer_small, global_small, non_internal_main) =
                self.non_internal_evict_state(total);
            let other_shards_have_primary = if prefer_small {
                global_small > shard.small.bytes
            } else {
                non_internal_main > shard.main.bytes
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
                evicted_any = true;
            } else if !single_shard {
                // When peer shards also hold entries, stop stepping locally to
                // avoid repeatedly demoting hot entries in one shard.
                break;
            }
        }
        if evicted_any {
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
        protected: EvictProtection<'_>,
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
            let excess = total - self.capacity_bytes;
            let target = (excess / (NUM_SHARDS as u64)).max(1);
            let mut freed = 0_u64;
            let mut demotions = 0_usize;
            let mut progressed = false;

            while freed < target && total > self.capacity_bytes {
                let (prefer_small, _, _) = self.non_internal_evict_state(total);
                let step = if respect_protected {
                    shard.evict_step(
                        prefer_small,
                        tier,
                        &|slot| protected.is_protected(current_shard, slot),
                        evicted,
                    )
                } else {
                    shard.evict_step(prefer_small, tier, &|_| false, evicted)
                };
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
                    if let Some(next_tier) = tier.next() {
                        tier = next_tier;
                    } else if respect_protected {
                        respect_protected = false;
                        tier = EvictTier::PrimaryNonInternal;
                    } else {
                        break self.total_bytes.load(Ordering::Acquire);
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
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len
            })
            .sum()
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
        for shard in &self.shards {
            let guard = shard
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.assert_invariants();
            sum_bytes += guard.total_bytes();
            sum_small_bytes += guard.small.bytes;
            sum_internal_bytes += guard.internal.bytes;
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
        self.small.bytes + self.main.bytes + self.internal.bytes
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
        match kind {
            QueueKind::Small => &self.small,
            QueueKind::Main => &self.main,
            QueueKind::Internal => &self.internal,
        }
    }

    #[inline]
    const fn queue_mut(&mut self, kind: QueueKind) -> &mut IntrusiveQueue {
        match kind {
            QueueKind::Small => &mut self.small,
            QueueKind::Main => &mut self.main,
            QueueKind::Internal => &mut self.internal,
        }
    }

    /// Finds the occupied slot matching `(hash, key)` via intrusive chaining.
    #[inline]
    fn find_slot(&self, hash: u64, key: CacheKeyRef<'_>) -> Option<u32> {
        self.find_slot_parts(
            hash,
            key.index,
            key.tree_key.as_bytes(),
            key.partition,
            key.kind,
            key.record_id,
        )
    }

    /// Finds the occupied slot matching `(hash, key parts)` via intrusive chaining.
    #[inline]
    fn find_slot_parts(
        &self,
        hash: u64,
        index: LogicalIndexId,
        tree_key: &[u8],
        partition: PartitionKey,
        kind: PartitionKind,
        record_id: &[u8],
    ) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.buckets[(hash as usize) & mask];
        while idx != NONE_IDX {
            let slot = self.slot(idx)?;
            if slot.hash == hash && slot.matches_parts(index, tree_key, partition, kind, record_id)
            {
                return Some(idx);
            }
            idx = slot.bucket_next;
        }
        None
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
            slot.set_queue(kind);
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
            let info = (slot.queue(), slot.prev, slot.next, slot.bytes);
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
    /// vacant (or an arena over 64 slots drains completely empty), preventing
    /// unbounded RSS retention after workload spikes.
    fn maybe_compact(&mut self) {
        let sparse =
            self.arena.len() > COMPACT_MIN_ARENA && self.len.saturating_mul(4) < self.arena.len();
        let empty_large = self.len == 0 && self.arena.len() > 64;
        if !sparse && !empty_large {
            return;
        }
        self.compact();
    }

    /// Rebuilds `arena` and `buckets` densely by walking `Small`, `Main`, and
    /// `Internal` in exact FIFO order without an auxiliary index remap table.
    fn compact(&mut self) {
        if self.len == 0 {
            self.arena = Vec::new();
            self.buckets = Vec::new();
            self.free_head = NONE_IDX;
            self.small = IntrusiveQueue::new();
            self.main = IntrusiveQueue::new();
            self.internal = IntrusiveQueue::new();
            self.trim_ghost(true);
            return;
        }
        let mut old_arena = std::mem::take(&mut self.arena);
        let mut new_arena = Vec::with_capacity(self.len);
        let new_buckets = self.len.saturating_mul(2).next_power_of_two().max(16);
        self.buckets = vec![NONE_IDX; new_buckets];
        self.free_head = NONE_IDX;
        let mask = new_buckets - 1;

        let old_small_head = self.small.head;
        let old_main_head = self.main.head;
        let old_internal_head = self.internal.head;
        self.small = IntrusiveQueue::new();
        self.main = IntrusiveQueue::new();
        self.internal = IntrusiveQueue::new();

        for (kind, mut cur) in [
            (QueueKind::Small, old_small_head),
            (QueueKind::Main, old_main_head),
            (QueueKind::Internal, old_internal_head),
        ] {
            let start = new_arena.len() as u32;
            let mut count = 0_usize;
            let mut bytes = 0_u64;
            while cur != NONE_IDX {
                let Some(entry) = old_arena.get_mut(cur as usize) else {
                    break;
                };
                let ArenaSlot::Occupied(mut slot) = std::mem::replace(
                    entry,
                    ArenaSlot::Vacant {
                        next_free: NONE_IDX,
                    },
                ) else {
                    break;
                };
                let old_next = slot.next;
                let new_idx = new_arena.len() as u32;
                slot.set_queue(kind);
                slot.prev = if count == 0 { NONE_IDX } else { new_idx - 1 };
                slot.next = NONE_IDX;
                if count > 0
                    && let Some(ArenaSlot::Occupied(prev_slot)) =
                        new_arena.get_mut((new_idx - 1) as usize)
                {
                    prev_slot.next = new_idx;
                }
                let bucket = (slot.hash as usize) & mask;
                slot.bucket_next = self.buckets[bucket];
                self.buckets[bucket] = new_idx;
                bytes = bytes.saturating_add(slot.bytes);
                count += 1;
                new_arena.push(ArenaSlot::Occupied(slot));
                cur = old_next;
            }
            if count > 0 {
                let queue = self.queue_mut(kind);
                queue.head = start;
                queue.tail = start + (count as u32) - 1;
                queue.len = count;
                queue.bytes = bytes;
            }
        }
        self.arena = new_arena;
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
            return None;
        }
        let (key_bytes, tree_key_len) =
            pack_key_bytes(key.tree_key.as_bytes(), key.record_id.as_ref())?;

        let mut preserved_freq = 0_u8;
        if let Some(existing_idx) = existing_idx
            && let Some(existing) = self.slot(existing_idx)
        {
            let stale_graph_downgrade = existing.epoch == epoch
                && matches!(
                    (&existing.payload, &payload),
                    (
                        CachePayload::Body(old_body),
                        CachePayload::Body(new_body),
                    ) if matches!(&old_body.entries, BodyEntries::InternalGraph(_))
                        && matches!(&new_body.entries, BodyEntries::Internal(_))
                );
            if existing.epoch > epoch || stale_graph_downgrade {
                return None;
            }
            if existing.epoch == epoch {
                preserved_freq = existing.frequency.load(Ordering::Relaxed);
            }
            if let Some((_, old_bytes, old_queue, old_payload)) = self.remove_slot(existing_idx) {
                deltas.record(old_queue, 0, old_bytes);
                evicted.push(old_payload);
            }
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
        Some(ProtectedSlot::new(partition, hash, epoch))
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
            let protected = self.slot(head).is_some_and(is_protected);
            if !protected {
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
        let primary = if prefer_small {
            QueueKind::Small
        } else {
            QueueKind::Main
        };
        let candidate = match tier {
            EvictTier::PrimaryNonInternal => self.pick_unprotected_head(primary, is_protected),
            EvictTier::AnyNonInternal => self
                .pick_unprotected_head(primary, is_protected)
                .or_else(|| self.pick_unprotected_head(primary.other_non_internal(), is_protected)),
            EvictTier::Internal => self.pick_unprotected_head(QueueKind::Internal, is_protected),
        };
        let Some(idx) = candidate else {
            return EvictStep::Empty;
        };
        let Some(slot) = self.slot_mut(idx) else {
            return EvictStep::Empty;
        };
        let queue = slot.queue();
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
        let graduated_small_bytes = if queue == QueueKind::Small {
            slot_bytes
        } else {
            0
        };
        EvictStep::Demoted {
            graduated_small_bytes,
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
        for (kind, queue) in [
            (QueueKind::Small, self.small),
            (QueueKind::Main, self.main),
            (QueueKind::Internal, self.internal),
        ] {
            let mut count = 0_usize;
            let mut bytes = 0_u64;
            let mut prev = NONE_IDX;
            let mut cur = queue.head;
            while cur != NONE_IDX {
                let cur_usize = cur as usize;
                assert!(!visited[cur_usize], "cycle or duplicate link at slot {cur}");
                visited[cur_usize] = true;
                let slot = self.slot(cur).expect("queue points to occupied slot");
                assert_eq!(slot.queue(), kind);
                assert_eq!(
                    slot.flags.kind() == PartitionKind::Internal,
                    kind == QueueKind::Internal
                );
                assert_eq!(slot.prev, prev);
                let tree_len = usize::from(slot.tree_key_len);
                assert_eq!(
                    self.find_slot_parts(
                        slot.hash,
                        slot.index,
                        &slot.key_bytes[..tree_len],
                        slot.partition,
                        slot.flags.kind(),
                        &slot.key_bytes[tree_len..],
                    ),
                    Some(cur)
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
        assert_eq!(self.small.len + self.main.len + self.internal.len, self.len);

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
        usize::try_from(CachedBody::internal_bytes(header.entry_count(), dimension))
            .unwrap_or(usize::MAX)
    } else {
        (header.entry_count() as usize).saturating_mul(dimension.saturating_add(64))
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
}

impl BodyScan {
    /// Builds a cold scan descriptor for a known cache miss without re-probing `PartitionCache`.
    pub(super) fn new(
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
        kind: PartitionKind,
    ) -> Result<Self> {
        let range = match kind {
            PartitionKind::Leaf => {
                LogicalRange::leaf_entries(manifest, request.tree_key, request.partition)
            }
            PartitionKind::Internal => {
                LogicalRange::child_entries(manifest, request.tree_key, request.partition)
            }
            PartitionKind::Synopsis | PartitionKind::Record => {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }?;
        Ok(Self {
            key: CacheKey::new(
                manifest.logical_index_id(),
                request.tree_key.clone(),
                request.partition,
                kind,
            ),
            header: *request.header,
            range,
        })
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

/// Incremental raw-scan decoder shared by single-body scans, search miss
/// batches, and maintenance internal-body scans.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    body: DecoderBody,
}

impl BodyDecoder {
    fn new(scan: BodyScan, manifest: &IndexManifest, limits: ScanLimits) -> Result<Self> {
        let dimension = manifest.config().dimension();
        // Do not trust an unchecked Header to request an unbounded allocation.
        // Multi-page bodies grow only as actual validated entries arrive.
        let initial_items = (scan.header.entry_count() as usize).min(limits.item_limit);
        let body = match scan.key.kind {
            PartitionKind::Leaf => DecoderBody::Leaf(LeafBodyBuilder::new(manifest, initial_items)),
            PartitionKind::Internal => {
                DecoderBody::Internal(InternalBodyBuilder::new(dimension, initial_items))
            }
            PartitionKind::Synopsis | PartitionKind::Record => {
                return Err(Error::new(ErrorKind::Corruption));
            }
        };
        Ok(Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            body,
        })
    }

    fn push_raw_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.cursor = next_cursor;
        let codec = ValueCodec::for_index(manifest);
        let prefix = self.range.prefix();
        let expected_count = self.header.entry_count() as usize;
        match &mut self.body {
            DecoderBody::Leaf(builder) => {
                for (raw_key, raw_value) in items {
                    if builder.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let id = parse_raw_leaf_key(prefix, &raw_key)?;
                    builder.push_raw(id, raw_value, codec)?;
                }
            }
            DecoderBody::Internal(builder) => {
                builder.push_raw_page(prefix, codec, expected_count, items)?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(CacheKey, Arc<CachedBody>)> {
        let expected = self.header.entry_count() as usize;
        let epoch = self.header.cache_epoch();
        let body = match self.body {
            DecoderBody::Leaf(builder) => {
                if builder.len() != expected {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                CachedBody::from_leaf_body(epoch, builder.finish())
            }
            DecoderBody::Internal(builder) => {
                CachedBody::from_internal_body(epoch, builder.finish(expected)?)
            }
        };
        Ok((self.key, Arc::new(body)))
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

/// Unified lockstep raw-scan loader used by `load_bodies_lockstep` and
/// `visit_internal_bodies`.
///
/// Validates every body's exact entry count against its snapshot Header before
/// returning any completed `Arc<CachedBody>`. Real async I/O yields naturally
/// on `Poll::Pending`, so cooperative yields are inserted only when a
/// multi-page scan resolves synchronously on ready-only storage.
async fn scan_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<(CacheKey, Arc<CachedBody>)>> {
    if scans.is_empty() {
        return Ok(Vec::new());
    }
    let mut decoders = Vec::with_capacity(scans.len());
    for scan in scans {
        decoders.push(BodyDecoder::new(scan, manifest, limits)?);
    }
    let mut active: Vec<usize> = (0..decoders.len()).collect();
    let mut next_active = Vec::new();
    while !active.is_empty() {
        check()?;
        let (pages, resolved_immediately) = if active.len() == 1 {
            let decoder = &decoders[active[0]];
            let (page, ready) = await_observing_readiness(reader.scan_raw_validated(
                &decoder.range,
                decoder.cursor.as_ref(),
                limits,
            ))
            .await;
            (vec![page?], ready)
        } else {
            let legs: Vec<_> = active
                .iter()
                .map(|&idx| (&decoders[idx].range, decoders[idx].cursor.as_ref()))
                .collect();
            let (pages, ready) =
                await_observing_readiness(reader.batch_scan_raw_validated(&legs, limits)).await;
            (pages?, ready)
        };
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        next_active.clear();
        for (&idx, (items, next_cursor)) in active.iter().zip(pages) {
            let has_more = next_cursor.is_some();
            decoders[idx].push_raw_page(items, next_cursor, manifest)?;
            if has_more {
                next_active.push(idx);
            }
        }
        std::mem::swap(&mut active, &mut next_active);
        if resolved_immediately && !active.is_empty() {
            super::cooperate(check).await?;
        }
    }

    let mut completed = Vec::with_capacity(decoders.len());
    for decoder in decoders {
        completed.push(decoder.finish()?);
    }
    Ok(completed)
}

/// Loads up to [`BODY_PREFETCH_BATCH`] cache misses in lockstep `batch_scan`
/// rounds, validating every body's exact count before batch-installing completed
/// entries into `cache`.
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
    let completed = scan_bodies_lockstep(txn, manifest, scans, BODY_SCAN_LIMITS, check).await?;
    if cache.capacity_bytes() == 0 {
        let mut oversized = [0_u64; PartitionKind::ALL.len()];
        let bodies = completed
            .into_iter()
            .map(|(key, body)| {
                oversized[key.kind.index()] += 1;
                body
            })
            .collect();
        for kind in PartitionKind::ALL {
            metrics::cache_install_batch(
                kind,
                CacheInstallResult::SkippedOversized,
                oversized[kind.index()],
            );
        }
        return Ok(bodies);
    }
    let bodies: Vec<Arc<CachedBody>> = completed.iter().map(|(_, body)| Arc::clone(body)).collect();
    cache.install_batch(completed);
    Ok(bodies)
}

/// Loads a wave of internal partition bodies in lockstep raw-scan rounds,
/// reusing cached `Internal` or `InternalGraph` bodies on epoch match and
/// batch-installing newly scanned bodies when `cache` is enabled (ADR 0023).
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
        Some(cache) => cache.lookup_payload_batch(
            bodies.len(),
            |i| {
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
            },
            CachePayload::as_body,
        ),
        None => vec![None; bodies.len()],
    };

    let mut miss_indices = Vec::new();
    let mut miss_scans = Vec::new();
    for (index, (&(partition, header), hit)) in bodies.iter().zip(cached).enumerate() {
        if let Some(body) = hit {
            visit_cached_internal_body(index, header, &body, visit)?;
        } else {
            let request = BodyRequest {
                tree_key,
                partition,
                header: &header,
            };
            miss_indices.push(index);
            miss_scans.push(BodyScan::new(manifest, &request, PartitionKind::Internal)?);
        }
    }

    if miss_scans.is_empty() {
        return Ok(());
    }

    let completed = scan_bodies_lockstep(reader, manifest, miss_scans, limits, check).await?;
    let mut to_install = Vec::new();
    for (index, (key, body)) in miss_indices.into_iter().zip(completed) {
        let (_, header) = bodies[index];
        visit_cached_internal_body(index, header, &body, visit)?;
        if cache.is_some() {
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

/// Validates and visits every child entry of an internal `CachedBody`.
fn visit_cached_internal_body(
    index: usize,
    header: PartitionHeader,
    body: &CachedBody,
    visit: &mut impl FnMut(usize, PartitionKey, &[f32]) -> Result<()>,
) -> Result<()> {
    let internal = match body.entries() {
        BodyEntries::Internal(internal) => internal.as_ref(),
        BodyEntries::InternalGraph(graph) => graph.body(),
        BodyEntries::Leaf { .. } => return Err(Error::new(ErrorKind::Corruption)),
    };
    if internal.len() != header.entry_count() as usize {
        return Err(Error::new(ErrorKind::Corruption));
    }
    for (ordinal, &child) in internal.keys().iter().enumerate() {
        visit(index, child, internal.centroid(ordinal))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use bytes::Bytes;
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    use crate::api::{
        DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        PartitionKey, Result, SynopsisConfig, Value,
    };
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, LogicalKey, TreeKey};
    use crate::storage::test_support::{MockReadTxn, pk};
    use crate::storage::values::{
        ChildEntry, DrainHeader, IndexLifecycle, IndexManifest, LeafEntry, PartitionCentroid,
        PartitionHeader, PartitionState, PartitionSynopsis, PersistentValue, ValueCodec,
        expect_header,
    };

    use super::super::rabitq::RaBitQ;
    use super::{
        BODY_PREFETCH_BATCH, BodyEntries, BodyRequest, BodyScan, CacheKey, CacheKeyRef, CachedBody,
        CachedRecordInstall, CachedSynopsisInstall, INLINE_SHARD_BATCH, InternalBody,
        InternalBodyBuilder, LeafBody, NUM_SHARDS, PartitionCache, PartitionKind, body_entry_bytes,
        load_bodies_lockstep, record_entry_bytes, shard_index,
    };

    fn index() -> LogicalIndexId {
        LogicalIndexId::new(7).expect("test Logical Index ID is nonzero")
    }

    fn manifest() -> IndexManifest {
        IndexManifest::new(
            IndexLifecycle::Active,
            index(),
            IndexConfig::new(1, Metric::L2).expect("valid config"),
            [7; 32],
        )
        .expect("valid manifest")
    }

    fn tree_key() -> TreeKey {
        TreeKey::encode(&[], &[]).expect("empty Tree Key is canonical")
    }

    fn key(partition: u64, kind: PartitionKind) -> CacheKey {
        CacheKey::new(index(), tree_key(), pk(partition), kind)
    }

    /// Generates `count` distinct `CacheKey`s guaranteed to hash to shard `target_shard`
    /// so intra-shard S3-FIFO invariants can be tested deterministically.
    fn same_shard_keys(count: usize, target_shard: usize, kind: PartitionKind) -> Vec<CacheKey> {
        let mut keys = Vec::with_capacity(count);
        let mut partition = 1_u64;
        while keys.len() < count {
            let candidate = key(partition, kind);
            if shard_index(candidate.hash_u64()) == target_shard {
                keys.push(candidate);
            }
            partition += 1;
        }
        keys
    }

    fn leaf_entry(id: &[u8]) -> LeafEntry {
        LeafEntry::new(
            Bytes::copy_from_slice(id),
            Vec::new(),
            RaBitQ::quantize(&[1.0]).expect("valid vector"),
        )
    }

    fn child_entry(child: u64) -> ChildEntry {
        ChildEntry::new(pk(child), vec![1.0])
    }

    fn cached_leaf_body(epoch: u64, ids: &[&[u8]]) -> Arc<CachedBody> {
        let entries: Vec<LeafEntry> = ids.iter().map(|id| leaf_entry(id)).collect();
        let leaf = LeafBody::from_test_entries(1, Metric::L2, &[], entries);
        Arc::new(CachedBody::from_leaf_body(epoch, leaf))
    }

    fn cached_internal_body(epoch: u64, children: &[u64]) -> Arc<CachedBody> {
        let entries: Vec<ChildEntry> = children.iter().map(|child| child_entry(*child)).collect();
        Arc::new(CachedBody::internal(epoch, entries))
    }

    fn empty_tree_body_bytes(body: &CachedBody) -> u64 {
        body_entry_bytes(0, body.bytes)
    }

    fn leaf_ids(body: &CachedBody) -> Vec<Bytes> {
        match body.entries() {
            BodyEntries::Leaf { body } => (0..body.len())
                .map(|row| Bytes::copy_from_slice(body.record_id(row)))
                .collect(),
            BodyEntries::Internal(_) | BodyEntries::InternalGraph(_) => {
                panic!("expected a leaf body")
            }
        }
    }

    #[test]
    fn expanded_leaf_body_does_not_retain_the_packed_wire_buffer_and_packs_ids() {
        let packed = RaBitQ::quantize(&[1.0; 768]).expect("valid code");
        let mut wire = vec![b'i', b'd'];
        wire.extend_from_slice(&packed);
        let wire = Bytes::from(wire);
        let entry = LeafEntry::new(wire.slice(..2), Vec::new(), wire.slice(2..));
        assert!(!wire.is_unique());
        let leaf = LeafBody::from_test_entries(768, Metric::Cosine, &[], vec![entry]);
        assert!(
            wire.is_unique(),
            "compact LeafBody must not retain the packed wire buffer"
        );
        assert_eq!(leaf.len(), 1);
        assert_eq!(leaf.record_id(0), b"id");
        assert_eq!(leaf.codes().len(), 768);
        assert_eq!(leaf.columns().len(), 0);
        assert_eq!(leaf.columns().heap_bytes(), 0);
        // Cosine omits L2 recon_norm_sq completely.
        assert_eq!(leaf.recon_norm_sq(0), 0.0);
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
        let m =
            IndexManifest::new(IndexLifecycle::Active, index(), config, [7; 32]).expect("manifest");
        assert_eq!(m.leaf_field_schemas().len(), 2);
        assert_eq!(m.synopsis_field_indices(), &[2]);

        let code = RaBitQ::quantize(&[1.0, 2.0]).expect("code");
        let e0 = LeafEntry::new(
            Bytes::from_static(b"r0"),
            vec![Value::I64(42), Value::String("alpha".to_owned())],
            code.clone(),
        );
        let e1 = LeafEntry::new(
            Bytes::from_static(b"r1"),
            vec![Value::Null, Value::Null],
            code,
        );

        let leaf = LeafBody::from_test_entries(2, Metric::L2, m.leaf_field_schemas(), vec![e0, e1]);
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
        let zero = InternalBody::from_child_entries(
            &[child_entry(10), child_entry(20), child_entry(30)],
            1,
        );
        assert!(!zero.has_dispersions());
        assert_eq!(zero.dispersion(0), 0.0);
        assert_eq!(
            zero.heap_bytes(),
            size_of::<InternalBody>() + 3 * (size_of::<PartitionKey>() + size_of::<f32>())
        );

        let shared = Arc::new(zero);
        let unchanged = shared
            .with_edits(&BTreeSet::new(), &BTreeMap::new())
            .expect("unchanged");
        assert!(Arc::ptr_eq(&shared, &unchanged));

        let removed = BTreeSet::from([pk(20)]);
        let mut added = BTreeMap::new();
        added.insert(
            pk(25),
            PartitionCentroid::with_dispersion(vec![2.5], 0.25).expect("disp"),
        );
        let edited = shared.with_edits(&removed, &added).expect("edited");
        assert_eq!(edited.keys(), &[pk(10), pk(25), pk(30)]);
        assert!(edited.has_dispersions());
        assert_eq!(edited.dispersion(0), 0.0);
        assert_eq!(edited.dispersion(1), 0.25);
        assert_eq!(edited.dispersion(2), 0.0);

        // Removing the sole nonzero dispersion collapses dispersions back to empty.
        let collapsed = edited
            .with_edits(&BTreeSet::from([pk(25)]), &BTreeMap::new())
            .expect("collapsed");
        assert_eq!(collapsed.keys(), &[pk(10), pk(30)]);
        assert!(!collapsed.has_dispersions());
    }

    #[test]
    fn ghost_history_stays_bounded_under_repeated_eviction_and_refill() {
        let body = cached_leaf_body(1, &[]);
        let entry_bytes = empty_tree_body_bytes(&body);
        let cache = PartitionCache::new(10 * entry_bytes);
        let keys = same_shard_keys(11, 0, PartitionKind::Leaf);
        for epoch in 1..=300 {
            for key in &keys {
                cache.install(key.clone(), cached_leaf_body(epoch, &[]));
            }
        }

        cache.assert_invariants();
        let shard = cache.write_shard(0);
        let limit = shard.len.saturating_mul(2).saturating_add(64);
        assert!(shard.ghost_set.len() <= limit);
        assert!(shard.ghost_order.len() <= limit);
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

        assert!(cache.lookup(&big_key, 1).is_some());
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

        let total_lookups: u64 = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .filter_map(|(k, _, _, v)| {
                if k.key().name() == "ktann.cache.lookup" {
                    let DebugValue::Counter(c) = v else {
                        return None;
                    };
                    Some(c)
                } else {
                    None
                }
            })
            .sum();
        assert_eq!(total_lookups, 4);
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
        let m =
            IndexManifest::new(IndexLifecycle::Active, index(), config, [7; 32]).expect("manifest");
        let tree = tree_key();
        let cache = PartitionCache::new(1 << 20);

        let mut base = PartitionSynopsis::empty(&m);
        base.expand(&m, &[Value::I64(10)]).expect("expand base");
        let ready = PartitionHeader::new(1, 1, 5, PartitionState::Ready).expect("ready");

        // Install Ready synopsis at epoch 5.
        cache.install_synopsis_batch(vec![CachedSynopsisInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            epoch: ready.cache_epoch(),
            synopsis: Arc::new(base.clone()),
        }]);

        // Hit at epoch 5, miss at historical epoch 4, stale miss at epoch 6.
        let probed = cache.peek_synopsis_batch(
            index(),
            &[(&tree, pk(1), 5), (&tree, pk(1), 4), (&tree, pk(1), 6)],
        );
        assert_eq!(probed[0].as_deref(), Some(&base));
        assert!(probed[1].is_none());
        assert!(probed[2].is_none());

        // ReceivingSplit uses effective combined epoch `header.with_drain(drain_header).cache_epoch()`.
        let receiving =
            PartitionHeader::new(1, 1, 5, PartitionState::ReceivingSplit).expect("receiving");
        let drain_header = DrainHeader::new(2, 3);
        let combined = receiving.with_drain(drain_header).expect("combined");
        assert_eq!(combined.cache_epoch(), 8);

        let mut merged = base.clone();
        let mut drain_syn = PartitionSynopsis::empty(&m);
        drain_syn
            .expand(&m, &[Value::I64(50)])
            .expect("expand drain");
        merged.merge(&m, &drain_syn).expect("merge");

        cache.install_synopsis_batch(vec![CachedSynopsisInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            epoch: combined.cache_epoch(),
            synopsis: Arc::new(merged.clone()),
        }]);
        // Newer epoch 8 is not downgraded by racing install of epoch 5.
        cache.install_synopsis_batch(vec![CachedSynopsisInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            epoch: ready.cache_epoch(),
            synopsis: Arc::new(base),
        }]);

        let hit = cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 8)]);
        assert_eq!(hit[0].as_deref(), Some(&merged));
        assert!(cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 5)])[0].is_none());

        // Cached synopsis never collides with cached leaf body of same partition & epoch.
        cache.install(key(1, PartitionKind::Leaf), cached_leaf_body(8, &[b"x"]));
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 8).is_some());
        assert_eq!(
            cache.peek_synopsis_batch(index(), &[(&tree, pk(1), 8)])[0].as_deref(),
            Some(&merged)
        );
        assert_eq!(cache.len(), 2);
        cache.assert_invariants();
    }

    #[test]
    fn an_equal_epoch_is_a_hit() {
        let cache = PartitionCache::new(1 << 20);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(5, &[b"a"]));

        let hit = cache.lookup(&key, 5).expect("equal epoch hits");
        assert_eq!(hit.epoch(), 5);
        assert_eq!(leaf_ids(&hit), vec![Bytes::from_static(b"a")]);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn borrowed_lookup_ref_matches_owned_key_without_cloning_tree_key() {
        let cache = PartitionCache::new(1 << 20);
        let tree = TreeKey::encode(
            &[crate::api::DataType::String],
            &[crate::api::Value::String("tenant-alpha".to_owned())],
        )
        .expect("valid tree key");
        let owned = CacheKey::new(index(), tree.clone(), pk(4), PartitionKind::Leaf);
        cache.install(owned, cached_leaf_body(9, &[b"a"]));

        let borrowed = CacheKeyRef::new(index(), &tree, pk(4), PartitionKind::Leaf);
        let hit = cache.lookup_ref(borrowed, 9).expect("borrowed hit");
        assert_eq!(hit.epoch(), 9);
        assert!(cache.lookup_ref(borrowed, 8).is_none());
        assert!(cache.lookup_ref(borrowed, 10).is_none());
    }

    #[test]
    fn a_cached_older_epoch_reports_stale_miss_without_write_lock_eviction() {
        let cache = PartitionCache::new(1 << 20);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(5, &[b"a"]));

        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            assert!(cache.lookup(&key, 6).is_none());
        });
        let stale_misses: u64 = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .filter_map(|(k, _, _, v)| {
                let is_stale = k.key().name() == "ktann.cache.lookup"
                    && k.key()
                        .labels()
                        .any(|label| label.key() == "result" && label.value() == "stale_miss");
                match (is_stale, v) {
                    (true, DebugValue::Counter(count)) => Some(count),
                    _ => None,
                }
            })
            .sum();
        assert_eq!(stale_misses, 1);

        // Stale lookup does not take the write lock to eagerly remove epoch 5;
        // a concurrent historical reader can still hit epoch 5 until epoch 6 installs.
        assert!(cache.lookup(&key, 5).is_some());
        assert_eq!(cache.len(), 1);

        // Subsequent install of epoch 6 replaces epoch 5 cleanly.
        cache.install(key.clone(), cached_leaf_body(6, &[b"b"]));
        assert!(cache.lookup(&key, 5).is_none());
        assert_eq!(
            leaf_ids(&cache.lookup(&key, 6).expect("new epoch hits")),
            vec![Bytes::from_static(b"b")]
        );
        assert_eq!(cache.len(), 1);
        cache.assert_invariants();
    }

    #[test]
    fn a_cached_newer_epoch_survives_a_historical_lookup() {
        let cache = PartitionCache::new(1 << 20);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(6, &[b"a"]));

        // A historical snapshot misses but must not evict the newer entry.
        assert!(cache.lookup(&key, 5).is_none());
        assert!(cache.lookup(&key, 6).is_some());
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn install_never_downgrades_a_newer_epoch() {
        let cache = PartitionCache::new(1 << 20);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(6, &[b"new"]));
        cache.install(key.clone(), cached_leaf_body(5, &[b"old"]));
        assert_eq!(
            leaf_ids(&cache.lookup(&key, 6).expect("hit")),
            vec![Bytes::from_static(b"new")]
        );
        assert!(cache.lookup(&key, 5).is_none());

        // A racing fill with an equal epoch may replace the entry.
        cache.install(key.clone(), cached_leaf_body(6, &[b"other"]));
        assert_eq!(
            leaf_ids(&cache.lookup(&key, 6).expect("hit")),
            vec![Bytes::from_static(b"other")]
        );
        assert_eq!(cache.len(), 1);
        cache.assert_invariants();
    }

    #[test]
    fn kinds_do_not_share_entries() {
        let cache = PartitionCache::new(1 << 20);
        let leaf = key(1, PartitionKind::Leaf);
        let internal = key(1, PartitionKind::Internal);
        cache.install(leaf.clone(), cached_leaf_body(3, &[b"a"]));
        cache.install(internal.clone(), cached_internal_body(3, &[2, 3]));

        assert!(matches!(
            cache.lookup(&leaf, 3).expect("leaf hit").entries(),
            BodyEntries::Leaf { .. }
        ));
        assert!(matches!(
            cache.lookup(&internal, 3).expect("internal hit").entries(),
            BodyEntries::Internal(_)
        ));
        assert_eq!(cache.len(), 2);
        cache.assert_invariants();
    }

    #[test]
    fn zero_capacity_disables_caching_without_touching_lock() {
        // Even an empty body is oversized for a zero-capacity cache.
        let cache = PartitionCache::new(0);
        let key = key(1, PartitionKind::Leaf);
        let target = shard_index(key.hash_u64());
        // Holding the shard write lock proves the zero-capacity fast-path does not acquire it.
        let _guard = cache.write_shard(target);
        cache.install(key.clone(), cached_leaf_body(1, &[]));
        assert!(cache.lookup(&key, 1).is_none());
        drop(_guard);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn intrusive_replacement_preserves_eviction_order_without_compaction() {
        // Three bodies go directly to main; ten bodies exercise the small queue.
        for capacity in [3_usize, 10] {
            let body = cached_leaf_body(1, &[]);
            let entry_bytes = empty_tree_body_bytes(&body);
            let cache = PartitionCache::new((capacity as u64) * entry_bytes);
            let keys = same_shard_keys(capacity + 1, 0, PartitionKind::Leaf);
            for key in &keys[..capacity] {
                cache.install(key.clone(), Arc::clone(&body));
            }
            for _ in 0..200 {
                cache.install(keys[1].clone(), Arc::clone(&body));
            }
            cache.install(keys[capacity].clone(), Arc::clone(&body));

            assert!(cache.lookup(&keys[0], 1).is_none());
            for key in &keys[1..=capacity] {
                assert!(cache.lookup(key, 1).is_some());
            }
            assert_eq!(cache.total_bytes(), cache.capacity_bytes());
            cache.assert_invariants();
            // O(1) intrusive unlinking reuses slots without unbounded arena growth.
            assert!(cache.write_shard(0).arena.len() <= capacity + 2);
        }
    }

    #[test]
    fn referenced_queue_front_survives_before_an_unreferenced_body() {
        for capacity in [3_usize, 10] {
            let body = cached_leaf_body(1, &[]);
            let entry_bytes = empty_tree_body_bytes(&body);
            let cache = PartitionCache::new((capacity as u64) * entry_bytes);
            let keys = same_shard_keys(capacity + 1, 0, PartitionKind::Leaf);
            for key in &keys[..capacity] {
                cache.install(key.clone(), Arc::clone(&body));
            }
            assert!(cache.lookup(&keys[0], 1).is_some());
            cache.install(keys[capacity].clone(), Arc::clone(&body));

            // A small-queue hit graduates; a main-queue hit spends its second chance.
            assert!(cache.lookup(&keys[0], 1).is_some());
            assert!(cache.lookup(&keys[1], 1).is_none());
            assert_eq!(cache.total_bytes(), cache.capacity_bytes());
            cache.assert_invariants();
        }
    }

    #[test]
    fn a_ghost_readmission_survives_small_queue_churn() {
        let body = cached_leaf_body(1, &[]);
        let entry_bytes = empty_tree_body_bytes(&body);
        let cache = PartitionCache::new(10 * entry_bytes);
        let keys = same_shard_keys(30, 0, PartitionKind::Leaf);
        for key in &keys[..11] {
            cache.install(key.clone(), Arc::clone(&body));
        }
        assert!(cache.lookup(&keys[0], 1).is_none());
        cache.install(keys[0].clone(), Arc::clone(&body));
        for key in &keys[11..30] {
            cache.install(key.clone(), Arc::clone(&body));
        }
        assert!(cache.lookup(&keys[0], 1).is_some());
        assert_eq!(cache.total_bytes(), cache.capacity_bytes());
        cache.assert_invariants();
    }

    #[test]
    fn total_bytes_and_intrusive_links_stay_valid_under_churn() {
        let cache = PartitionCache::new(4_096);
        let mut state = 0x2545_F491_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for round in 0..200_u64 {
            let partition = next() % 64 + 1;
            let epoch = round + 1;
            let id = [(next() % 26) as u8 + b'a'];
            let key = key(u64::from(partition), PartitionKind::Leaf);
            cache.install(key.clone(), cached_leaf_body(epoch, &[&id]));
            assert!(cache.total_bytes() <= cache.capacity_bytes());
            cache.assert_invariants();
            // Every lookup that hits returns exactly the requested epoch.
            let query_epoch = u64::from(next()) % (epoch + 1);
            if let Some(hit) = cache.lookup(&key, query_epoch) {
                assert_eq!(hit.epoch(), query_epoch);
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
                        if let Some(hit) = cache.lookup(&key, epoch) {
                            assert_eq!(hit.epoch(), epoch);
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
                if let Some(hit) = cache.lookup(&key, epoch) {
                    assert_eq!(hit.epoch(), epoch);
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
        let header = PartitionHeader::new(level, entry_count, epoch, PartitionState::Ready)
            .expect("valid header");
        (
            key,
            encode(manifest, &PersistentValue::PartitionHeader(header)),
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
            encode(manifest, &PersistentValue::LeafEntry(leaf_entry(id))),
        )
    }

    fn child_item(manifest: &IndexManifest, partition: u64, child: u64) -> (Vec<u8>, Vec<u8>) {
        let key = keys::child_entry_key(index(), &tree_key(), pk(partition), pk(child));
        (
            key,
            encode(manifest, &PersistentValue::ChildEntry(child_entry(child))),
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
        let body = if let Some(hit) = cache.lookup_ref(key_ref, header.cache_epoch()) {
            hit
        } else {
            let scan = BodyScan::new(
                manifest,
                &BodyRequest {
                    tree_key: &tree,
                    partition: pk(partition),
                    header: &header,
                },
                kind,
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
        let data = (0_u32..600)
            .map(|id| leaf_item(&manifest, 1, &id.to_be_bytes()))
            .collect();
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let header = PartitionHeader::new(1, 600, 11, PartitionState::Ready).unwrap();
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
            PartitionKind::Leaf,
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
    async fn a_miss_scans_decodes_and_publishes_the_body() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mock = mock_txn(leaf_data(&manifest, &[b"a", b"b"], 11));

        let (first, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.gets, 1, "a miss reads the snapshot Header once");
        assert_eq!(mock.scans, 1);
        assert_eq!(first.epoch(), 11);
        assert_eq!(
            leaf_ids(&first),
            vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")]
        );

        let (second, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.gets, 2, "a hit validates the snapshot Header once");
        assert_eq!(mock.scans, 1, "the equal-epoch hit performs no body scan");
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[tokio::test]
    async fn an_epoch_bump_forces_a_reload_and_replaces_the_stale_body() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mock = mock_txn(leaf_data(&manifest, &[b"a"], 11));

        let (first, mut mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        // A body mutation commits with exactly one epoch increment.
        mock.data = leaf_data(&manifest, &[b"b"], 12);
        let (second, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.scans, 2);
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(second.epoch(), 12);
        assert_eq!(leaf_ids(&second), vec![Bytes::from_static(b"b")]);

        // The stale epoch-11 entry was replaced by installing epoch 12.
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 11).is_none());
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 12).is_some());
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn internal_bodies_decode_soa_child_entries_and_preserve_dispersion() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        let (key, value) = header_item(&manifest, 1, 2, 2, 7);
        data.insert(key, value);
        for (child, disp) in [(2, 0.0), (3, 0.375)] {
            let entry = ChildEntry::from_centroid(
                pk(child),
                PartitionCentroid::with_dispersion(vec![child as f32], disp).expect("valid"),
            );
            let k = keys::child_entry_key(index(), &tree_key(), pk(1), pk(child));
            let v = encode(&manifest, &PersistentValue::ChildEntry(entry));
            data.insert(k, v);
        }

        let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
            .await
            .expect("load");
        match body.entries() {
            BodyEntries::Internal(entries) => {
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
    async fn raw_body_scan_rejects_malformed_keys_and_identity_mismatches() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);

        // Leaf: value's embedded Record ID disagrees with the raw key suffix.
        let mut bad_leaf = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 1, 1, 1, 1);
        bad_leaf.insert(hkey, hval);
        let k = keys::leaf_entry_key(index(), &tree_key(), pk(1), &Bytes::from_static(b"a"))
            .expect("leaf key");
        let v = encode(&manifest, &PersistentValue::LeafEntry(leaf_entry(b"b")));
        bad_leaf.insert(k, v);
        assert_eq!(
            load(&cache, &manifest, mock_txn(bad_leaf), 1)
                .await
                .err()
                .expect("mismatched record id")
                .kind(),
            ErrorKind::Corruption
        );

        // Leaf: empty terminal Record ID (exact prefix key) fails closed.
        let mut empty_id = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 1, 1, 1, 1);
        empty_id.insert(hkey, hval);
        let prefix = keys::leaf_entry_range(index(), &tree_key(), pk(1))
            .start()
            .to_vec();
        let (_, v) = leaf_item(&manifest, 1, b"a");
        empty_id.insert(prefix, v);
        assert_eq!(
            load(&cache, &manifest, mock_txn(empty_id), 1)
                .await
                .err()
                .expect("empty terminal id")
                .kind(),
            ErrorKind::Corruption
        );

        // Internal: child key with trailing byte or mismatched embedded child ID fails closed.
        let mut bad_child_key = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 2, 2, 1, 1);
        bad_child_key.insert(hkey, hval);
        let (mut k, v) = child_item(&manifest, 2, 3);
        k.push(0x00);
        bad_child_key.insert(k, v);
        assert_eq!(
            load(&cache, &manifest, mock_txn(bad_child_key), 2)
                .await
                .err()
                .expect("overlong child key")
                .kind(),
            ErrorKind::Corruption
        );

        let mut bad_child_id = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 2, 2, 1, 1);
        bad_child_id.insert(hkey, hval);
        let k = keys::child_entry_key(index(), &tree_key(), pk(2), pk(3));
        let v = encode(&manifest, &PersistentValue::ChildEntry(child_entry(4)));
        bad_child_id.insert(k, v);
        assert_eq!(
            load(&cache, &manifest, mock_txn(bad_child_id), 2)
                .await
                .err()
                .expect("mismatched child id")
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn an_empty_body_is_cached() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mock = mock_txn(leaf_data(&manifest, &[], 3));

        let (first, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert!(leaf_ids(&first).is_empty());
        assert_eq!(
            first.bytes,
            (size_of::<CachedBody>() + size_of::<LeafBody>()) as u64
        );
        let (second, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.scans, 1);
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[tokio::test]
    async fn a_missing_header_is_corruption() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let error = load(&cache, &manifest, mock_txn(BTreeMap::new()), 1)
            .await
            .map(|_| ())
            .expect_err("a partition without a Header fails closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn a_corrupt_body_fails_closed_and_is_never_cached() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = leaf_data(&manifest, &[b"a"], 11);
        let (entry_key, _) = leaf_item(&manifest, 1, b"a");
        data.insert(entry_key.clone(), vec![0xFF; 3]);

        let error = load(&cache, &manifest, mock_txn(data.clone()), 1)
            .await
            .map(|_| ())
            .expect_err("malformed entry bytes fail closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0, "corruption is never cached");

        // Once repaired, the same snapshot loads and caches normally.
        let mut repaired = data;
        let (_, value) = leaf_item(&manifest, 1, b"a");
        repaired.insert(entry_key, value);
        let (_, mock) = load(&cache, &manifest, mock_txn(repaired), 1)
            .await
            .expect("repaired load");
        assert_eq!(mock.scans, 1);
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn an_entry_count_mismatch_is_corruption_and_not_cached() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        // The Header claims two entries; the body holds only one.
        let (key, value) = header_item(&manifest, 1, 1, 2, 11);
        data.insert(key, value);
        let (key, value) = leaf_item(&manifest, 1, b"a");
        data.insert(key, value);

        let error = load(&cache, &manifest, mock_txn(data), 1)
            .await
            .map(|_| ())
            .expect_err("a divergent exact entry count fails closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn an_oversized_body_is_served_but_never_cached() {
        let manifest = manifest();
        let cache = PartitionCache::new(1);
        let mock = mock_txn(leaf_data(&manifest, &[b"a"], 11));

        let (body, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(leaf_ids(&body), vec![Bytes::from_static(b"a")]);
        assert_eq!(cache.len(), 0);
        let (_, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
        assert_eq!(mock.scans, 2, "an uncacheable body is re-scanned");
    }

    #[tokio::test]
    async fn lockstep_batch_coalesces_continuation_pages_and_caches_in_order() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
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

        let headers = [300, 300, 1].map(|count| {
            PartitionHeader::new(1, count, 11, PartitionState::Ready).expect("header")
        });
        let tree = tree_key();
        let mut scans = Vec::new();
        for (i, header) in headers.iter().enumerate() {
            let req = BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            };
            scans.push(BodyScan::new(&manifest, &req, PartitionKind::Leaf).expect("scan"));
        }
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

        let headers = [257, 1].map(|count| {
            PartitionHeader::new(1, count, 11, PartitionState::Ready).expect("header")
        });
        let tree = tree_key();
        let mut scans = Vec::new();
        for (i, header) in headers.iter().enumerate() {
            let req = BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            };
            scans.push(BodyScan::new(&manifest, &req, PartitionKind::Leaf).expect("scan"));
        }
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
        disabled.install_record_batch(vec![CachedRecordInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            record_id: Bytes::from_static(b"r1"),
            epoch: 5,
            vector: Arc::clone(&vec_v1),
        }]);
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
            let initial = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)]);
            assert!(initial[0].is_none());

            // Install epoch 5 -> hit on epoch 5.
            cache.install_record_batch(vec![CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"r1"),
                epoch: 5,
                vector: Arc::clone(&vec_v1),
            }]);
            let hit = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)]);
            assert_eq!(hit[0].as_deref(), Some(vec_v1.as_ref()));

            // Newer epoch 6 observes StaleMiss and replaces epoch 5 on install.
            let stale = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 6)]);
            assert!(stale[0].is_none());
            cache.install_record_batch(vec![CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"r1"),
                epoch: 6,
                vector: Arc::clone(&vec_v2),
            }]);

            // Historical snapshot epoch 5 observes Miss and cannot downgrade epoch 6.
            let historical = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 5)]);
            assert!(historical[0].is_none());
            cache.install_record_batch(vec![CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"r1"),
                epoch: 5,
                vector: Arc::clone(&vec_v1),
            }]);
            let kept = cache.lookup_record_batch(index(), &[(&tree, pk(1), b"r1", 6)]);
            assert_eq!(kept[0].as_deref(), Some(vec_v2.as_ref()));
        });

        cache.assert_invariants();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), entry_bytes);

        let mut counters = BTreeMap::new();
        for (key, _, _, value) in snapshotter.snapshot().into_vec() {
            if let DebugValue::Counter(count) = value
                && matches!(
                    key.key().name(),
                    "ktann.cache.lookup" | "ktann.cache.install"
                )
            {
                let mut labels: Vec<(String, String)> = key
                    .key()
                    .labels()
                    .map(|l| (l.key().to_owned(), l.value().to_owned()))
                    .collect();
                labels.sort();
                counters.insert((key.key().name().to_owned(), labels), count);
            }
        }
        let lookup = |result: &str| {
            counters
                .get(&(
                    "ktann.cache.lookup".to_owned(),
                    vec![
                        ("level".to_owned(), "record".to_owned()),
                        ("result".to_owned(), result.to_owned()),
                    ],
                ))
                .copied()
                .unwrap_or(0)
        };
        let install = |result: &str| {
            counters
                .get(&(
                    "ktann.cache.install".to_owned(),
                    vec![
                        ("level".to_owned(), "record".to_owned()),
                        ("result".to_owned(), result.to_owned()),
                    ],
                ))
                .copied()
                .unwrap_or(0)
        };
        assert_eq!(lookup("hit"), 2);
        assert_eq!(lookup("stale_miss"), 1);
        assert_eq!(lookup("miss"), 2);
        assert_eq!(install("installed"), 2);
        assert_eq!(install("skipped_stale"), 1);

        // Shared byte capacity bounds records + leaf bodies combined.
        for i in 0..32_u8 {
            cache.install_record_batch(vec![CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: Bytes::copy_from_slice(&[b'k', i]),
                epoch: 6,
                vector: Arc::clone(&vec_v2),
            }]);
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
            CachedRecordInstall {
                index: index(),
                tree_key: tree_a.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"c"),
                epoch: 3,
                vector: Arc::clone(&vec_a),
            },
            CachedRecordInstall {
                index: index(),
                tree_key: tree_b.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"bc"),
                epoch: 3,
                vector: Arc::clone(&vec_b),
            },
            CachedRecordInstall {
                index: index(),
                tree_key: tree_a.clone(),
                partition: pk(2),
                record_id: Bytes::from_static(b"c"),
                epoch: 3,
                vector: Arc::clone(&vec_c),
            },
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
            cache
                .lookup_ref(
                    CacheKeyRef::new(index(), &tree_a, pk(1), PartitionKind::Leaf),
                    3
                )
                .is_some()
        );
        cache.assert_invariants();
    }

    fn cached_multi_mib_internal_graph(epoch: u64, partition: PartitionKey) -> Arc<CachedBody> {
        use super::super::local_hnsw::{
            Parameters,
            body::InternalGraphBody,
            persistence::{GraphSource, build_records},
        };
        use super::super::numeric::MetricKernel;

        // 64 children (GRAPH_MIN_NODES) * 10,240 dims * 4 bytes = ~2.5 MiB real InternalGraph.
        let dim = 10_240_usize;
        let count = crate::storage::values::GRAPH_MIN_NODES;
        let header = PartitionHeader::new(2, count, epoch, PartitionState::Ready).expect("header");
        let children: Vec<ChildEntry> = (0..count)
            .map(|i| {
                let mut vec = vec![0.0_f32; dim];
                vec[(i as usize) % dim] = (i + 1) as f32;
                ChildEntry::new(pk(u64::from(i) + 2), vec)
            })
            .collect();
        let kernel = MetricKernel::new(dim, Metric::L2).expect("kernel");
        let parameters = Parameters {
            m: 2,
            ef_construction: 8,
            seed: [9; 32],
        };
        let tree = tree_key();
        let body = Arc::new(InternalBody::from_child_entries(&children, dim));
        let prepared = build_records(
            &body,
            kernel,
            GraphSource {
                index: index(),
                tree: &tree,
                parent: partition,
                header,
                parameters,
            },
            64 * 1024 * 1024,
            &|| Ok(()),
        )
        .expect("build_records");
        let graph = InternalGraphBody::prepared_from_body(
            body,
            kernel,
            prepared.graph,
            prepared.identity,
            prepared.records.descriptor,
            header.level(),
        );
        let bytes = (size_of::<CachedBody>() as u64).saturating_add(graph.retained_bytes() as u64);
        Arc::new(CachedBody {
            epoch,
            bytes,
            entries: BodyEntries::InternalGraph(Box::new(graph)),
        })
    }

    #[test]
    fn multi_mib_internal_graph_enters_main_and_survives_leaf_and_record_churn() {
        use std::sync::atomic::Ordering;

        let capacity = 32 * 1024 * 1024_u64; // 32 MiB medium cache (small_target = 3.2 MiB)
        let graph_body = cached_multi_mib_internal_graph(7, pk(1));
        assert!(
            graph_body.bytes > 2 * 1024 * 1024,
            "expected multi-MiB InternalGraph, got {} bytes",
            graph_body.bytes
        );
        assert!(
            graph_body.bytes > (capacity / (NUM_SHARDS as u64)) / super::SMALL_QUEUE_DIVISOR,
            "graph must exceed legacy per-shard 10% threshold"
        );
        assert!(
            graph_body.bytes <= capacity / super::SMALL_QUEUE_DIVISOR,
            "graph fits under global 10% threshold (the exact case that used to enter Small)"
        );

        let cache = PartitionCache::new(capacity);
        let graph_key = key(1, PartitionKind::Internal);
        let graph_shard = shard_index(graph_key.hash_u64());
        let internal_key = key(2, PartitionKind::Internal);
        let internal_body = cached_internal_body(7, &(1..=64).collect::<Vec<_>>());

        // Install InternalGraph and Internal without any subsequent lookup before churn.
        cache.install(graph_key.clone(), Arc::clone(&graph_body));
        cache.install(internal_key.clone(), Arc::clone(&internal_body));
        assert_eq!(
            cache.small_bytes.load(Ordering::Acquire),
            0,
            "Internal and InternalGraph must admit directly into the Internal queue"
        );
        assert_eq!(cache.read_shard(graph_shard).small.len, 0);
        assert!(cache.read_shard(graph_shard).internal.bytes >= graph_body.bytes);

        // Build one ~132 KiB leaf body and flood > 2x capacity across all shards,
        // including explicit installs targeting `graph_shard`.
        let leaf_code = RaBitQ::quantize(&[1.0_f32; 1024]).expect("valid code");
        let leaf_entries: Vec<LeafEntry> = (0_u32..128)
            .map(|i| {
                LeafEntry::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    Vec::new(),
                    leaf_code.clone(),
                )
            })
            .collect();
        let leaf = Arc::new(CachedBody::from_leaf_body(
            3,
            LeafBody::from_test_entries(1024, Metric::Cosine, &[], leaf_entries),
        ));
        assert!(leaf.bytes > 100 * 1024 && leaf.bytes <= capacity / super::SMALL_QUEUE_DIVISOR);

        // First wave: install leaves specifically into `graph_shard` + across all shards.
        let same_shard_leaves = same_shard_keys(32, graph_shard, PartitionKind::Leaf);
        for chunk in same_shard_leaves.chunks(8) {
            cache.install_batch(
                chunk
                    .iter()
                    .map(|k| (k.clone(), Arc::clone(&leaf)))
                    .collect(),
            );
        }
        let mut p = 10_000_u64;
        for _ in 0..32 {
            let batch: Vec<_> = (0..16)
                .map(|_| {
                    p += 1;
                    (key(p, PartitionKind::Leaf), Arc::clone(&leaf))
                })
                .collect();
            cache.install_batch(batch);
        }

        // Also flood canonical f32 vector records across all shards (including `graph_shard`).
        let tree = tree_key();
        let record_vec: Arc<[f32]> = Arc::from(vec![0.0_f32; 1024]);
        for wave in 0..64_u32 {
            let batch: Vec<_> = (0..64_u32)
                .map(|j| CachedRecordInstall {
                    index: index(),
                    tree_key: tree.clone(),
                    partition: pk(u64::from(wave % 16) + 1),
                    record_id: Bytes::copy_from_slice(&(wave * 64 + j).to_be_bytes()),
                    epoch: 3,
                    vector: Arc::clone(&record_vec),
                })
                .collect();
            cache.install_record_batch(batch);
        }

        assert!(
            matches!(
                cache
                    .lookup(&graph_key, 7)
                    .as_deref()
                    .map(CachedBody::entries),
                Some(BodyEntries::InternalGraph(_))
            ),
            "multi-MiB InternalGraph must survive Leaf and Record churn"
        );
        assert!(
            cache.lookup(&internal_key, 7).is_some(),
            "Internal routing body must survive Leaf and Record churn"
        );
        assert!(cache.total_bytes() <= capacity);
        cache.assert_invariants();
    }

    #[test]
    fn multi_shard_batch_install_protects_peers_and_enforces_capacity() {
        use std::sync::atomic::Ordering;

        let body = cached_leaf_body(1, &[b"peer"]);
        let entry_bytes = empty_tree_body_bytes(&body);
        let capacity = 16 * entry_bytes;
        let cache = PartitionCache::new(capacity);

        // Fill capacity completely with 16 old entries living exclusively in shards 8..16.
        for s in 8..NUM_SHARDS {
            for old_key in same_shard_keys(2, s, PartitionKind::Leaf) {
                cache.install(old_key, Arc::clone(&body));
            }
        }
        assert_eq!(cache.total_bytes(), capacity);

        // Start evict_global_excess deterministically at shard 0 so unprotected peer
        // eviction would immediately hit the freshly installed batch entries in shards 0..8.
        cache.evict_cursor.store(0, Ordering::Relaxed);

        // Build a 12-entry multi-shard batch: 2 entries per shard in shards 0..4
        // (exercising both inline `first` and `extra` overflow protection) plus
        // 1 entry per shard in shards 4..8.
        let mut batch_keys = Vec::with_capacity(12);
        for s in 0..4 {
            let ks = same_shard_keys(2, s, PartitionKind::Leaf);
            batch_keys.extend(ks);
        }
        for s in 4..8 {
            batch_keys.extend(same_shard_keys(1, s, PartitionKind::Leaf));
        }
        cache.install_batch(
            batch_keys
                .iter()
                .map(|k| (k.clone(), Arc::clone(&body)))
                .collect(),
        );

        for (i, k) in batch_keys.iter().enumerate() {
            assert!(
                cache.lookup(k, 1).is_some(),
                "freshly installed multi-shard batch peer {i} was prematurely evicted"
            );
        }
        assert_eq!(cache.total_bytes(), capacity);
        cache.assert_invariants();

        // An oversized multi-shard batch exceeding global capacity must still enforce
        // `total_bytes <= capacity_bytes` via unprotected fallback eviction.
        let small_cap = 8 * entry_bytes;
        let tight = PartitionCache::new(small_cap);
        let mut oversized_batch = Vec::with_capacity(24);
        for s in 0..NUM_SHARDS {
            let count = if s < 8 { 2 } else { 1 };
            for k in same_shard_keys(count, s, PartitionKind::Leaf) {
                oversized_batch.push((k, Arc::clone(&body)));
            }
        }
        tight.install_batch(oversized_batch);
        assert!(tight.total_bytes() <= small_cap);
        assert_eq!(tight.len(), 8);
        tight.assert_invariants();

        // In an oversized mixed batch, unprotected fallback still drains Small before Main
        // so an Internal entry survives ahead of excess cold Leaf entries.
        let internal = cached_internal_body(1, &[10, 20, 30]);
        let mixed_cap = empty_tree_body_bytes(&internal) + 4 * entry_bytes;
        let mixed = PartitionCache::new(mixed_cap);
        let internal_key = key(500, PartitionKind::Internal);
        let mut mixed_batch = vec![(internal_key.clone(), Arc::clone(&internal))];
        for p in 1..=20_u64 {
            mixed_batch.push((key(p, PartitionKind::Leaf), Arc::clone(&body)));
        }
        mixed.install_batch(mixed_batch);
        assert!(mixed.lookup(&internal_key, 1).is_some());
        assert!(mixed.total_bytes() <= mixed_cap);
        mixed.assert_invariants();
    }

    #[test]
    fn s3_fifo_small_to_main_promotion_and_eviction_for_leaf_and_record() {
        use std::sync::atomic::Ordering;

        // 1. Leaf: 1-touch reuse, global 10% small-queue threshold, Small -> Main promotion,
        //    and cold eviction across multiple shards.
        let leaf = cached_leaf_body(1, &[b"leaf"]);
        let leaf_bytes = empty_tree_body_bytes(&leaf);
        let leaf_cap = 40 * leaf_bytes; // small_target = 4 * leaf_bytes across 16 shards
        let cache = PartitionCache::new(leaf_cap);

        let shard0_leaves = same_shard_keys(10, 0, PartitionKind::Leaf);
        let hot_leaf = shard0_leaves[0].clone();
        let cold_leaf = shard0_leaves[1].clone();
        cache.install(hot_leaf.clone(), Arc::clone(&leaf));
        cache.install(cold_leaf.clone(), Arc::clone(&leaf));
        // 1-touch warm reuse in Small bumps frequency so hot_leaf graduates on eviction.
        assert!(cache.lookup(&hot_leaf, 1).is_some());
        assert_eq!(cache.small_bytes.load(Ordering::Acquire), 2 * leaf_bytes);

        // Flood 80 cold leaves across all shards (including shard 0).
        for k in &shard0_leaves[2..] {
            cache.install(k.clone(), Arc::clone(&leaf));
        }
        for p in 10_000..10_080_u64 {
            cache.install(key(p, PartitionKind::Leaf), Arc::clone(&leaf));
        }
        assert!(
            cache.lookup(&hot_leaf, 1).is_some(),
            "referenced Leaf must graduate from Small to Main and survive cold scan"
        );
        assert!(
            cache.lookup(&cold_leaf, 1).is_none(),
            "unreferenced Leaf must be evicted from Small"
        );
        assert!(cache.read_shard(0).main.len >= 1);
        assert!(cache.total_bytes() <= leaf_cap);
        cache.assert_invariants();

        // 2. Verify global small-queue threshold (`capacity / 10`) is used instead of the
        //    16x smaller per-shard `shard.total_bytes() / 10` threshold:
        //    Fill 37 slots in Main across shards 1..16, then install 4 Small leaves in shard 0.
        //    At `small_bytes == 4 * B == small_target`, shard 0 must NOT evict its own Small
        //    leaves (even though `4 * B > shard0.total_bytes() / 10`); installing a 5th Small
        //    leaf pushes `small_bytes == 5 * B > small_target` and evicts the oldest Small leaf.
        let aligned = PartitionCache::new(leaf_cap);
        let mut main_seeded = 0_usize;
        let mut part = 1_u64;
        while main_seeded < 37 {
            let k = key(part, PartitionKind::Leaf);
            let s = shard_index(k.hash_u64());
            part += 1;
            if s == 0 {
                continue;
            }
            // Pre-seed ghost entry in shard `s` so the leaf enters Main cleanly at freq=0.
            aligned.write_shard(s).ghost_insert(k.hash_u64());
            aligned.install(k, Arc::clone(&leaf));
            main_seeded += 1;
        }
        assert_eq!(aligned.small_bytes.load(Ordering::Acquire), 0);
        assert_eq!(aligned.total_bytes(), 37 * leaf_bytes);

        let probe_small = same_shard_keys(5, 0, PartitionKind::Leaf);
        for k in &probe_small[..4] {
            aligned.install(k.clone(), Arc::clone(&leaf));
        }
        // `small_bytes == 4 * B == small_target`: eviction must target Main in shards 1..16,
        // preserving all 4 Small entries in shard 0.
        assert_eq!(aligned.small_bytes.load(Ordering::Acquire), 4 * leaf_bytes);
        for k in &probe_small[..4] {
            assert!(
                aligned.lookup_ref(k.as_ref(), 1).is_some(),
                "Small entries within global 10% target must not be evicted by shard-local 10%"
            );
        }
        // Install 5th Small leaf on a fresh aligned cache (without bumping freq on probe_small[0])
        // to verify `small_bytes > small_target` switches primary eviction back to Small.
        let aligned2 = PartitionCache::new(leaf_cap);
        let mut seeded2 = 0_usize;
        let mut part2 = 1_u64;
        while seeded2 < 37 {
            let k = key(part2, PartitionKind::Leaf);
            let s = shard_index(k.hash_u64());
            part2 += 1;
            if s == 0 {
                continue;
            }
            aligned2.write_shard(s).ghost_insert(k.hash_u64());
            aligned2.install(k, Arc::clone(&leaf));
            seeded2 += 1;
        }
        for k in &probe_small[..5] {
            aligned2.install(k.clone(), Arc::clone(&leaf));
        }
        assert!(
            aligned2.lookup(&probe_small[0], 1).is_none(),
            "once global small_bytes exceeds capacity / 10, oldest unreferenced Small entry is evicted"
        );
        assert_eq!(aligned2.small_bytes.load(Ordering::Acquire), 4 * leaf_bytes);
        aligned2.assert_invariants();

        // 3. Record: 1-touch warm-cache reuse (no 2nd-touch gate), Small -> Main promotion,
        //    and cold eviction across shards.
        let tree = tree_key();
        let rec_vec: Arc<[f32]> = Arc::from(vec![0.0_f32; 16]);
        let rec_bytes = record_entry_bytes(tree.as_bytes().len(), 4, rec_vec.len());
        let rec_cap = 40 * rec_bytes;
        let rec_cache = PartitionCache::new(rec_cap);

        // Pick two record IDs hashing to the same shard so Small -> Main promotion is exact.
        let rec_id = |n: u32| Bytes::copy_from_slice(&n.to_be_bytes());
        let rec_shard = |n: u32| {
            shard_index(CacheKeyRef::record(index(), &tree, pk(1), &n.to_be_bytes()).hash_u64())
        };
        let target_shard = rec_shard(1);
        let mut same_shard_ids = Vec::new();
        for n in 1_u32..500 {
            if rec_shard(n) == target_shard {
                same_shard_ids.push(n);
                if same_shard_ids.len() == 10 {
                    break;
                }
            }
        }
        let hot_id = same_shard_ids[0];
        let cold_id = same_shard_ids[1];
        rec_cache.install_record_batch(vec![
            CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: rec_id(hot_id),
                epoch: 5,
                vector: Arc::clone(&rec_vec),
            },
            CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: rec_id(cold_id),
                epoch: 5,
                vector: Arc::clone(&rec_vec),
            },
        ]);
        assert_eq!(rec_cache.small_bytes.load(Ordering::Acquire), 2 * rec_bytes);
        // 1-touch reuse immediately hits and bumps hot_id's frequency for Small -> Main promotion.
        let hot_hit =
            rec_cache.lookup_record_batch(index(), &[(&tree, pk(1), &hot_id.to_be_bytes(), 5)]);
        assert_eq!(hot_hit[0].as_deref(), Some(rec_vec.as_ref()));

        // Flood cold records into target_shard and across all shards.
        let mut flood = Vec::new();
        for &n in &same_shard_ids[2..] {
            flood.push(CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: rec_id(n),
                epoch: 5,
                vector: Arc::clone(&rec_vec),
            });
        }
        for n in 10_000_u32..10_120 {
            flood.push(CachedRecordInstall {
                index: index(),
                tree_key: tree.clone(),
                partition: pk(1),
                record_id: rec_id(n),
                epoch: 5,
                vector: Arc::clone(&rec_vec),
            });
        }
        for chunk in flood.chunks(16) {
            rec_cache.install_record_batch(
                chunk
                    .iter()
                    .map(|item| CachedRecordInstall {
                        index: item.index,
                        tree_key: item.tree_key.clone(),
                        partition: item.partition,
                        record_id: item.record_id.clone(),
                        epoch: item.epoch,
                        vector: Arc::clone(&item.vector),
                    })
                    .collect(),
            );
        }

        let after = rec_cache.lookup_record_batch(
            index(),
            &[
                (&tree, pk(1), &hot_id.to_be_bytes(), 5),
                (&tree, pk(1), &cold_id.to_be_bytes(), 5),
            ],
        );
        assert_eq!(
            after[0].as_deref(),
            Some(rec_vec.as_ref()),
            "referenced Record must graduate to Main and survive cold record scan"
        );
        assert!(
            after[1].is_none(),
            "unreferenced one-hit-wonder Record must be evicted from Small"
        );
        assert!(rec_cache.read_shard(target_shard).main.len >= 1);
        assert!(rec_cache.total_bytes() <= rec_cap);
        rec_cache.assert_invariants();
    }

    #[test]
    fn sparse_shard_arena_and_buckets_compact_while_preserving_order_and_protection() {
        let small = cached_leaf_body(1, &[b"s"]);
        let small_bytes = empty_tree_body_bytes(&small);
        // 400 small entries fill shard 0 past `COMPACT_MIN_ARENA` (256).
        let capacity = 400 * small_bytes;
        let cache = PartitionCache::new(capacity);
        let keys = same_shard_keys(400, 0, PartitionKind::Leaf);
        for k in &keys {
            cache.install(k.clone(), Arc::clone(&small));
        }
        assert!(cache.read_shard(0).arena.len() >= 400);
        assert!(cache.read_shard(0).buckets.len() >= 512);

        // Touch the last 10 keys so they graduate/survive in FIFO order when a large
        // internal entry evicts > 75% of shard 0.
        for k in &keys[390..400] {
            assert!(cache.lookup(k, 1).is_some());
        }
        let per_child = (size_of::<PartitionKey>() + size_of::<f32>()) as u64;
        let big_count = (capacity * 85 / 100) / per_child;
        let big_children: Vec<u64> = (1..=big_count).collect();
        let big = cached_internal_body(7, &big_children);
        let big_bytes = empty_tree_body_bytes(&big);
        assert!(big_bytes < capacity && big_bytes > capacity * 3 / 4);
        let big_key = same_shard_keys(1, 0, PartitionKind::Internal)
            .pop()
            .expect("shard 0 internal key");
        cache.install(big_key.clone(), Arc::clone(&big));

        {
            let shard = cache.read_shard(0);
            assert!(shard.len < 100);
            assert_eq!(
                shard.arena.len(),
                shard.len,
                "sparse shard arena must compact densely"
            );
            assert!(shard.arena.capacity() <= shard.len + 4);
            assert!(shard.buckets.len() <= 256);
        }
        assert!(cache.lookup(&big_key, 7).is_some());
        cache.assert_invariants();

        // Multi-shard batch install into a sparse shard must keep its newly
        // installed peer protected even after compaction moves its slot index.
        let batch_cache = PartitionCache::new(capacity);
        for k in &keys {
            batch_cache.install(k.clone(), Arc::clone(&small));
        }
        let s0_peer = same_shard_keys(1, 0, PartitionKind::Internal)
            .pop()
            .expect("shard 0 peer");
        let s1_big = same_shard_keys(1, 1, PartitionKind::Internal)
            .pop()
            .expect("shard 1 big");
        let peer_body = cached_internal_body(11, &[10, 20]);
        batch_cache.install_batch(vec![
            (s0_peer.clone(), Arc::clone(&peer_body)),
            (s1_big.clone(), Arc::clone(&big)),
        ]);
        assert!(
            batch_cache.lookup(&s0_peer, 11).is_some(),
            "batch peer in shard 0 must stay protected across compaction"
        );
        assert!(batch_cache.lookup(&s1_big, 7).is_some());
        assert!(
            batch_cache.read_shard(0).arena.len() <= super::COMPACT_MIN_ARENA,
            "sparse shard 0 must compact below COMPACT_MIN_ARENA during multi-shard eviction"
        );
        batch_cache.assert_invariants();

        // Evicting shard 0 completely (via a capacity-filling install in shard 1)
        // releases both `arena` and `buckets` down to 0 bytes.
        let full_count = (capacity * 105 / 100) / per_child;
        let full_children: Vec<u64> = (1..=full_count).collect();
        let full = cached_internal_body(9, &full_children);
        let full_bytes = empty_tree_body_bytes(&full);
        assert!(full_bytes >= capacity);
        let drain_cache = PartitionCache::new(full_bytes);
        for k in &keys {
            drain_cache.install(k.clone(), Arc::clone(&small));
        }
        assert!(drain_cache.read_shard(0).arena.len() >= 400);
        drain_cache.install(s1_big.clone(), full);
        assert!(drain_cache.lookup(&s1_big, 9).is_some());
        drain_cache.assert_invariants();
        let s0 = drain_cache.read_shard(0);
        assert_eq!(s0.len, 0);
        assert_eq!(s0.arena.len(), 0);
        assert_eq!(s0.arena.capacity(), 0);
        assert_eq!(s0.buckets.len(), 0);
    }

    #[test]
    fn single_item_and_large_prefetch_batches_preserve_results_and_stack_bounds() {
        assert_eq!(INLINE_SHARD_BATCH, 64);
        assert_eq!(BODY_PREFETCH_BATCH, 256);

        let cache = PartitionCache::new(1 << 20);
        let tree = tree_key();
        let leaf = cached_leaf_body(3, &[b"solo"]);
        let k1 = key(1, PartitionKind::Leaf);
        cache.install_batch(vec![(k1.clone(), Arc::clone(&leaf))]);
        assert_eq!(cache.lookup_batch(&[(k1.as_ref(), 3)]).len(), 1);
        assert!(cache.lookup_batch(&[(k1.as_ref(), 3)])[0].is_some());
        assert_eq!(
            cache.has_synopsis_batch(index(), &[(&tree, pk(1))]),
            vec![false]
        );

        // Exercise > INLINE_SHARD_BATCH (heap ShardGroups fallback) across all 16 shards.
        let count = INLINE_SHARD_BATCH + 32;
        let items: Vec<_> = (100..100 + count as u64)
            .map(|p| (key(p, PartitionKind::Leaf), Arc::clone(&leaf)))
            .collect();
        cache.install_batch(items.clone());
        let reqs: Vec<_> = items.iter().map(|(k, _)| (k.as_ref(), 3_u64)).collect();
        let hits = cache.lookup_batch(&reqs);
        assert_eq!(hits.len(), count);
        assert!(hits.iter().all(Option::is_some));
        cache.assert_invariants();
    }

    #[test]
    fn internal_body_builder_exact_capacity_avoids_reallocation_and_preserves_values() {
        let manifest = manifest();
        let tree = tree_key();
        let range = crate::storage::LogicalRange::child_entries(&manifest, &tree, pk(1))
            .expect("child range");
        let codec = ValueCodec::for_index(&manifest);
        let n = 300_usize;
        let mut builder = InternalBodyBuilder::try_with_exact_capacity(1, n).expect("exact cap");
        let keys_ptr = builder.keys.as_ptr();
        let centroids_ptr = builder.centroids.as_ptr();
        assert_eq!(builder.keys.capacity(), n);
        assert_eq!(builder.centroids.capacity(), n);

        let items: Vec<_> = (2..2 + n as u64)
            .map(|child| {
                let (k, v) = child_item(&manifest, 1, child);
                (Bytes::from(k), Bytes::from(v))
            })
            .collect();
        builder
            .push_raw_page(range.prefix(), codec, n, items)
            .expect("push exact");
        assert_eq!(builder.keys.as_ptr(), keys_ptr);
        assert_eq!(builder.centroids.as_ptr(), centroids_ptr);

        let body = builder.finish(n).expect("finish");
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
        let (k2, v2) = child_item(&manifest, 1, 2);
        let (k3, v3) = child_item(&manifest, 1, 3);

        // Duplicate child key fails closed as Corruption.
        let mut dup = InternalBodyBuilder::new(1, 2);
        let err = dup
            .push_raw_page(
                range.prefix(),
                codec,
                2,
                vec![
                    (Bytes::from(k2.clone()), Bytes::from(v2.clone())),
                    (Bytes::from(k2.clone()), Bytes::from(v2.clone())),
                ],
            )
            .expect_err("duplicate child key must fail closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);

        // Descending child key across or within a page fails closed as Corruption.
        let mut desc = InternalBodyBuilder::new(1, 2);
        desc.push_raw_page(
            range.prefix(),
            codec,
            2,
            vec![(Bytes::from(k3), Bytes::from(v3))],
        )
        .expect("first page");
        let err = desc
            .push_raw_page(
                range.prefix(),
                codec,
                2,
                vec![(Bytes::from(k2), Bytes::from(v2))],
            )
            .expect_err("descending child key must fail closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
    }

    #[test]
    fn concurrent_leaf_and_record_churn_preserves_hot_internal_graph_and_evicts_cold_internals() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Model the Cohere 1M 128 MiB pressure ratio: one InternalGraph at ~32%
        // of cache capacity under 16 concurrent query threads each touching the
        // root 1x and installing batches of 64 leaves + 64 records across shards.
        const THREADS: usize = 16;
        const ROUNDS: usize = 128;
        const LEAVES_PER_ROUND: usize = 64;
        const RECORDS_PER_ROUND: usize = 64;

        let root_graph = cached_multi_mib_internal_graph(7, pk(1));
        let root_bytes = empty_tree_body_bytes(&root_graph);
        let capacity = root_bytes * 100 / 32;
        assert!(
            root_bytes * 100 / capacity >= 31 && root_bytes * 100 / capacity <= 33,
            "root should occupy ~32% of cache capacity"
        );

        let leaf_code = RaBitQ::quantize(&[1.0_f32; 192]).expect("valid code");
        let leaf_entries: Vec<LeafEntry> = (0_u32..16)
            .map(|i| {
                LeafEntry::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    Vec::new(),
                    leaf_code.clone(),
                )
            })
            .collect();
        let leaf_body = Arc::new(CachedBody::from_leaf_body(
            3,
            LeafBody::from_test_entries(192, Metric::Cosine, &[], leaf_entries),
        ));
        let record_vec: Arc<[f32]> = Arc::from(vec![0.5_f32; 128]);

        let cache = Arc::new(PartitionCache::new(capacity));
        let root_key = key(1, PartitionKind::Internal);
        cache.install(root_key.clone(), Arc::clone(&root_graph));

        let barrier = Arc::new(Barrier::new(THREADS));
        let root_hits = Arc::new(AtomicUsize::new(0));
        let root_misses = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let cache = Arc::clone(&cache);
            let root_key = root_key.clone();
            let root_graph = Arc::clone(&root_graph);
            let leaf_body = Arc::clone(&leaf_body);
            let record_vec = Arc::clone(&record_vec);
            let barrier = Arc::clone(&barrier);
            let root_hits = Arc::clone(&root_hits);
            let root_misses = Arc::clone(&root_misses);
            handles.push(std::thread::spawn(move || {
                let tree = tree_key();
                let mut state = 0x9E37_79B9_u64.wrapping_mul((tid as u64) + 1) | 1;
                let mut next = || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                };
                barrier.wait();
                for round in 0..ROUNDS {
                    if cache.lookup(&root_key, 7).is_some() {
                        root_hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        root_misses.fetch_add(1, Ordering::Relaxed);
                        cache.install(root_key.clone(), Arc::clone(&root_graph));
                    }

                    // Mix repeated pool IDs (driving Small->Main promotion and
                    // ghost readmissions so small_bytes hovers around small_target)
                    // with cold unique leaf IDs.
                    let mut leaf_keys = Vec::with_capacity(LEAVES_PER_ROUND);
                    for i in 0..LEAVES_PER_ROUND {
                        let part = if i % 2 == 0 {
                            (next() % 2_500) + 100
                        } else {
                            1_000_000
                                + ((tid as u64) * (ROUNDS as u64) + (round as u64))
                                    * (LEAVES_PER_ROUND as u64)
                                + (i as u64)
                        };
                        leaf_keys.push(key(part, PartitionKind::Leaf));
                    }
                    let reqs: Vec<_> = leaf_keys.iter().map(|k| (k.as_ref(), 3_u64)).collect();
                    let found = cache.lookup_batch(&reqs);
                    let misses: Vec<_> = leaf_keys
                        .into_iter()
                        .zip(found)
                        .filter_map(|(k, hit)| hit.is_none().then(|| (k, Arc::clone(&leaf_body))))
                        .collect();
                    cache.install_batch(misses);

                    let base = ((tid * ROUNDS + round) * RECORDS_PER_ROUND) as u32;
                    let rec_batch: Vec<_> = (0..RECORDS_PER_ROUND as u32)
                        .map(|j| {
                            let id_num = if j % 2 == 0 {
                                (next() as u32) % 4_000
                            } else {
                                10_000_000 + base + j
                            };
                            CachedRecordInstall {
                                index: index(),
                                tree_key: tree.clone(),
                                partition: pk(u64::from(j % 16) + 10),
                                record_id: Bytes::copy_from_slice(&id_num.to_be_bytes()),
                                epoch: 3,
                                vector: Arc::clone(&record_vec),
                            }
                        })
                        .collect();
                    cache.install_record_batch(rec_batch);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread must not panic");
        }

        let hits = root_hits.load(Ordering::Relaxed);
        let misses = root_misses.load(Ordering::Relaxed);
        assert_eq!(
            misses, 0,
            "hot InternalGraph must not suffer spurious evictions under concurrent leaf/record churn (hits={hits}, misses={misses})"
        );
        assert_eq!(hits, THREADS * ROUNDS);
        assert!(cache.lookup(&root_key, 7).is_some());
        assert!(cache.total_bytes() <= capacity);
        cache.assert_invariants();

        // Cold Internal entries are NOT pinned: newer Internal entries exceeding
        // capacity must evict cold Internal entries while keeping hot ones.
        let small_internal = cached_internal_body(1, &(1..=256).collect::<Vec<_>>());
        let small_internal_bytes = empty_tree_body_bytes(&small_internal);
        let tight_cap = small_internal_bytes * 2 + small_internal_bytes / 2;
        let tight = PartitionCache::new(tight_cap);
        let cold_k = key(10, PartitionKind::Internal);
        let hot_k = key(11, PartitionKind::Internal);
        tight.install(cold_k.clone(), Arc::clone(&small_internal));
        tight.install(hot_k.clone(), Arc::clone(&small_internal));
        assert!(tight.lookup(&cold_k, 1).is_some());
        assert!(tight.lookup(&hot_k, 1).is_some());

        // Displace cold_k with a sequence of newer Internal entries while keeping hot_k warm.
        for p in 12..=20_u64 {
            assert!(tight.lookup(&hot_k, 1).is_some());
            tight.install(key(p, PartitionKind::Internal), Arc::clone(&small_internal));
            assert!(tight.total_bytes() <= tight_cap);
        }
        assert!(
            tight.lookup(&cold_k, 1).is_none(),
            "cold Internal must be evicted when newer Internal entries exceed capacity"
        );
        assert!(
            tight.lookup(&hot_k, 1).is_some(),
            "actively hit Internal should survive cold Internal eviction"
        );
        tight.assert_invariants();

        // Even a non-Internal install must still evict a cold Internal when no
        // non-Internal entries exist to satisfy strict `total_bytes <= capacity`.
        let leaf_bytes = empty_tree_body_bytes(&leaf_body);
        let one_cap = small_internal_bytes.max(leaf_bytes);
        assert!(small_internal_bytes + leaf_bytes > one_cap);
        let strict = PartitionCache::new(one_cap);
        let solo_internal = key(30, PartitionKind::Internal);
        strict.install(solo_internal.clone(), Arc::clone(&small_internal));
        let leaf_k = key(31, PartitionKind::Leaf);
        strict.install(leaf_k.clone(), Arc::clone(&leaf_body));
        assert!(strict.lookup(&leaf_k, 3).is_some());
        assert!(strict.lookup(&solo_internal, 1).is_none());
        assert!(strict.total_bytes() <= one_cap);
        strict.assert_invariants();
    }
}
