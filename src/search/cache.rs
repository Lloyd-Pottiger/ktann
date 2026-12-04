//! Byte-bounded sharded cache of snapshot-validated, immutable Partition search
//! bodies, persisted Partition Synopses, and `Ready`-leaf canonical record
//! vector bytes.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Explicit graph-index reads can attach a restored graph sharing the Child
//! Entries (`Arc<InternalBody>`). Persisted Partition Synopses (including
//! merged `Synopsis ∪ DrainSynopsis` for `ReceivingSplit` leaves keyed by the
//! effective combined epoch) are cached under [`PartitionKind::Synopsis`] and
//! are never synthesized from cached `LeafEntry`s (ADR 0010). Validated
//! canonical raw little-endian `f32` vector slices from `Ready` leaves are
//! cached under [`PartitionKind::Record`] keyed by `(index, tree_key,
//! partition, record_id)` and validated against the leaf's monotonic `Ready`
//! `cache_epoch`; `OpaquePayload` and filter fields are never cached.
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
use std::hash::{BuildHasher, Hasher};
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

/// Sentinel for an absent intrusive queue link, hash bucket chain, or free list.
const NONE_IDX: usize = usize::MAX;

/// The small queue's divisor of the byte capacity.
const SMALL_QUEUE_DIVISOR: u64 = 10;

/// The maximum value of a slot's 2-bit S3-FIFO frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Number of [`PartitionKind`] variants for compact metric counter arrays.
const PARTITION_KIND_COUNT: usize = 4;

/// All [`PartitionKind`] variants in discriminant order for batched metric emission.
const ALL_KINDS: [PartitionKind; PARTITION_KIND_COUNT] = [
    PartitionKind::Leaf,
    PartitionKind::Internal,
    PartitionKind::Synopsis,
    PartitionKind::Record,
];

/// Maximum cache misses batched together in one lockstep `batch_scan` wave.
pub(super) const BODY_PREFETCH_BATCH: usize = 64;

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
    /// A persisted `PartitionSynopsis` (or merged `ReceivingSplit` synopsis).
    Synopsis = 2,
    /// Validated canonical raw little-endian `f32` vector bytes for one
    /// `VectorRecord` belonging to a `Ready` leaf epoch.
    Record = 3,
}

impl PartitionKind {
    /// Derives the body kind from the snapshot Header level; leaves are level
    /// one.
    #[must_use]
    const fn from_level(level: u32) -> Self {
        if level == 1 {
            Self::Leaf
        } else {
            Self::Internal
        }
    }

    /// Returns the dense array index for metric batching.
    #[inline]
    const fn index(self) -> usize {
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

    /// Compares this owned key against a borrowed key without allocating.
    #[inline]
    fn matches_ref(&self, other: CacheKeyRef<'_>) -> bool {
        self.partition == other.partition
            && self.index == other.index
            && self.kind == other.kind
            && self.record_id.as_ref() == other.record_id
            && self.tree_key.as_bytes() == other.tree_key.as_bytes()
    }

    /// Computes the fast XXH3-64 hash of this owned key.
    #[inline]
    fn hash_u64(&self) -> u64 {
        self.as_ref().hash_u64()
    }
}

/// Fast non-cryptographic XXH3-64 hash over cache key components.
///
/// Avoids streaming state initialization on the common zero-Tree-Key paths
/// (both partition keys and short Record IDs `<= 32` bytes) by hashing a single
/// stack buffer directly.
#[inline]
fn hash_cache_key(
    index: LogicalIndexId,
    tree_key: &[u8],
    partition: PartitionKey,
    kind: PartitionKind,
    record_id: &[u8],
) -> u64 {
    let mut fixed = [0_u8; 17];
    fixed[..8].copy_from_slice(&index.get().to_le_bytes());
    fixed[8..16].copy_from_slice(&partition.get().to_le_bytes());
    fixed[16] = kind as u8;
    if tree_key.is_empty() {
        if record_id.is_empty() {
            xxh3_64(&fixed)
        } else if record_id.len() <= 32 {
            let mut buf = [0_u8; 49];
            buf[..17].copy_from_slice(&fixed);
            buf[17..17 + record_id.len()].copy_from_slice(record_id);
            xxh3_64(&buf[..17 + record_id.len()])
        } else {
            let mut hasher = Xxh3::new();
            hasher.update(&fixed);
            hasher.update(record_id);
            hasher.digest()
        }
    } else {
        let mut hasher = Xxh3::new();
        hasher.update(&fixed);
        if !record_id.is_empty() {
            hasher.update(&(tree_key.len() as u32).to_le_bytes());
        }
        hasher.update(tree_key);
        if !record_id.is_empty() {
            hasher.update(record_id);
        }
        hasher.digest()
    }
}

/// Selects one of [`NUM_SHARDS`] shards from the upper bits of an XXH3-64 hash,
/// keeping the lower bits independent for per-shard hash-bucket indexing.
#[inline]
const fn shard_index(hash: u64) -> usize {
    ((hash >> 32) as usize) & (NUM_SHARDS - 1)
}

/// Identity hasher for pre-hashed `u64` XXH3 digests stored in S3-FIFO ghost sets.
#[derive(Clone, Copy, Default)]
struct PassThroughBuildHasher;

impl BuildHasher for PassThroughBuildHasher {
    type Hasher = PassThroughHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PassThroughHasher(0)
    }
}

/// Single-word pass-through `Hasher` for pre-hashed `u64` ghost digests.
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
            match (self.keys.get(old_idx).copied(), added_iter.peek().copied()) {
                (Some(old_key), Some((&add_key, add_centroid))) => {
                    if old_key == add_key {
                        return Err(Error::invalid_argument());
                    }
                    let out_idx = keys.len();
                    if old_key < add_key {
                        keys.push(old_key);
                        centroids.extend_from_slice(self.centroid(old_idx));
                        push_lazy_dispersion(&mut dispersions, out_idx, self.dispersion(old_idx));
                        old_idx += 1;
                    } else {
                        keys.push(add_key);
                        centroids.extend_from_slice(add_centroid.components());
                        push_lazy_dispersion(&mut dispersions, out_idx, add_centroid.dispersion());
                        added_iter.next();
                    }
                }
                (Some(old_key), None) => {
                    let out_idx = keys.len();
                    keys.push(old_key);
                    centroids.extend_from_slice(self.centroid(old_idx));
                    push_lazy_dispersion(&mut dispersions, out_idx, self.dispersion(old_idx));
                    old_idx += 1;
                }
                (None, Some((&add_key, add_centroid))) => {
                    let out_idx = keys.len();
                    keys.push(add_key);
                    centroids.extend_from_slice(add_centroid.components());
                    push_lazy_dispersion(&mut dispersions, out_idx, add_centroid.dispersion());
                    added_iter.next();
                }
                (None, None) => break,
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
    #[cfg(test)]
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
            let model = PartitionCentroid::with_dispersion(centroid.clone(), dispersion)
                .unwrap_or_else(|_| PartitionCentroid::new(centroid));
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

    /// Materializes all `ChildEntry` values for compatibility test APIs.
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
pub(super) fn push_lazy_dispersion(dispersions: &mut Vec<f64>, index: usize, dispersion: f64) {
    if !dispersions.is_empty() {
        dispersions.push(dispersion);
    } else if dispersion != 0.0 {
        dispersions.resize(index, 0.0);
        dispersions.push(dispersion);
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

/// One snapshot-validated canonical raw little-endian `f32` vector slice from
/// a `Ready` leaf, ready for batch installation into [`PartitionCache`].
///
/// Carries only the validated raw vector bytes (`dimension * 4` bytes) — never
/// `OpaquePayload` or filter fields.
pub(crate) struct CachedRecordInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_key: TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) record_id: Bytes,
    pub(crate) epoch: u64,
    pub(crate) vector_le_bytes: Arc<[u8]>,
}

/// Accounted byte footprint of one cached canonical LE record vector entry,
/// covering the `Arc<[u8]>` vector bytes, owned key bytes, and slot envelope.
#[must_use]
pub(crate) fn record_entry_bytes(
    tree_key_bytes: usize,
    record_id_bytes: usize,
    vector_bytes: usize,
) -> u64 {
    (size_of::<CacheSlot>() as u64)
        .saturating_add(16)
        .saturating_add(tree_key_bytes as u64)
        .saturating_add(record_id_bytes as u64)
        .saturating_add(vector_bytes as u64)
}

/// Private payload stored in a `PartitionCache` slot without expanding
/// `BodyEntries`.
enum CachePayload {
    Body(Arc<CachedBody>),
    Synopsis(Arc<PartitionSynopsis>),
    Record(Arc<[u8]>),
}

/// Cache-line-aligned wrapper around one shard's `RwLock<CacheShard>` to prevent
/// false sharing across concurrent search threads.
#[repr(align(64))]
struct ShardLock(RwLock<CacheShard>);

/// A byte-bounded, 16-way sharded, runtime-owned shared cache of decoded
/// partition search bodies and persisted Partition Synopses.
///
/// Shards share one global `capacity_bytes` and `total_bytes: AtomicU64`, so a
/// single large `InternalGraph` (> `capacity_bytes / NUM_SHARDS`) is never
/// rejected by a per-shard cap while concurrent lookups and installs scale
/// across shards. Each shard runs O(1) S3-FIFO with intrusive doubly linked
/// queues, an intrusive XXH3 hash table (zero SipHash or vtable dispatch), and
/// compact `u64` ghost-history digests.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    total_bytes: AtomicU64,
    evict_cursor: AtomicUsize,
    shards: [ShardLock; NUM_SHARDS],
}

/// Doubly linked FIFO queue threaded through [`CacheShard::arena`] by slot index.
#[derive(Clone, Copy)]
struct IntrusiveQueue {
    head: usize,
    tail: usize,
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
    Vacant { next_free: usize },
}

/// One shard's lock-protected entries, intrusive XXH3 bucket table, and O(1)
/// S3-FIFO queues.
struct CacheShard {
    buckets: Vec<usize>,
    len: usize,
    arena: Vec<ArenaSlot>,
    free_head: usize,
    small: IntrusiveQueue,
    main: IntrusiveQueue,
    /// Recent small-queue eviction history as compact 64-bit XXH3 key digests.
    ghost_set: HashSet<u64, PassThroughBuildHasher>,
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
            ghost_set: HashSet::with_hasher(PassThroughBuildHasher),
            ghost_order: VecDeque::new(),
        }
    }
}

/// One cached artifact and its intrusive queue and hash-bucket links.
struct CacheSlot {
    hash: u64,
    key: CacheKey,
    epoch: u64,
    bytes: u64,
    payload: CachePayload,
    frequency: AtomicU8,
    queue: QueueKind,
    prev: usize,
    next: usize,
    bucket_next: usize,
}

/// Distinguishes probationary entries from entries admitted to the main eviction
/// queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum QueueKind {
    Small,
    Main,
}

/// Outcome of one O(1) S3-FIFO eviction step inside a shard.
enum EvictStep {
    /// Evicted one unreferenced slot, freeing its exact byte charge.
    Evicted(u64),
    /// Graduated a referenced Small entry or decremented a referenced Main entry.
    Demoted,
    /// No unprotected slot remained in this shard.
    Empty,
}

/// Outcome of inserting one item into its owning shard.
enum InsertOutcome {
    /// Installed at `slot_idx`; `(added_bytes, removed_bytes)` already reflect
    /// any replaced slot.
    Installed {
        slot_idx: usize,
        added_bytes: u64,
        removed_bytes: u64,
    },
    /// Rejected because a strictly newer epoch (or same-epoch `InternalGraph`)
    /// is already present.
    SkippedStale,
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
            evict_cursor: AtomicUsize::new(0),
            shards: std::array::from_fn(|_| ShardLock(RwLock::new(CacheShard::new()))),
        }
    }

    /// Returns the configured global byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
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
        let (hit, result) = shard.lookup_body(hash, key, epoch);
        drop(shard);
        metrics::cache_lookup(key.kind, result);
        hit
    }

    /// Looks up an epoch-matched `BodyEntries::InternalGraph` hit for the warm
    /// `beam >= n` direct-routing shortcut.
    ///
    /// Emits `ktann.cache.lookup{level="internal", result="hit"}` ONLY when an
    /// `InternalGraph` hit is returned; emits no metric on miss, stale epoch,
    /// or projections-only `Internal` body so the subsequent `read_graph` call
    /// records the single authoritative lookup metric.
    #[must_use]
    pub(crate) fn lookup_internal_graph_hit(
        &self,
        key: CacheKeyRef<'_>,
        epoch: u64,
    ) -> Option<Arc<CachedBody>> {
        if self.capacity_bytes == 0 || key.kind != PartitionKind::Internal {
            return None;
        }
        let hash = key.hash_u64();
        let shard = self.read_shard(shard_index(hash));
        let hit = shard
            .find_slot(hash, key)
            .and_then(|slot_idx| shard.slot(slot_idx))
            .filter(|slot| slot.epoch == epoch)
            .and_then(|slot| match &slot.payload {
                CachePayload::Body(body)
                    if matches!(body.entries(), BodyEntries::InternalGraph(_)) =>
                {
                    bump_frequency(&slot.frequency);
                    Some(Arc::clone(body))
                }
                _ => None,
            });
        drop(shard);
        if hit.is_some() {
            metrics::cache_lookup(PartitionKind::Internal, CacheLookupResult::Hit);
        }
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
        let len = requests.len();
        if len == 0 {
            return Vec::new();
        }
        if self.capacity_bytes == 0 {
            let mut misses = [0_u64; PARTITION_KIND_COUNT];
            for (key, _) in requests {
                misses[key.kind.index()] += 1;
            }
            for kind in ALL_KINDS {
                metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[kind.index()]);
            }
            return vec![None; len];
        }

        let mut out = vec![None; len];
        let mut shard_heads = [NONE_IDX; NUM_SHARDS];
        let mut links = Vec::with_capacity(len);
        for (i, (key, _)) in requests.iter().enumerate() {
            let hash = key.hash_u64();
            let s = shard_index(hash);
            links.push((hash, shard_heads[s]));
            shard_heads[s] = i;
        }

        let mut hits = [0_u64; PARTITION_KIND_COUNT];
        let mut stale_misses = [0_u64; PARTITION_KIND_COUNT];
        let mut misses = [0_u64; PARTITION_KIND_COUNT];

        for (s, &head) in shard_heads.iter().enumerate() {
            if head == NONE_IDX {
                continue;
            }
            let shard = self.read_shard(s);
            let mut idx = head;
            while idx != NONE_IDX {
                let (hash, next) = links[idx];
                let (key, epoch) = requests[idx];
                let (body, result) = shard.lookup_body(hash, key, epoch);
                out[idx] = body;
                let k = key.kind.index();
                match result {
                    CacheLookupResult::Hit => hits[k] += 1,
                    CacheLookupResult::StaleMiss => stale_misses[k] += 1,
                    CacheLookupResult::Miss => misses[k] += 1,
                }
                idx = next;
            }
        }

        for kind in ALL_KINDS {
            let k = kind.index();
            metrics::cache_lookup_batch(kind, CacheLookupResult::Hit, hits[k]);
            metrics::cache_lookup_batch(kind, CacheLookupResult::StaleMiss, stale_misses[k]);
            metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[k]);
        }
        out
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
        let kind = key.kind;
        let bytes = body.bytes.max(1);
        if self.capacity_bytes == 0 || bytes > self.capacity_bytes {
            metrics::cache_install(kind, CacheInstallResult::SkippedOversized);
            return;
        }
        let hash = key.hash_u64();
        let target_shard = shard_index(hash);
        let small_admit_bytes = self.capacity_bytes / SMALL_QUEUE_DIVISOR;
        let epoch = body.epoch;
        let mut evicted = Vec::new();
        let mut total_after;
        {
            let mut shard = self.write_shard(target_shard);
            match shard.insert_entry(
                hash,
                key,
                epoch,
                bytes,
                CachePayload::Body(body),
                small_admit_bytes,
                &mut evicted,
            ) {
                InsertOutcome::SkippedStale => {
                    drop(shard);
                    drop(evicted);
                    metrics::cache_install(kind, CacheInstallResult::SkippedStale);
                    return;
                }
                InsertOutcome::Installed {
                    slot_idx,
                    added_bytes,
                    removed_bytes,
                } => {
                    total_after = self.apply_delta(added_bytes, removed_bytes);
                    total_after = self.evict_local_shard(
                        &mut shard,
                        total_after,
                        &|idx| idx == slot_idx,
                        &mut evicted,
                    );
                }
            }
        }
        if total_after > self.capacity_bytes {
            total_after = self.evict_global_excess(Some(target_shard), &mut evicted);
        }
        // Drop evicted payloads outside every lock.
        drop(evicted);
        metrics::cache_install(kind, CacheInstallResult::Installed);
        metrics::cache_bytes(total_after);
    }

    /// Publishes a batch of decoded bodies, locking each touched shard once per
    /// wave and emitting batched install and cache-byte metrics.
    pub(crate) fn install_batch(&self, items: Vec<(CacheKey, Arc<CachedBody>)>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            let mut oversized = [0_u64; PARTITION_KIND_COUNT];
            for (key, _) in &items {
                oversized[key.kind.index()] += 1;
            }
            for kind in ALL_KINDS {
                metrics::cache_install_batch(
                    kind,
                    CacheInstallResult::SkippedOversized,
                    oversized[kind.index()],
                );
            }
            return;
        }
        let entries = items
            .into_iter()
            .map(|(key, body)| {
                let epoch = body.epoch;
                let bytes = body.bytes.max(1);
                (key, epoch, bytes, CachePayload::Body(body))
            })
            .collect();
        self.install_payload_batch(entries);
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
        if len == 0 || self.capacity_bytes == 0 {
            return vec![false; len];
        }

        let mut out = vec![false; len];
        let mut shard_heads = [NONE_IDX; NUM_SHARDS];
        let mut links = Vec::with_capacity(len);
        for (i, &(tree_key, partition)) in requests.iter().enumerate() {
            let hash = hash_cache_key(
                index,
                tree_key.as_bytes(),
                partition,
                PartitionKind::Synopsis,
                &[],
            );
            let s = shard_index(hash);
            links.push((hash, shard_heads[s]));
            shard_heads[s] = i;
        }

        for (s, &head) in shard_heads.iter().enumerate() {
            if head == NONE_IDX {
                continue;
            }
            let shard = self.read_shard(s);
            let mut idx = head;
            while idx != NONE_IDX {
                let (hash, next) = links[idx];
                let (tree_key, partition) = requests[idx];
                let key = CacheKeyRef::new(index, tree_key, partition, PartitionKind::Synopsis);
                out[idx] = shard.find_slot(hash, key).is_some();
                idx = next;
            }
        }
        out
    }

    /// Looks up a batch of epoch-validated persisted `PartitionSynopsis` values.
    ///
    /// Callers MUST supply the effective snapshot Header epoch (`header.cache_epoch()`
    /// for `Ready`/`Splitting`/`DrainingSplit`/`Merging`, or
    /// `header.with_drain(drain_header)?.cache_epoch()` for `ReceivingSplit`).
    #[must_use]
    pub(crate) fn peek_synopsis_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, u64)],
    ) -> Vec<Option<Arc<PartitionSynopsis>>> {
        let len = requests.len();
        if len == 0 {
            return Vec::new();
        }
        if self.capacity_bytes == 0 {
            metrics::cache_lookup_batch(
                PartitionKind::Synopsis,
                CacheLookupResult::Miss,
                len as u64,
            );
            return vec![None; len];
        }

        let mut out = vec![None; len];
        let mut shard_heads = [NONE_IDX; NUM_SHARDS];
        let mut links = Vec::with_capacity(len);
        for (i, &(tree_key, partition, _)) in requests.iter().enumerate() {
            let hash = hash_cache_key(
                index,
                tree_key.as_bytes(),
                partition,
                PartitionKind::Synopsis,
                &[],
            );
            let s = shard_index(hash);
            links.push((hash, shard_heads[s]));
            shard_heads[s] = i;
        }

        let mut hits = 0_u64;
        let mut stale_misses = 0_u64;
        let mut misses = 0_u64;

        for (s, &head) in shard_heads.iter().enumerate() {
            if head == NONE_IDX {
                continue;
            }
            let shard = self.read_shard(s);
            let mut idx = head;
            while idx != NONE_IDX {
                let (hash, next) = links[idx];
                let (tree_key, partition, epoch) = requests[idx];
                let key = CacheKeyRef::new(index, tree_key, partition, PartitionKind::Synopsis);
                let (syn, result) = shard.lookup_synopsis(hash, key, epoch);
                out[idx] = syn;
                match result {
                    CacheLookupResult::Hit => hits += 1,
                    CacheLookupResult::StaleMiss => stale_misses += 1,
                    CacheLookupResult::Miss => misses += 1,
                }
                idx = next;
            }
        }

        metrics::cache_lookup_batch(PartitionKind::Synopsis, CacheLookupResult::Hit, hits);
        metrics::cache_lookup_batch(
            PartitionKind::Synopsis,
            CacheLookupResult::StaleMiss,
            stale_misses,
        );
        metrics::cache_lookup_batch(PartitionKind::Synopsis, CacheLookupResult::Miss, misses);
        out
    }

    /// Publishes a batch of persisted (or merged `ReceivingSplit`)
    /// `PartitionSynopsis` entries validated against their effective snapshot
    /// Header epochs.
    pub(crate) fn install_synopsis_batch(&self, items: Vec<CachedSynopsisInstall>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            metrics::cache_install_batch(
                PartitionKind::Synopsis,
                CacheInstallResult::SkippedOversized,
                items.len() as u64,
            );
            return;
        }
        let entries = items
            .into_iter()
            .map(|item| {
                let bytes = item.synopsis.heap_bytes().max(1);
                let key = CacheKey::new(
                    item.index,
                    item.tree_key,
                    item.partition,
                    PartitionKind::Synopsis,
                );
                (
                    key,
                    item.epoch,
                    bytes,
                    CachePayload::Synopsis(item.synopsis),
                )
            })
            .collect();
        self.install_payload_batch(entries);
    }

    /// Looks up a batch of epoch-validated canonical raw LE `VectorRecord`
    /// vector slices for `Ready` leaf candidates, locking each touched shard at
    /// most once and emitting batched `ktann.cache.lookup{level="record", ...}`
    /// metrics.
    ///
    /// Callers MUST supply the `Ready` leaf's snapshot `PartitionHeader::cache_epoch()`.
    /// Any Foreground Mutation touching that `Ready` leaf strictly increments its
    /// monotonic `cache_epoch`, so `(index, tree_key, partition, record_id, epoch)`
    /// uniquely identifies the exact validated vector bytes across all snapshots
    /// and processes.
    #[must_use]
    pub(crate) fn lookup_record_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, &[u8], u64)],
    ) -> Vec<Option<Arc<[u8]>>> {
        let len = requests.len();
        if len == 0 {
            return Vec::new();
        }
        if self.capacity_bytes == 0 {
            metrics::cache_lookup_batch(PartitionKind::Record, CacheLookupResult::Miss, len as u64);
            return vec![None; len];
        }

        let mut out = vec![None; len];
        let mut shard_heads = [NONE_IDX; NUM_SHARDS];
        let mut links = Vec::with_capacity(len);
        for (i, &(tree_key, partition, record_id, _)) in requests.iter().enumerate() {
            let hash = hash_cache_key(
                index,
                tree_key.as_bytes(),
                partition,
                PartitionKind::Record,
                record_id,
            );
            let s = shard_index(hash);
            links.push((hash, shard_heads[s]));
            shard_heads[s] = i;
        }

        let mut hits = 0_u64;
        let mut stale_misses = 0_u64;
        let mut misses = 0_u64;

        for (s, &head) in shard_heads.iter().enumerate() {
            if head == NONE_IDX {
                continue;
            }
            let shard = self.read_shard(s);
            let mut idx = head;
            while idx != NONE_IDX {
                let (hash, next) = links[idx];
                let (tree_key, partition, record_id, epoch) = requests[idx];
                let key = CacheKeyRef::record(index, tree_key, partition, record_id);
                let (record, result) = shard.lookup_record(hash, key, epoch);
                out[idx] = record;
                match result {
                    CacheLookupResult::Hit => hits += 1,
                    CacheLookupResult::StaleMiss => stale_misses += 1,
                    CacheLookupResult::Miss => misses += 1,
                }
                idx = next;
            }
        }

        metrics::cache_lookup_batch(PartitionKind::Record, CacheLookupResult::Hit, hits);
        metrics::cache_lookup_batch(
            PartitionKind::Record,
            CacheLookupResult::StaleMiss,
            stale_misses,
        );
        metrics::cache_lookup_batch(PartitionKind::Record, CacheLookupResult::Miss, misses);
        out
    }

    /// Publishes a batch of snapshot-validated canonical raw LE record vector
    /// slices from `Ready` leaves, sharing the global byte capacity and 16-way
    /// S3-FIFO shards with partition bodies and synopses.
    pub(crate) fn install_record_batch(&self, items: Vec<CachedRecordInstall>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            metrics::cache_install_batch(
                PartitionKind::Record,
                CacheInstallResult::SkippedOversized,
                items.len() as u64,
            );
            return;
        }
        let entries = items
            .into_iter()
            .map(|item| {
                let bytes = record_entry_bytes(
                    item.tree_key.as_bytes().len(),
                    item.record_id.len(),
                    item.vector_le_bytes.len(),
                )
                .max(1);
                let key =
                    CacheKey::record(item.index, item.tree_key, item.partition, item.record_id);
                (
                    key,
                    item.epoch,
                    bytes,
                    CachePayload::Record(item.vector_le_bytes),
                )
            })
            .collect();
        self.install_payload_batch(entries);
    }

    /// Shared batched install path for decoded bodies, persisted synopses, and
    /// `Ready`-leaf record vector slices. Locks each touched shard once, runs
    /// bounded local eviction, and resolves any remaining global excess
    /// round-robin across shards.
    fn install_payload_batch(&self, items: Vec<(CacheKey, u64, u64, CachePayload)>) {
        let mut oversized = [0_u64; PARTITION_KIND_COUNT];
        let mut installed = [0_u64; PARTITION_KIND_COUNT];
        let mut skipped_stale = [0_u64; PARTITION_KIND_COUNT];

        let mut slots: Vec<Option<(CacheKey, u64, u64, CachePayload)>> =
            Vec::with_capacity(items.len());
        let mut shard_heads = [NONE_IDX; NUM_SHARDS];
        let mut links = Vec::with_capacity(items.len());

        for (key, epoch, bytes, payload) in items {
            if bytes > self.capacity_bytes {
                oversized[key.kind.index()] += 1;
                continue;
            }
            let hash = key.hash_u64();
            let s = shard_index(hash);
            let idx = slots.len();
            slots.push(Some((key, epoch, bytes, payload)));
            links.push((hash, shard_heads[s]));
            shard_heads[s] = idx;
        }

        let small_admit_bytes = self.capacity_bytes / SMALL_QUEUE_DIVISOR;
        let mut evicted = Vec::new();
        let mut protected = Vec::new();
        let mut total_after = self.total_bytes.load(Ordering::Acquire);
        let mut any_installed = false;

        for (s, &head) in shard_heads.iter().enumerate() {
            if head == NONE_IDX {
                continue;
            }
            protected.clear();
            let mut shard = self.write_shard(s);
            let mut added_bytes = 0_u64;
            let mut removed_bytes = 0_u64;
            let mut idx = head;
            while idx != NONE_IDX {
                let (hash, next) = links[idx];
                if let Some((key, epoch, bytes, payload)) = slots[idx].take() {
                    let kind_idx = key.kind.index();
                    match shard.insert_entry(
                        hash,
                        key,
                        epoch,
                        bytes,
                        payload,
                        small_admit_bytes,
                        &mut evicted,
                    ) {
                        InsertOutcome::Installed {
                            slot_idx,
                            added_bytes: add,
                            removed_bytes: rem,
                        } => {
                            added_bytes = added_bytes.saturating_add(add);
                            removed_bytes = removed_bytes.saturating_add(rem);
                            protected.push(slot_idx);
                            installed[kind_idx] += 1;
                            any_installed = true;
                        }
                        InsertOutcome::SkippedStale => {
                            skipped_stale[kind_idx] += 1;
                        }
                    }
                }
                idx = next;
            }
            if added_bytes > 0 || removed_bytes > 0 {
                total_after = self.apply_delta(added_bytes, removed_bytes);
                total_after = self.evict_local_shard(
                    &mut shard,
                    total_after,
                    &|slot_idx| protected.contains(&slot_idx),
                    &mut evicted,
                );
            }
        }

        if total_after > self.capacity_bytes {
            total_after = self.evict_global_excess(None, &mut evicted);
        }
        drop(evicted);

        for kind in ALL_KINDS {
            let k = kind.index();
            metrics::cache_install_batch(kind, CacheInstallResult::Installed, installed[k]);
            metrics::cache_install_batch(kind, CacheInstallResult::SkippedOversized, oversized[k]);
            metrics::cache_install_batch(kind, CacheInstallResult::SkippedStale, skipped_stale[k]);
        }
        if any_installed {
            metrics::cache_bytes(total_after);
        }
    }

    /// Applies an atomic add-before-sub update to `total_bytes`, returning the
    /// resulting global byte total without any possibility of underflow.
    #[inline]
    fn apply_delta(&self, added: u64, removed: u64) -> u64 {
        if added > 0 {
            let after_add = self.total_bytes.fetch_add(added, Ordering::AcqRel) + added;
            if removed > 0 {
                self.total_bytes.fetch_sub(removed, Ordering::AcqRel) - removed
            } else {
                after_add
            }
        } else if removed > 0 {
            self.total_bytes.fetch_sub(removed, Ordering::AcqRel) - removed
        } else {
            self.total_bytes.load(Ordering::Acquire)
        }
    }

    /// Evicts cold unprotected entries locally while holding `shard`'s write
    /// lock. Stops on the first demotion when other shards also hold bytes so a
    /// hot large entry is not penalized over cold entries in peer shards.
    fn evict_local_shard(
        &self,
        shard: &mut CacheShard,
        mut total: u64,
        is_protected: &impl Fn(usize) -> bool,
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        while total > self.capacity_bytes {
            match shard.evict_step(is_protected, evicted) {
                EvictStep::Evicted(bytes) => {
                    total = self.total_bytes.fetch_sub(bytes, Ordering::AcqRel) - bytes;
                }
                EvictStep::Demoted => {
                    // When all bytes live in this single shard, keep stepping to
                    // complete exact S3-FIFO graduation/eviction without extra locks.
                    if shard.total_bytes() < total {
                        break;
                    }
                }
                EvictStep::Empty => break,
            }
        }
        total
    }

    /// Evicts global excess across shards round-robin without ever holding more
    /// than one shard lock at a time.
    fn evict_global_excess(
        &self,
        skip_shard: Option<usize>,
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        let mut empty_streak = 0_usize;
        let mut allow_skipped = false;
        loop {
            let current = self.total_bytes.load(Ordering::Acquire);
            if current <= self.capacity_bytes {
                return current;
            }
            let shard_idx = self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (NUM_SHARDS - 1);
            if !allow_skipped && skip_shard == Some(shard_idx) {
                continue;
            }
            let mut shard = self.write_shard(shard_idx);
            let mut total = self.total_bytes.load(Ordering::Acquire);
            if total <= self.capacity_bytes {
                return total;
            }
            let excess = total - self.capacity_bytes;
            let target = (excess / (NUM_SHARDS as u64)).max(1);
            let mut freed = 0_u64;
            let mut demotions = 0_usize;
            let mut progressed = false;
            while freed < target && total > self.capacity_bytes {
                match shard.evict_step(&|_| false, evicted) {
                    EvictStep::Evicted(bytes) => {
                        total = self.total_bytes.fetch_sub(bytes, Ordering::AcqRel) - bytes;
                        freed = freed.saturating_add(bytes);
                        progressed = true;
                    }
                    EvictStep::Demoted => {
                        progressed = true;
                        demotions += 1;
                        // Give peer shards a chance to yield cold entries before
                        // repeatedly demoting hot entries in this shard.
                        if demotions >= 2 && shard.total_bytes() < total {
                            break;
                        }
                    }
                    EvictStep::Empty => break,
                }
            }
            if progressed {
                empty_streak = 0;
            } else {
                empty_streak += 1;
                if empty_streak >= NUM_SHARDS {
                    if skip_shard.is_some() && !allow_skipped {
                        allow_skipped = true;
                        empty_streak = 0;
                    } else {
                        return self.total_bytes.load(Ordering::Acquire);
                    }
                }
            }
        }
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
    /// history, and global byte accounting in tests.
    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut sum_bytes = 0_u64;
        for shard in &self.shards {
            let guard = shard
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.assert_invariants();
            sum_bytes += guard.total_bytes();
        }
        assert_eq!(sum_bytes, self.total_bytes.load(Ordering::Acquire));
        assert!(sum_bytes <= self.capacity_bytes);
    }
}

impl CacheShard {
    #[inline]
    const fn total_bytes(&self) -> u64 {
        self.small.bytes + self.main.bytes
    }

    #[inline]
    fn slot(&self, idx: usize) -> Option<&CacheSlot> {
        match self.arena.get(idx) {
            Some(ArenaSlot::Occupied(slot)) => Some(slot),
            _ => None,
        }
    }

    #[inline]
    fn slot_mut(&mut self, idx: usize) -> Option<&mut CacheSlot> {
        match self.arena.get_mut(idx) {
            Some(ArenaSlot::Occupied(slot)) => Some(slot),
            _ => None,
        }
    }

    #[inline]
    const fn queue(&self, kind: QueueKind) -> &IntrusiveQueue {
        match kind {
            QueueKind::Small => &self.small,
            QueueKind::Main => &self.main,
        }
    }

    #[inline]
    const fn queue_mut(&mut self, kind: QueueKind) -> &mut IntrusiveQueue {
        match kind {
            QueueKind::Small => &mut self.small,
            QueueKind::Main => &mut self.main,
        }
    }

    /// Finds the occupied slot matching `(hash, key)` via intrusive chaining.
    #[inline]
    fn find_slot(&self, hash: u64, key: CacheKeyRef<'_>) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut idx = self.buckets[(hash as usize) & mask];
        while idx != NONE_IDX {
            let slot = self.slot(idx)?;
            if slot.hash == hash && slot.key.matches_ref(key) {
                return Some(idx);
            }
            idx = slot.bucket_next;
        }
        None
    }

    /// Performs a read-locked body lookup and saturating 2-bit frequency bump.
    fn lookup_body(
        &self,
        hash: u64,
        key: CacheKeyRef<'_>,
        epoch: u64,
    ) -> (Option<Arc<CachedBody>>, CacheLookupResult) {
        let Some(slot_idx) = self.find_slot(hash, key) else {
            return (None, CacheLookupResult::Miss);
        };
        let Some(slot) = self.slot(slot_idx) else {
            return (None, CacheLookupResult::Miss);
        };
        if slot.epoch == epoch {
            if let CachePayload::Body(body) = &slot.payload {
                bump_frequency(&slot.frequency);
                return (Some(Arc::clone(body)), CacheLookupResult::Hit);
            }
            return (None, CacheLookupResult::Miss);
        }
        if slot.epoch < epoch {
            (None, CacheLookupResult::StaleMiss)
        } else {
            (None, CacheLookupResult::Miss)
        }
    }

    /// Performs a read-locked synopsis lookup and saturating 2-bit frequency bump.
    fn lookup_synopsis(
        &self,
        hash: u64,
        key: CacheKeyRef<'_>,
        epoch: u64,
    ) -> (Option<Arc<PartitionSynopsis>>, CacheLookupResult) {
        let Some(slot_idx) = self.find_slot(hash, key) else {
            return (None, CacheLookupResult::Miss);
        };
        let Some(slot) = self.slot(slot_idx) else {
            return (None, CacheLookupResult::Miss);
        };
        if slot.epoch == epoch {
            if let CachePayload::Synopsis(syn) = &slot.payload {
                bump_frequency(&slot.frequency);
                return (Some(Arc::clone(syn)), CacheLookupResult::Hit);
            }
            return (None, CacheLookupResult::Miss);
        }
        if slot.epoch < epoch {
            (None, CacheLookupResult::StaleMiss)
        } else {
            (None, CacheLookupResult::Miss)
        }
    }

    /// Performs a read-locked canonical LE record vector lookup and saturating
    /// 2-bit frequency bump.
    fn lookup_record(
        &self,
        hash: u64,
        key: CacheKeyRef<'_>,
        epoch: u64,
    ) -> (Option<Arc<[u8]>>, CacheLookupResult) {
        let Some(slot_idx) = self.find_slot(hash, key) else {
            return (None, CacheLookupResult::Miss);
        };
        let Some(slot) = self.slot(slot_idx) else {
            return (None, CacheLookupResult::Miss);
        };
        if slot.epoch == epoch {
            if let CachePayload::Record(vector_le_bytes) = &slot.payload {
                bump_frequency(&slot.frequency);
                return (Some(Arc::clone(vector_le_bytes)), CacheLookupResult::Hit);
            }
            return (None, CacheLookupResult::Miss);
        }
        if slot.epoch < epoch {
            (None, CacheLookupResult::StaleMiss)
        } else {
            (None, CacheLookupResult::Miss)
        }
    }

    /// Ensures the hash bucket table stays below 0.75 load factor.
    fn maybe_grow_buckets(&mut self) {
        let needed = self.len.saturating_add(1);
        if self.buckets.len() * 3 >= needed * 4 && !self.buckets.is_empty() {
            return;
        }
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let mask = new_cap - 1;
        self.buckets.clear();
        self.buckets.resize(new_cap, NONE_IDX);
        for idx in 0..self.arena.len() {
            let Some(hash) = self.slot(idx).map(|slot| slot.hash) else {
                continue;
            };
            let bucket = (hash as usize) & mask;
            let prev_head = self.buckets[bucket];
            if let Some(slot) = self.slot_mut(idx) {
                slot.bucket_next = prev_head;
            }
            self.buckets[bucket] = idx;
        }
    }

    /// Links an occupied slot into its hash bucket chain in O(1).
    fn link_bucket(&mut self, idx: usize) {
        let Some(hash) = self.slot(idx).map(|slot| slot.hash) else {
            return;
        };
        let mask = self.buckets.len() - 1;
        let bucket = (hash as usize) & mask;
        let prev_head = self.buckets[bucket];
        if let Some(slot) = self.slot_mut(idx) {
            slot.bucket_next = prev_head;
        }
        self.buckets[bucket] = idx;
    }

    /// Unlinks an occupied slot from its hash bucket chain.
    fn unlink_bucket(&mut self, hash: u64, target_idx: usize) {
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
    fn link_back(&mut self, kind: QueueKind, idx: usize) {
        let Some(bytes) = self.slot(idx).map(|slot| slot.bytes) else {
            return;
        };
        let old_tail = self.queue_mut(kind).tail;
        if let Some(slot) = self.slot_mut(idx) {
            slot.queue = kind;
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
    fn unlink(&mut self, idx: usize) -> Option<QueueKind> {
        let (kind, prev, next, bytes) = {
            let slot = self.slot_mut(idx)?;
            let info = (slot.queue, slot.prev, slot.next, slot.bytes);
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
    fn alloc_slot(&mut self, slot: CacheSlot) -> usize {
        if self.free_head != NONE_IDX {
            let idx = self.free_head;
            if let Some(ArenaSlot::Vacant { next_free }) = self.arena.get(idx) {
                self.free_head = *next_free;
            } else {
                self.free_head = NONE_IDX;
            }
            self.arena[idx] = ArenaSlot::Occupied(slot);
            idx
        } else {
            let idx = self.arena.len();
            self.arena.push(ArenaSlot::Occupied(slot));
            idx
        }
    }

    /// Replaces `arena[idx]` with a free-list node and returns the removed slot.
    fn recycle_slot(&mut self, idx: usize) -> Option<CacheSlot> {
        let entry = self.arena.get_mut(idx)?;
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

    /// Unlinks, deindexes, and recycles `idx` in O(1), returning `(hash, bytes, payload)`.
    fn remove_slot(&mut self, idx: usize) -> Option<(u64, u64, CachePayload)> {
        let hash = self.slot(idx)?.hash;
        self.unlink(idx)?;
        self.unlink_bucket(hash, idx);
        let slot = self.recycle_slot(idx)?;
        self.len = self.len.saturating_sub(1);
        Some((slot.hash, slot.bytes, slot.payload))
    }

    /// Inserts or replaces an entry while enforcing epoch monotonicity and
    /// same-epoch `InternalGraph` preservation.
    #[expect(
        clippy::too_many_arguments,
        reason = "shard-local insert takes precomputed hash, metadata, payload, and caller eviction sink"
    )]
    fn insert_entry(
        &mut self,
        hash: u64,
        key: CacheKey,
        epoch: u64,
        bytes: u64,
        payload: CachePayload,
        small_admit_bytes: u64,
        evicted: &mut Vec<CachePayload>,
    ) -> InsertOutcome {
        let mut removed_bytes = 0_u64;
        if let Some(existing_idx) = self.find_slot(hash, key.as_ref())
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
                return InsertOutcome::SkippedStale;
            }
            if let Some((_, old_bytes, old_payload)) = self.remove_slot(existing_idx) {
                removed_bytes = old_bytes;
                evicted.push(old_payload);
            }
        }

        self.maybe_grow_buckets();
        // Ghost hits and bodies too large for the small queue enter Main directly.
        let queue = if self.ghost_set.contains(&hash) || bytes > small_admit_bytes {
            QueueKind::Main
        } else {
            QueueKind::Small
        };
        let slot = CacheSlot {
            hash,
            key,
            epoch,
            bytes,
            payload,
            frequency: AtomicU8::new(0),
            queue,
            prev: NONE_IDX,
            next: NONE_IDX,
            bucket_next: NONE_IDX,
        };
        let slot_idx = self.alloc_slot(slot);
        self.len += 1;
        self.link_bucket(slot_idx);
        self.link_back(queue, slot_idx);
        InsertOutcome::Installed {
            slot_idx,
            added_bytes: bytes,
            removed_bytes,
        }
    }

    /// Rotates past any protected entries in `kind` and returns the first
    /// unprotected head, or `None` if every entry in `kind` is protected.
    fn pick_unprotected_head(
        &mut self,
        kind: QueueKind,
        is_protected: &impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let len = self.queue(kind).len;
        for _ in 0..len {
            let head = self.queue(kind).head;
            if !is_protected(head) {
                return Some(head);
            }
            self.unlink(head);
            self.link_back(kind, head);
        }
        None
    }

    /// Performs one O(1) S3-FIFO eviction or demotion step on an unprotected slot.
    fn evict_step(
        &mut self,
        is_protected: &impl Fn(usize) -> bool,
        evicted: &mut Vec<CachePayload>,
    ) -> EvictStep {
        let shard_small_cap = self.total_bytes() / SMALL_QUEUE_DIVISOR;
        let idx = if self.small.bytes > shard_small_cap {
            self.pick_unprotected_head(QueueKind::Small, is_protected)
                .or_else(|| self.pick_unprotected_head(QueueKind::Main, is_protected))
        } else {
            self.pick_unprotected_head(QueueKind::Main, is_protected)
                .or_else(|| self.pick_unprotected_head(QueueKind::Small, is_protected))
        };
        let Some(idx) = idx else {
            return EvictStep::Empty;
        };
        let Some(queue) = self.unlink(idx) else {
            return EvictStep::Empty;
        };
        let frequency = match self.slot_mut(idx) {
            Some(slot) => *slot.frequency.get_mut(),
            None => return EvictStep::Empty,
        };
        if frequency == 0 {
            if let Some(hash) = self.slot(idx).map(|slot| slot.hash) {
                self.unlink_bucket(hash, idx);
            }
            if let Some(slot) = self.recycle_slot(idx) {
                self.len = self.len.saturating_sub(1);
                let freed = slot.bytes;
                evicted.push(slot.payload);
                if queue == QueueKind::Small {
                    self.ghost_insert(slot.hash);
                }
                return EvictStep::Evicted(freed);
            }
            return EvictStep::Empty;
        }
        if let Some(slot) = self.slot_mut(idx) {
            match queue {
                QueueKind::Small => *slot.frequency.get_mut() = 0,
                QueueKind::Main => *slot.frequency.get_mut() -= 1,
            }
        }
        self.link_back(QueueKind::Main, idx);
        EvictStep::Demoted
    }

    /// Remembers a compact 64-bit key digest evicted from the small queue,
    /// bounded relative to the shard's live count.
    fn ghost_insert(&mut self, hash: u64) {
        if self.ghost_set.insert(hash) {
            self.ghost_order.push_back(hash);
        }
        let limit = self.len.saturating_mul(2).saturating_add(64);
        while self.ghost_set.len() > limit {
            let Some(front) = self.ghost_order.pop_front() else {
                break;
            };
            self.ghost_set.remove(&front);
        }
    }

    /// Verifies every intrusive list, hash bucket chain, free-list, and
    /// byte-accounting invariant inside this shard.
    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut visited = vec![false; self.arena.len()];
        for (kind, queue) in [(QueueKind::Small, self.small), (QueueKind::Main, self.main)] {
            let mut count = 0_usize;
            let mut bytes = 0_u64;
            let mut prev = NONE_IDX;
            let mut cur = queue.head;
            while cur != NONE_IDX {
                assert!(!visited[cur], "cycle or duplicate link at slot {cur}");
                visited[cur] = true;
                let slot = self.slot(cur).expect("queue points to occupied slot");
                assert_eq!(slot.queue, kind);
                assert_eq!(slot.prev, prev);
                assert_eq!(self.find_slot(slot.hash, slot.key.as_ref()), Some(cur));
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
        assert_eq!(self.small.len + self.main.len, self.len);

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
            assert!(!visited[cur], "free list overlaps live or cycles at {cur}");
            visited[cur] = true;
            let ArenaSlot::Vacant { next_free } = self.arena[cur] else {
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

/// A validated cache hit or a pending cold body scan.
/// No incomplete body is published to the cache.
pub(super) enum BodyRead {
    Cached(Arc<CachedBody>),
    Scan(BodyScan),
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

impl BodyRead {
    /// Validates the cache epoch before choosing a snapshot body scan.
    pub(super) fn start(
        cache: &PartitionCache,
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
    ) -> Result<Self> {
        let kind = PartitionKind::from_level(request.header.level());
        let key_ref = CacheKeyRef::new(
            manifest.logical_index_id(),
            request.tree_key,
            request.partition,
            kind,
        );
        if let Some(body) = cache.lookup_ref(key_ref, request.header.cache_epoch()) {
            return Ok(Self::Cached(body));
        }
        Ok(Self::Scan(BodyScan::new(manifest, request, kind)?))
    }

    /// Streams the rest of one body, validates its count, and publishes it.
    pub(super) async fn finish<T: ReadOps>(
        self,
        txn: &mut ReadLogicalTxn<'_, T>,
        cache: &PartitionCache,
        manifest: &IndexManifest,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<Arc<CachedBody>> {
        match self {
            Self::Cached(body) => Ok(body),
            Self::Scan(scan) => {
                let mut completed =
                    scan_bodies_lockstep(txn, manifest, vec![scan], BODY_SCAN_LIMITS, false, check)
                        .await?;
                let (key, body) = completed
                    .pop()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                cache.install(key, Arc::clone(&body));
                Ok(body)
            }
        }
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
    Internal {
        dimension: usize,
        keys: Vec<PartitionKey>,
        centroids: Vec<f32>,
        dispersions: Vec<f64>,
    },
}

/// Incremental raw-scan decoder shared by single-body scans, search miss
/// batches, and maintenance internal-body scans.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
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
            PartitionKind::Internal => DecoderBody::Internal {
                dimension,
                keys: Vec::with_capacity(initial_items),
                centroids: Vec::with_capacity(initial_items.saturating_mul(dimension)),
                dispersions: Vec::new(),
            },
            PartitionKind::Synopsis | PartitionKind::Record => {
                return Err(Error::new(ErrorKind::Corruption));
            }
        };
        Ok(Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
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
        self.done = self.cursor.is_none();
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
            DecoderBody::Internal {
                dimension,
                keys,
                centroids,
                dispersions,
            } => {
                let dim = *dimension;
                for (raw_key, raw_value) in items {
                    if keys.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let child = parse_raw_child_key(prefix, &raw_key)?;
                    let start = centroids.len();
                    centroids.resize(start + dim, 0.0_f32);
                    let dispersion = codec.decode_child_entry_into(
                        child,
                        raw_value,
                        &mut centroids[start..start + dim],
                    )?;
                    let index = keys.len();
                    keys.push(child);
                    push_lazy_dispersion(dispersions, index, dispersion);
                }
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
            DecoderBody::Internal {
                dimension,
                keys,
                centroids,
                dispersions,
            } => {
                if keys.len() != expected {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                CachedBody::from_internal_body(
                    epoch,
                    InternalBody::from_parts(dimension, keys, centroids, dispersions),
                )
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

/// Unified lockstep raw-scan loader used by `load_body`, `load_bodies_lockstep`,
/// and `visit_internal_bodies`.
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
    prefer_batch_scan: bool,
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
    while !active.is_empty() {
        check()?;
        let (pages, resolved_immediately) = if active.len() == 1 && !prefer_batch_scan {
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
        let mut next_active = Vec::new();
        for (&idx, (items, next_cursor)) in active.iter().zip(pages) {
            decoders[idx].push_raw_page(items, next_cursor, manifest)?;
            if !decoders[idx].done {
                next_active.push(idx);
            }
        }
        active = next_active;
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
    let completed =
        scan_bodies_lockstep(txn, manifest, scans, BODY_SCAN_LIMITS, false, check).await?;
    let mut bodies = Vec::with_capacity(completed.len());
    let mut to_install = Vec::with_capacity(completed.len());
    for (key, body) in completed {
        to_install.push((key, Arc::clone(&body)));
        bodies.push(body);
    }
    cache.install_batch(to_install);
    Ok(bodies)
}

/// Loads a wave of internal partition bodies in lockstep raw-scan rounds,
/// reusing cached `Internal` or `InternalGraph` bodies on epoch match and
/// batch-installing newly scanned bodies when `cache` is enabled and the body
/// fits within `cache`'s byte capacity (ADR 0023).
pub(crate) async fn visit_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    visit: &mut impl FnMut(usize, PartitionKey, &[f32]) -> Result<()>,
) -> Result<()> {
    if bodies.is_empty() {
        return Ok(());
    }
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    let cached = if let Some(cache) = cache {
        let requests: Vec<_> = bodies
            .iter()
            .map(|&(partition, header)| {
                (
                    CacheKeyRef::new(
                        manifest.logical_index_id(),
                        tree_key,
                        partition,
                        PartitionKind::Internal,
                    ),
                    header.cache_epoch(),
                )
            })
            .collect();
        cache.lookup_batch(&requests)
    } else {
        vec![None; bodies.len()]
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

    let completed =
        scan_bodies_lockstep(reader, manifest, miss_scans, limits, true, &|| Ok(())).await?;
    let mut to_install = Vec::new();
    let capacity = cache.map_or(0, PartitionCache::capacity_bytes);
    for (index, (key, body)) in miss_indices.into_iter().zip(completed) {
        let (_, header) = bodies[index];
        visit_cached_internal_body(index, header, &body, visit)?;
        if cache.is_some() && body.bytes <= capacity {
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

/// Loads one partition's decoded search body, validated against the snapshot
/// Header and cached under its cache epoch.
///
/// The caller must supply the Header already decoded for this exact Logical
/// Index, Tree Key, and partition from `txn`'s snapshot. An equal cached epoch
/// is served without touching the body. On a miss the same transaction scans
/// and decodes the complete body, whose entry count must equal that Header's
/// exact count before publishing. Any disagreement is Corruption and nothing
/// is cached. The body is returned even when it is too large to cache.
pub(super) async fn load_body<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: &PartitionHeader,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Arc<CachedBody>> {
    BodyRead::start(
        cache,
        manifest,
        &BodyRequest {
            tree_key,
            partition,
            header,
        },
    )?
    .finish(txn, cache, manifest, check)
    .await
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
        BodyEntries, CacheKey, CacheKeyRef, CachedBody, CachedRecordInstall, CachedSynopsisInstall,
        InternalBody, LeafBody, NUM_SHARDS, PartitionCache, PartitionKind, load_body,
        record_entry_bytes, shard_index,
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
        let cache = PartitionCache::new(10 * body.bytes);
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
        // `large.bytes > capacity / NUM_SHARDS` proves there is no per-shard cap.
        let small = cached_leaf_body(1, &[b"a"]);
        let large_children: Vec<u64> = (1..=512).collect();
        let large = cached_internal_body(1, &large_children);
        let capacity = large.bytes + 4 * small.bytes;
        assert!(large.bytes > capacity / (NUM_SHARDS as u64));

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
            let cache = PartitionCache::new((capacity as u64) * body.bytes);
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
            let cache = PartitionCache::new((capacity as u64) * body.bytes);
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
        let cache = PartitionCache::new(10 * body.bytes);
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
        let header = expect_header(
            txn.get(LogicalKey::Header {
                index: manifest.logical_index_id(),
                tree_key: tree_key(),
                partition: pk(partition),
            })
            .await?,
        )?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let body = load_body(
            &mut txn,
            cache,
            manifest,
            &tree_key(),
            pk(partition),
            &header,
            &|| Ok(()),
        )
        .await?;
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
        let error = load_body(
            &mut txn,
            &cache,
            &manifest,
            &tree_key(),
            pk(1),
            &header,
            &check,
        )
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
            let req = super::BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            };
            match super::BodyRead::start(&cache, &manifest, &req).expect("start") {
                super::BodyRead::Scan(scan) => scans.push(scan),
                super::BodyRead::Cached(_) => panic!("expected miss"),
            }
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
            let req = super::BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            };
            match super::BodyRead::start(&cache, &manifest, &req).expect("start") {
                super::BodyRead::Scan(scan) => scans.push(scan),
                super::BodyRead::Cached(_) => panic!("expected miss"),
            }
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
        let vec_v1: Arc<[u8]> = Arc::from(
            [1.0_f32, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let vec_v2: Arc<[u8]> = Arc::from(
            [9.0_f32, 8.0, 7.0, 6.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let entry_bytes = record_entry_bytes(tree.as_bytes().len(), 2, vec_v1.len());

        // Zero capacity disables record caching completely without storing anything.
        let disabled = PartitionCache::new(0);
        disabled.install_record_batch(vec![CachedRecordInstall {
            index: index(),
            tree_key: tree.clone(),
            partition: pk(1),
            record_id: Bytes::from_static(b"r1"),
            epoch: 5,
            vector_le_bytes: Arc::clone(&vec_v1),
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
                vector_le_bytes: Arc::clone(&vec_v1),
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
                vector_le_bytes: Arc::clone(&vec_v2),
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
                vector_le_bytes: Arc::clone(&vec_v1),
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
                vector_le_bytes: Arc::clone(&vec_v2),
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
        let vec_a: Arc<[u8]> = Arc::from(
            [1.0_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let vec_b: Arc<[u8]> = Arc::from(
            [2.0_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let vec_c: Arc<[u8]> = Arc::from(
            [3.0_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );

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
                vector_le_bytes: Arc::clone(&vec_a),
            },
            CachedRecordInstall {
                index: index(),
                tree_key: tree_b.clone(),
                partition: pk(1),
                record_id: Bytes::from_static(b"bc"),
                epoch: 3,
                vector_le_bytes: Arc::clone(&vec_b),
            },
            CachedRecordInstall {
                index: index(),
                tree_key: tree_a.clone(),
                partition: pk(2),
                record_id: Bytes::from_static(b"c"),
                epoch: 3,
                vector_le_bytes: Arc::clone(&vec_c),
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
}
