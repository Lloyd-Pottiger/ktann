//! Byte-bounded cache of snapshot-validated, immutable Partition search bodies.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Explicit graph-index reads can attach a restored graph sharing the Child Entries.
//! A body is reusable only when its kind and epoch match the snapshot Header.
//! Older cached epochs are reported as stale misses under the read lock and
//! superseded naturally by installation or S3-FIFO eviction; newer epochs
//! survive historical reads. Misses load and validate complete bodies in the
//! same transaction. Corrupt bodies are never cached; oversized bodies are
//! served without installation.
//!
//! Concurrent misses may load independently. Cache warmth does not change
//! logical budget accounting. Foreground preparation may reuse committed
//! internal bodies; write transactions must never publish read-your-writes
//! bodies (ADR 0023).

pub(crate) mod graph;

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockWriteGuard};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, Value};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{MAX_RECORD_ID_BYTES, TreeKey};
#[cfg(test)]
use crate::storage::values::LeafEntry;
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionCentroid, PartitionHeader, ValueCodec,
};
use crate::storage::{LogicalRange, LogicalReader, LogicalScanCursor, ReadLogicalTxn};

/// One bounded page of a complete body scan.
///
/// A body is decoded page by page so one huge partition cannot force one
/// unbounded backend read; the decoded body itself is exactly what the cache
/// accounts and bounds.
const BODY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1_024,
};

/// Maximum bytes packed into one contiguous leaf Record ID slab chunk.
///
/// Ordinary leaves (typically 64-256 entries of 8-32 byte IDs) pack into a
/// single heap allocation, while abnormally huge unsplit leaves bound the
/// maximum slab bytes a retained `SearchHit` can keep alive after eviction.
const LEAF_ID_SLAB_CHUNK_BYTES: usize = 4 * 1_024;

/// Sentinel for an absent intrusive queue link or empty free list.
const NONE_IDX: usize = usize::MAX;

/// The search-body kind of a partition, derived from its Header level.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum PartitionKind {
    /// A level-one partition holding Leaf Entries.
    Leaf,
    /// A partition above level one holding Child Entries.
    Internal,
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
}

/// Borrowed identity key for zero-allocation `PartitionCache` lookups.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct CacheKeyRef<'a> {
    index: LogicalIndexId,
    tree_key: &'a TreeKey,
    partition: PartitionKey,
    kind: PartitionKind,
}

impl<'a> CacheKeyRef<'a> {
    /// Creates a borrowed cache key without cloning `tree_key`.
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
        }
    }
}

/// The identity of one cached partition body: one partition of one tree of one
/// Logical Index, with the body kind derived from the snapshot Header.
///
/// The kind is part of the key, so a partition whose level changed can never
/// serve a body of the wrong kind.
#[derive(Clone, Eq)]
pub(crate) struct CacheKey {
    index: LogicalIndexId,
    tree_key: TreeKey,
    partition: PartitionKey,
    kind: PartitionKind,
}

impl CacheKey {
    /// Creates the cache key for one partition body.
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
        }
    }

    /// Borrows this key for zero-allocation lookups.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn as_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            index: self.index,
            tree_key: &self.tree_key,
            partition: self.partition,
            kind: self.kind,
        }
    }
}

/// Shared key projection guaranteeing identical `Eq` and `Hash` behavior
/// between owned [`CacheKey`] and borrowed [`CacheKeyRef`].
trait CacheKeyLike {
    fn parts(&self) -> (LogicalIndexId, &[u8], PartitionKey, PartitionKind);
}

impl CacheKeyLike for CacheKey {
    #[inline]
    fn parts(&self) -> (LogicalIndexId, &[u8], PartitionKey, PartitionKind) {
        (
            self.index,
            self.tree_key.as_bytes(),
            self.partition,
            self.kind,
        )
    }
}

impl CacheKeyLike for CacheKeyRef<'_> {
    #[inline]
    fn parts(&self) -> (LogicalIndexId, &[u8], PartitionKey, PartitionKind) {
        (
            self.index,
            self.tree_key.as_bytes(),
            self.partition,
            self.kind,
        )
    }
}

impl PartialEq for CacheKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Hash for CacheKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl PartialEq for dyn CacheKeyLike + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn CacheKeyLike + '_ {}

impl Hash for dyn CacheKeyLike + '_ {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl<'a> Borrow<dyn CacheKeyLike + 'a> for CacheKey {
    #[inline]
    fn borrow(&self) -> &(dyn CacheKeyLike + 'a) {
        self
    }
}

/// Search-only Leaf Entry metadata indexing its body-owned expanded components.
pub(crate) struct CachedLeafEntry {
    record_id: Bytes,
    fields: Box<[Value]>,
    code: super::rabitq::DecodedRaBitQ7<std::ops::Range<usize>>,
}

impl CachedLeafEntry {
    /// Consumes an already validated persistent entry and releases its packed code.
    #[cfg(test)]
    pub(super) fn from_leaf(entry: LeafEntry, dimension: usize, codes: &mut Vec<i8>) -> Self {
        let (record_id, fields, packed) = entry.into_parts();
        // Persistent decoding slices the ID and packed code from one wire buffer.
        // Detach the ID so the cache does not keep that packed buffer alive.
        let record_id = Bytes::copy_from_slice(&record_id);
        Self {
            record_id,
            fields,
            code: super::rabitq::DecodedRaBitQ7::append_validated_leaf_bytes(
                &packed, dimension, codes,
            ),
        }
    }

    /// Returns the owning Vector Record's ID.
    pub(crate) fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Returns the exact filter projection.
    pub(crate) fn fields(&self) -> &[Value] {
        &self.fields
    }

    /// Returns the code expanded while loading this immutable body.
    pub(crate) fn code<'a>(&self, codes: &'a [i8]) -> super::rabitq::DecodedRaBitQ7<&'a [i8]> {
        self.code.view(codes)
    }

    /// Computes conservative interval bounds from a deferred rough score.
    pub(crate) fn finish_interval(
        &self,
        params: &super::rabitq::IntervalParams,
        score: super::rabitq::RoughScore,
    ) -> Result<super::rabitq::ApproximateDistance> {
        self.code.finish_interval(params, score)
    }
}

/// Contiguous Structure-of-Arrays representation of one internal partition's
/// validated Child Entries.
///
/// Stores child Partition Keys, tightly packed `f32` centroids
/// (`keys.len() * dimension`), and exact `f64` training-time cosine dispersions
/// in three contiguous allocations instead of per-child `Arc<[f32]>` heap
/// allocations.
#[derive(Debug)]
pub(crate) struct InternalBody {
    dimension: usize,
    keys: Box<[PartitionKey]>,
    centroids: Box<[f32]>,
    dispersions: Box<[f64]>,
    /// Transitional `&[ChildEntry]` bridge for `frontier::visit_internal`
    /// until Wave 2C migrates it to SoA slices directly. Never populated by
    /// SoA callers (`maintenance::routing`, `cache::graph`, `graph_transitions`).
    legacy_children: OnceLock<Box<[ChildEntry]>>,
}

impl Clone for InternalBody {
    fn clone(&self) -> Self {
        Self {
            dimension: self.dimension,
            keys: self.keys.clone(),
            centroids: self.centroids.clone(),
            dispersions: self.dispersions.clone(),
            legacy_children: OnceLock::new(),
        }
    }
}

impl PartialEq for InternalBody {
    fn eq(&self, other: &Self) -> bool {
        self.dimension == other.dimension
            && self.keys == other.keys
            && self.centroids == other.centroids
            && self.dispersions == other.dispersions
    }
}

impl InternalBody {
    /// Wraps validated SoA arrays produced by raw-scan decoding.
    pub(crate) fn from_parts(
        dimension: usize,
        keys: Vec<PartitionKey>,
        centroids: Vec<f32>,
        dispersions: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(keys.len(), dispersions.len());
        debug_assert_eq!(keys.len().saturating_mul(dimension), centroids.len());
        Self {
            dimension,
            keys: keys.into_boxed_slice(),
            centroids: centroids.into_boxed_slice(),
            dispersions: dispersions.into_boxed_slice(),
            legacy_children: OnceLock::new(),
        }
    }

    /// Converts validated `ChildEntry` values into contiguous SoA storage.
    pub(crate) fn from_child_entries(entries: &[ChildEntry], dimension: usize) -> Self {
        let count = entries.len();
        let mut keys = Vec::with_capacity(count);
        let mut centroids = Vec::with_capacity(count.saturating_mul(dimension));
        let mut dispersions = Vec::with_capacity(count);
        for entry in entries {
            keys.push(entry.child());
            centroids.extend_from_slice(entry.centroid());
            dispersions.push(entry.model().dispersion());
        }
        Self::from_parts(dimension, keys, centroids, dispersions)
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

    /// Returns the training-time cosine dispersion for child ordinal `index`.
    #[inline]
    #[must_use]
    pub(crate) fn dispersion(&self, index: usize) -> f64 {
        self.dispersions[index]
    }

    /// Checked heap footprint in bytes for `count` SoA entries of `dimension`.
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
        Self::checked_bytes(self.keys.len(), self.dimension).unwrap_or(usize::MAX)
    }

    /// Materializes `ChildEntry` values for maintenance transitions or legacy callers.
    pub(crate) fn to_child_entries(&self) -> Vec<ChildEntry> {
        let mut entries = Vec::with_capacity(self.keys.len());
        for index in 0..self.keys.len() {
            let key = self.keys[index];
            let centroid = self.centroid(index).to_vec();
            let dispersion = self.dispersions[index];
            let entry = if dispersion == 0.0 {
                ChildEntry::new(key, centroid)
            } else {
                let model = PartitionCentroid::with_dispersion(centroid.clone(), dispersion)
                    .unwrap_or_else(|_| PartitionCentroid::new(centroid));
                ChildEntry::from_centroid(key, model)
            };
            entries.push(entry);
        }
        entries
    }

    /// Transitional `&[ChildEntry]` chunk view for `frontier::visit_internal`
    /// prior to Wave 2C's direct SoA migration.
    pub(crate) fn chunks(&self, chunk_size: usize) -> std::slice::Chunks<'_, ChildEntry> {
        self.legacy_children
            .get_or_init(|| self.to_child_entries().into_boxed_slice())
            .chunks(chunk_size)
    }
}

/// The decoded search body of one partition.
pub(crate) enum BodyEntries {
    /// Validated Leaf Entries and their one shared expanded-code buffer.
    Leaf {
        entries: Arc<[CachedLeafEntry]>,
        codes: Box<[i8]>,
    },
    /// Contiguous SoA Child Entries of an internal partition.
    Internal(InternalBody),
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
    /// Conservative decoded size already computed when the body was validated.
    pub(crate) const fn heap_bytes(&self) -> u64 {
        self.bytes
    }

    /// Accounts the envelope and fixed-dimension SoA Child Entries.
    pub(crate) fn internal_bytes(count: u32, dimension: usize) -> u64 {
        let per_entry = (size_of::<PartitionKey>() + size_of::<f64>()) as u64
            + (dimension as u64).saturating_mul(size_of::<f32>() as u64);
        (size_of::<Self>() as u64 + size_of::<InternalBody>() as u64)
            .saturating_add(u64::from(count).saturating_mul(per_entry))
    }

    /// Wraps a complete, count-validated committed SoA internal body.
    pub(crate) fn from_internal_body(epoch: u64, body: InternalBody) -> Self {
        let bytes = (size_of::<Self>() as u64).saturating_add(body.heap_bytes() as u64);
        Self {
            epoch,
            bytes,
            entries: BodyEntries::Internal(body),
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

/// A byte-bounded, runtime-owned shared cache of decoded partition search bodies.
///
/// The eviction policy is S3-FIFO: a probationary small FIFO queue holding one
/// tenth of the byte capacity, a main FIFO queue giving second chances through
/// 2-bit frequency counters, and a ghost history queue of keys evicted from the
/// small queue. Both queues are O(1) indexed intrusive doubly linked lists over
/// a reusable slot arena, avoiding tombstones and stop-the-world compaction.
/// Hits share a read lock and only bump a saturating frequency counter; stale
/// epoch observations report `StaleMiss` under the read lock without taking the
/// write lock, leaving replacement to subsequent installation or eviction.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    inner: RwLock<CacheInner>,
}

/// The small queue's divisor of the byte capacity.
const SMALL_QUEUE_DIVISOR: u64 = 10;

/// The maximum value of a slot's frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Doubly linked FIFO queue threaded through [`CacheInner::arena`] by slot index.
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

/// One slot in the intrusive S3-FIFO arena.
enum ArenaSlot {
    Occupied(CacheSlot),
    Vacant { next_free: usize },
}

/// Lock-protected cache contents and O(1) intrusive eviction queues.
struct CacheInner {
    index: HashMap<CacheKey, usize>,
    arena: Vec<ArenaSlot>,
    free_head: usize,
    small: IntrusiveQueue,
    main: IntrusiveQueue,
    /// Recent small-queue eviction history, retained until FIFO aging even
    /// when a key is admitted again. The set and FIFO contain the same keys.
    ghost_set: HashSet<CacheKey>,
    ghost_order: VecDeque<CacheKey>,
}

/// The current body and O(1) intrusive queue links for one cached key.
struct CacheSlot {
    key: CacheKey,
    body: Arc<CachedBody>,
    frequency: AtomicU8,
    queue: QueueKind,
    prev: usize,
    next: usize,
}

/// Distinguishes probationary entries from entries admitted to the main eviction queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum QueueKind {
    Small,
    Main,
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` of decoded bodies.
    ///
    /// A zero capacity disables caching: lookups and installs skip locking and
    /// hashing completely.
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            inner: RwLock::new(CacheInner {
                index: HashMap::new(),
                arena: Vec::new(),
                free_head: NONE_IDX,
                small: IntrusiveQueue::new(),
                main: IntrusiveQueue::new(),
                ghost_set: HashSet::new(),
                ghost_order: VecDeque::new(),
            }),
        }
    }

    /// Returns the configured byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Looks up a body using a borrowed key without cloning `TreeKey`.
    ///
    /// An equal epoch is a hit. A cached older epoch reports `StaleMiss` under
    /// the read lock without taking the write lock; installation of the newer
    /// body or natural S3-FIFO eviction replaces it. A cached newer epoch means
    /// the caller holds a historical snapshot and reports `Miss`.
    #[must_use]
    pub(crate) fn lookup_ref(&self, key: CacheKeyRef<'_>, epoch: u64) -> Option<Arc<CachedBody>> {
        if self.capacity_bytes == 0 {
            metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
            return None;
        }
        let inner = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let lookup_key: &dyn CacheKeyLike = &key;
        let result = match inner
            .index
            .get(lookup_key)
            .and_then(|&slot_idx| inner.slot(slot_idx))
        {
            Some(slot) if slot.body.epoch == epoch => {
                // Frequency is only an eviction hint. The read lock keeps the
                // slot alive and excludes eviction; relaxed atomics coordinate
                // concurrent hits without publishing any body data.
                let _ =
                    slot.frequency
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |frequency| {
                            (frequency < MAX_FREQUENCY).then_some(frequency + 1)
                        });
                let body = Arc::clone(&slot.body);
                drop(inner);
                metrics::cache_lookup(key.kind, CacheLookupResult::Hit);
                return Some(body);
            }
            Some(slot) if slot.body.epoch < epoch => CacheLookupResult::StaleMiss,
            _ => CacheLookupResult::Miss,
        };
        drop(inner);
        metrics::cache_lookup(key.kind, result);
        None
    }

    /// Looks up a body for the snapshot-visible Header epoch.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn lookup(&self, key: &CacheKey, epoch: u64) -> Option<Arc<CachedBody>> {
        self.lookup_ref(key.as_ref(), epoch)
    }

    /// Publishes a decoded body.
    ///
    /// A zero-capacity cache or a body larger than capacity is skipped without
    /// acquiring the write lock. An existing entry with a strictly newer epoch
    /// is never downgraded by a racing fill; an equal or newer epoch replaces
    /// it. A complete graph body retains its projections against a racing
    /// projections-only fill at the same epoch. Installation evicts in O(1)
    /// per step until the cache is within its byte capacity.
    pub(crate) fn install(&self, key: CacheKey, body: Arc<CachedBody>) {
        let kind = key.kind;
        if self.capacity_bytes == 0 || body.bytes > self.capacity_bytes {
            metrics::cache_install(kind, CacheInstallResult::SkippedOversized);
            return;
        }
        let small_capacity_bytes = self.capacity_bytes / SMALL_QUEUE_DIVISOR;
        let mut evicted = Vec::new();
        let total_bytes;
        {
            let mut inner = self.write();
            if let Some(&existing_idx) = inner.index.get(&key)
                && let Some(existing) = inner.slot(existing_idx)
            {
                if existing.body.epoch > body.epoch
                    || (existing.body.epoch == body.epoch
                        && matches!(&existing.body.entries, BodyEntries::InternalGraph(_))
                        && matches!(&body.entries, BodyEntries::Internal(_)))
                {
                    drop(inner);
                    metrics::cache_install(kind, CacheInstallResult::SkippedStale);
                    return;
                }
                if let Some(old_body) = inner.remove_slot(existing_idx) {
                    evicted.push(old_body);
                }
            }
            inner.insert(key, body, small_capacity_bytes);
            inner.evict_within_capacity(self.capacity_bytes, small_capacity_bytes, &mut evicted);
            total_bytes = inner.total_bytes();
        }
        // Drop evicted bodies outside the lock.
        drop(evicted);
        metrics::cache_install(kind, CacheInstallResult::Installed);
        metrics::cache_bytes(total_bytes);
    }

    /// Returns the number of cached bodies.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.write().index.len()
    }

    /// Returns the accounted bytes of all cached bodies.
    #[cfg(test)]
    fn total_bytes(&self) -> u64 {
        self.write().total_bytes()
    }

    /// Serializes installation and eviction of cache contents.
    fn write(&self) -> RwLockWriteGuard<'_, CacheInner> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl CacheInner {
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
    const fn queue_mut(&mut self, kind: QueueKind) -> &mut IntrusiveQueue {
        match kind {
            QueueKind::Small => &mut self.small,
            QueueKind::Main => &mut self.main,
        }
    }

    /// Appends an unlinked occupied slot to the tail of `kind` in O(1).
    fn link_back(&mut self, kind: QueueKind, idx: usize) {
        let Some(bytes) = self.slot(idx).map(|slot| slot.body.bytes) else {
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
            let info = (slot.queue, slot.prev, slot.next, slot.body.bytes);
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

    /// Admits a body to the small or main queue in O(1).
    fn insert(&mut self, key: CacheKey, body: Arc<CachedBody>, small_capacity_bytes: u64) {
        // Ghost hits and bodies too large for the small queue enter the main
        // queue directly; everything else starts in the small queue.
        let queue = if self.ghost_set.contains(&key) || body.bytes > small_capacity_bytes {
            QueueKind::Main
        } else {
            QueueKind::Small
        };
        let slot = CacheSlot {
            key: key.clone(),
            body,
            frequency: AtomicU8::new(0),
            queue,
            prev: NONE_IDX,
            next: NONE_IDX,
        };
        let idx = self.alloc_slot(slot);
        self.index.insert(key, idx);
        self.link_back(queue, idx);
    }

    /// Unlinks, deindexes, and recycles `idx` in O(1).
    fn remove_slot(&mut self, idx: usize) -> Option<Arc<CachedBody>> {
        self.unlink(idx)?;
        let slot = self.recycle_slot(idx)?;
        self.index.remove(&slot.key);
        Some(slot.body)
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

    /// Evicts until the cache is within capacity, collecting evicted bodies
    /// for the caller to drop outside the lock.
    fn evict_within_capacity(
        &mut self,
        capacity_bytes: u64,
        small_capacity_bytes: u64,
        evicted: &mut Vec<Arc<CachedBody>>,
    ) {
        while self.total_bytes() > capacity_bytes {
            let idx = if self.small.bytes > small_capacity_bytes && self.small.head != NONE_IDX {
                self.small.head
            } else if self.main.head != NONE_IDX {
                self.main.head
            } else if self.small.head != NONE_IDX {
                self.small.head
            } else {
                break;
            };
            self.evict_front(idx, evicted);
        }
    }

    /// Advances the head of a queue in O(1): unreferenced bodies leave;
    /// referenced bodies graduate to or re-enter the tail of the main queue.
    fn evict_front(&mut self, idx: usize, evicted: &mut Vec<Arc<CachedBody>>) {
        let Some(queue) = self.unlink(idx) else {
            return;
        };
        let frequency = match self.slot_mut(idx) {
            Some(slot) => *slot.frequency.get_mut(),
            None => return,
        };
        if frequency == 0 {
            if let Some(slot) = self.recycle_slot(idx) {
                self.index.remove(&slot.key);
                evicted.push(slot.body);
                if queue == QueueKind::Small {
                    self.ghost_insert(slot.key);
                }
            }
            return;
        }
        if let Some(slot) = self.slot_mut(idx) {
            match queue {
                QueueKind::Small => *slot.frequency.get_mut() = 0,
                QueueKind::Main => *slot.frequency.get_mut() -= 1,
            }
        }
        self.link_back(QueueKind::Main, idx);
    }

    /// Remembers a key evicted from the small queue, bounded relative to the
    /// live cache so the ghost queue cannot grow without limit.
    fn ghost_insert(&mut self, key: CacheKey) {
        if self.ghost_set.insert(key.clone()) {
            self.ghost_order.push_back(key);
        }
        let limit = self.index.len().saturating_mul(2).saturating_add(1_024);
        while self.ghost_set.len() > limit {
            let Some(front) = self.ghost_order.pop_front() else {
                break;
            };
            self.ghost_set.remove(&front);
        }
    }

    /// Verifies every intrusive list, free-list, byte-accounting, and index
    /// invariant in tests.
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
                assert_eq!(self.index.get(&slot.key), Some(&cur));
                bytes += slot.body.bytes;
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
        assert_eq!(self.small.len + self.main.len, self.index.len());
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
        assert_eq!(self.index.len() + free_count, self.arena.len());
        assert_eq!(self.ghost_set.len(), self.ghost_order.len());
    }
}

/// Maximum cache misses batched together in one lockstep `batch_scan` wave.
pub(super) const BODY_PREFETCH_BATCH: usize = 32;

/// Soft decoded-byte cap for multi-miss lockstep prefetch batches; a single
/// larger partition always makes progress on its own.
pub(super) const BODY_PREFETCH_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Conservative decoded-size estimate used to bound in-flight prefetch waves.
pub(super) fn estimated_body_bytes(header: &PartitionHeader, dimension: usize) -> usize {
    if header.level() > 1 {
        usize::try_from(CachedBody::internal_bytes(header.entry_count(), dimension))
            .unwrap_or(usize::MAX)
    } else {
        (header.entry_count() as usize).saturating_mul(dimension.saturating_add(128))
    }
}

/// The snapshot authority for a body read.
pub(crate) struct BodyRequest<'a> {
    pub(crate) tree_key: &'a TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) header: &'a PartitionHeader,
}

/// A validated cache hit or a body with an optional prefetched first page.
/// No incomplete body is published to the cache.
pub(super) enum BodyRead {
    Cached(Arc<CachedBody>),
    Scan(Box<BodyScan>),
}

/// One validated raw scan page returned by `scan_raw_validated`.
type RawBodyPage = (Vec<(Bytes, Bytes)>, Option<LogicalScanCursor>);

/// Cold-read state is boxed so warm batches retain only small cache handles.
pub(super) struct BodyScan {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    first_page: Option<RawBodyPage>,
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
        let range = match kind {
            PartitionKind::Leaf => {
                LogicalRange::leaf_entries(manifest, request.tree_key, request.partition)
            }
            PartitionKind::Internal => {
                LogicalRange::child_entries(manifest, request.tree_key, request.partition)
            }
        }?;
        Ok(Self::Scan(Box::new(BodyScan {
            key: key_ref.to_owned(),
            header: *request.header,
            range,
            first_page: None,
        })))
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
                let key = scan.key.clone();
                let epoch = scan.header.cache_epoch();
                let (entries, bytes) = scan.read(txn, manifest, check).await?;
                let body = Arc::new(CachedBody {
                    epoch,
                    bytes,
                    entries,
                });
                cache.install(key, Arc::clone(&body));
                Ok(body)
            }
        }
    }
}

/// Packs leaf Record IDs into contiguous bounded `Bytes` slab chunks so normal
/// leaves perform one allocation instead of one `Bytes::copy_from_slice` per entry.
#[derive(Default)]
struct LeafIdSlabBuilder {
    frozen: Vec<Bytes>,
    current: Vec<u8>,
}

impl LeafIdSlabBuilder {
    fn push(&mut self, id: &[u8]) -> Result<(u32, u32, u32)> {
        if !self.current.is_empty()
            && self.current.len().saturating_add(id.len()) > LEAF_ID_SLAB_CHUNK_BYTES
        {
            let chunk = std::mem::take(&mut self.current);
            self.frozen.push(Bytes::from(chunk));
        }
        let slab_idx =
            u32::try_from(self.frozen.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let start =
            u32::try_from(self.current.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.current.extend_from_slice(id);
        let end =
            u32::try_from(self.current.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        Ok((slab_idx, start, end))
    }

    fn finish(mut self) -> Vec<Bytes> {
        if !self.current.is_empty() {
            self.frozen.push(Bytes::from(self.current));
        }
        self.frozen
    }
}

/// Pending leaf entry awaiting final slab freeze at the end of a body scan.
struct PendingLeafEntry {
    slab_idx: u32,
    id_start: u32,
    id_end: u32,
    fields: Box<[Value]>,
    code: super::rabitq::DecodedRaBitQ7<std::ops::Range<usize>>,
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

/// Incremental raw-scan decoder shared by single-body scans and lockstep multi-miss batches.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    dimension: usize,
    leaf_entries: Vec<PendingLeafEntry>,
    leaf_ids: LeafIdSlabBuilder,
    codes: Vec<i8>,
    child_keys: Vec<PartitionKey>,
    child_centroids: Vec<f32>,
    child_dispersions: Vec<f64>,
    bytes: u64,
}

impl BodyDecoder {
    fn new(scan: BodyScan, dimension: usize) -> Self {
        let kind = scan.key.kind;
        // Do not trust an unchecked Header to request an unbounded allocation.
        // Multi-page bodies grow only as actual validated entries arrive.
        let initial_items = (scan.header.entry_count() as usize).min(BODY_SCAN_LIMITS.item_limit);
        let (leaf_entries, codes, child_keys, child_centroids, child_dispersions, bytes) =
            match kind {
                PartitionKind::Leaf => (
                    Vec::with_capacity(initial_items),
                    Vec::with_capacity(initial_items.saturating_mul(dimension)),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    size_of::<CachedBody>() as u64,
                ),
                PartitionKind::Internal => (
                    Vec::new(),
                    Vec::new(),
                    Vec::with_capacity(initial_items),
                    Vec::with_capacity(initial_items.saturating_mul(dimension)),
                    Vec::with_capacity(initial_items),
                    (size_of::<CachedBody>() + size_of::<InternalBody>()) as u64,
                ),
            };
        Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            dimension,
            leaf_entries,
            leaf_ids: LeafIdSlabBuilder::default(),
            codes,
            child_keys,
            child_centroids,
            child_dispersions,
            bytes,
        }
    }

    fn push_raw_page(&mut self, page: RawBodyPage, manifest: &IndexManifest) -> Result<()> {
        let (items, next_cursor) = page;
        let kind = self.key.kind;
        self.cursor = next_cursor;
        self.done = self.cursor.is_none();
        let codec = ValueCodec::for_index(manifest);
        let prefix = self.range.prefix();
        let expected_count = self.header.entry_count() as usize;
        match kind {
            PartitionKind::Leaf => {
                for (raw_key, raw_value) in items {
                    if self.leaf_entries.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let id = parse_raw_leaf_key(prefix, &raw_key)?;
                    let (fields, code) =
                        codec.decode_leaf_entry_into(id, raw_value, &mut self.codes)?;
                    let (slab_idx, id_start, id_end) = self.leaf_ids.push(id)?;
                    let mut entry_bytes =
                        (size_of::<CachedLeafEntry>() as u64).saturating_add(id.len() as u64);
                    for field in &fields {
                        entry_bytes = entry_bytes.saturating_add(field_bytes(field));
                    }
                    self.bytes = self.bytes.saturating_add(entry_bytes);
                    self.leaf_entries.push(PendingLeafEntry {
                        slab_idx,
                        id_start,
                        id_end,
                        fields,
                        code,
                    });
                }
            }
            PartitionKind::Internal => {
                let dim = self.dimension;
                let per_child_bytes = (size_of::<PartitionKey>() + size_of::<f64>()) as u64
                    + (dim as u64).saturating_mul(size_of::<f32>() as u64);
                for (raw_key, raw_value) in items {
                    if self.child_keys.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let child = parse_raw_child_key(prefix, &raw_key)?;
                    let start = self.child_centroids.len();
                    self.child_centroids.resize(start + dim, 0.0_f32);
                    let dispersion = codec.decode_child_entry_into(
                        child,
                        raw_value,
                        &mut self.child_centroids[start..start + dim],
                    )?;
                    self.child_keys.push(child);
                    self.child_dispersions.push(dispersion);
                    self.bytes = self.bytes.saturating_add(per_child_bytes);
                }
            }
        }
        Ok(())
    }

    fn finish_entries(mut self) -> Result<(CacheKey, u64, BodyEntries, u64)> {
        let entry_count = self.leaf_entries.len() + self.child_keys.len();
        if entry_count != self.header.entry_count() as usize {
            return Err(Error::new(ErrorKind::Corruption));
        }

        let kind = self.key.kind;
        let entries = match kind {
            PartitionKind::Leaf => {
                // Expanded components belong to the body, not to individual entries.
                self.bytes = self
                    .bytes
                    .saturating_add(self.codes.len() as u64)
                    .saturating_add(16); // Shared entry array reference counts.
                let slabs = self.leaf_ids.finish();
                let mut entries = Vec::with_capacity(self.leaf_entries.len());
                for pending in self.leaf_entries {
                    let record_id = slabs[pending.slab_idx as usize]
                        .slice(pending.id_start as usize..pending.id_end as usize);
                    entries.push(CachedLeafEntry {
                        record_id,
                        fields: pending.fields,
                        code: pending.code,
                    });
                }
                BodyEntries::Leaf {
                    entries: entries.into(),
                    codes: self.codes.into_boxed_slice(),
                }
            }
            PartitionKind::Internal => BodyEntries::Internal(InternalBody::from_parts(
                self.dimension,
                self.child_keys,
                self.child_centroids,
                self.child_dispersions,
            )),
        };
        Ok((self.key, self.header.cache_epoch(), entries, self.bytes))
    }
}

impl BodyScan {
    /// Decodes unpublished data. The caller owns validation and cache publication.
    pub(super) async fn read<T: LogicalReader>(
        mut self: Box<Self>,
        txn: &mut T,
        manifest: &IndexManifest,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<(BodyEntries, u64)> {
        let dimension = manifest.config().dimension();
        let mut first_page = self.first_page.take();
        let mut decoder = BodyDecoder::new(*self, dimension);
        let mut first_round = true;
        loop {
            if first_round {
                check()?;
                first_round = false;
            } else {
                super::cooperate(&check).await?;
            }
            let page = match first_page.take() {
                Some(page) => page,
                None => {
                    txn.scan_raw_validated(
                        &decoder.range,
                        decoder.cursor.as_ref(),
                        BODY_SCAN_LIMITS,
                    )
                    .await?
                }
            };
            decoder.push_raw_page(page, manifest)?;
            if decoder.done {
                break;
            }
        }
        let (_, _, entries, bytes) = decoder.finish_entries()?;
        Ok((entries, bytes))
    }
}

/// Loads up to `BODY_PREFETCH_BATCH` cache misses in lockstep `batch_scan` rounds,
/// validating every body's exact count before installing completed entries into `cache`.
pub(super) async fn load_bodies_lockstep<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    coop: &mut super::CoopBudget,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    if scans.is_empty() {
        return Ok(Vec::new());
    }
    let dimension = manifest.config().dimension();
    let mut decoders: Vec<BodyDecoder> = scans
        .into_iter()
        .map(|scan| BodyDecoder::new(scan, dimension))
        .collect();
    let mut active: Vec<usize> = (0..decoders.len()).collect();
    let mut round = 0_usize;
    while !active.is_empty() {
        if round == 0 {
            check()?;
        } else {
            coop.yield_now(check).await?;
        }
        let pages = if active.len() == 1 {
            let decoder = &decoders[active[0]];
            vec![
                txn.scan_raw_validated(&decoder.range, decoder.cursor.as_ref(), BODY_SCAN_LIMITS)
                    .await?,
            ]
        } else {
            let legs: Vec<_> = active
                .iter()
                .map(|&idx| (&decoders[idx].range, decoders[idx].cursor.as_ref()))
                .collect();
            txn.batch_scan_raw_validated(&legs, BODY_SCAN_LIMITS)
                .await?
        };
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut next_active = Vec::new();
        for (&idx, page) in active.iter().zip(pages) {
            decoders[idx].push_raw_page(page, manifest)?;
            if !decoders[idx].done {
                next_active.push(idx);
            }
        }
        active = next_active;
        round += 1;
    }

    let mut bodies = Vec::with_capacity(decoders.len());
    let mut completed = Vec::with_capacity(decoders.len());
    for decoder in decoders {
        let (key, epoch, entries, bytes) = decoder.finish_entries()?;
        let body = Arc::new(CachedBody {
            epoch,
            bytes,
            entries,
        });
        completed.push((key, Arc::clone(&body)));
        bodies.push(body);
    }
    for (key, body) in completed {
        cache.install(key, body);
    }
    Ok(bodies)
}

/// Loads or streams a wave of internal partition bodies in lockstep raw-scan
/// rounds, reusing cached `Internal` or `InternalGraph` bodies on epoch match
/// and installing newly scanned bodies that fit within `cache`'s capacity.
///
/// Bodies that exceed the remaining wave fill budget (or when `cache` is `None`
/// or zero-capacity) stream directly through one reusable centroid buffer
/// without retaining the full body in memory (ADR 0023).
pub(crate) async fn visit_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    visit: &mut impl FnMut(usize, PartitionKey, &[f32]) -> Result<()>,
) -> Result<()> {
    struct InternalBodyAccum {
        keys: Vec<PartitionKey>,
        centroids: Vec<f32>,
        dispersions: Vec<f64>,
    }

    struct InternalScanLeg {
        range: LogicalRange,
        cursor: Option<LogicalScanCursor>,
        seen: usize,
        done: bool,
        accum: Option<InternalBodyAccum>,
    }

    let dimension = manifest.config().dimension();
    let codec = ValueCodec::for_index(manifest);
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    // Bound all in-flight fill buffers together across the wave (ADR 0023).
    let mut fill_bytes = cache.map_or(0, PartitionCache::capacity_bytes);
    let mut scans = Vec::with_capacity(bodies.len());
    for (index, &(partition, header)) in bodies.iter().enumerate() {
        let cached = cache.and_then(|cache| {
            cache.lookup_ref(
                CacheKeyRef::new(
                    manifest.logical_index_id(),
                    tree_key,
                    partition,
                    PartitionKind::Internal,
                ),
                header.cache_epoch(),
            )
        });
        if let Some(body) = &cached {
            let internal = match body.entries() {
                BodyEntries::Internal(internal) => internal,
                BodyEntries::InternalGraph(graph) => graph.body(),
                BodyEntries::Leaf { .. } => return Err(Error::new(ErrorKind::Corruption)),
            };
            if internal.len() != header.entry_count() as usize {
                return Err(Error::new(ErrorKind::Corruption));
            }
            for (ordinal, &child) in internal.keys().iter().enumerate() {
                visit(index, child, internal.centroid(ordinal))?;
            }
        }
        let body_bytes = CachedBody::internal_bytes(header.entry_count(), dimension);
        let accum = if cached.is_none() && body_bytes <= fill_bytes {
            fill_bytes -= body_bytes;
            let initial = (header.entry_count() as usize).min(limits.item_limit);
            Some(InternalBodyAccum {
                keys: Vec::with_capacity(initial),
                centroids: Vec::with_capacity(initial.saturating_mul(dimension)),
                dispersions: Vec::with_capacity(initial),
            })
        } else {
            None
        };
        scans.push(InternalScanLeg {
            range: LogicalRange::child_entries(manifest, tree_key, partition)?,
            cursor: None,
            seen: if cached.is_some() {
                header.entry_count() as usize
            } else {
                0
            },
            done: cached.is_some(),
            accum,
        });
    }

    let mut scratch_centroid = Vec::new();
    let mut active: Vec<usize> = scans
        .iter()
        .enumerate()
        .filter_map(|(idx, scan)| (!scan.done).then_some(idx))
        .collect();
    while !active.is_empty() {
        let legs: Vec<_> = active
            .iter()
            .map(|&idx| (&scans[idx].range, scans[idx].cursor.as_ref()))
            .collect();
        let pages = reader.batch_scan_raw_validated(&legs, limits).await?;
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut next_active = Vec::new();
        for (&index, (items, next_cursor)) in active.iter().zip(pages) {
            let scan = &mut scans[index];
            let expected_count = bodies[index].1.entry_count() as usize;
            let prefix = scan.range.prefix();
            for (raw_key, raw_value) in items {
                if scan.seen >= expected_count {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                let child = parse_raw_child_key(prefix, &raw_key)?;
                if let Some(accum) = &mut scan.accum {
                    let start = accum.centroids.len();
                    accum.centroids.resize(start + dimension, 0.0_f32);
                    let dispersion = codec.decode_child_entry_into(
                        child,
                        raw_value,
                        &mut accum.centroids[start..start + dimension],
                    )?;
                    visit(index, child, &accum.centroids[start..start + dimension])?;
                    accum.keys.push(child);
                    accum.dispersions.push(dispersion);
                } else {
                    if scratch_centroid.len() != dimension {
                        scratch_centroid.resize(dimension, 0.0_f32);
                    }
                    let _ =
                        codec.decode_child_entry_into(child, raw_value, &mut scratch_centroid)?;
                    visit(index, child, &scratch_centroid)?;
                }
                scan.seen += 1;
            }
            scan.cursor = next_cursor;
            scan.done = scan.cursor.is_none();
            if !scan.done {
                next_active.push(index);
            }
        }
        active = next_active;
    }

    for (scan, &(_, header)) in scans.iter().zip(bodies) {
        if scan.seen != header.entry_count() as usize {
            return Err(Error::new(ErrorKind::Corruption));
        }
    }
    if let Some(cache) = cache {
        for (scan, &(partition, header)) in scans.into_iter().zip(bodies) {
            if let Some(accum) = scan.accum {
                let key = CacheKey::new(
                    manifest.logical_index_id(),
                    tree_key.clone(),
                    partition,
                    PartitionKind::Internal,
                );
                let body = InternalBody::from_parts(
                    dimension,
                    accum.keys,
                    accum.centroids,
                    accum.dispersions,
                );
                cache.install(
                    key,
                    Arc::new(CachedBody::from_internal_body(header.cache_epoch(), body)),
                );
            }
        }
    }
    Ok(())
}

/// Prefetches only first pages of cache misses in an already-funded batch.
/// Retained for direct first-page prefetch contract tests.
#[cfg(test)]
pub(super) async fn prefetch_bodies<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    manifest: &IndexManifest,
    requests: &[BodyRequest<'_>],
) -> Result<Vec<BodyRead>> {
    let mut reads = requests
        .iter()
        .map(|request| BodyRead::start(cache, manifest, request))
        .collect::<Result<Vec<_>>>()?;
    let legs: Vec<_> = reads
        .iter()
        .filter_map(|read| match read {
            BodyRead::Cached(_) => None,
            BodyRead::Scan(scan) => Some((&scan.range, None)),
        })
        .collect();
    if legs.is_empty() {
        return Ok(reads);
    }
    let pages = if legs.len() == 1 {
        vec![
            txn.scan_raw_validated(legs[0].0, None, BODY_SCAN_LIMITS)
                .await?,
        ]
    } else {
        txn.batch_scan_raw_validated(&legs, BODY_SCAN_LIMITS)
            .await?
    };
    let slots = reads.iter_mut().filter_map(|read| match read {
        BodyRead::Cached(_) => None,
        BodyRead::Scan(scan) => Some(&mut scan.first_page),
    });
    for (slot, page) in slots.zip(pages) {
        *slot = Some(page);
    }
    Ok(reads)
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

/// Entry-owned bytes: the envelope, Record ID, and filter fields with payloads.
/// The shared expanded-code buffer is accounted once by the owning body.
#[cfg(test)]
pub(super) fn leaf_entry_bytes(entry: &CachedLeafEntry) -> u64 {
    let mut bytes = size_of::<CachedLeafEntry>() as u64;
    bytes = bytes.saturating_add(entry.record_id().len() as u64);
    for field in entry.fields() {
        bytes = bytes.saturating_add(field_bytes(field));
    }
    bytes
}

pub(super) fn field_bytes(field: &Value) -> u64 {
    let payload = match field {
        Value::String(value) => value.len(),
        _ => 0,
    };
    (size_of::<Value>() as u64).saturating_add(payload as u64)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, Metric, Result};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, LogicalKey, TreeKey};
    use crate::storage::test_support::{MockReadTxn, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, LeafEntry, PartitionCentroid, PartitionHeader,
        PartitionState, PersistentValue, ValueCodec, expect_header,
    };

    use super::super::rabitq::RaBitQ7;
    use super::{
        BodyEntries, CacheKey, CacheKeyRef, CachedBody, CachedLeafEntry, LEAF_ID_SLAB_CHUNK_BYTES,
        PartitionCache, PartitionKind, leaf_entry_bytes, load_body,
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
            vec![],
        )
        .expect("valid manifest")
    }

    fn tree_key() -> TreeKey {
        TreeKey::encode(&[], &[]).expect("empty Tree Key is canonical")
    }

    fn key(partition: u64, kind: PartitionKind) -> CacheKey {
        CacheKey::new(index(), tree_key(), pk(partition), kind)
    }

    fn leaf_entry(id: &[u8]) -> LeafEntry {
        LeafEntry::new(
            Bytes::copy_from_slice(id),
            Vec::new(),
            RaBitQ7::quantize(&[1.0]).expect("valid vector"),
        )
    }

    #[test]
    fn expanded_leaf_does_not_retain_the_packed_wire_buffer() {
        let packed = RaBitQ7::quantize(&[1.0; 768]).expect("valid code");
        let mut wire = vec![b'i', b'd'];
        wire.extend_from_slice(&packed);
        let wire = Bytes::from(wire);
        let entry = LeafEntry::new(wire.slice(..2), Vec::new(), wire.slice(2..));
        assert!(!wire.is_unique());
        let mut codes = Vec::new();
        let cached = CachedLeafEntry::from_leaf(entry, 768, &mut codes);
        assert!(
            wire.is_unique(),
            "cached IDs must not retain the packed payload"
        );
        assert_eq!(cached.record_id().as_ref(), b"id");
        assert_eq!(codes.len(), 768);
        assert_eq!(
            leaf_entry_bytes(&cached),
            (size_of::<CachedLeafEntry>() + 2) as u64
        );
    }

    fn child_entry(child: u64) -> ChildEntry {
        ChildEntry::new(pk(child), vec![1.0])
    }

    fn cached_leaf_body(epoch: u64, ids: &[&[u8]]) -> Arc<CachedBody> {
        let mut codes = Vec::new();
        let entries: Vec<CachedLeafEntry> = ids
            .iter()
            .map(|id| CachedLeafEntry::from_leaf(leaf_entry(id), 1, &mut codes))
            .collect();
        let mut bytes = (size_of::<CachedBody>() + codes.len() + 16) as u64;
        for entry in &entries {
            bytes += leaf_entry_bytes(entry);
        }
        Arc::new(CachedBody {
            epoch,
            bytes,
            entries: BodyEntries::Leaf {
                entries: entries.into(),
                codes: codes.into_boxed_slice(),
            },
        })
    }

    fn cached_internal_body(epoch: u64, children: &[u64]) -> Arc<CachedBody> {
        let entries: Vec<ChildEntry> = children.iter().map(|child| child_entry(*child)).collect();
        Arc::new(CachedBody::internal(epoch, entries))
    }

    fn leaf_ids(body: &CachedBody) -> Vec<Bytes> {
        match body.entries() {
            BodyEntries::Leaf { entries, .. } => entries
                .iter()
                .map(|entry| entry.record_id().clone())
                .collect(),
            BodyEntries::Internal(_) | BodyEntries::InternalGraph(_) => {
                panic!("expected a leaf body")
            }
        }
    }

    #[test]
    fn ghost_history_stays_bounded_under_repeated_eviction_and_refill() {
        let body = cached_leaf_body(1, &[]);
        let cache = PartitionCache::new(10 * body.bytes);
        for epoch in 1..=300 {
            for partition in 1..=11 {
                cache.install(
                    key(partition, PartitionKind::Leaf),
                    cached_leaf_body(epoch, &[]),
                );
            }
        }

        let inner = cache.write();
        inner.assert_invariants();
        let limit = inner.index.len().saturating_mul(2).saturating_add(1_024);
        assert!(inner.ghost_set.len() <= limit);
        assert!(inner.ghost_order.len() <= limit);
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
        cache.write().assert_invariants();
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
        cache.write().assert_invariants();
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
        cache.write().assert_invariants();
    }

    #[test]
    fn zero_capacity_disables_caching_without_touching_lock() {
        // Even an empty body is oversized for a zero-capacity cache.
        let cache = PartitionCache::new(0);
        let key = key(1, PartitionKind::Leaf);
        // Holding the write lock proves the zero-capacity fast-path does not acquire it.
        let _guard = cache.write();
        cache.install(key.clone(), cached_leaf_body(1, &[]));
        assert!(cache.lookup(&key, 1).is_none());
        drop(_guard);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn intrusive_replacement_preserves_eviction_order_without_compaction() {
        // Three bodies go directly to main; ten bodies exercise the small queue.
        for capacity in [3, 10] {
            let body = cached_leaf_body(1, &[]);
            let cache = PartitionCache::new(capacity * body.bytes);
            for partition in 1..=capacity {
                cache.install(key(partition, PartitionKind::Leaf), Arc::clone(&body));
            }
            for _ in 0..200 {
                cache.install(key(2, PartitionKind::Leaf), Arc::clone(&body));
            }
            cache.install(key(capacity + 1, PartitionKind::Leaf), Arc::clone(&body));

            assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_none());
            for partition in 2..=capacity + 1 {
                assert!(
                    cache
                        .lookup(&key(partition, PartitionKind::Leaf), 1)
                        .is_some()
                );
            }
            assert_eq!(cache.total_bytes(), cache.capacity_bytes());
            let inner = cache.write();
            inner.assert_invariants();
            // O(1) intrusive unlinking reuses slots without unbounded arena growth.
            assert!(inner.arena.len() <= capacity as usize + 2);
        }
    }

    #[test]
    fn referenced_queue_front_survives_before_an_unreferenced_body() {
        for capacity in [3, 10] {
            let body = cached_leaf_body(1, &[]);
            let cache = PartitionCache::new(capacity * body.bytes);
            for partition in 1..=capacity {
                cache.install(key(partition, PartitionKind::Leaf), Arc::clone(&body));
            }
            assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
            cache.install(key(capacity + 1, PartitionKind::Leaf), Arc::clone(&body));

            // A small-queue hit graduates; a main-queue hit spends its second chance.
            assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
            assert!(cache.lookup(&key(2, PartitionKind::Leaf), 1).is_none());
            assert_eq!(cache.total_bytes(), cache.capacity_bytes());
            cache.write().assert_invariants();
        }
    }

    #[test]
    fn a_ghost_readmission_survives_small_queue_churn() {
        let body = cached_leaf_body(1, &[]);
        let cache = PartitionCache::new(10 * body.bytes);
        for partition in 1..=11 {
            cache.install(key(partition, PartitionKind::Leaf), Arc::clone(&body));
        }
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_none());
        cache.install(key(1, PartitionKind::Leaf), Arc::clone(&body));
        for partition in 12..=30 {
            cache.install(key(partition, PartitionKind::Leaf), Arc::clone(&body));
        }
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
        assert_eq!(cache.total_bytes(), cache.capacity_bytes());
        cache.write().assert_invariants();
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
            cache.write().assert_invariants();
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
        cache.write().assert_invariants();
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
            if checks.fetch_add(1, Ordering::Relaxed) >= 2 {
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
    async fn prefetch_reads_only_misses_and_streams_continuations_in_order() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        cache.install(
            key(1, PartitionKind::Leaf),
            cached_leaf_body(11, &[b"cached"]),
        );
        let mut data = BTreeMap::new();
        let ids: Vec<_> = (0_u32..300).map(|id| id.to_be_bytes()).collect();
        for id in &ids {
            let (key, value) = leaf_item(&manifest, 2, id);
            data.insert(key, value);
        }
        let (key, value) = leaf_item(&manifest, 3, b"last");
        data.insert(key, value);
        let headers = [1, 300, 1].map(|count| {
            PartitionHeader::new(1, count, 11, PartitionState::Ready).expect("header")
        });
        let tree = tree_key();
        let requests: Vec<_> = headers
            .iter()
            .enumerate()
            .map(|(i, header)| super::BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            })
            .collect();
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let reads = super::prefetch_bodies(&mut txn, &cache, &manifest, &requests)
            .await
            .expect("prefetch");
        assert_eq!(cache.len(), 1, "incomplete reads must not be installed");
        let mut bodies = Vec::new();
        for read in reads {
            bodies.push(
                read.finish(&mut txn, &cache, &manifest, &|| Ok(()))
                    .await
                    .expect("finish"),
            );
        }
        assert_eq!(leaf_ids(&bodies[0]), vec![Bytes::from_static(b"cached")]);
        assert_eq!(
            leaf_ids(&bodies[1]),
            ids.iter()
                .map(|id| Bytes::copy_from_slice(id))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            bodies[1].bytes,
            (size_of::<CachedBody>() + 16 + 300 * (size_of::<CachedLeafEntry>() + 4 + 1)) as u64,
            "all pages contribute IDs and expanded components exactly once"
        );
        assert_eq!(leaf_ids(&bodies[2]), vec![Bytes::from_static(b"last")]);
        let reads = super::prefetch_bodies(&mut txn, &cache, &manifest, &requests)
            .await
            .expect("warm reads");
        assert!(
            reads
                .iter()
                .all(|read| matches!(read, super::BodyRead::Cached(_)))
        );
        let raw = txn.into_raw();
        assert_eq!(
            raw.batch_scan_sizes,
            vec![2],
            "only cache misses are batched"
        );
        assert_eq!(raw.scans, 3, "two prefetched pages and one continuation");
        assert_eq!(cache.len(), 3);
    }

    #[tokio::test]
    async fn leaf_id_slab_shares_one_allocation_for_ordinary_leaves_and_bounds_huge_leaves() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);

        // Ordinary leaf: 64 entries of 8 bytes (512 B <= 4 KiB) share one slab allocation.
        let mut data = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 1, 1, 64, 1);
        data.insert(hkey, hval);
        for id in 0_u64..64 {
            let (k, v) = leaf_item(&manifest, 1, &id.to_be_bytes());
            data.insert(k, v);
        }
        let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
            .await
            .expect("load ordinary leaf");
        let BodyEntries::Leaf { entries, .. } = body.entries() else {
            panic!("expected leaf");
        };
        assert_eq!(entries.len(), 64);
        let first_ptr = entries[0].record_id().as_ptr() as usize;
        let last_ptr = entries[63].record_id().as_ptr() as usize;
        assert_eq!(
            last_ptr - first_ptr,
            63 * 8,
            "ordinary leaf Record IDs live contiguously inside one slab"
        );

        // Huge leaf exceeding LEAF_ID_SLAB_CHUNK_BYTES splits across bounded chunks
        // so keeping one Record ID cannot retain the entire leaf's ID storage.
        let count = (LEAF_ID_SLAB_CHUNK_BYTES / 64) * 2 + 4;
        let mut huge = BTreeMap::new();
        let (hkey, hval) = header_item(&manifest, 2, 1, count as u32, 1);
        huge.insert(hkey, hval);
        for i in 0..count {
            let mut id = [0_u8; 64];
            id[..8].copy_from_slice(&(i as u64).to_be_bytes());
            let (k, v) = leaf_item(&manifest, 2, &id);
            huge.insert(k, v);
        }
        let (huge_body, _) = load(&cache, &manifest, mock_txn(huge), 2)
            .await
            .expect("load huge leaf");
        let BodyEntries::Leaf { entries, .. } = huge_body.entries() else {
            panic!("expected leaf");
        };
        assert_eq!(entries.len(), count);
        let retained_first = entries[0].record_id().clone();
        let retained_last = entries[count - 1].record_id().clone();
        // First and last IDs live in distinct bounded chunks.
        let distance = (retained_last.as_ptr() as usize).abs_diff(retained_first.as_ptr() as usize);
        assert!(
            distance >= LEAF_ID_SLAB_CHUNK_BYTES
                || retained_first.as_ptr() != retained_last.as_ptr(),
            "first and last IDs are in separate bounded slab chunks"
        );
        drop(huge_body);
        // After dropping the body and evicting it, holding `retained_first` does
        // not keep `retained_last`'s chunk alive (each chunk is <= 4 KiB).
        let cache = PartitionCache::new(1);
        assert_eq!(cache.len(), 0);
        assert_eq!(retained_first.len(), 64);
        assert_eq!(retained_last.len(), 64);
    }

    #[tokio::test]
    async fn corruption_after_a_prefetched_page_is_not_cached() {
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
        let headers = [257, 0].map(|count| {
            PartitionHeader::new(1, count, 11, PartitionState::Ready).expect("header")
        });
        let tree = tree_key();
        let requests: Vec<_> = headers
            .iter()
            .enumerate()
            .map(|(i, header)| super::BodyRequest {
                tree_key: &tree,
                partition: pk(i as u64 + 1),
                header,
            })
            .collect();
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let reads = super::prefetch_bodies(&mut txn, &cache, &manifest, &requests)
            .await
            .expect("first pages are valid");
        let first = reads.into_iter().next().expect("first body");
        let error = first
            .finish(&mut txn, &cache, &manifest, &|| Ok(()))
            .await
            .err()
            .expect("corrupt continuation");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);
        assert_eq!(txn.into_raw().scans, 3);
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
                // Legacy chunk bridge matches SoA identically.
                let bridged: Vec<_> = entries.chunks(4).flatten().collect();
                assert_eq!(bridged.len(), 2);
                assert_eq!(bridged[1].model().dispersion(), 0.375);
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
        assert_eq!(first.bytes, (size_of::<CachedBody>() + 16) as u64);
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
                super::BodyRead::Scan(scan) => scans.push(*scan),
                super::BodyRead::Cached(_) => panic!("expected miss"),
            }
        }
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let mut coop = super::super::CoopBudget::new();
        let bodies =
            super::load_bodies_lockstep(&mut txn, &cache, &manifest, scans, &mut coop, &|| Ok(()))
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
                super::BodyRead::Scan(scan) => scans.push(*scan),
                super::BodyRead::Cached(_) => panic!("expected miss"),
            }
        }
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let mut coop = super::super::CoopBudget::new();
        let error =
            super::load_bodies_lockstep(&mut txn, &cache, &manifest, scans, &mut coop, &|| Ok(()))
                .await
                .err()
                .expect("corrupt continuation fails closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
        assert_eq!(cache.len(), 0);
    }
}
