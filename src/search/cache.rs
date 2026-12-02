//! Byte-bounded cache of snapshot-validated, immutable Partition search bodies.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Explicit graph-index reads can attach a restored graph sharing the Child Entries.
//! A body is reusable only when its kind and epoch match the snapshot Header.
//! Older cached epochs are evicted; newer epochs survive historical reads.
//! Misses load and validate complete bodies in the same transaction. Corrupt
//! bodies are never cached; oversized bodies are served without installation.
//!
//! Concurrent misses may load independently. Cache warmth does not change
//! logical budget accounting. Foreground preparation may reuse committed
//! internal bodies; write transactions must never publish read-your-writes
//! bodies (ADR 0023).

pub(crate) mod graph;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, RwLock, RwLockWriteGuard};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, Value};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafEntry, PartitionHeader, PersistentValue,
};
use crate::storage::{LogicalRange, LogicalScanCursor, LogicalScanPage, ReadLogicalTxn};

/// One bounded page of a complete body scan.
///
/// A body is decoded page by page so one huge partition cannot force one
/// unbounded backend read; the decoded body itself is exactly what the cache
/// accounts and bounds.
const BODY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1_024,
};

/// The search-body kind of a partition, derived from its Header level.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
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

/// The identity of one cached partition body: one partition of one tree of one
/// Logical Index, with the body kind derived from the snapshot Header.
///
/// The kind is part of the key, so a partition whose level changed can never
/// serve a body of the wrong kind.
#[derive(Clone, Eq, Hash, PartialEq)]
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
}

/// Search-only Leaf Entry metadata indexing its body-owned expanded components.
pub(crate) struct CachedLeafEntry {
    record_id: bytes::Bytes,
    fields: Box<[Value]>,
    code: super::rabitq::DecodedRaBitQ7<std::ops::Range<usize>>,
}

impl CachedLeafEntry {
    /// Consumes an already validated persistent entry and releases its packed code.
    pub(super) fn from_leaf(entry: LeafEntry, dimension: usize, codes: &mut Vec<i8>) -> Self {
        let (record_id, fields, packed) = entry.into_parts();
        // Persistent decoding slices the ID and packed code from one wire buffer.
        // Detach the ID so the cache does not keep that packed buffer alive.
        let record_id = bytes::Bytes::copy_from_slice(&record_id);
        Self {
            record_id,
            fields,
            code: super::rabitq::DecodedRaBitQ7::append_validated_leaf_bytes(
                &packed, dimension, codes,
            ),
        }
    }

    /// Returns the owning Vector Record's ID.
    pub(crate) fn record_id(&self) -> &bytes::Bytes {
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

/// The decoded search body of one partition.
pub(crate) enum BodyEntries {
    /// Validated Leaf Entries and their one shared expanded-code buffer.
    Leaf {
        entries: Arc<[CachedLeafEntry]>,
        codes: Box<[i8]>,
    },
    /// The decoded Child Entries of an internal partition.
    Internal(Box<[ChildEntry]>),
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

    /// Accounts the envelope and fixed-dimension decoded Child Entries.
    pub(crate) fn internal_bytes(count: u32, dimension: usize) -> u64 {
        let entry_bytes = (size_of::<ChildEntry>() as u64 + 32)
            .saturating_add((dimension as u64).saturating_mul(size_of::<f32>() as u64));
        (size_of::<Self>() as u64 + 64).saturating_add(u64::from(count).saturating_mul(entry_bytes))
    }

    /// Wraps a complete, count-validated committed internal body.
    pub(crate) fn internal(epoch: u64, entries: Vec<ChildEntry>) -> Self {
        let bytes = entries
            .iter()
            .fold(size_of::<Self>() as u64 + 64, |bytes, entry| {
                bytes.saturating_add(child_entry_bytes(entry))
            });
        Self {
            epoch,
            bytes,
            entries: BodyEntries::Internal(entries.into()),
        }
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
/// 2-bit frequency counters, and a ghost history queue of keys evicted
/// from the small queue. A hit only increments a saturating frequency counter
/// and never touches a queue. Hits share a read lock; installation and eviction
/// take the write lock. Saturated counters require no atomic writes. The policy is
/// an internal benchmark-tunable detail, not a persistent or public
/// compatibility contract.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    inner: RwLock<CacheInner>,
}

/// The small queue's divisor of the byte capacity.
const SMALL_QUEUE_DIVISOR: u64 = 10;

/// The maximum value of a slot's frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Lock-protected cache contents and eviction history; queue generations distinguish stale records.
struct CacheInner {
    slots: HashMap<CacheKey, CacheSlot>,
    /// The probationary small FIFO queue: one record per enqueue, matched to
    /// its slot by tick. Stale records are skipped on eviction.
    small: VecDeque<QueueRecord>,
    /// The main FIFO queue, reinserting entries that spent a second chance.
    main: VecDeque<QueueRecord>,
    /// Recent small-queue eviction history, retained until FIFO aging even
    /// when a key is admitted again. The set and FIFO contain the same keys.
    ghost_set: HashSet<CacheKey>,
    ghost_order: VecDeque<CacheKey>,
    queue_tick: u64,
    small_bytes: u64,
    main_bytes: u64,
}

/// The current body and eviction state for a key; its generation identifies the live queue record.
struct CacheSlot {
    body: Arc<CachedBody>,
    frequency: AtomicU8,
    queue: QueueKind,
    queue_tick: u64,
}

/// Distinguishes probationary entries from entries admitted to the main eviction queue.
#[derive(Clone, Copy, Eq, PartialEq)]
enum QueueKind {
    Small,
    Main,
}

/// An enqueue generation; older records for a replaced or requeued slot are ignored.
struct QueueRecord {
    key: CacheKey,
    tick: u64,
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` of decoded bodies.
    ///
    /// A zero capacity disables caching: every body is oversized and skipped.
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            inner: RwLock::new(CacheInner {
                slots: HashMap::new(),
                small: VecDeque::new(),
                main: VecDeque::new(),
                ghost_set: HashSet::new(),
                ghost_order: VecDeque::new(),
                queue_tick: 0,
                small_bytes: 0,
                main_bytes: 0,
            }),
        }
    }

    /// Returns the configured byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Looks up a body for the snapshot-visible Header epoch.
    ///
    /// An equal epoch is a hit. A cached older epoch is stale: it is evicted
    /// and reported as a miss. A cached newer epoch means the caller holds a
    /// historical snapshot: it misses without evicting the newer entry.
    #[must_use]
    pub(crate) fn lookup(&self, key: &CacheKey, epoch: u64) -> Option<Arc<CachedBody>> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stale = match inner.slots.get(key) {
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
            Some(slot) => slot.body.epoch < epoch,
            None => false,
        };
        drop(inner);
        if !stale {
            metrics::cache_lookup(key.kind, CacheLookupResult::Miss);
            return None;
        }
        self.evict_older(key, epoch);
        None
    }

    /// Rechecks a stale observation after switching from the read to write lock.
    fn evict_older(&self, key: &CacheKey, epoch: u64) {
        let mut inner = self.write();
        // A fill can replace the slot while acquiring the write lock. Never
        // evict a body that is now equal to or newer than this snapshot.
        let stale = inner
            .slots
            .get(key)
            .is_some_and(|slot| slot.body.epoch < epoch);
        let evicted = if stale { inner.remove(key) } else { None };
        let remaining_bytes = inner.small_bytes + inner.main_bytes;
        drop(inner);
        // Drop the evicted body outside the lock.
        drop(evicted);
        let result = if stale {
            CacheLookupResult::StaleMiss
        } else {
            CacheLookupResult::Miss
        };
        metrics::cache_lookup(key.kind, result);
        if stale {
            metrics::cache_bytes(remaining_bytes);
        }
    }

    /// Publishes a decoded body.
    ///
    /// A body larger than the capacity is skipped. An existing entry with a
    /// strictly newer epoch is never downgraded by a racing fill; an equal or
    /// newer epoch replaces it. A complete graph body retains its projections
    /// against a racing projections-only fill at the same epoch. Installation
    /// evicts until the cache is within
    /// its byte capacity.
    pub(crate) fn install(&self, key: CacheKey, body: Arc<CachedBody>) {
        let kind = key.kind;
        if body.bytes > self.capacity_bytes {
            metrics::cache_install(kind, CacheInstallResult::SkippedOversized);
            return;
        }
        let small_capacity_bytes = self.capacity_bytes / SMALL_QUEUE_DIVISOR;
        let mut evicted = Vec::new();
        let total_bytes;
        {
            let mut inner = self.write();
            if let Some(existing) = inner.slots.get(&key) {
                if existing.body.epoch > body.epoch
                    || (existing.body.epoch == body.epoch
                        && matches!(&existing.body.entries, BodyEntries::InternalGraph(_))
                        && matches!(&body.entries, BodyEntries::Internal(_)))
                {
                    drop(inner);
                    metrics::cache_install(kind, CacheInstallResult::SkippedStale);
                    return;
                }
                evicted.extend(inner.remove(&key));
            }
            inner.insert(key, body, small_capacity_bytes);
            inner.evict_within_capacity(self.capacity_bytes, small_capacity_bytes, &mut evicted);
            inner.compact_queues();
            total_bytes = inner.small_bytes + inner.main_bytes;
        }
        // Drop evicted bodies outside the lock.
        drop(evicted);
        metrics::cache_install(kind, CacheInstallResult::Installed);
        metrics::cache_bytes(total_bytes);
    }

    /// Returns the number of cached bodies.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.write().slots.len()
    }

    /// Returns the accounted bytes of all cached bodies.
    #[cfg(test)]
    fn total_bytes(&self) -> u64 {
        let inner = self.write();
        inner.small_bytes + inner.main_bytes
    }

    /// Serializes installation and eviction of cache contents.
    fn write(&self) -> RwLockWriteGuard<'_, CacheInner> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl CacheInner {
    fn next_queue_tick(&mut self) -> u64 {
        if self.queue_tick == u64::MAX {
            // Renumber: rebuild both queues so every live slot keeps exactly
            // one matching record and ticks stay unique within the new
            // numbering.
            self.small.clear();
            self.main.clear();
            self.queue_tick = 0;
            for (key, slot) in &mut self.slots {
                self.queue_tick += 1;
                let tick = self.queue_tick;
                slot.queue_tick = tick;
                let record = QueueRecord {
                    key: key.clone(),
                    tick,
                };
                match slot.queue {
                    QueueKind::Small => self.small.push_back(record),
                    QueueKind::Main => self.main.push_back(record),
                }
            }
        }
        self.queue_tick += 1;
        self.queue_tick
    }

    /// Admits a body to the small or main queue and updates byte accounting for any replaced slot.
    fn insert(&mut self, key: CacheKey, body: Arc<CachedBody>, small_capacity_bytes: u64) {
        // Ghost hits and bodies too large for the small queue enter the main
        // queue directly; everything else starts in the small queue.
        let queue = if self.ghost_set.contains(&key) || body.bytes > small_capacity_bytes {
            QueueKind::Main
        } else {
            QueueKind::Small
        };
        let tick = self.next_queue_tick();
        let bytes = body.bytes;
        let record = QueueRecord {
            key: key.clone(),
            tick,
        };
        match queue {
            QueueKind::Small => {
                self.small_bytes += bytes;
                self.small.push_back(record);
            }
            QueueKind::Main => {
                self.main_bytes += bytes;
                self.main.push_back(record);
            }
        }
        self.slots.insert(
            key,
            CacheSlot {
                body,
                frequency: AtomicU8::new(0),
                queue,
                queue_tick: tick,
            },
        );
    }

    fn remove(&mut self, key: &CacheKey) -> Option<Arc<CachedBody>> {
        let slot = self.slots.remove(key)?;
        match slot.queue {
            QueueKind::Small => self.small_bytes -= slot.body.bytes,
            QueueKind::Main => self.main_bytes -= slot.body.bytes,
        }
        Some(slot.body)
    }

    /// Pops the oldest live record of one queue, skipping stale records.
    fn pop_live(&mut self, queue: QueueKind) -> Option<CacheKey> {
        let records = match queue {
            QueueKind::Small => &mut self.small,
            QueueKind::Main => &mut self.main,
        };
        while let Some(record) = records.pop_front() {
            let live = self
                .slots
                .get(&record.key)
                .is_some_and(|slot| slot.queue == queue && slot.queue_tick == record.tick);
            if live {
                return Some(record.key);
            }
        }
        None
    }

    /// Evicts until the cache is within capacity, collecting evicted bodies
    /// for the caller to drop outside the lock.
    fn evict_within_capacity(
        &mut self,
        capacity_bytes: u64,
        small_capacity_bytes: u64,
        evicted: &mut Vec<Arc<CachedBody>>,
    ) {
        while self.small_bytes + self.main_bytes > capacity_bytes {
            let key = if self.small_bytes > small_capacity_bytes {
                self.pop_live(QueueKind::Small)
            } else {
                None
            };
            // Every live slot has a queue record, and excess bytes imply a
            // live slot. Missing records would violate cache bookkeeping.
            let key = key
                .or_else(|| self.pop_live(QueueKind::Main))
                .or_else(|| self.pop_live(QueueKind::Small))
                .expect("an over-capacity cache has a live eviction record");
            self.evict_front(key, evicted);
        }
    }

    /// Advances a live queue record: unreferenced bodies leave; referenced
    /// bodies enter the main queue, graduating or spending a second chance.
    /// The key comes from pop_live under the same exclusive cache lock.
    fn evict_front(&mut self, key: CacheKey, evicted: &mut Vec<Arc<CachedBody>>) {
        let slot = self.slots.get_mut(&key).expect("a live record has a slot");
        let queue = slot.queue;
        if *slot.frequency.get_mut() == 0 {
            evicted.push(self.remove(&key).expect("a live record has a slot"));
            if queue == QueueKind::Small {
                self.ghost_insert(key);
            }
            return;
        }
        let tick = self.next_queue_tick();
        let slot = self.slots.get_mut(&key).expect("a live record has a slot");
        match queue {
            QueueKind::Small => {
                *slot.frequency.get_mut() = 0;
                slot.queue = QueueKind::Main;
                self.small_bytes -= slot.body.bytes;
                self.main_bytes += slot.body.bytes;
            }
            QueueKind::Main => {
                *slot.frequency.get_mut() -= 1;
            }
        }
        slot.queue_tick = tick;
        self.main.push_back(QueueRecord { key, tick });
    }

    /// Remembers a key evicted from the small queue, bounded relative to the
    /// live cache so the ghost queue cannot grow without limit.
    fn ghost_insert(&mut self, key: CacheKey) {
        if self.ghost_set.insert(key.clone()) {
            self.ghost_order.push_back(key);
        }
        let limit = self.slots.len().saturating_mul(2).saturating_add(1_024);
        while self.ghost_set.len() > limit {
            let front = self
                .ghost_order
                .pop_front()
                .expect("the ghost set and FIFO contain the same keys");
            self.ghost_set.remove(&front);
        }
    }

    /// Rebuilds both queues when stale records dominate them.
    fn compact_queues(&mut self) {
        if self.small.len() + self.main.len()
            <= self.slots.len().saturating_mul(2).saturating_add(64)
        {
            return;
        }
        let mut small_records = Vec::with_capacity(self.slots.len());
        let mut main_records = Vec::with_capacity(self.slots.len());
        for (key, slot) in &self.slots {
            let record = QueueRecord {
                key: key.clone(),
                tick: slot.queue_tick,
            };
            match slot.queue {
                QueueKind::Small => small_records.push(record),
                QueueKind::Main => main_records.push(record),
            }
        }
        small_records.sort_by_key(|record| record.tick);
        main_records.sort_by_key(|record| record.tick);
        self.small = small_records.into_iter().collect();
        self.main = main_records.into_iter().collect();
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

/// Cold-read state is boxed so warm batches retain only small cache handles.
pub(super) struct BodyScan {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    first_page: Option<LogicalScanPage>,
}

impl BodyRead {
    /// Validates the cache epoch before choosing a snapshot body scan.
    pub(super) fn start(
        cache: &PartitionCache,
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
    ) -> Result<Self> {
        let kind = PartitionKind::from_level(request.header.level());
        let key = CacheKey::new(
            manifest.logical_index_id(),
            request.tree_key.clone(),
            request.partition,
            kind,
        );
        if let Some(body) = cache.lookup(&key, request.header.cache_epoch()) {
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
            key,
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

/// Incremental decoder shared by single-body scans and lockstep multi-miss batches.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    leaf_entries: Vec<CachedLeafEntry>,
    codes: Vec<i8>,
    child_entries: Vec<ChildEntry>,
    bytes: u64,
}

impl BodyDecoder {
    fn new(scan: BodyScan, dimension: usize) -> Self {
        let kind = scan.key.kind;
        // Do not trust an unchecked Header to request an unbounded allocation.
        // Multi-page bodies grow only as actual validated entries arrive.
        let initial_items = (scan.header.entry_count() as usize).min(BODY_SCAN_LIMITS.item_limit);
        let leaf_entries = if kind == PartitionKind::Leaf {
            Vec::with_capacity(initial_items)
        } else {
            Vec::new()
        };
        let codes = if kind == PartitionKind::Leaf {
            Vec::with_capacity(initial_items * dimension)
        } else {
            Vec::new()
        };
        let child_entries = if kind == PartitionKind::Internal {
            Vec::with_capacity(initial_items)
        } else {
            Vec::new()
        };
        let bytes = size_of::<CachedBody>() as u64
            + if kind == PartitionKind::Internal {
                64
            } else {
                0
            };
        Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            leaf_entries,
            codes,
            child_entries,
            bytes,
        }
    }

    fn push_page(&mut self, page: LogicalScanPage, dimension: usize) -> Result<()> {
        let kind = self.key.kind;
        self.cursor = page.next_cursor().cloned();
        self.done = self.cursor.is_none();
        for item in page.into_items() {
            if self.leaf_entries.len() + self.child_entries.len()
                >= self.header.entry_count() as usize
            {
                return Err(Error::new(ErrorKind::Corruption));
            }
            match (kind, item.into_value()) {
                (PartitionKind::Leaf, PersistentValue::LeafEntry(entry)) => {
                    let entry = CachedLeafEntry::from_leaf(entry, dimension, &mut self.codes);
                    self.bytes = self.bytes.saturating_add(leaf_entry_bytes(&entry));
                    self.leaf_entries.push(entry);
                }
                (PartitionKind::Internal, PersistentValue::ChildEntry(entry)) => {
                    self.bytes = self.bytes.saturating_add(child_entry_bytes(&entry));
                    self.child_entries.push(entry);
                }
                _ => return Err(Error::new(ErrorKind::Corruption)),
            }
        }
        Ok(())
    }

    fn finish_entries(mut self) -> Result<(CacheKey, u64, BodyEntries, u64)> {
        let entry_count = self.leaf_entries.len() + self.child_entries.len();
        if entry_count != self.header.entry_count() as usize {
            return Err(Error::new(ErrorKind::Corruption));
        }

        // Expanded components belong to the body, not to individual entries.
        self.bytes = self.bytes.saturating_add(self.codes.len() as u64);
        let kind = self.key.kind;
        if kind == PartitionKind::Leaf {
            self.bytes = self.bytes.saturating_add(16); // Shared entry array reference counts.
        }
        let entries = match kind {
            PartitionKind::Leaf => BodyEntries::Leaf {
                entries: self.leaf_entries.into(),
                codes: self.codes.into_boxed_slice(),
            },
            PartitionKind::Internal => BodyEntries::Internal(self.child_entries.into()),
        };
        Ok((self.key, self.header.cache_epoch(), entries, self.bytes))
    }
}

impl BodyScan {
    /// Decodes unpublished data. The caller owns validation and cache publication.
    async fn read<T: crate::storage::LogicalReader>(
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
                    txn.scan(&decoder.range, decoder.cursor.as_ref(), BODY_SCAN_LIMITS)
                        .await?
                }
            };
            decoder.push_page(page, dimension)?;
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
                txn.scan(&decoder.range, decoder.cursor.as_ref(), BODY_SCAN_LIMITS)
                    .await?,
            ]
        } else {
            let legs: Vec<_> = active
                .iter()
                .map(|&idx| (&decoders[idx].range, decoders[idx].cursor.as_ref()))
                .collect();
            txn.batch_scan(&legs, BODY_SCAN_LIMITS).await?
        };
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut next_active = Vec::new();
        for (&idx, page) in active.iter().zip(pages) {
            decoders[idx].push_page(page, dimension)?;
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
        vec![txn.scan(legs[0].0, None, BODY_SCAN_LIMITS).await?]
    } else {
        txn.batch_scan(&legs, BODY_SCAN_LIMITS).await?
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

/// The accounted decoded size of one Child Entry: the envelope, the Child
/// Partition Key, and the full-f32 centroid.
fn child_entry_bytes(entry: &ChildEntry) -> u64 {
    let centroid = entry.centroid().len() as u64 * size_of::<f32>() as u64;
    (size_of::<ChildEntry>() as u64 + 32).saturating_add(centroid)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;

    use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, Metric, Result};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, LogicalKey, TreeKey};
    use crate::storage::test_support::{MockReadTxn, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, LeafEntry, PartitionHeader, PartitionState,
        PersistentValue, ValueCodec, expect_header,
    };

    use super::super::rabitq::RaBitQ7;
    use super::{
        BodyEntries, CacheKey, CachedBody, CachedLeafEntry, PartitionCache, PartitionKind,
        child_entry_bytes, leaf_entry_bytes, load_body,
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
        let mut bytes = size_of::<CachedBody>() as u64;
        for entry in &entries {
            bytes += child_entry_bytes(entry);
        }
        Arc::new(CachedBody {
            epoch,
            bytes,
            entries: BodyEntries::Internal(entries.into()),
        })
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
        let limit = inner.slots.len().saturating_mul(2).saturating_add(1_024);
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
    fn a_cached_older_epoch_misses_and_is_evicted() {
        let cache = PartitionCache::new(1 << 20);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(5, &[b"a"]));

        assert!(cache.lookup(&key, 6).is_none());
        // The stale entry was evicted, so its own epoch misses too.
        assert!(cache.lookup(&key, 5).is_none());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);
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
    }

    #[test]
    fn zero_capacity_disables_caching() {
        // Even an empty body is oversized for a zero-capacity cache.
        let cache = PartitionCache::new(0);
        let key = key(1, PartitionKind::Leaf);
        cache.install(key.clone(), cached_leaf_body(1, &[]));
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(&key, 1).is_none());
    }

    #[test]
    fn queue_compaction_preserves_eviction_order_after_replacements() {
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
    }

    #[test]
    fn queue_generation_rollover_preserves_live_bodies_and_capacity() {
        for capacity in [3, 10] {
            // Exercise rollover during both insertion and a second chance.
            for tick in [u64::MAX, u64::MAX - 1] {
                let body = cached_leaf_body(1, &[]);
                let cache = PartitionCache::new(capacity * body.bytes);
                for partition in 1..=capacity {
                    cache.install(key(partition, PartitionKind::Leaf), Arc::clone(&body));
                }
                // Old generations must not survive rollover as live records.
                for _ in 0..3 {
                    cache.install(key(2, PartitionKind::Leaf), Arc::clone(&body));
                }
                assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
                cache.write().queue_tick = tick;
                cache.install(key(capacity + 1, PartitionKind::Leaf), Arc::clone(&body));
                assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
                assert_eq!(cache.len(), capacity as usize);
                assert_eq!(cache.total_bytes(), cache.capacity_bytes());
                // Subsequent compaction must still retain every live body.
                for _ in 0..200 {
                    cache.install(key(1, PartitionKind::Leaf), Arc::clone(&body));
                }
                assert!(cache.lookup(&key(1, PartitionKind::Leaf), 1).is_some());
                assert_eq!(cache.len(), capacity as usize);
                assert_eq!(cache.total_bytes(), cache.capacity_bytes());
            }
        }
    }

    #[test]
    fn total_bytes_stay_within_capacity_under_churn() {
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
    async fn an_epoch_bump_forces_a_reload_and_evicts_the_stale_body() {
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

        // The stale epoch-11 entry was evicted by the first lookup at epoch 12.
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 11).is_none());
        assert!(cache.lookup(&key(1, PartitionKind::Leaf), 12).is_some());
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn internal_bodies_decode_child_entries() {
        let manifest = manifest();
        let cache = PartitionCache::new(1 << 20);
        let mut data = BTreeMap::new();
        let (key, value) = header_item(&manifest, 1, 2, 2, 7);
        data.insert(key, value);
        for child in [2, 3] {
            let (key, value) = child_item(&manifest, 1, child);
            data.insert(key, value);
        }

        let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
            .await
            .expect("load");
        match body.entries() {
            BodyEntries::Internal(entries) => {
                let children: Vec<u64> = entries.iter().map(|entry| entry.child().get()).collect();
                assert_eq!(children, vec![2, 3]);
            }
            BodyEntries::Leaf { .. } | BodyEntries::InternalGraph(_) => {
                panic!("expected an internal body")
            }
        }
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

    #[test]
    fn stale_observation_does_not_evict_a_concurrent_fill() {
        for filled_epoch in [6, 7] {
            let cache = PartitionCache::new(1 << 20);
            let key = key(1, PartitionKind::Leaf);
            cache.install(key.clone(), cached_leaf_body(5, &[b"old"]));
            // A lookup for epoch 6 observed epoch 5 under its read lock.
            // A fill wins the write lock before that lookup's stale cleanup.
            cache.install(key.clone(), cached_leaf_body(filled_epoch, &[b"new"]));
            cache.evict_older(&key, 6);
            assert_eq!(
                leaf_ids(&cache.lookup(&key, filled_epoch).unwrap()),
                vec![Bytes::from_static(b"new")]
            );
        }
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
