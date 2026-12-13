//! Byte-bounded tiered partition cache for [`super::PartitionCache`].
//!
//! Three independent typed [`ShardedClock`] tiers share one `capacity_bytes`
//! budget under strict eviction priority (`Internal` > `Leaf` > `Record`):
//! - **Internal tier** (`N = 1`): internal routing bodies and HNSW graphs. A
//!   single shard eliminates per-shard bin skew and oversized rejection for
//!   multi-MiB roots/L2 nodes, returns older cached epochs on `StaleMiss` for
//!   `ChildDelta` catch-up, and preserves same-epoch `InternalGraph` entries.
//! - **Leaf tier** (`N = 16`): decoded `LeafBody` entries with read-only
//!   presence probes (`has_leaf_batch`) for cold-leaf pipelining.
//! - **Record tier** (`N = 16` + [`RecordDoorkeeper`]): validated canonical
//!   `f32` rerank vectors using only residual capacity left after `Internal`
//!   and `Leaf`, gated lock-free before decoding so 1-hit rerank misses avoid
//!   heap allocations and shard write locks.
//!
//! Lock ordering: at most one shard lock is ever held at a time, and evicted
//! payloads are always dropped outside every lock.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use bytes::Bytes;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{LogicalIndexId, PartitionKey};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;

use super::clock::{ClockSlot, ShardedClock, SlotItem, SlotKey, for_each_shard_group, shard_index};
use super::internal::{BodyEntries, CachedBody};

/// Number of cache-line-aligned shards for `Leaf`, `Record`, and `LeafCenter` tiers.
pub(super) const NUM_SHARDS: usize = 16;

/// Bounded immutable `LeafCenter` cache limits derived from `capacity_bytes`
/// (`0` disables caching; otherwise `capacity_bytes / 16` clamped to
/// `[16 KiB, 16 MiB]` and never exceeding `capacity_bytes`).
const LEAF_CENTER_MIN_BYTES: u64 = 16 * 1024;
const LEAF_CENTER_MAX_BYTES: u64 = 16 * 1024 * 1024;
const LEAF_CENTER_CAPACITY_DIVISOR: u64 = 16;

/// Doorkeeper bitset bounds (`512 B` min, `512 KiB` max per generation, `1 MiB` total).
const DOORKEEPER_MIN_BITS: usize = 4_096;
const DOORKEEPER_MAX_BITS: usize = 4_194_304;
const DOORKEEPER_BYTES_PER_BIT: u64 = 128;
const DOORKEEPER_FILL_DIVISOR: usize = 8;

/// Cached entry kind derived from Header level or metadata role.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum PartitionKind {
    /// A level-one partition holding Leaf Entries.
    Leaf = 0,
    /// A partition above level one holding Child Entries (or an attached graph).
    Internal = 1,
    /// Validated canonical `f32` vector for one `VectorRecord` belonging to a leaf epoch.
    Record = 2,
}

impl PartitionKind {
    /// All [`PartitionKind`] variants in discriminant order.
    pub(crate) const ALL: [Self; 3] = [Self::Leaf, Self::Internal, Self::Record];

    /// Derives the body kind from the snapshot Header level; leaves are level one.
    #[must_use]
    pub(crate) const fn from_level(level: u32) -> Self {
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
    /// Creates a borrowed cache key for a partition body without cloning `tree_key`.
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

    /// Creates a borrowed cache key for a leaf record vector.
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
        CacheKey::new(self.index, self.tree_key.clone(), self.partition, self.kind)
    }

    #[inline]
    fn as_body_key(self) -> BodyKeyRef<'a> {
        (self.index, self.tree_key.as_bytes(), self.partition)
    }

    #[inline]
    fn as_record_key(self) -> RecordKeyRef<'a> {
        (
            self.index,
            self.tree_key.as_bytes(),
            self.partition,
            self.record_id,
        )
    }
}

/// Owned identity of one cached partition body.
#[derive(Clone, Eq, PartialEq)]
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

    #[cfg(test)]
    #[must_use]
    pub(crate) fn as_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef::new(self.index, &self.tree_key, self.partition, self.kind)
    }

    #[inline]
    pub(super) const fn index(&self) -> LogicalIndexId {
        self.index
    }

    #[inline]
    pub(super) const fn kind(&self) -> PartitionKind {
        self.kind
    }

    #[inline]
    pub(super) const fn tree_key(&self) -> &TreeKey {
        &self.tree_key
    }

    #[inline]
    pub(super) const fn partition(&self) -> PartitionKey {
        self.partition
    }
}

/// One snapshot-validated canonical `f32` vector from a leaf, ready for batch
/// installation into [`PartitionCache`].
pub(crate) struct CachedRecordInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_key: TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) record_id: Bytes,
    pub(crate) epoch: u64,
    pub(crate) vector: Arc<[f32]>,
}

type BodyKeyRef<'a> = (LogicalIndexId, &'a [u8], PartitionKey);
type RecordKeyRef<'a> = (LogicalIndexId, &'a [u8], PartitionKey, &'a [u8]);

/// Compact owned partition-body key; empty `tree_key` allocates zero heap bytes.
struct BodyKey {
    index: LogicalIndexId,
    partition: PartitionKey,
    tree_key: Box<[u8]>,
}

impl BodyKey {
    fn from_parts(index: LogicalIndexId, tree_key: &[u8], partition: PartitionKey) -> Self {
        Self {
            index,
            partition,
            tree_key: if tree_key.is_empty() {
                Box::default()
            } else {
                Box::from(tree_key)
            },
        }
    }
}

impl SlotKey for BodyKey {
    type Ref<'a> = BodyKeyRef<'a>;

    #[inline]
    fn hash_ref((index, tree_key, partition): Self::Ref<'_>) -> u64 {
        hash_key(index, tree_key, partition, None)
    }

    #[inline]
    fn as_ref(&self) -> Self::Ref<'_> {
        (self.index, &self.tree_key, self.partition)
    }

    #[inline]
    fn matches(&self, (index, tree_key, partition): Self::Ref<'_>) -> bool {
        self.partition == partition && self.index == index && self.tree_key.as_ref() == tree_key
    }
}

/// Compact owned record-vector key packing `[tree_key || record_id]` in one allocation.
struct RecordKey {
    index: LogicalIndexId,
    partition: PartitionKey,
    key_bytes: Box<[u8]>,
    tree_key_len: u16,
}

impl RecordKey {
    fn from_parts(
        index: LogicalIndexId,
        tree_key: &[u8],
        partition: PartitionKey,
        record_id: &[u8],
    ) -> Option<Self> {
        let tree_key_len = u16::try_from(tree_key.len()).ok()?;
        let key_bytes = match (tree_key, record_id) {
            ([], []) => Box::default(),
            (only, []) | ([], only) => Box::from(only),
            _ => [tree_key, record_id].concat().into_boxed_slice(),
        };
        Some(Self {
            index,
            partition,
            key_bytes,
            tree_key_len,
        })
    }
}

impl SlotKey for RecordKey {
    type Ref<'a> = RecordKeyRef<'a>;

    #[inline]
    fn hash_ref((index, tree_key, partition, record_id): Self::Ref<'_>) -> u64 {
        hash_key(index, tree_key, partition, Some(record_id))
    }

    #[inline]
    fn as_ref(&self) -> Self::Ref<'_> {
        let split = usize::from(self.tree_key_len);
        (
            self.index,
            &self.key_bytes[..split],
            self.partition,
            &self.key_bytes[split..],
        )
    }

    #[inline]
    fn matches(&self, (index, tree_key, partition, record_id): Self::Ref<'_>) -> bool {
        let split = usize::from(self.tree_key_len);
        self.partition == partition
            && self.index == index
            && &self.key_bytes[..split] == tree_key
            && &self.key_bytes[split..] == record_id
    }
}

const _: () = {
    assert!(crate::storage::keys::MAX_TREE_KEY_BYTES <= u16::MAX as usize);
    assert!(size_of::<ClockSlot<BodyKey, Arc<CachedBody>>>() <= 72);
    assert!(size_of::<ClockSlot<RecordKey, Arc<[f32]>>>() <= 88);
};

/// Fast stack-buffered XXH3-64 hash over cache key components, length-prefixing
/// `tree_key` for record keys so variable-length `(tree_key, record_id)` pairs
/// never collide.
#[inline]
fn hash_key(
    index: LogicalIndexId,
    tree_key: &[u8],
    partition: PartitionKey,
    record_id: Option<&[u8]>,
) -> u64 {
    let mut buf = [0_u8; 64];
    buf[..8].copy_from_slice(&index.get().to_le_bytes());
    buf[8..16].copy_from_slice(&partition.get().to_le_bytes());
    let Some(record_id) = record_id else {
        if tree_key.is_empty() {
            return xxh3_64(&buf[..16]);
        }
        let total = 16_usize.saturating_add(tree_key.len());
        if total <= buf.len() {
            buf[16..total].copy_from_slice(tree_key);
            return xxh3_64(&buf[..total]);
        }
        let mut hasher = Xxh3::new();
        hasher.update(&buf[..16]);
        hasher.update(tree_key);
        return hasher.digest();
    };
    buf[16..20].copy_from_slice(&(tree_key.len() as u32).to_le_bytes());
    let total = 20_usize
        .saturating_add(tree_key.len())
        .saturating_add(record_id.len());
    if total <= buf.len() {
        let id_start = 20 + tree_key.len();
        buf[20..id_start].copy_from_slice(tree_key);
        buf[id_start..total].copy_from_slice(record_id);
        xxh3_64(&buf[..total])
    } else {
        let mut hasher = Xxh3::new();
        hasher.update(&buf[..20]);
        hasher.update(tree_key);
        hasher.update(record_id);
        hasher.digest()
    }
}

/// Accounted byte footprint of one cached partition body entry.
#[inline]
pub(crate) const fn body_entry_bytes(tree_key_bytes: usize, body_bytes: u64) -> u64 {
    (size_of::<ClockSlot<BodyKey, Arc<CachedBody>>>() as u64)
        .saturating_add(tree_key_bytes as u64)
        .saturating_add(body_bytes)
}

/// Accounted byte footprint of one cached canonical `f32` record vector entry.
#[must_use]
pub(crate) const fn record_entry_bytes(
    tree_key_bytes: usize,
    record_id_bytes: usize,
    dimension: usize,
) -> u64 {
    (size_of::<ClockSlot<RecordKey, Arc<[f32]>>>() as u64)
        .saturating_add(tree_key_bytes as u64)
        .saturating_add(record_id_bytes as u64)
        .saturating_add(16)
        .saturating_add((dimension as u64).saturating_mul(size_of::<f32>() as u64))
}

/// Accounted byte footprint of one cached immutable `LeafCenter` entry.
#[inline]
const fn leaf_center_entry_bytes(tree_key_bytes: usize, center_heap_bytes: usize) -> u64 {
    (size_of::<ClockSlot<BodyKey, Arc<LeafCenter>>>() as u64)
        .saturating_add(tree_key_bytes as u64)
        .saturating_add(size_of::<LeafCenter>() as u64)
        .saturating_add(center_heap_bytes as u64)
}

/// Lock-free two-generation Bloom doorkeeper gating `PartitionKind::Record`
/// admission once the cache reaches capacity.
struct RecordDoorkeeper {
    gens: [Box<[AtomicU64]>; 2],
    bit_mask: usize,
    reset_threshold: usize,
    active: AtomicUsize,
    inserts: AtomicUsize,
    rotating: AtomicBool,
}

impl RecordDoorkeeper {
    fn new(capacity_bytes: u64) -> Self {
        if capacity_bytes == 0 {
            return Self {
                gens: [Box::new([]), Box::new([])],
                bit_mask: 0,
                reset_threshold: 0,
                active: AtomicUsize::new(0),
                inserts: AtomicUsize::new(0),
                rotating: AtomicBool::new(false),
            };
        }
        let target_bits = (capacity_bytes / DOORKEEPER_BYTES_PER_BIT)
            .clamp(DOORKEEPER_MIN_BITS as u64, DOORKEEPER_MAX_BITS as u64)
            as usize;
        let num_bits = target_bits.next_power_of_two().min(DOORKEEPER_MAX_BITS);
        let alloc_gen = || {
            (0..num_bits / 64)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        };
        Self {
            gens: [alloc_gen(), alloc_gen()],
            bit_mask: num_bits - 1,
            reset_threshold: (num_bits / DOORKEEPER_FILL_DIVISOR).max(1),
            active: AtomicUsize::new(0),
            inserts: AtomicUsize::new(0),
            rotating: AtomicBool::new(false),
        }
    }

    #[inline]
    fn check_and_mark(&self, hash: u64) -> bool {
        if self.gens[0].is_empty() {
            return false;
        }
        let cur = self.active.load(Ordering::Acquire) & 1;
        let b1 = (hash as usize) & self.bit_mask;
        let b2 = ((hash >> 32) as usize) & self.bit_mask;
        let (w1, m1) = (b1 >> 6, 1_u64 << (b1 & 63));
        let (w2, m2) = (b2 >> 6, 1_u64 << (b2 & 63));

        let active_gen = &self.gens[cur];
        let a1 = active_gen[w1].load(Ordering::Relaxed);
        let a2 = active_gen[w2].load(Ordering::Relaxed);
        if (a1 & m1) != 0 && (a2 & m2) != 0 {
            return true;
        }
        let prev_gen = &self.gens[cur ^ 1];
        let seen_in_prev = (prev_gen[w1].load(Ordering::Relaxed) & m1) != 0
            && (prev_gen[w2].load(Ordering::Relaxed) & m2) != 0;
        if (a1 & m1) == 0 {
            active_gen[w1].fetch_or(m1, Ordering::Relaxed);
        }
        if (a2 & m2) == 0 {
            active_gen[w2].fetch_or(m2, Ordering::Relaxed);
        }
        if self
            .inserts
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
            >= self.reset_threshold
        {
            self.try_rotate(cur);
        }
        seen_in_prev
    }

    #[cold]
    fn try_rotate(&self, expected_cur: usize) {
        if self
            .rotating
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let cur = self.active.load(Ordering::Acquire) & 1;
        if cur == expected_cur && self.inserts.load(Ordering::Relaxed) >= self.reset_threshold {
            let next = cur ^ 1;
            for word in &self.gens[next] {
                word.store(0, Ordering::Relaxed);
            }
            self.inserts.store(0, Ordering::Relaxed);
            self.active.store(next, Ordering::Release);
        }
        self.rotating.store(false, Ordering::Release);
    }
}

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

/// Prevents a racing projections-only fill or older graph epoch from downgrading
/// an already cached same-epoch `InternalGraph`.
#[inline]
fn reject_same_epoch_internal(existing: &Arc<CachedBody>, incoming: &Arc<CachedBody>) -> bool {
    match (existing.entries(), incoming.entries()) {
        (BodyEntries::InternalGraph(_), BodyEntries::Internal { .. }) => true,
        (BodyEntries::InternalGraph(old_g), BodyEntries::InternalGraph(new_g)) => {
            old_g.graph_epoch() > new_g.graph_epoch()
        }
        _ => false,
    }
}

type BodySlotItem = Option<SlotItem<BodyKey, Arc<CachedBody>>>;

/// Byte-bounded, runtime-owned shared cache of decoded partition search bodies
/// and canonical record vectors split into independent `Internal` (1-shard),
/// `Leaf` (16-shard), and `Record` (16-shard + doorkeeper) tiers sharing one
/// dynamic `capacity_bytes` budget.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    leaf_center_capacity_bytes: u64,
    internal: ShardedClock<BodyKey, Arc<CachedBody>, 1>,
    leaves: ShardedClock<BodyKey, Arc<CachedBody>, NUM_SHARDS>,
    records: ShardedClock<RecordKey, Arc<[f32]>, NUM_SHARDS>,
    leaf_centers: ShardedClock<BodyKey, Arc<LeafCenter>, NUM_SHARDS>,
    doorkeeper: RecordDoorkeeper,
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` across all tiers combined.
    /// Zero disables caching (lookups and installs skip locking and hashing).
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        let leaf_center_capacity_bytes = if capacity_bytes == 0 {
            0
        } else {
            (capacity_bytes / LEAF_CENTER_CAPACITY_DIVISOR)
                .clamp(LEAF_CENTER_MIN_BYTES, LEAF_CENTER_MAX_BYTES)
                .min(capacity_bytes)
        };
        Self {
            capacity_bytes,
            leaf_center_capacity_bytes,
            internal: ShardedClock::new(),
            leaves: ShardedClock::new(),
            records: ShardedClock::new(),
            leaf_centers: ShardedClock::new(),
            doorkeeper: RecordDoorkeeper::new(capacity_bytes),
        }
    }

    /// Returns the configured global byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[inline]
    fn non_record_bytes(&self) -> u64 {
        self.internal
            .used_bytes()
            .saturating_add(self.leaves.used_bytes())
    }

    #[inline]
    fn current_total_bytes(&self) -> u64 {
        self.non_record_bytes()
            .saturating_add(self.records.used_bytes())
    }

    /// Reports which `(tree_key, partition)` pairs currently have a cached
    /// `Leaf` entry without mutating frequency counters or emitting metrics.
    #[must_use]
    pub(crate) fn has_leaf_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey)],
    ) -> Vec<bool> {
        if requests.is_empty() || self.capacity_bytes == 0 {
            return vec![false; requests.len()];
        }
        self.leaves.has_batch(requests.len(), |i| {
            let (tree_key, partition) = requests[i];
            (index, tree_key.as_bytes(), partition)
        })
    }

    /// Looks up one immutable `LeafCenter`, checking the dedicated bounded
    /// center cache first and falling back to any resident `LeafBody` (even
    /// stale-epoch, because a leaf's center never changes until retirement).
    #[must_use]
    pub(crate) fn lookup_leaf_center(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        partition: PartitionKey,
    ) -> Option<Arc<LeafCenter>> {
        if self.leaf_center_capacity_bytes == 0 {
            return None;
        }
        let bkey = (index, tree_key.as_bytes(), partition);
        let hash = BodyKey::hash_ref(bkey);
        let shard = shard_index::<NUM_SHARDS>(hash);
        if self.leaf_centers.used_bytes() > 0
            && let Some(center) = self
                .leaf_centers
                .read_shard(shard)
                .lookup_any_epoch(hash, bkey)
        {
            return Some(center);
        }
        if self.leaves.used_bytes() > 0
            && let Some(body) = self.leaves.read_shard(shard).lookup_any_epoch(hash, bkey)
            && let BodyEntries::Leaf { body: leaf } = body.entries()
        {
            return Some(Arc::clone(leaf.center_arc()));
        }
        None
    }

    /// Publishes committed immutable `LeafCenter`s into the bounded center
    /// cache, locking each touched shard at most once.
    ///
    /// Callers must pass only centers read from or committed to durable storage
    /// (never uncommitted speculative writes from an in-flight transaction).
    pub(crate) fn install_leaf_centers(
        &self,
        index: LogicalIndexId,
        items: impl IntoIterator<Item = (TreeKey, PartitionKey, Arc<LeafCenter>)>,
    ) {
        let cap = self.leaf_center_capacity_bytes;
        if cap == 0 {
            return;
        }
        let mut slots = Vec::new();
        for (tree_key, partition, center) in items {
            let bytes = leaf_center_entry_bytes(tree_key.as_bytes().len(), center.heap_bytes());
            if bytes > cap {
                continue;
            }
            let key = BodyKey::from_parts(index, tree_key.as_bytes(), partition);
            slots.push(Some(SlotItem {
                key,
                epoch: 0,
                bytes,
                value: center,
            }));
        }
        if slots.is_empty() {
            return;
        }
        let mut evicted = Vec::new();
        let total = || self.leaf_centers.used_bytes();
        let summary = self.leaf_centers.install_slots(
            &mut slots,
            cap,
            &total,
            &|| true,
            |_, _| true,
            &mut evicted,
        );
        if summary.installed > 0 && total() > cap {
            let defer = (summary.touched_shards == 1).then_some(summary.last_shard);
            if self.leaf_centers.used_bytes() > summary.installed_bytes {
                self.leaf_centers.trim_excess(
                    cap,
                    &total,
                    defer,
                    Some(&summary.protected),
                    &mut evicted,
                );
            }
            self.leaf_centers
                .trim_excess(cap, &total, None, None, &mut evicted);
        }
        drop(evicted);
    }

    /// Evicts cached immutable `LeafCenter`s belonging to a dropped Logical
    /// Index.
    pub(crate) fn evict_index_leaf_centers(&self, index: LogicalIndexId) {
        self.leaf_centers.remove_matching(|key| key.index == index);
    }

    /// Looks up a batch of `Leaf` and/or `Internal` bodies, locking each
    /// touched shard at most once and emitting batched `ktann.cache.lookup`
    /// metrics outside locks.
    ///
    /// Equal epoch is `Hit`; older epoch is `StaleMiss` (returning the stale
    /// body only for `Internal` `ChildDelta` catch-up); newer epoch is `Miss`.
    #[must_use]
    pub(crate) fn lookup_batch<'a>(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (CacheKeyRef<'a>, u64),
    ) -> Vec<Option<Arc<CachedBody>>> {
        if len == 0 {
            return Vec::new();
        }
        let mut out: Vec<Option<Arc<CachedBody>>> = vec![None; len];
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
        if (0..len).all(|i| req_at(i).0.kind == PartitionKind::Internal) {
            self.lookup_internal_indices(0..len, &req_at, &mut out, &mut counts);
        } else {
            let mut internal_indices = Vec::new();
            for_each_shard_group::<NUM_SHARDS, _>(
                len,
                &mut (&mut internal_indices, &mut counts),
                |(internal_indices, counts), i| {
                    let (key, _) = req_at(i);
                    match key.kind {
                        PartitionKind::Leaf => Some(BodyKey::hash_ref(key.as_body_key())),
                        PartitionKind::Internal => {
                            internal_indices.push(i);
                            None
                        }
                        PartitionKind::Record => {
                            counts[PartitionKind::Record.index()]
                                [CacheLookupResult::Miss.index()] += 1;
                            None
                        }
                    }
                },
                |(_, counts), s, group| {
                    let shard = self.leaves.read_shard(s);
                    for (idx, hash) in group {
                        let (key, epoch) = req_at(idx);
                        let (val, result) = shard.lookup(hash, key.as_body_key(), epoch, false);
                        out[idx] = val;
                        counts[PartitionKind::Leaf.index()][result.index()] += 1;
                    }
                },
            );
            if !internal_indices.is_empty() {
                self.lookup_internal_indices(internal_indices, &req_at, &mut out, &mut counts);
            }
        }

        for kind in PartitionKind::ALL {
            for &result in CacheLookupResult::ALL {
                metrics::cache_lookup_batch(kind, result, counts[kind.index()][result.index()]);
            }
        }
        out
    }

    fn lookup_internal_indices<'a>(
        &self,
        indices: impl IntoIterator<Item = usize>,
        req_at: &impl Fn(usize) -> (CacheKeyRef<'a>, u64),
        out: &mut [Option<Arc<CachedBody>>],
        counts: &mut [[u64; CacheLookupResult::ALL.len()]; PartitionKind::ALL.len()],
    ) {
        let shard = self.internal.read_shard(0);
        for idx in indices {
            let (key, epoch) = req_at(idx);
            let bkey = key.as_body_key();
            let (val, result) = shard.lookup(BodyKey::hash_ref(bkey), bkey, epoch, true);
            out[idx] = val;
            counts[PartitionKind::Internal.index()][result.index()] += 1;
        }
    }

    /// Publishes one decoded `Leaf` or `Internal` body without batch-buffer
    /// heap allocation.
    pub(crate) fn install(&self, key: CacheKey, body: Arc<CachedBody>) {
        if self.capacity_bytes == 0 {
            metrics::cache_install_batch(key.kind, CacheInstallResult::SkippedOversized, 1);
            return;
        }
        let epoch = body.epoch();
        let bytes = body_entry_bytes(key.tree_key.as_bytes().len(), body.bytes());
        if bytes > self.capacity_bytes {
            metrics::cache_install_batch(key.kind, CacheInstallResult::SkippedOversized, 1);
            return;
        }
        let bkey = BodyKey::from_parts(key.index, key.tree_key.as_bytes(), key.partition);
        let mut single = [Some(SlotItem {
            key: bkey,
            epoch,
            bytes,
            value: body,
        })];
        match key.kind {
            PartitionKind::Leaf => self.install_body_slices(&mut single, &mut [], [0; 3]),
            PartitionKind::Internal => self.install_body_slices(&mut [], &mut single, [0; 3]),
            PartitionKind::Record => {
                metrics::cache_install_batch(
                    PartitionKind::Record,
                    CacheInstallResult::SkippedStale,
                    1,
                );
            }
        }
    }

    /// Publishes a batch of decoded `Leaf` and/or `Internal` bodies, locking
    /// each touched shard at most once per wave and emitting metrics outside locks.
    pub(crate) fn install_batch(
        &self,
        items: impl IntoIterator<Item = (CacheKey, Arc<CachedBody>), IntoIter: ExactSizeIterator>,
    ) {
        let mut items = items.into_iter();
        match items.len() {
            0 => return,
            1 => {
                if let Some((key, body)) = items.next() {
                    self.install(key, body);
                }
                return;
            }
            _ => {}
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(items.map(|(key, _)| key.kind));
            return;
        }

        let mut oversized = [0_u64; PartitionKind::ALL.len()];
        let mut leaf_items = Vec::new();
        let mut internal_items = Vec::new();
        for (key, body) in items {
            let epoch = body.epoch();
            let bytes = body_entry_bytes(key.tree_key.as_bytes().len(), body.bytes());
            if bytes > self.capacity_bytes {
                oversized[key.kind.index()] += 1;
                continue;
            }
            let bkey = BodyKey::from_parts(key.index, key.tree_key.as_bytes(), key.partition);
            let item = Some(SlotItem {
                key: bkey,
                epoch,
                bytes,
                value: body,
            });
            match key.kind {
                PartitionKind::Leaf => leaf_items.push(item),
                PartitionKind::Internal => internal_items.push(item),
                PartitionKind::Record => {
                    metrics::cache_install_batch(
                        PartitionKind::Record,
                        CacheInstallResult::SkippedStale,
                        1,
                    );
                }
            }
        }
        self.install_body_slices(&mut leaf_items, &mut internal_items, oversized);
    }

    fn install_body_slices(
        &self,
        leaf_items: &mut [BodySlotItem],
        internal_items: &mut [BodySlotItem],
        oversized: [u64; PartitionKind::ALL.len()],
    ) {
        let mut counts = [[0_u64; CacheInstallResult::ALL.len()]; PartitionKind::ALL.len()];
        for kind in PartitionKind::ALL {
            counts[kind.index()][CacheInstallResult::SkippedOversized.index()] =
                oversized[kind.index()];
        }
        let mut evicted_bodies = Vec::new();
        let mut evicted_records = Vec::new();
        let mut any_installed = false;
        let cap = self.capacity_bytes;
        let total = || self.current_total_bytes();

        if !leaf_items.is_empty() {
            let s = self.leaves.install_slots(
                leaf_items,
                cap,
                &total,
                &|| self.records.used_bytes() == 0,
                |_, _| false,
                &mut evicted_bodies,
            );
            counts[PartitionKind::Leaf.index()][CacheInstallResult::Installed.index()] +=
                s.installed;
            counts[PartitionKind::Leaf.index()][CacheInstallResult::SkippedStale.index()] +=
                s.skipped_stale;
            if s.installed > 0 {
                any_installed = true;
                // Strict priority: Record -> unprotected Leaf -> Internal -> protected Leaf.
                self.records
                    .trim_excess(cap, &total, None, None, &mut evicted_records);
                if total() > cap && self.leaves.used_bytes() > s.installed_bytes {
                    let defer = (s.touched_shards == 1).then_some(s.last_shard);
                    self.leaves.trim_excess(
                        cap,
                        &total,
                        defer,
                        Some(&s.protected),
                        &mut evicted_bodies,
                    );
                }
                self.internal
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
                self.leaves
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
            }
        }

        if !internal_items.is_empty() {
            let s = self.internal.install_slots(
                internal_items,
                cap,
                &total,
                &|| self.records.used_bytes() == 0 && self.leaves.used_bytes() == 0,
                reject_same_epoch_internal,
                &mut evicted_bodies,
            );
            counts[PartitionKind::Internal.index()][CacheInstallResult::Installed.index()] +=
                s.installed;
            counts[PartitionKind::Internal.index()][CacheInstallResult::SkippedStale.index()] +=
                s.skipped_stale;
            if s.installed > 0 {
                any_installed = true;
                // Strict priority: Record -> Leaf -> unprotected Internal -> protected Internal.
                self.records
                    .trim_excess(cap, &total, None, None, &mut evicted_records);
                self.leaves
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
                if total() > cap && self.internal.used_bytes() > s.installed_bytes {
                    self.internal.trim_excess(
                        cap,
                        &total,
                        None,
                        Some(&s.protected),
                        &mut evicted_bodies,
                    );
                }
                self.internal
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
            }
        }

        // Drop evicted payloads outside every lock.
        drop(evicted_records);
        drop(evicted_bodies);

        for kind in PartitionKind::ALL {
            for &result in CacheInstallResult::ALL {
                metrics::cache_install_batch(kind, result, counts[kind.index()][result.index()]);
            }
        }
        if any_installed {
            metrics::cache_bytes(self.current_total_bytes());
        }
    }

    /// Looks up a batch of epoch-validated canonical `f32` `VectorRecord`
    /// vectors, bypassing hashing and shard locks when no records are resident.
    #[must_use]
    pub(crate) fn lookup_record_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, &[u8], u64)],
    ) -> Vec<Option<Arc<[f32]>>> {
        if requests.is_empty() {
            return Vec::new();
        }
        if self.capacity_bytes == 0 || self.records.used_bytes() == 0 {
            metrics::cache_lookup_batch(
                PartitionKind::Record,
                CacheLookupResult::Miss,
                requests.len() as u64,
            );
            return vec![None; requests.len()];
        }
        let mut out: Vec<Option<Arc<[f32]>>> = vec![None; requests.len()];
        let mut counts = [0_u64; CacheLookupResult::ALL.len()];
        let key_at = |i: usize| {
            let (tree_key, partition, record_id, _) = requests[i];
            (index, tree_key.as_bytes(), partition, record_id)
        };
        for_each_shard_group::<NUM_SHARDS, _>(
            requests.len(),
            &mut counts,
            |_, i| Some(RecordKey::hash_ref(key_at(i))),
            |counts, s, group| {
                let shard = self.records.read_shard(s);
                for (idx, hash) in group {
                    let (val, result) = shard.lookup(hash, key_at(idx), requests[idx].3, false);
                    out[idx] = val;
                    counts[result.index()] += 1;
                }
            },
        );
        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Record, result, counts[result.index()]);
        }
        out
    }

    /// Lock-free pre-decode admission gate for one `PartitionKind::Record` miss.
    ///
    /// Rejects immediately when `Internal` + `Leaf` leave no residual capacity;
    /// otherwise admits on 1st touch while free space remains and requires a
    /// 2nd doorkeeper touch once full.
    #[inline]
    pub(crate) fn should_admit_record(
        &self,
        key: CacheKeyRef<'_>,
        estimated_bytes: u64,
        pending_bytes: u64,
    ) -> bool {
        if self.capacity_bytes == 0 || estimated_bytes > self.capacity_bytes {
            return false;
        }
        let non_record = self.non_record_bytes();
        if non_record.saturating_add(estimated_bytes) > self.capacity_bytes {
            return false;
        }
        let seen = self
            .doorkeeper
            .check_and_mark(RecordKey::hash_ref(key.as_record_key()));
        seen || non_record
            .saturating_add(self.records.used_bytes())
            .saturating_add(pending_bytes)
            .saturating_add(estimated_bytes)
            <= self.capacity_bytes
    }

    /// Publishes a batch of `Record` entries already admitted through
    /// [`Self::should_admit_record`], evicting strictly within `Record`.
    pub(crate) fn install_admitted_record_batch(&self, items: Vec<CachedRecordInstall>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(std::iter::repeat_n(PartitionKind::Record, items.len()));
            return;
        }

        let (mut oversized, mut stale) = (0_u64, 0_u64);
        let non_record = self.non_record_bytes();
        let mut slots = Vec::with_capacity(items.len());
        for item in items {
            let bytes = record_entry_bytes(
                item.tree_key.as_bytes().len(),
                item.record_id.len(),
                item.vector.len(),
            );
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            if non_record.saturating_add(bytes) > self.capacity_bytes {
                continue;
            }
            let Some(key) = RecordKey::from_parts(
                item.index,
                item.tree_key.as_bytes(),
                item.partition,
                item.record_id.as_ref(),
            ) else {
                stale += 1;
                continue;
            };
            slots.push(Some(SlotItem {
                key,
                epoch: item.epoch,
                bytes,
                value: item.vector,
            }));
        }

        let mut evicted = Vec::new();
        let cap = self.capacity_bytes;
        let total = || self.current_total_bytes();
        let s = self.records.install_slots(
            &mut slots,
            cap,
            &total,
            &|| true,
            |_, _| false,
            &mut evicted,
        );
        if s.installed > 0 && total() > cap {
            let defer = (s.touched_shards == 1).then_some(s.last_shard);
            if self.records.used_bytes() > s.installed_bytes {
                self.records
                    .trim_excess(cap, &total, defer, Some(&s.protected), &mut evicted);
            }
            // Lift protection rather than ever evicting higher-priority tiers.
            self.records
                .trim_excess(cap, &total, None, None, &mut evicted);
        }
        drop(evicted);

        metrics::cache_install_batch(
            PartitionKind::Record,
            CacheInstallResult::Installed,
            s.installed,
        );
        metrics::cache_install_batch(
            PartitionKind::Record,
            CacheInstallResult::SkippedStale,
            stale.saturating_add(s.skipped_stale),
        );
        metrics::cache_install_batch(
            PartitionKind::Record,
            CacheInstallResult::SkippedOversized,
            oversized,
        );
        if s.installed > 0 {
            metrics::cache_bytes(self.current_total_bytes());
        }
    }

    /// Publishes a batch of record vectors gated through [`Self::should_admit_record`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "rerank calls should_admit_record before decoding and install_admitted_record_batch after"
        )
    )]
    pub(crate) fn install_record_batch(&self, items: Vec<CachedRecordInstall>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(std::iter::repeat_n(PartitionKind::Record, items.len()));
            return;
        }
        let mut pending_bytes = 0_u64;
        let mut admitted = Vec::with_capacity(items.len());
        let mut oversized = 0_u64;
        for item in items {
            let bytes = record_entry_bytes(
                item.tree_key.as_bytes().len(),
                item.record_id.len(),
                item.vector.len(),
            );
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            let key = CacheKeyRef::record(
                item.index,
                &item.tree_key,
                item.partition,
                item.record_id.as_ref(),
            );
            if self.should_admit_record(key, bytes, pending_bytes) {
                pending_bytes = pending_bytes.saturating_add(bytes);
                admitted.push(item);
            }
        }
        if oversized > 0 {
            metrics::cache_install_batch(
                PartitionKind::Record,
                CacheInstallResult::SkippedOversized,
                oversized,
            );
        }
        if !admitted.is_empty() {
            self.install_admitted_record_batch(admitted);
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.internal.len() + self.leaves.len() + self.records.len()
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> u64 {
        self.current_total_bytes()
    }

    #[cfg(test)]
    pub(super) fn write_lock_acquisitions(&self) -> usize {
        self.internal.write_lock_count()
            + self.leaves.write_lock_count()
            + self.records.write_lock_count()
    }

    #[cfg(test)]
    pub(super) fn reset_write_lock_acquisitions(&self) {
        self.internal.reset_write_lock_count();
        self.leaves.reset_write_lock_count();
        self.records.reset_write_lock_count();
    }

    #[cfg(test)]
    pub(super) fn slot_capacity_stats(&self) -> (usize, usize) {
        let (il, ic) = self.internal.slot_stats();
        let (ll, lc) = self.leaves.slot_stats();
        let (rl, rc) = self.records.slot_stats();
        (il + ll + rl, ic + lc + rc)
    }

    #[cfg(test)]
    pub(super) fn leaf_center_len(&self) -> usize {
        self.leaf_centers.len()
    }

    #[cfg(test)]
    pub(super) fn leaf_center_bytes(&self) -> u64 {
        self.leaf_centers.used_bytes()
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        self.internal.assert_invariants();
        self.leaves.assert_invariants();
        self.records.assert_invariants();
        self.leaf_centers.assert_invariants();
        assert!(self.current_total_bytes() <= self.capacity_bytes);
        assert!(self.leaf_centers.used_bytes() <= self.leaf_center_capacity_bytes);
    }
}
