//! Byte-bounded tiered partition cache for [`super::PartitionCache`].
//!
//! Three independent typed 16-shard [`ShardedClock`] body/record tiers share
//! one global `capacity_bytes` budget under strict eviction priority
//! (`Internal` > `Leaf` > `Record`):
//! - **Internal tier** (`N = 16`): `(level, Arc<InternalBody>)` routing bodies
//!   without outer wrapper indirection, enforcing global `capacity_bytes`
//!   across shards and returning older cached epochs on `StaleMiss` for
//!   `ChildDelta` catch-up. Bodies left unread while the lower tiers turn over
//!   age out, so dead ones cannot hold capacity.
//! - **Leaf tier** (`N = 16`): `Arc<LeafBody>` entries with any-epoch peeks
//!   (`peek_leaf_batch`) for cold-leaf pipelining and single-lookup warm-wave
//!   reuse (`resolve_leaf_batch_with_peeked`).
//! - **Record tier** (`N = 16` + [`RecordDoorkeeper`]): validated canonical
//!   little-endian `f32`/`f16` rerank vectors (`Arc<[u8]>`) with exact `f64`
//!   norms using only residual capacity left after `Internal` and `Leaf`, gated
//!   lock-free before decoding so 1-hit rerank misses avoid heap allocations
//!   and shard write locks.
//!
//! Three metadata tiers use independent clamped budgets (no global-tier
//! eviction cascades or cross-tier atomic checks):
//! - **LeafCenter tier** (`N = 16`, `(capacity_bytes / 16).clamp(16 KiB, 16 MiB).min(capacity_bytes)`,
//!   disabled when `capacity_bytes == 0`): immutable per-leaf encoding centers
//!   installed on post-commit write misses and split starts/drains, falling
//!   back to resident `LeafBody` centers on lookup.
//! - **Root hint tier** (`N = 16`): advisory `(LogicalIndexId, TreeKey) ->
//!   (TreeId, root)` hints. Readers validate a hint with `Header.is_root()` in
//!   their own snapshot and record what they observe; the latest observation
//!   wins because root Partition Keys come from per-Runtime `KeyPool` chunks
//!   and are not ordered across Runtimes.
//! - **Tree Key binding tier** (`N = 16`): exact `TreeId -> TreeKey` bindings
//!   read from immutable `TreeReverse`, so maintenance resolves a tree's root
//!   with one `TreeManifest` read.
//!
//! Lock ordering: at most one shard lock is ever held at a time, and evicted
//! payloads are always dropped outside every lock.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use xxhash_rust::xxh3::{Xxh3, xxh3_64, xxh3_64_with_seed};

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;
use crate::storage::values::PartitionHeader;

use super::clock::{ClockSlot, ShardedClock, SlotItem, SlotKey, for_each_shard_group, shard_index};
use super::flight::{
    Claim, FlightFollower, FlightKey, FlightLeader, FlightValue, InternalSingleflight,
};
use super::internal::{CachedInternal, InternalBody, internal_matches_header};
use super::leaf::LeafBody;

/// Number of cache-line-aligned shards across all cache tiers.
pub(super) const NUM_SHARDS: usize = 16;

/// `Leaf` and `Record` turnover between two aging passes over the `Internal`
/// tier: `capacity_bytes * INTERNAL_AGING_CAPACITIES`, but at least
/// `INTERNAL_AGING_MIN_BYTES`.
///
/// An evicted live body was unread for at least one interval and costs one
/// reload. `Internal` never exceeds `capacity_bytes`, so the multiple bounds
/// those reloads to `1 / 16` of the bytes the lower tiers already reload. The
/// minimum keeps an interval at a hundred or so searches: one search alone can
/// turn over about 10 MiB of leaves, several times a small cache.
const INTERNAL_AGING_CAPACITIES: u64 = 16;
const INTERNAL_AGING_MIN_BYTES: u64 = 1024 * 1024 * 1024;

/// Bounded immutable `LeafCenter` cache limits derived from `capacity_bytes`
/// (`0` disables caching; otherwise `capacity_bytes / 16` clamped to
/// `[16 KiB, 16 MiB]` and never exceeding `capacity_bytes`).
const LEAF_CENTER_MIN_BYTES: u64 = 16 * 1024;
const LEAF_CENTER_MAX_BYTES: u64 = 16 * 1024 * 1024;
const LEAF_CENTER_CAPACITY_DIVISOR: u64 = 16;

/// Root hint and Tree Key binding tier budgets: `capacity_bytes / divisor`
/// clamped to `[min, max]`. They keep their minimum even when `capacity_bytes`
/// is zero, because without them every keyed operation pays an extra round
/// trip. Every cached keyed tree needs a root hint, so that tier gets the
/// larger share.
const ROOT_HINT_MIN_BYTES: u64 = 1024 * 1024;
const ROOT_HINT_MAX_BYTES: u64 = 64 * 1024 * 1024;
const ROOT_HINT_CAPACITY_DIVISOR: u64 = 16;
const TREE_KEY_BINDING_MIN_BYTES: u64 = 64 * 1024;
const TREE_KEY_BINDING_MAX_BYTES: u64 = 4 * 1024 * 1024;
const TREE_KEY_BINDING_CAPACITY_DIVISOR: u64 = 64;

const fn tier_capacity(capacity: u64, divisor: u64, min: u64, max: u64) -> u64 {
    let share = capacity / divisor;
    if share < min {
        min
    } else if share > max {
        max
    } else {
        share
    }
}

/// A tree's `(TreeId, root)` as last observed.
type RootHint = (TreeId, PartitionKey);

/// Owned root-hint key; lookups borrow `(index, tree_key bytes)`.
struct RootHintKey {
    index: LogicalIndexId,
    tree_key: Box<[u8]>,
}

impl SlotKey for RootHintKey {
    type Ref<'a> = (LogicalIndexId, &'a [u8]);

    #[inline]
    fn hash_ref((index, tree_key): Self::Ref<'_>) -> u64 {
        xxh3_64_with_seed(tree_key, index.get())
    }

    #[inline]
    fn as_ref(&self) -> Self::Ref<'_> {
        (self.index, &self.tree_key)
    }

    #[inline]
    fn matches(&self, (index, tree_key): Self::Ref<'_>) -> bool {
        self.index == index && *self.tree_key == *tree_key
    }
}

/// Tree Key binding key `(index, tree_id)`.
#[derive(Clone, Copy)]
struct TreeIdKey {
    index: LogicalIndexId,
    tree_id: TreeId,
}

impl SlotKey for TreeIdKey {
    type Ref<'a> = Self;

    #[inline]
    fn hash_ref(key: Self) -> u64 {
        let mut buf = [0_u8; 16];
        buf[..8].copy_from_slice(&key.index.get().to_le_bytes());
        buf[8..].copy_from_slice(&key.tree_id.get().to_le_bytes());
        xxh3_64(&buf)
    }

    #[inline]
    fn as_ref(&self) -> Self {
        *self
    }

    #[inline]
    fn matches(&self, key: Self) -> bool {
        self.index == key.index && self.tree_id == key.tree_id
    }
}

/// Pre-evicts `tier` to make room for `slots`, installs them at `frequency = 1`,
/// and runs one post-trim pass to stay bounded under concurrency.
fn install_latest<K: SlotKey, V: Clone, const N: usize>(
    tier: &ShardedClock<K, V, N>,
    capacity: u64,
    slots: &mut [Option<SlotItem<K, V>>],
    reject_same_epoch: fn(&V, &V) -> bool,
) {
    let mut batch_bytes = 0_u64;
    for slot in slots.iter_mut() {
        match slot.as_ref() {
            Some(item) if item.bytes > capacity => *slot = None,
            Some(item) => batch_bytes = batch_bytes.saturating_add(item.bytes),
            None => {}
        }
    }
    if batch_bytes == 0 {
        return;
    }
    let mut evicted = Vec::new();
    let total = || tier.used_bytes();
    tier.trim_excess(capacity.saturating_sub(batch_bytes), &total, &mut evicted);
    let summary = tier.install_slots(slots, reject_same_epoch, &mut evicted);
    if summary.installed > 0 {
        tier.trim_excess(capacity, &total, &mut evicted);
    }
    drop(evicted);
}

/// One epoch-0 slot for [`install_latest`].
fn latest_slot<K, V>(key: K, bytes: u64, value: V) -> Option<SlotItem<K, V>> {
    Some(SlotItem {
        key,
        epoch: 0,
        bytes,
        value,
    })
}

/// Doorkeeper bitset bounds (`512 B` min, `512 KiB` max per generation, `1 MiB` total).
const DOORKEEPER_MIN_BITS: usize = 4_096;
const DOORKEEPER_MAX_BITS: usize = 4_194_304;
const DOORKEEPER_BYTES_PER_BIT: u64 = 128;
const DOORKEEPER_FILL_DIVISOR: usize = 8;

/// Cache tier of one entry, indexing per-tier accounting and metric labels.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum PartitionKind {
    /// A level-one partition holding Leaf Entries.
    Leaf = 0,
    /// A partition above level one holding Child Entries.
    Internal = 1,
    /// Validated canonical vector bytes (`f32` or `f16`) for one `VectorRecord` belonging to a leaf epoch.
    Record = 2,
}

impl PartitionKind {
    /// All [`PartitionKind`] variants in discriminant order.
    pub(crate) const ALL: [Self; 3] = [Self::Leaf, Self::Internal, Self::Record];

    /// Returns the dense ordinal of this variant in [`Self::ALL`].
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// Maximum Record ID length stored inline inside [`RecordKey`] without a
/// separate heap allocation (covers 8-byte integer IDs and 16-byte UUIDs).
pub(crate) const INLINE_RECORD_ID_MAX: usize = 16;

/// Compact owned Record ID stored inline for short IDs (`<= 16` bytes) and
/// heap-boxed for longer IDs.
pub(crate) enum RecordIdKey {
    Inline {
        len: u8,
        bytes: [u8; INLINE_RECORD_ID_MAX],
    },
    Heap(Box<[u8]>),
}

impl RecordIdKey {
    /// Copies `id` inline when `id.len() <= INLINE_RECORD_ID_MAX` (zero heap
    /// allocation) and boxes longer IDs.
    #[inline]
    pub(crate) fn from_slice(id: &[u8]) -> Self {
        if id.len() <= INLINE_RECORD_ID_MAX {
            let mut bytes = [0_u8; INLINE_RECORD_ID_MAX];
            bytes[..id.len()].copy_from_slice(id);
            Self::Inline {
                len: id.len() as u8,
                bytes,
            }
        } else {
            Self::Heap(Box::from(id))
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, bytes } => &bytes[..usize::from(*len)],
            Self::Heap(boxed) => boxed,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(boxed) => boxed.len(),
        }
    }
}

/// Snapshot-validated canonical vector bytes (`f32` or `f16` according to the
/// owning index's `VectorPrecision`) cached under [`PartitionKind::Record`],
/// paired with its exact fixed eight-chain `f64` Euclidean norm for Cosine
/// indexes (`0.0` for non-Cosine indexes).
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct CachedRecord {
    vector: Arc<[u8]>,
    norm: f64,
}

impl CachedRecord {
    /// Wraps validated canonical little-endian vector bytes and their exact
    /// `f64` norm.
    ///
    /// Cosine indexes must supply the validated positive finite norm from
    /// `ExactQuery::distance_le_bytes_with_norm`; non-Cosine indexes pass `0.0`.
    #[inline]
    pub(crate) fn new(vector: Arc<[u8]>, norm: f64) -> Self {
        Self { vector, norm }
    }

    /// Returns the validated canonical little-endian vector bytes.
    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.vector
    }

    /// Returns the cached exact eight-chain `f64` Euclidean norm (positive
    /// finite for Cosine entries; `0.0` for non-Cosine indexes).
    #[inline]
    pub(crate) const fn norm(&self) -> f64 {
        self.norm
    }

    /// Returns the cached vector payload length in bytes.
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.vector.len()
    }
}

/// One snapshot-validated canonical record vector from a leaf, ready for batch
/// installation into [`PartitionCache`].
pub(crate) struct CachedRecordInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_id: TreeId,
    pub(crate) partition: PartitionKey,
    pub(crate) record_id: RecordIdKey,
    pub(crate) epoch: u64,
    pub(crate) record: CachedRecord,
}

type BodyKeyRef = (LogicalIndexId, TreeId, PartitionKey);

/// Borrowed `(index, tree_id, partition, record_id)` identity of one cached
/// record vector.
pub(crate) type RecordKeyRef<'a> = (LogicalIndexId, TreeId, PartitionKey, &'a [u8]);

/// Fixed-size inline partition-body key (24 bytes, zero heap allocation).
#[derive(Clone, Copy, Eq, PartialEq)]
struct BodyKey {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
}

impl BodyKey {
    const fn from_parts(index: LogicalIndexId, tree_id: TreeId, partition: PartitionKey) -> Self {
        Self {
            index,
            tree_id,
            partition,
        }
    }
}

impl SlotKey for BodyKey {
    type Ref<'a> = BodyKeyRef;

    #[inline]
    fn hash_ref((index, tree_id, partition): Self::Ref<'_>) -> u64 {
        hash_key(index, tree_id, partition, None)
    }

    #[inline]
    fn as_ref(&self) -> Self::Ref<'_> {
        (self.index, self.tree_id, self.partition)
    }

    #[inline]
    fn matches(&self, (index, tree_id, partition): Self::Ref<'_>) -> bool {
        self.partition == partition && self.tree_id == tree_id && self.index == index
    }
}

/// Compact owned record-vector key storing fixed tree/partition IDs plus an
/// inline-optimized `record_id` (`<= 16` bytes inline with zero heap chase).
struct RecordKey {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    record_id: RecordIdKey,
}

impl RecordKey {
    fn from_parts(
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        record_id: RecordIdKey,
    ) -> Self {
        Self {
            index,
            tree_id,
            partition,
            record_id,
        }
    }
}

impl SlotKey for RecordKey {
    type Ref<'a> = RecordKeyRef<'a>;

    #[inline]
    fn hash_ref((index, tree_id, partition, record_id): Self::Ref<'_>) -> u64 {
        hash_key(index, tree_id, partition, Some(record_id))
    }

    #[inline]
    fn as_ref(&self) -> Self::Ref<'_> {
        (
            self.index,
            self.tree_id,
            self.partition,
            self.record_id.as_slice(),
        )
    }

    #[inline]
    fn matches(&self, (index, tree_id, partition, record_id): Self::Ref<'_>) -> bool {
        self.partition == partition
            && self.tree_id == tree_id
            && self.index == index
            && self.record_id.as_slice() == record_id
    }
}

const _: () = {
    assert!(size_of::<BodyKey>() == 24);
    assert!(size_of::<RecordIdKey>() <= 24);
    assert!(size_of::<CachedRecord>() <= 24);
    assert!(size_of::<ClockSlot<BodyKey, Arc<LeafBody>>>() <= 64);
    assert!(size_of::<ClockSlot<BodyKey, (u32, Arc<InternalBody>)>>() <= 72);
    assert!(size_of::<ClockSlot<RecordKey, CachedRecord>>() <= 104);
};

/// Fast stack-buffered XXH3-64 hash over fixed-size cache key components plus
/// optional terminal `record_id`.
#[inline]
fn hash_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    record_id: Option<&[u8]>,
) -> u64 {
    let mut buf = [0_u8; 64];
    buf[..8].copy_from_slice(&index.get().to_le_bytes());
    buf[8..16].copy_from_slice(&tree_id.get().to_le_bytes());
    buf[16..24].copy_from_slice(&partition.get().to_le_bytes());
    let Some(record_id) = record_id else {
        return xxh3_64(&buf[..24]);
    };
    let total = 24_usize.saturating_add(record_id.len());
    if total <= buf.len() {
        buf[24..total].copy_from_slice(record_id);
        xxh3_64(&buf[..total])
    } else {
        let mut hasher = Xxh3::new();
        hasher.update(&buf[..24]);
        hasher.update(record_id);
        hasher.digest()
    }
}

/// Accounted byte footprint of one cached [`LeafBody`] entry.
#[inline]
pub(crate) fn leaf_entry_bytes(body: &LeafBody) -> u64 {
    (size_of::<ClockSlot<BodyKey, Arc<LeafBody>>>() as u64)
        .saturating_add((2 * size_of::<usize>()) as u64)
        .saturating_add(body.heap_bytes())
}

/// Accounted byte footprint of one cached [`InternalBody`] entry.
#[inline]
pub(crate) fn internal_entry_bytes(body: &InternalBody) -> u64 {
    (size_of::<ClockSlot<BodyKey, (u32, Arc<InternalBody>)>>() as u64)
        .saturating_add((2 * size_of::<usize>()) as u64)
        .saturating_add(body.heap_bytes() as u64)
}

/// Accounted byte footprint of one cached canonical record vector entry.
///
/// Short Record IDs (`<= INLINE_RECORD_ID_MAX`) live inline inside
/// [`RecordKey`]; only longer IDs allocate an external `Box<[u8]>`.
#[must_use]
pub(crate) const fn record_entry_bytes(record_id_bytes: usize, vector_bytes: usize) -> u64 {
    let heap_id_bytes = if record_id_bytes <= INLINE_RECORD_ID_MAX {
        0
    } else {
        record_id_bytes as u64
    };
    (size_of::<ClockSlot<RecordKey, CachedRecord>>() as u64)
        .saturating_add(heap_id_bytes)
        // `Arc<[u8]>` control header (strong + weak reference counts).
        .saturating_add((2 * size_of::<usize>()) as u64)
        .saturating_add(vector_bytes as u64)
}

/// Accounted byte footprint of one root hint entry.
const fn root_hint_entry_bytes(tree_key_len: usize) -> u64 {
    (size_of::<ClockSlot<RootHintKey, RootHint>>() as u64).saturating_add(tree_key_len as u64)
}

/// Accounted byte footprint of one Tree Key binding entry.
const fn tree_key_entry_bytes(tree_key_len: usize) -> u64 {
    (size_of::<ClockSlot<TreeIdKey, TreeKey>>() as u64).saturating_add(tree_key_len as u64)
}

/// Accounted byte footprint of one cached immutable `LeafCenter` entry.
#[inline]
pub(super) const fn leaf_center_entry_bytes(center_heap_bytes: usize) -> u64 {
    (size_of::<ClockSlot<BodyKey, Arc<LeafCenter>>>() as u64)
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

/// Outcome of claiming committed `InternalBody` singleflight on [`PartitionCache`].
pub(super) enum InternalFlightClaim<'a> {
    /// Another leader already installed the exact validated body in cache.
    Resolved(FlightValue),
    /// This caller owns loading and publishing the body.
    Leader(FlightLeader<'a>),
    /// Another task is already loading the exact same `(index, tree, partition, epoch)`.
    Follower(FlightFollower),
    /// Caller opted out of leading (`allow_lead == false`) and no leader is active.
    Private,
}

/// Global byte-budgeted tier selector for unified table-driven eviction.
#[derive(Clone, Copy)]
enum GlobalTier {
    Record,
    Leaf,
    Internal,
}

/// Byte-bounded, runtime-owned shared cache of decoded partition search bodies,
/// canonical record vectors, and independent metadata tiers (`LeafCenter`,
/// `RootHint`, `TreeKey`).
///
/// The three global tiers — `Internal` (16-shard), `Leaf` (16-shard), and
/// `Record` (16-shard + doorkeeper) — share one dynamic `capacity_bytes`
/// budget (`Internal + Leaf + Record <= capacity_bytes`).
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    internal: ShardedClock<BodyKey, (u32, Arc<InternalBody>), NUM_SHARDS>,
    leaves: ShardedClock<BodyKey, Arc<LeafBody>, NUM_SHARDS>,
    records: ShardedClock<RecordKey, CachedRecord, NUM_SHARDS>,
    /// `Leaf` and `Record` bytes evicted or refused since the last `Internal`
    /// aging pass (see [`Self::note_turnover`]).
    turnover_bytes: AtomicU64,
    /// Last byte total published to the process-global `ktann.cache.bytes`
    /// additive gauge; synchronized on install/evict and subtracted on drop so
    /// multiple `Runtime` instances in one process compose without overwriting.
    published_bytes: Mutex<u64>,
    leaf_center_capacity_bytes: u64,
    leaf_centers: ShardedClock<BodyKey, Arc<LeafCenter>, NUM_SHARDS>,
    root_hint_capacity_bytes: u64,
    root_hints: ShardedClock<RootHintKey, RootHint, NUM_SHARDS>,
    tree_key_capacity_bytes: u64,
    tree_keys: ShardedClock<TreeIdKey, TreeKey, NUM_SHARDS>,
    doorkeeper: RecordDoorkeeper,
    internal_flights: InternalSingleflight,
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` across the `Internal`,
    /// `Leaf`, and `Record` tiers; zero disables those tiers and `LeafCenter`
    /// (lookups and installs skip locking and hashing). `LeafCenter`, root
    /// hint, and Tree Key binding tiers have independent clamped budgets.
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        let leaf_center_capacity_bytes = if capacity_bytes == 0 {
            0
        } else {
            tier_capacity(
                capacity_bytes,
                LEAF_CENTER_CAPACITY_DIVISOR,
                LEAF_CENTER_MIN_BYTES,
                LEAF_CENTER_MAX_BYTES,
            )
            .min(capacity_bytes)
        };
        Self {
            capacity_bytes,
            internal: ShardedClock::new(),
            leaves: ShardedClock::new(),
            records: ShardedClock::new(),
            turnover_bytes: AtomicU64::new(0),
            published_bytes: Mutex::new(0),
            leaf_center_capacity_bytes,
            leaf_centers: ShardedClock::new(),
            root_hint_capacity_bytes: tier_capacity(
                capacity_bytes,
                ROOT_HINT_CAPACITY_DIVISOR,
                ROOT_HINT_MIN_BYTES,
                ROOT_HINT_MAX_BYTES,
            ),
            root_hints: ShardedClock::new(),
            tree_key_capacity_bytes: tier_capacity(
                capacity_bytes,
                TREE_KEY_BINDING_CAPACITY_DIVISOR,
                TREE_KEY_BINDING_MIN_BYTES,
                TREE_KEY_BINDING_MAX_BYTES,
            ),
            tree_keys: ShardedClock::new(),
            doorkeeper: RecordDoorkeeper::new(capacity_bytes),
            internal_flights: InternalSingleflight::new(),
        }
    }

    /// Evicts from `order` in priority order until `current_total_bytes() <= target_bytes`
    /// (or every tier in `order` is empty), dropping evicted payloads outside all locks.
    fn evict_to_budget(&self, target_bytes: u64, order: &[GlobalTier]) {
        if self.current_total_bytes() <= target_bytes {
            return;
        }
        let total = || self.current_total_bytes();
        let mut evicted_records = Vec::new();
        let mut evicted_leaves = Vec::new();
        let mut evicted_internal = Vec::new();
        let mut turnover = 0_u64;
        for &tier in order {
            if total() <= target_bytes {
                break;
            }
            match tier {
                GlobalTier::Record => {
                    turnover +=
                        self.records
                            .trim_excess(target_bytes, &total, &mut evicted_records);
                }
                GlobalTier::Leaf => {
                    turnover += self
                        .leaves
                        .trim_excess(target_bytes, &total, &mut evicted_leaves);
                }
                GlobalTier::Internal => {
                    self.internal
                        .trim_excess(target_bytes, &total, &mut evicted_internal);
                }
            }
        }
        drop(evicted_records);
        drop(evicted_leaves);
        drop(evicted_internal);
        self.note_turnover(turnover);
    }

    /// Charges `bytes` of `Leaf` or `Record` entries that capacity pressure
    /// evicted or refused, and ages the `Internal` tier once per
    /// [`INTERNAL_AGING_CAPACITIES`] interval of them.
    ///
    /// `Internal` outranks both lower tiers, so a body nobody reads again (a
    /// retired partition, or a dropped index) would otherwise hold capacity
    /// until restart. Aging evicts such bodies while every body read between
    /// passes keeps strict priority. Measuring idleness in turnover needs no
    /// clock and no work on a hit, and stops when nothing presses on capacity.
    fn note_turnover(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let interval = self
            .capacity_bytes
            .saturating_mul(INTERNAL_AGING_CAPACITIES)
            .max(INTERNAL_AGING_MIN_BYTES);
        let before = self.turnover_bytes.fetch_add(bytes, Ordering::Relaxed);
        // Only the caller that crosses the interval runs the pass.
        if before < interval && before.saturating_add(bytes) >= interval {
            self.turnover_bytes.store(0, Ordering::Relaxed);
            if self.internal.evict_idle() > 0 {
                self.sync_cache_bytes_metric();
            }
        }
    }

    /// Installs `slots` into one global-budgeted `tier`, pre-evicting along
    /// `pre_order` to `capacity_bytes - batch_bytes`, inserting at
    /// `frequency = 1`, post-trimming along `post_order`, and emitting
    /// `ktann.cache.install` + `ktann.cache.bytes` metrics outside every lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "unifies pre-evict, shard-batched install, post-trim, and metrics across global tiers"
    )]
    fn install_global_slots<K: SlotKey, V: Clone>(
        &self,
        kind: PartitionKind,
        tier: &ShardedClock<K, V, NUM_SHARDS>,
        slots: &mut [Option<SlotItem<K, V>>],
        batch_bytes: u64,
        oversized: u64,
        pre_order: &[GlobalTier],
        post_order: &[GlobalTier],
    ) {
        let mut evicted = Vec::new();
        let (installed, skipped_stale) = if slots.is_empty() {
            (0, 0)
        } else {
            self.evict_to_budget(self.capacity_bytes.saturating_sub(batch_bytes), pre_order);
            let s = tier.install_slots(slots, |_, _| false, &mut evicted);
            drop(evicted);
            if s.installed > 0 {
                self.evict_to_budget(self.capacity_bytes, post_order);
            }
            (s.installed, s.skipped_stale)
        };
        metrics::cache_install_batch(kind, CacheInstallResult::Installed, installed);
        metrics::cache_install_batch(kind, CacheInstallResult::SkippedStale, skipped_stale);
        metrics::cache_install_batch(kind, CacheInstallResult::SkippedOversized, oversized);
        if !slots.is_empty() {
            self.sync_cache_bytes_metric();
        }
    }

    /// Publishes the exact delta between `self.current_total_bytes()` and this
    /// cache's last published contribution to the process-global
    /// `ktann.cache.bytes` gauge.
    fn sync_cache_bytes_metric(&self) {
        let mut published = self
            .published_bytes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let current = self.current_total_bytes();
        if current != *published {
            metrics::cache_bytes_delta(current, *published);
            *published = current;
        }
    }

    /// Claims singleflight participation for one committed `InternalBody` miss
    /// without double-probing the `Internal` shard lock on uncontended misses.
    pub(super) fn claim_internal(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        header: PartitionHeader,
        allow_lead: bool,
    ) -> InternalFlightClaim<'_> {
        if self.capacity_bytes == 0 {
            return InternalFlightClaim::Private;
        }
        let flight_key = FlightKey::new(index, tree_id, partition, header.cache_epoch());
        if !allow_lead {
            if let Some(follower) = self.internal_flights.follow(flight_key) {
                return InternalFlightClaim::Follower(follower);
            }
            if let Some(value) = self.probe_internal_exact(index, tree_id, partition, header) {
                return InternalFlightClaim::Resolved(value);
            }
            return InternalFlightClaim::Private;
        }
        match self.internal_flights.claim(flight_key) {
            Claim::Follower(follower) => InternalFlightClaim::Follower(follower),
            Claim::Leader(leader) => {
                if let Some(value) = self.probe_internal_exact(index, tree_id, partition, header) {
                    leader.complete(value.clone());
                    return InternalFlightClaim::Resolved(value);
                }
                InternalFlightClaim::Leader(leader)
            }
        }
    }

    /// Silently probes whether `Internal` already caches an exact validated
    /// body matching `header`, without emitting lookup metrics.
    pub(super) fn probe_internal_exact(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        header: PartitionHeader,
    ) -> Option<FlightValue> {
        if self.capacity_bytes == 0 || self.internal.used_bytes() == 0 {
            return None;
        }
        let bkey = (index, tree_id, partition);
        let hash = BodyKey::hash_ref(bkey);
        let (entry, _) = self
            .internal
            .read_shard(shard_index::<NUM_SHARDS>(hash))
            .lookup(hash, bkey, header.cache_epoch());
        entry.filter(|(level, body)| internal_matches_header(*level, body, header))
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

    /// Peeks each `(tree_id, partition)` pair for a resident `Leaf` body at any
    /// epoch without emitting `ktann.cache.lookup` metrics, eagerly bumping the
    /// 2-bit Clock frequency of resident slots so warm hits avoid a second
    /// shard lock in [`Self::resolve_leaf_batch_with_peeked`].
    #[must_use]
    pub(crate) fn peek_leaf_batch(
        &self,
        index: LogicalIndexId,
        len: usize,
        req_at: impl Fn(usize) -> (TreeId, PartitionKey),
    ) -> Vec<Option<(u64, Arc<LeafBody>)>> {
        if len == 0 || self.capacity_bytes == 0 {
            return vec![None; len];
        }
        self.leaves.peek_batch_with_epoch(len, |i| {
            let (tree_id, partition) = req_at(i);
            (index, tree_id, partition)
        })
    }

    /// Looks up one immutable `LeafCenter`, checking the dedicated bounded
    /// center cache first and falling back to any resident `LeafBody` (even
    /// stale-epoch, because a leaf's center never changes until retirement).
    #[must_use]
    pub(crate) fn lookup_leaf_center(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
    ) -> Option<Arc<LeafCenter>> {
        if self.leaf_center_capacity_bytes == 0 {
            return None;
        }
        let bkey = (index, tree_id, partition);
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
            && let Some(leaf) = self.leaves.read_shard(shard).lookup_any_epoch(hash, bkey)
        {
            return Some(Arc::clone(leaf.center_arc()));
        }
        None
    }

    /// Publishes committed immutable `LeafCenter`s into the dedicated bounded
    /// center tier, locking each touched shard at most once.
    ///
    /// Callers must pass only centers read from or committed to durable storage
    /// (never uncommitted speculative writes from an in-flight transaction).
    pub(crate) fn install_leaf_centers(
        &self,
        index: LogicalIndexId,
        items: impl IntoIterator<Item = (TreeId, PartitionKey, Arc<LeafCenter>)>,
    ) {
        if self.leaf_center_capacity_bytes == 0 {
            return;
        }
        let mut slots: Vec<_> = items
            .into_iter()
            .map(|(tree_id, partition, center)| {
                let bytes = leaf_center_entry_bytes(center.heap_bytes());
                latest_slot(
                    BodyKey::from_parts(index, tree_id, partition),
                    bytes,
                    center,
                )
            })
            .collect();
        if !slots.is_empty() {
            install_latest(
                &self.leaf_centers,
                self.leaf_center_capacity_bytes,
                &mut slots,
                |_, _| true,
            );
        }
    }

    /// Evicts a dropped Logical Index from every tier except `Record`.
    ///
    /// This frees the bytes at once. Dead `Internal` bodies would otherwise wait
    /// for aging, and dead `Leaf` bodies would keep outranking live `Record`
    /// entries. `Record` is the lowest tier: its dead entries yield to any
    /// install, and scanning its slots, which can number in the millions, would
    /// stall searches on the shard write locks.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        self.internal.remove_matching(|key| key.index == index);
        self.leaves.remove_matching(|key| key.index == index);
        self.sync_cache_bytes_metric();
        self.leaf_centers.remove_matching(|key| key.index == index);
        self.root_hints.remove_matching(|key| key.index == index);
        self.tree_keys.remove_matching(|key| key.index == index);
    }

    /// Returns the hinted `(TreeId, root)` of `(index, tree_key)`.
    ///
    /// An uncached zero-Tree-Key tree returns its unsplit identity; an
    /// uncached keyed tree returns `None`, so callers read `TreeManifest`.
    pub(crate) fn root_hint(&self, index: LogicalIndexId, tree_key: &TreeKey) -> Option<RootHint> {
        let key = (index, tree_key.as_bytes());
        let hash = RootHintKey::hash_ref(key);
        let hit = (self.root_hints.used_bytes() > 0)
            .then(|| {
                self.root_hints
                    .read_shard(shard_index::<NUM_SHARDS>(hash))
                    .lookup_any_epoch(hash, key)
            })
            .flatten();
        hit.or_else(|| {
            tree_key
                .as_bytes()
                .is_empty()
                .then_some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT))
        })
    }

    /// Records the `(TreeId, root)` most recently observed for `(index, tree_key)`.
    pub(crate) fn note_root(
        &self,
        index: LogicalIndexId,
        tree_key: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
    ) {
        let bytes = root_hint_entry_bytes(tree_key.as_bytes().len());
        let key = RootHintKey {
            index,
            tree_key: Box::from(tree_key.as_bytes()),
        };
        install_latest(
            &self.root_hints,
            self.root_hint_capacity_bytes,
            &mut [latest_slot(key, bytes, (tree_id, root))],
            |_, _| false,
        );
    }

    /// Returns the cached Tree Key bound to `tree_id`.
    pub(crate) fn tree_key(&self, index: LogicalIndexId, tree_id: TreeId) -> Option<TreeKey> {
        if self.tree_keys.used_bytes() == 0 {
            return None;
        }
        let key = TreeIdKey { index, tree_id };
        let hash = TreeIdKey::hash_ref(key);
        self.tree_keys
            .read_shard(shard_index::<NUM_SHARDS>(hash))
            .lookup_any_epoch(hash, key)
    }

    /// Records the immutable `TreeReverse` binding of `tree_id`.
    pub(crate) fn install_tree_key(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        tree_key: &TreeKey,
    ) {
        install_latest(
            &self.tree_keys,
            self.tree_key_capacity_bytes,
            &mut [latest_slot(
                TreeIdKey { index, tree_id },
                tree_key_entry_bytes(tree_key.as_bytes().len()),
                tree_key.clone(),
            )],
            // The binding is immutable, so a resident copy is kept.
            |_, _| true,
        );
    }

    /// Resolves a batch of `Leaf` body lookups in place, reusing any
    /// pre-peeked `(epoch, Arc<LeafBody>)` whose cached epoch matches the
    /// snapshot header and falling back to shard lookups only for misses or
    /// epoch mismatches.
    ///
    /// Emits exact batched `ktann.cache.lookup` metrics outside locks.
    pub(crate) fn resolve_leaf_batch_with_peeked(
        &self,
        bodies: &mut [Option<(u64, Arc<LeafBody>)>],
        req_at: impl Fn(usize) -> (LogicalIndexId, TreeId, PartitionKey, u64),
    ) {
        let len = bodies.len();
        if len == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            for slot in bodies.iter_mut() {
                *slot = None;
            }
            metrics::cache_lookup_batch(PartitionKind::Leaf, CacheLookupResult::Miss, len as u64);
            return;
        }

        let mut counts = [0_u64; CacheLookupResult::ALL.len()];
        let mut fallback = Vec::new();
        for (i, slot) in bodies.iter_mut().enumerate() {
            let (_, _, _, epoch) = req_at(i);
            if slot
                .as_ref()
                .is_some_and(|(peek_epoch, _)| *peek_epoch == epoch)
            {
                counts[CacheLookupResult::Hit.index()] += 1;
                continue;
            }
            *slot = None;
            fallback.push(i);
        }

        if !fallback.is_empty() {
            for_each_shard_group::<NUM_SHARDS, _>(
                fallback.len(),
                &mut (&mut *bodies, &mut counts),
                |_, j| {
                    let (index, tree_id, partition, _) = req_at(fallback[j]);
                    Some(BodyKey::hash_ref((index, tree_id, partition)))
                },
                |(bodies, counts), s, group| {
                    let shard = self.leaves.read_shard(s);
                    for (j, hash) in group {
                        let idx = fallback[j];
                        let (index, tree_id, partition, epoch) = req_at(idx);
                        let (val, result) = shard.lookup(hash, (index, tree_id, partition), epoch);
                        bodies[idx] = val.map(|leaf| (epoch, leaf));
                        counts[result.index()] += 1;
                    }
                },
            );
        }

        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Leaf, result, counts[result.index()]);
        }
    }

    /// Looks up a batch of `Internal` bodies, locking each touched shard at
    /// most once and emitting batched `ktann.cache.lookup` metrics outside
    /// locks.
    ///
    /// Equal epoch is `Hit`; older epoch is `StaleMiss` (returning the stale
    /// [`CachedInternal`] for `ChildDelta` catch-up); newer epoch is `Miss`.
    #[must_use]
    pub(crate) fn lookup_internal_batch(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (LogicalIndexId, TreeId, PartitionKey, u64),
    ) -> Vec<Option<CachedInternal>> {
        let mut out = vec![None; len];
        if len == 0 {
            return out;
        }
        if self.capacity_bytes == 0 || self.internal.used_bytes() == 0 {
            metrics::cache_lookup_batch(
                PartitionKind::Internal,
                CacheLookupResult::Miss,
                len as u64,
            );
            return out;
        }

        let mut counts = [0_u64; CacheLookupResult::ALL.len()];
        for_each_shard_group::<NUM_SHARDS, _>(
            len,
            &mut (&mut out, &mut counts),
            |_, i| {
                let (index, tree_id, partition, _) = req_at(i);
                Some(BodyKey::hash_ref((index, tree_id, partition)))
            },
            |(out, counts), s, group| {
                let shard = self.internal.read_shard(s);
                for (idx, hash) in group {
                    let (index, tree_id, partition, epoch) = req_at(idx);
                    let (entry, result) =
                        shard.lookup_with_epoch(hash, (index, tree_id, partition), epoch, true);
                    out[idx] = entry.map(|(cached_epoch, (level, body))| CachedInternal {
                        epoch: cached_epoch,
                        level,
                        body,
                    });
                    counts[result.index()] += 1;
                }
            },
        );
        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Internal, result, counts[result.index()]);
        }
        out
    }

    /// Looks up a batch of `Leaf` bodies without pre-peeked entries, for tests.
    #[cfg(test)]
    #[must_use]
    pub(super) fn lookup_leaf_batch(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (LogicalIndexId, TreeId, PartitionKey, u64),
    ) -> Vec<Option<Arc<LeafBody>>> {
        let mut out = vec![None; len];
        self.resolve_leaf_batch_with_peeked(&mut out, req_at);
        out.into_iter()
            .map(|slot| slot.map(|(_, body)| body))
            .collect()
    }

    /// Publishes one decoded `LeafBody`, for unit tests.
    #[cfg(test)]
    pub(crate) fn install_leaf(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
        body: Arc<LeafBody>,
    ) {
        self.install_leaf_batch([(index, tree_id, partition, epoch, body)]);
    }

    /// Publishes one decoded `InternalBody`, for unit tests.
    #[cfg(test)]
    pub(crate) fn install_internal(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
        level: u32,
        body: Arc<InternalBody>,
    ) {
        self.install_internal_batch([(index, tree_id, partition, epoch, level, body)]);
    }

    /// Publishes a batch of decoded `LeafBody` entries, pre-evicting lower
    /// tiers (`Record` -> `Leaf`), installing at `frequency = 1`, and running a
    /// unified post-trim pass outside every lock.
    pub(crate) fn install_leaf_batch(
        &self,
        items: impl IntoIterator<
            Item = (LogicalIndexId, TreeId, PartitionKey, u64, Arc<LeafBody>),
            IntoIter: ExactSizeIterator,
        >,
    ) {
        let items = items.into_iter();
        let len = items.len();
        if len == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            metrics::cache_install_batch(
                PartitionKind::Leaf,
                CacheInstallResult::SkippedOversized,
                len as u64,
            );
            return;
        }
        let mut oversized = 0_u64;
        let mut batch_bytes = 0_u64;
        let mut slots = Vec::with_capacity(len);
        for (index, tree_id, partition, epoch, body) in items {
            let bytes = leaf_entry_bytes(&body);
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            batch_bytes = batch_bytes.saturating_add(bytes);
            slots.push(Some(SlotItem {
                key: BodyKey::from_parts(index, tree_id, partition),
                epoch,
                bytes,
                value: body,
            }));
        }
        self.install_global_slots(
            PartitionKind::Leaf,
            &self.leaves,
            &mut slots,
            batch_bytes,
            oversized,
            &[GlobalTier::Record, GlobalTier::Leaf],
            &[GlobalTier::Record, GlobalTier::Leaf, GlobalTier::Internal],
        );
    }

    /// Publishes a batch of decoded `InternalBody` entries, pre-evicting in
    /// strict priority order (`Record` -> `Leaf` -> `Internal`), installing at
    /// `frequency = 1`, and running a unified post-trim pass outside locks.
    pub(crate) fn install_internal_batch(
        &self,
        items: impl IntoIterator<
            Item = (
                LogicalIndexId,
                TreeId,
                PartitionKey,
                u64,
                u32,
                Arc<InternalBody>,
            ),
            IntoIter: ExactSizeIterator,
        >,
    ) {
        let items = items.into_iter();
        let len = items.len();
        if len == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            metrics::cache_install_batch(
                PartitionKind::Internal,
                CacheInstallResult::SkippedOversized,
                len as u64,
            );
            return;
        }
        let mut oversized = 0_u64;
        let mut batch_bytes = 0_u64;
        let mut slots = Vec::with_capacity(len);
        for (index, tree_id, partition, epoch, level, body) in items {
            let bytes = internal_entry_bytes(&body);
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            batch_bytes = batch_bytes.saturating_add(bytes);
            slots.push(Some(SlotItem {
                key: BodyKey::from_parts(index, tree_id, partition),
                epoch,
                bytes,
                value: (level, body),
            }));
        }
        const ALL: [GlobalTier; 3] = [GlobalTier::Record, GlobalTier::Leaf, GlobalTier::Internal];
        self.install_global_slots(
            PartitionKind::Internal,
            &self.internal,
            &mut slots,
            batch_bytes,
            oversized,
            &ALL,
            &ALL,
        );
    }

    /// Looks up `len` epoch-validated canonical `VectorRecord` entries
    /// into caller-reused `out`, bypassing hashing and shard locks when no
    /// records are resident and avoiding per-chunk request/result allocations.
    pub(crate) fn lookup_record_batch_into<'a>(
        &self,
        index: LogicalIndexId,
        len: usize,
        key_at: impl Fn(usize) -> (TreeId, PartitionKey, &'a [u8], u64),
        out: &mut Vec<Option<CachedRecord>>,
    ) {
        out.clear();
        if len == 0 {
            return;
        }
        out.resize(len, None);
        if self.capacity_bytes == 0 || self.records.used_bytes() == 0 {
            metrics::cache_lookup_batch(PartitionKind::Record, CacheLookupResult::Miss, len as u64);
            return;
        }
        let mut counts = [0_u64; CacheLookupResult::ALL.len()];
        for_each_shard_group::<NUM_SHARDS, _>(
            len,
            &mut counts,
            |_, i| {
                let (tree_id, partition, record_id, _) = key_at(i);
                Some(RecordKey::hash_ref((index, tree_id, partition, record_id)))
            },
            |counts, s, group| {
                let shard = self.records.read_shard(s);
                for (idx, hash) in group {
                    let (tree_id, partition, record_id, epoch) = key_at(idx);
                    let (val, result) =
                        shard.lookup(hash, (index, tree_id, partition, record_id), epoch);
                    out[idx] = val;
                    counts[result.index()] += 1;
                }
            },
        );
        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Record, result, counts[result.index()]);
        }
    }

    /// Looks up a batch of epoch-validated canonical `VectorRecord`
    /// entries, for unit tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn lookup_record_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(TreeId, PartitionKey, &[u8], u64)],
    ) -> Vec<Option<CachedRecord>> {
        let mut out = Vec::with_capacity(requests.len());
        self.lookup_record_batch_into(index, requests.len(), |i| requests[i], &mut out);
        out
    }

    /// Lock-free pre-decode admission gate for one `PartitionKind::Record` miss.
    ///
    /// Rejects immediately when `Internal` and `Leaf` leave no residual
    /// capacity; otherwise admits on 1st touch while free space remains and
    /// requires a 2nd doorkeeper touch once full. Callers sum the bytes it
    /// refuses for [`Self::install_admitted_record_batch`].
    #[inline]
    pub(crate) fn should_admit_record(
        &self,
        key: RecordKeyRef<'_>,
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
        let seen = self.doorkeeper.check_and_mark(RecordKey::hash_ref(key));
        seen || non_record
            .saturating_add(self.records.used_bytes())
            .saturating_add(pending_bytes)
            .saturating_add(estimated_bytes)
            <= self.capacity_bytes
    }

    /// Publishes a batch of `Record` entries already admitted through
    /// [`Self::should_admit_record`], evicting strictly within `Record`, and
    /// charges the `refused_bytes` of the batch's other misses as turnover.
    pub(crate) fn install_admitted_record_batch(
        &self,
        items: Vec<CachedRecordInstall>,
        refused_bytes: u64,
    ) {
        self.note_turnover(refused_bytes);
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

        let mut oversized = 0_u64;
        let mut batch_bytes = 0_u64;
        let non_record = self.non_record_bytes();
        let mut slots = Vec::with_capacity(items.len());
        for item in items {
            let bytes = record_entry_bytes(item.record_id.len(), item.record.byte_len());
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            if non_record.saturating_add(bytes) > self.capacity_bytes {
                continue;
            }
            batch_bytes = batch_bytes.saturating_add(bytes);
            let key =
                RecordKey::from_parts(item.index, item.tree_id, item.partition, item.record_id);
            slots.push(Some(SlotItem {
                key,
                epoch: item.epoch,
                bytes,
                value: item.record,
            }));
        }

        self.install_global_slots(
            PartitionKind::Record,
            &self.records,
            &mut slots,
            batch_bytes,
            oversized,
            &[GlobalTier::Record],
            &[GlobalTier::Record],
        );
    }

    /// Publishes a batch of record vectors gated through [`Self::should_admit_record`].
    #[cfg(test)]
    pub(super) fn install_record_batch(&self, items: Vec<CachedRecordInstall>) {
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
        let mut pending_bytes = 0_u64;
        let mut admitted = Vec::with_capacity(items.len());
        let mut oversized = 0_u64;
        for item in items {
            let bytes = record_entry_bytes(item.record_id.len(), item.record.byte_len());
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            let key = (
                item.index,
                item.tree_id,
                item.partition,
                item.record_id.as_slice(),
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
            self.install_admitted_record_batch(admitted, 0);
        }
    }

    #[cfg(test)]
    pub(crate) fn turnover_bytes(&self) -> u64 {
        self.turnover_bytes.load(Ordering::Relaxed)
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
    pub(super) fn leaf_center_len(&self) -> usize {
        self.leaf_centers.len()
    }

    #[cfg(test)]
    pub(super) fn internal_flight_followers(
        &self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
    ) -> usize {
        self.internal_flights
            .follower_count(FlightKey::new(index, tree_id, partition, epoch))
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
        assert_eq!(
            self.current_total_bytes(),
            self.internal.used_bytes() + self.leaves.used_bytes() + self.records.used_bytes()
        );
        assert!(self.current_total_bytes() <= self.capacity_bytes);
        assert!(self.leaf_centers.used_bytes() <= self.leaf_center_capacity_bytes);
        assert_eq!(self.internal_flights.active_len(), 0);
    }
}

impl Drop for PartitionCache {
    fn drop(&mut self) {
        let published = *self
            .published_bytes
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        if published > 0 {
            metrics::cache_bytes_delta(0, published);
        }
    }
}

#[cfg(test)]
mod tree_directory_tests {
    use super::*;
    use crate::storage::test_support::{empty_tree_key, i64_tree_key, id, pk, tid};
    use crate::storage::values::ChildEntry;

    #[test]
    fn root_hints_keep_latest_observation_even_when_root_decreases() {
        let cache = PartitionCache::new(0);
        let empty = empty_tree_key();
        let unsplit = Some((TreeId::INITIAL, PartitionKey::INITIAL_ROOT));
        assert_eq!(cache.root_hint(id(1), &empty), unsplit);

        // Roots allocated from different Runtimes' KeyPool chunks are not
        // ordered: a later root split may produce a smaller Partition Key.
        let keyed = i64_tree_key(7);
        assert_eq!(cache.root_hint(id(1), &keyed), None);
        cache.note_root(id(1), &keyed, tid(3), pk(65_538));
        cache.note_root(id(1), &keyed, tid(3), pk(10));
        assert_eq!(cache.root_hint(id(1), &keyed), Some((tid(3), pk(10))));
        cache.note_root(id(1), &empty, TreeId::INITIAL, pk(9));
        assert_eq!(
            cache.root_hint(id(1), &empty),
            Some((TreeId::INITIAL, pk(9)))
        );

        cache.install_tree_key(id(1), tid(3), &keyed);
        assert_eq!(cache.tree_key(id(1), tid(3)), Some(keyed.clone()));

        cache.evict_index(id(1));
        assert_eq!(cache.root_hint(id(1), &keyed), None);
        assert_eq!(cache.root_hint(id(1), &empty), unsplit);
        assert_eq!(cache.tree_key(id(1), tid(3)), None);
    }

    #[test]
    fn root_hint_tier_stays_within_its_budget() {
        let cache = PartitionCache::new(0);
        let cap = cache.root_hint_capacity_bytes;
        let per_entry = root_hint_entry_bytes(i64_tree_key(0).as_bytes().len());
        let entries = cap / per_entry + 1_000;
        for tenant in 0..entries {
            let tenant = i64::try_from(tenant).unwrap();
            cache.note_root(id(1), &i64_tree_key(tenant), tid(2), pk(1));
        }
        assert!(cache.root_hints.used_bytes() <= cap);
    }

    #[test]
    fn cache_bytes_gauge_tracks_eviction_only_installs_multiple_caches_and_drop() {
        use ::metrics::{
            Counter, Gauge, GaugeFn, Histogram, Key, KeyName, Metadata, Recorder, SharedString,
            Unit,
        };

        struct AdditiveGauge(Arc<Mutex<f64>>);

        impl GaugeFn for AdditiveGauge {
            fn increment(&self, value: f64) {
                *self.0.lock().unwrap() += value;
            }

            fn decrement(&self, value: f64) {
                *self.0.lock().unwrap() -= value;
            }

            fn set(&self, _value: f64) {
                panic!("ktann.cache.bytes must use additive deltas, never set()");
            }
        }

        struct TestRecorder {
            cache_bytes: Arc<Mutex<f64>>,
        }

        impl Recorder for TestRecorder {
            fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
            fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
            fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}

            fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> Counter {
                Counter::noop()
            }

            fn register_gauge(&self, key: &Key, _: &Metadata<'_>) -> Gauge {
                if key.name() == "ktann.cache.bytes" {
                    Gauge::from_arc(Arc::new(AdditiveGauge(Arc::clone(&self.cache_bytes))))
                } else {
                    Gauge::noop()
                }
            }

            fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> Histogram {
                Histogram::noop()
            }
        }

        let cache_bytes = Arc::new(Mutex::new(0.0_f64));
        let recorder = TestRecorder {
            cache_bytes: Arc::clone(&cache_bytes),
        };
        let gauge_bytes = || *cache_bytes.lock().unwrap();

        let make_record = |partition: u64, record_id: &[u8], epoch: u64| CachedRecordInstall {
            index: id(1),
            tree_id: tid(1),
            partition: pk(partition),
            record_id: RecordIdKey::from_slice(record_id),
            epoch,
            record: CachedRecord::new(Arc::from([0_u8; 16]), 1.0),
        };
        let entry_bytes = record_entry_bytes(2, 16);

        ::metrics::with_local_recorder(&recorder, || {
            // Budget fits two entries: pre-eviction frees one entry even if the
            // incoming slot is `SkippedStale` (`installed == 0`).
            let cache_a = PartitionCache::new(entry_bytes * 2);
            cache_a.install_admitted_record_batch(
                vec![make_record(1, b"r1", 5), make_record(2, b"r2", 5)],
                0,
            );
            assert_eq!(cache_a.total_bytes(), entry_bytes * 2);
            assert_eq!(gauge_bytes(), (entry_bytes * 2) as f64);

            // Installing a stale epoch for `r1` alongside a full cache triggers
            // pre-eviction (freeing one slot), then `install_slots` skips `r1`
            // as stale (`installed == 0`): the gauge must drop to actual bytes.
            cache_a.install_admitted_record_batch(vec![make_record(1, b"r1", 1)], 0);
            assert_eq!(cache_a.total_bytes(), entry_bytes);
            assert_eq!(gauge_bytes(), entry_bytes as f64);

            // A second `PartitionCache` adds its own bytes instead of overwriting.
            let cache_b = PartitionCache::new(entry_bytes * 2);
            cache_b.install_admitted_record_batch(vec![make_record(3, b"r3", 1)], 0);
            assert_eq!(cache_b.total_bytes(), entry_bytes);
            assert_eq!(gauge_bytes(), (entry_bytes * 2) as f64);

            // Evicting a dropped index publishes the bytes its bodies freed.
            let children = [(pk(2), ChildEntry::new(vec![1.0]))];
            let body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
            let cache_c = PartitionCache::new(1 << 20);
            cache_c.install_internal(id(1), tid(1), pk(1), 1, 2, Arc::new(body));
            assert!(gauge_bytes() > (entry_bytes * 2) as f64);
            cache_c.evict_index(id(1));
            assert_eq!(gauge_bytes(), (entry_bytes * 2) as f64);

            // Refused records install nothing, yet the bodies they age out
            // leave the gauge: a fresh body lasts one pass, not two.
            let children = [(pk(2), ChildEntry::new(vec![1.0]))];
            let body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
            let body_bytes = internal_entry_bytes(&body);
            let cache_d = PartitionCache::new(1 << 20);
            cache_d.install_internal(id(1), tid(1), pk(1), 1, 2, Arc::new(body));
            cache_d.install_admitted_record_batch(Vec::new(), INTERNAL_AGING_MIN_BYTES);
            assert_eq!(gauge_bytes(), (entry_bytes * 2 + body_bytes) as f64);
            cache_d.install_admitted_record_batch(Vec::new(), INTERNAL_AGING_MIN_BYTES);
            assert_eq!(gauge_bytes(), (entry_bytes * 2) as f64);

            // Dropping caches subtracts only their own published bytes.
            drop(cache_a);
            assert_eq!(gauge_bytes(), entry_bytes as f64);
            drop(cache_b);
            assert_eq!(gauge_bytes(), 0.0);
        });
    }
}
