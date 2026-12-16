//! Byte-bounded tiered partition cache for [`super::PartitionCache`].
//!
//! Three independent typed [`ShardedClock`] body/record tiers plus an
//! immutable `LeafCenter` tier share one `capacity_bytes` budget under strict
//! eviction priority (`Internal` > `Leaf` > `LeafCenter` (capped at
//! `(capacity_bytes / 16).clamp(16 KiB, 16 MiB).min(capacity_bytes)`) >
//! `Record`):
//! - **Internal tier** (`N = 1`): internal routing bodies. A single shard
//!   eliminates per-shard bin skew and oversized rejection for multi-MiB
//!   roots/L2 nodes and returns older cached epochs on `StaleMiss` for
//!   `ChildDelta` catch-up.
//! - **Leaf tier** (`N = 16`): decoded `LeafBody` entries with any-epoch
//!   peeks (`peek_leaf_batch`) for cold-leaf pipelining and single-lookup
//!   warm-wave reuse (`resolve_batch_with_peeked`).
//! - **Record tier** (`N = 16` + [`RecordDoorkeeper`]): validated canonical
//!   `f32` rerank vectors using only residual capacity left after `Internal`,
//!   `Leaf`, and `LeafCenter`, gated lock-free before decoding so 1-hit rerank
//!   misses avoid heap allocations and shard write locks.
//! - **LeafCenter tier** (`N = 16`): immutable per-leaf encoding centers
//!   installed on post-commit write misses and split starts/drains.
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

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use xxhash_rust::xxh3::{Xxh3, xxh3_64, xxh3_64_with_seed};

use crate::api::{LogicalIndexId, PartitionKey, TreeId};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::search::rabitq::LeafCenter;
use crate::storage::keys::TreeKey;
use crate::storage::values::PartitionHeader;

use super::clock::{
    ClockSlot, InstallSummary, ShardedClock, SlotItem, SlotKey, for_each_shard_group, shard_index,
};
use super::flight::{Claim, FlightFollower, FlightKey, FlightLeader, InternalSingleflight};
use super::internal::{BodyEntries, CachedBody};

/// Number of cache-line-aligned shards for `Leaf`, `Record`, and `LeafCenter` tiers.
pub(super) const NUM_SHARDS: usize = 16;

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

/// Trims `tier` back under `capacity` against `total`, evicting entries outside
/// `summary.protected` first and lifting protection only if needed.
fn trim_tier_protected<K: SlotKey, V: Clone, const N: usize>(
    tier: &ShardedClock<K, V, N>,
    capacity: u64,
    total: &impl Fn() -> u64,
    summary: &InstallSummary,
    evicted: &mut Vec<V>,
) {
    if total() <= capacity {
        return;
    }
    let defer = (summary.touched_shards == 1).then_some(summary.last_shard);
    if tier.used_bytes() > summary.installed_bytes {
        tier.trim_excess(capacity, total, defer, Some(&summary.protected), evicted);
    }
    tier.trim_excess(capacity, total, None, None, evicted);
}

/// Installs `slots` into `tier`, skipping any larger than `capacity`, then
/// trims the tier back under `capacity`, evicting other entries before the
/// batch's own. `reject_same_epoch` decides whether a resident entry at the
/// same epoch is kept (`true`) or replaced.
fn install_latest<K: SlotKey, V: Clone, const N: usize>(
    tier: &ShardedClock<K, V, N>,
    capacity: u64,
    slots: &mut [Option<SlotItem<K, V>>],
    reject_same_epoch: fn(&V, &V) -> bool,
) {
    for slot in slots.iter_mut() {
        if slot.as_ref().is_some_and(|item| item.bytes > capacity) {
            *slot = None;
        }
    }
    let mut evicted = Vec::new();
    let total = || tier.used_bytes();
    let summary = tier.install_slots(
        slots,
        capacity,
        &total,
        &|| true,
        reject_same_epoch,
        &mut evicted,
    );
    if summary.installed > 0 {
        trim_tier_protected(tier, capacity, &total, &summary, &mut evicted);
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

/// Cache tier of one entry, indexing per-tier accounting and metric labels;
/// body keys name only the [`BodyKind`] subset.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum PartitionKind {
    /// A level-one partition holding Leaf Entries.
    Leaf = 0,
    /// A partition above level one holding Child Entries.
    Internal = 1,
    /// Validated canonical `f32` vector for one `VectorRecord` belonging to a leaf epoch.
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

/// Tier of one cached partition body: the body subset of [`PartitionKind`],
/// so a [`CacheKey`] can never name a record vector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BodyKind {
    /// A level-one body of Leaf Entries.
    Leaf,
    /// A body of Child Entries above level one.
    Internal,
}

impl BodyKind {
    /// Derives the body kind from the snapshot Header level; leaves are level one.
    #[must_use]
    pub(crate) const fn from_level(level: u32) -> Self {
        if level == 1 {
            Self::Leaf
        } else {
            Self::Internal
        }
    }

    /// Returns the matching [`PartitionKind`] metric label tier.
    #[inline]
    pub(crate) const fn partition_kind(self) -> PartitionKind {
        match self {
            Self::Leaf => PartitionKind::Leaf,
            Self::Internal => PartitionKind::Internal,
        }
    }
}

/// Identity of one cached partition body: its tier kind plus the
/// `(index, tree_id, partition)` body key.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct CacheKey {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    kind: BodyKind,
}

impl CacheKey {
    /// Creates the cache key for one partition body.
    #[must_use]
    pub(crate) const fn new(
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        kind: BodyKind,
    ) -> Self {
        Self {
            index,
            tree_id,
            partition,
            kind,
        }
    }

    #[inline]
    const fn as_body_key(self) -> BodyKeyRef {
        (self.index, self.tree_id, self.partition)
    }

    #[inline]
    pub(super) const fn index(&self) -> LogicalIndexId {
        self.index
    }

    #[inline]
    pub(super) const fn kind(&self) -> BodyKind {
        self.kind
    }

    #[inline]
    pub(super) const fn tree_id(&self) -> TreeId {
        self.tree_id
    }

    #[inline]
    pub(super) const fn partition(&self) -> PartitionKey {
        self.partition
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

/// Snapshot-validated canonical `f32` vector cached under
/// [`PartitionKind::Record`], paired with its exact fixed eight-chain `f64`
/// Euclidean norm (`squared_norm_8(&vector).sqrt()`) for Cosine indexes (`0.0`
/// for non-Cosine indexes).
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct CachedRecord {
    vector: Arc<[f32]>,
    norm: f64,
}

impl CachedRecord {
    /// Wraps a validated canonical vector and its exact `f64` norm (`0.0` when
    /// not precomputed, e.g. for non-Cosine indexes).
    #[inline]
    pub(crate) fn new(vector: Arc<[f32]>, norm: f64) -> Self {
        Self { vector, norm }
    }

    /// Returns the validated canonical `f32` vector components.
    #[inline]
    pub(crate) fn vector(&self) -> &[f32] {
        &self.vector
    }

    /// Returns the cached exact eight-chain `f64` Euclidean norm (`> 0.0` for
    /// Cosine entries admitted by exact reranking; `0.0` otherwise).
    #[inline]
    pub(crate) const fn norm(&self) -> f64 {
        self.norm
    }

    /// Returns the cached vector length.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.vector.len()
    }
}

/// One snapshot-validated canonical `f32` vector from a leaf, ready for batch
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
    assert!(size_of::<ClockSlot<BodyKey, Arc<CachedBody>>>() <= 72);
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

/// Accounted byte footprint of one cached partition body entry.
#[inline]
pub(crate) const fn body_entry_bytes(body_bytes: u64) -> u64 {
    (size_of::<ClockSlot<BodyKey, Arc<CachedBody>>>() as u64).saturating_add(body_bytes)
}

/// Accounted byte footprint of one cached canonical `f32` record vector entry.
///
/// Short Record IDs (`<= INLINE_RECORD_ID_MAX`) live inline inside
/// [`RecordKey`]; only longer IDs allocate an external `Box<[u8]>`.
#[must_use]
pub(crate) const fn record_entry_bytes(record_id_bytes: usize, dimension: usize) -> u64 {
    let heap_id_bytes = if record_id_bytes <= INLINE_RECORD_ID_MAX {
        0
    } else {
        record_id_bytes as u64
    };
    (size_of::<ClockSlot<RecordKey, CachedRecord>>() as u64)
        .saturating_add(heap_id_bytes)
        .saturating_add(16)
        .saturating_add((dimension as u64).saturating_mul(size_of::<f32>() as u64))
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

/// Outcome of claiming committed `InternalBody` singleflight on [`PartitionCache`].
pub(super) enum InternalFlightClaim<'a> {
    /// Another leader already installed the exact validated body in cache.
    Resolved(Arc<CachedBody>),
    /// This caller owns loading and publishing the body.
    Leader(FlightLeader<'a>),
    /// Another task is already loading the exact same `(index, tree, partition, epoch)`.
    Follower(FlightFollower),
    /// Caller opted out of leading (`allow_lead == false`) and no leader is active.
    Private,
}

type BodySlotItem = Option<SlotItem<BodyKey, Arc<CachedBody>>>;

/// Byte-bounded, runtime-owned shared cache of decoded partition search bodies,
/// canonical record vectors, and immutable `LeafCenter`s split into independent
/// `Internal` (1-shard), `Leaf` (16-shard), `LeafCenter` (16-shard), and
/// `Record` (16-shard + doorkeeper) tiers sharing one dynamic `capacity_bytes`
/// budget (`Internal + Leaf + Record + LeafCenter <= capacity_bytes`).
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    leaf_center_capacity_bytes: u64,
    internal: ShardedClock<BodyKey, Arc<CachedBody>, 1>,
    leaves: ShardedClock<BodyKey, Arc<CachedBody>, NUM_SHARDS>,
    records: ShardedClock<RecordKey, CachedRecord, NUM_SHARDS>,
    leaf_centers: ShardedClock<BodyKey, Arc<LeafCenter>, NUM_SHARDS>,
    root_hint_capacity_bytes: u64,
    root_hints: ShardedClock<RootHintKey, RootHint, NUM_SHARDS>,
    tree_key_capacity_bytes: u64,
    tree_keys: ShardedClock<TreeIdKey, TreeKey, NUM_SHARDS>,
    doorkeeper: RecordDoorkeeper,
    internal_flights: InternalSingleflight,
}

impl PartitionCache {
    /// Creates a cache holding at most `capacity_bytes` across the body,
    /// record, and `LeafCenter` tiers; zero disables those tiers (lookups and
    /// installs skip locking and hashing). Root hint and Tree Key binding
    /// tiers have their own clamped budgets.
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

    /// Claims singleflight participation for one committed `InternalBody` miss
    /// without double-probing the `Internal` shard lock on uncontended misses.
    ///
    /// When `allow_lead` is `true`, claims leadership or attaches as a follower
    /// in one flight-map lookup and performs a single post-claim cache probe on
    /// leadership to close the install-then-remove window. When `allow_lead` is
    /// `false` (callers with smaller scan page limits), attaches to an existing
    /// leader if present, else checks the cache once and returns `Private`.
    pub(super) fn claim_internal(
        &self,
        key: CacheKey,
        header: PartitionHeader,
        allow_lead: bool,
    ) -> InternalFlightClaim<'_> {
        debug_assert_eq!(key.kind(), BodyKind::Internal);
        if self.capacity_bytes == 0 {
            return InternalFlightClaim::Private;
        }
        let flight_key = FlightKey::new(key, header.cache_epoch());
        if !allow_lead {
            if let Some(follower) = self.internal_flights.follow(flight_key) {
                return InternalFlightClaim::Follower(follower);
            }
            if let Some(body) = self.probe_internal_exact(key, header) {
                return InternalFlightClaim::Resolved(body);
            }
            return InternalFlightClaim::Private;
        }
        match self.internal_flights.claim(flight_key) {
            Claim::Follower(follower) => InternalFlightClaim::Follower(follower),
            Claim::Leader(leader) => {
                if let Some(body) = self.probe_internal_exact(key, header) {
                    leader.complete(Arc::clone(&body));
                    return InternalFlightClaim::Resolved(body);
                }
                InternalFlightClaim::Leader(leader)
            }
        }
    }

    /// Silently probes whether `Internal` already caches an exact validated
    /// body matching `header`, without emitting lookup metrics (each visit
    /// records its lookup once in [`Self::lookup_batch`]).
    pub(super) fn probe_internal_exact(
        &self,
        key: CacheKey,
        header: PartitionHeader,
    ) -> Option<Arc<CachedBody>> {
        debug_assert_eq!(key.kind(), BodyKind::Internal);
        if self.capacity_bytes == 0 || self.internal.used_bytes() == 0 {
            return None;
        }
        let bkey = key.as_body_key();
        let hash = BodyKey::hash_ref(bkey);
        let (body, _) = self
            .internal
            .read_shard(0)
            .lookup(hash, bkey, header.cache_epoch(), false);
        body.filter(|cached| cached.matches_internal_header(header))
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
            .saturating_add(self.leaf_centers.used_bytes())
    }

    #[inline]
    fn current_total_bytes(&self) -> u64 {
        self.non_record_bytes()
            .saturating_add(self.records.used_bytes())
    }

    /// Peeks each `(tree_id, partition)` pair for a resident `Leaf` body at any
    /// epoch without emitting `ktann.cache.lookup` metrics, eagerly bumping the
    /// 2-bit Clock frequency of resident slots so warm hits avoid a second
    /// shard lock in [`Self::resolve_batch_with_peeked`].
    ///
    /// Callers may reuse returned bodies only after validating
    /// `body.epoch() == header.cache_epoch()` via [`Self::resolve_batch_with_peeked`].
    #[must_use]
    pub(crate) fn peek_leaf_batch(
        &self,
        index: LogicalIndexId,
        len: usize,
        req_at: impl Fn(usize) -> (TreeId, PartitionKey),
    ) -> Vec<Option<Arc<CachedBody>>> {
        if len == 0 || self.capacity_bytes == 0 {
            return vec![None; len];
        }
        self.leaves.peek_batch(len, |i| {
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
            && let Some(body) = self.leaves.read_shard(shard).lookup_any_epoch(hash, bkey)
            && let BodyEntries::Leaf { body: leaf } = body.entries()
        {
            return Some(Arc::clone(leaf.center_arc()));
        }
        None
    }

    /// Publishes committed immutable `LeafCenter`s into the bounded center
    /// tier accounted inside `capacity_bytes`, locking each touched shard at
    /// most once.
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
        let internal_bytes = self.internal.used_bytes();
        let batch_budget = self
            .leaf_center_capacity_bytes
            .min(self.capacity_bytes.saturating_sub(internal_bytes));
        if batch_budget == 0 {
            return;
        }
        let mut batch_bytes = 0_u64;
        let mut slots: Vec<_> = items
            .into_iter()
            .filter_map(|(tree_id, partition, center)| {
                let bytes = leaf_center_entry_bytes(center.heap_bytes());
                let next_batch = batch_bytes.saturating_add(bytes);
                if next_batch > batch_budget {
                    return None;
                }
                batch_bytes = next_batch;
                Some(latest_slot(
                    BodyKey::from_parts(index, tree_id, partition),
                    bytes,
                    center,
                ))
            })
            .collect();
        if slots.is_empty() {
            return;
        }

        let mut evicted_centers = Vec::new();
        let mut evicted_records = Vec::new();
        let mut evicted_bodies = Vec::new();
        let center_cap = self.leaf_center_capacity_bytes;
        let cap = self.capacity_bytes;
        let center_total = || self.leaf_centers.used_bytes();
        let total = || self.current_total_bytes();
        // Centers are immutable, so a resident center is kept.
        let s = self.leaf_centers.install_slots(
            &mut slots,
            center_cap,
            &center_total,
            &|| self.records.used_bytes() == 0,
            |_, _| true,
            &mut evicted_centers,
        );
        if s.installed > 0 {
            trim_tier_protected(
                &self.leaf_centers,
                center_cap,
                &center_total,
                &s,
                &mut evicted_centers,
            );
            if total() > cap {
                // Evict Record -> unprotected LeafCenter -> Leaf -> protected
                // LeafCenter without ever displacing Internal.
                let defer = (s.touched_shards == 1).then_some(s.last_shard);
                self.records
                    .trim_excess(cap, &total, None, None, &mut evicted_records);
                if total() > cap && self.leaf_centers.used_bytes() > s.installed_bytes {
                    self.leaf_centers.trim_excess(
                        cap,
                        &total,
                        defer,
                        Some(&s.protected),
                        &mut evicted_centers,
                    );
                }
                self.leaves
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
                self.leaf_centers
                    .trim_excess(cap, &total, None, None, &mut evicted_centers);
            }
        }
        drop(evicted_records);
        drop(evicted_bodies);
        drop(evicted_centers);
        if s.installed > 0 {
            metrics::cache_bytes(self.current_total_bytes());
        }
    }

    /// Evicts cached `LeafCenter`s, root hints, and Tree Key bindings
    /// belonging to a dropped Logical Index.
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        let freed_centers = self.leaf_centers.remove_matching(|key| key.index == index);
        self.root_hints.remove_matching(|key| key.index == index);
        self.tree_keys.remove_matching(|key| key.index == index);
        if freed_centers > 0 {
            metrics::cache_bytes(self.current_total_bytes());
        }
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

    /// Resolves a batch of `Leaf` and/or `Internal` body lookups in place,
    /// reusing any pre-peeked `Leaf` bodies in `bodies` whose cached epoch
    /// matches the snapshot header and falling back to shard lookups only for
    /// misses, epoch mismatches, and `Internal` bodies.
    ///
    /// Emits exact batched `ktann.cache.lookup` metrics outside locks.
    pub(crate) fn resolve_batch_with_peeked(
        &self,
        bodies: &mut [Option<Arc<CachedBody>>],
        req_at: impl Fn(usize) -> (CacheKey, u64),
    ) {
        let len = bodies.len();
        if len == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            let mut misses = [0_u64; PartitionKind::ALL.len()];
            for (i, slot) in bodies.iter_mut().enumerate() {
                *slot = None;
                misses[req_at(i).0.kind.partition_kind().index()] += 1;
            }
            for kind in PartitionKind::ALL {
                metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[kind.index()]);
            }
            return;
        }

        let mut counts = [[0_u64; CacheLookupResult::ALL.len()]; PartitionKind::ALL.len()];
        let mut leaf_fallback = Vec::new();
        let mut internal_fallback = Vec::new();
        for (i, slot) in bodies.iter_mut().enumerate() {
            let (key, epoch) = req_at(i);
            if key.kind == BodyKind::Leaf
                && let Some(body) = slot.as_ref()
                && body.epoch() == epoch
                && matches!(body.entries(), BodyEntries::Leaf { .. })
            {
                counts[PartitionKind::Leaf.index()][CacheLookupResult::Hit.index()] += 1;
                continue;
            }
            *slot = None;
            match key.kind {
                BodyKind::Leaf => leaf_fallback.push(i),
                BodyKind::Internal => internal_fallback.push(i),
            }
        }

        if !leaf_fallback.is_empty() {
            for_each_shard_group::<NUM_SHARDS, _>(
                leaf_fallback.len(),
                &mut (&mut *bodies, &mut counts),
                |_, j| {
                    let (key, _) = req_at(leaf_fallback[j]);
                    Some(BodyKey::hash_ref(key.as_body_key()))
                },
                |(bodies, counts), s, group| {
                    let shard = self.leaves.read_shard(s);
                    for (j, hash) in group {
                        let idx = leaf_fallback[j];
                        let (key, epoch) = req_at(idx);
                        let (val, result) = shard.lookup(hash, key.as_body_key(), epoch, false);
                        bodies[idx] = val;
                        counts[PartitionKind::Leaf.index()][result.index()] += 1;
                    }
                },
            );
        }
        if !internal_fallback.is_empty() {
            self.lookup_internal_indices(internal_fallback, &req_at, bodies, &mut counts);
        }

        for kind in PartitionKind::ALL {
            for &result in CacheLookupResult::ALL {
                metrics::cache_lookup_batch(kind, result, counts[kind.index()][result.index()]);
            }
        }
    }

    /// Looks up a batch of `Leaf` and/or `Internal` bodies, locking each
    /// touched shard at most once and emitting batched `ktann.cache.lookup`
    /// metrics outside locks.
    ///
    /// Equal epoch is `Hit`; older epoch is `StaleMiss` (returning the stale
    /// body only for `Internal` `ChildDelta` catch-up); newer epoch is `Miss`.
    #[must_use]
    pub(crate) fn lookup_batch(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (CacheKey, u64),
    ) -> Vec<Option<Arc<CachedBody>>> {
        if len == 0 {
            return Vec::new();
        }
        let mut out: Vec<Option<Arc<CachedBody>>> = vec![None; len];
        if self.capacity_bytes == 0 {
            let mut misses = [0_u64; PartitionKind::ALL.len()];
            for i in 0..len {
                misses[req_at(i).0.kind.partition_kind().index()] += 1;
            }
            for kind in PartitionKind::ALL {
                metrics::cache_lookup_batch(kind, CacheLookupResult::Miss, misses[kind.index()]);
            }
            return out;
        }

        let mut counts = [[0_u64; CacheLookupResult::ALL.len()]; PartitionKind::ALL.len()];
        if (0..len).all(|i| req_at(i).0.kind == BodyKind::Internal) {
            self.lookup_internal_indices(0..len, &req_at, &mut out, &mut counts);
        } else {
            let mut internal_indices = Vec::new();
            for_each_shard_group::<NUM_SHARDS, _>(
                len,
                &mut (&mut internal_indices, &mut counts),
                |(internal_indices, _), i| {
                    let (key, _) = req_at(i);
                    match key.kind {
                        BodyKind::Leaf => Some(BodyKey::hash_ref(key.as_body_key())),
                        BodyKind::Internal => {
                            internal_indices.push(i);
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

    fn lookup_internal_indices(
        &self,
        indices: impl IntoIterator<Item = usize>,
        req_at: &impl Fn(usize) -> (CacheKey, u64),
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
        let epoch = body.epoch();
        let bytes = body_entry_bytes(body.bytes());
        // Every entry is nonzero bytes, so this also skips a disabled cache.
        if bytes > self.capacity_bytes {
            metrics::cache_install_batch(
                key.kind.partition_kind(),
                CacheInstallResult::SkippedOversized,
                1,
            );
            return;
        }
        let bkey = BodyKey::from_parts(key.index, key.tree_id, key.partition);
        let mut single = [Some(SlotItem {
            key: bkey,
            epoch,
            bytes,
            value: body,
        })];
        match key.kind {
            BodyKind::Leaf => self.install_body_slices(&mut single, &mut [], [0; 3]),
            BodyKind::Internal => self.install_body_slices(&mut [], &mut single, [0; 3]),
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
            emit_oversized_metrics(items.map(|(key, _)| key.kind.partition_kind()));
            return;
        }

        let mut oversized = [0_u64; PartitionKind::ALL.len()];
        let mut leaf_items = Vec::new();
        let mut internal_items = Vec::new();
        for (key, body) in items {
            let epoch = body.epoch();
            let bytes = body_entry_bytes(body.bytes());
            if bytes > self.capacity_bytes {
                oversized[key.kind.partition_kind().index()] += 1;
                continue;
            }
            let bkey = BodyKey::from_parts(key.index, key.tree_id, key.partition);
            let item = Some(SlotItem {
                key: bkey,
                epoch,
                bytes,
                value: body,
            });
            match key.kind {
                BodyKind::Leaf => leaf_items.push(item),
                BodyKind::Internal => internal_items.push(item),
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
        let mut evicted_centers = Vec::new();
        let mut any_installed = false;
        let cap = self.capacity_bytes;
        let total = || self.current_total_bytes();

        if !leaf_items.is_empty() {
            let s = self.leaves.install_slots(
                leaf_items,
                cap,
                &total,
                &|| self.records.used_bytes() == 0 && self.leaf_centers.used_bytes() == 0,
                |_, _| false,
                &mut evicted_bodies,
            );
            counts[PartitionKind::Leaf.index()][CacheInstallResult::Installed.index()] +=
                s.installed;
            counts[PartitionKind::Leaf.index()][CacheInstallResult::SkippedStale.index()] +=
                s.skipped_stale;
            if s.installed > 0 {
                any_installed = true;
                // Strict priority: Record -> LeafCenter -> unprotected Leaf -> Internal -> protected Leaf.
                self.records
                    .trim_excess(cap, &total, None, None, &mut evicted_records);
                self.leaf_centers
                    .trim_excess(cap, &total, None, None, &mut evicted_centers);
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
                &|| {
                    self.records.used_bytes() == 0
                        && self.leaf_centers.used_bytes() == 0
                        && self.leaves.used_bytes() == 0
                },
                |_, _| false,
                &mut evicted_bodies,
            );
            counts[PartitionKind::Internal.index()][CacheInstallResult::Installed.index()] +=
                s.installed;
            counts[PartitionKind::Internal.index()][CacheInstallResult::SkippedStale.index()] +=
                s.skipped_stale;
            if s.installed > 0 {
                any_installed = true;
                // Strict priority: Record -> LeafCenter -> Leaf -> unprotected Internal -> protected Internal.
                self.records
                    .trim_excess(cap, &total, None, None, &mut evicted_records);
                self.leaf_centers
                    .trim_excess(cap, &total, None, None, &mut evicted_centers);
                self.leaves
                    .trim_excess(cap, &total, None, None, &mut evicted_bodies);
                trim_tier_protected(&self.internal, cap, &total, &s, &mut evicted_bodies);
            }
        }

        // Drop evicted payloads outside every lock.
        drop(evicted_records);
        drop(evicted_centers);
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

    /// Looks up `len` epoch-validated canonical `f32` `VectorRecord` entries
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
                        shard.lookup(hash, (index, tree_id, partition, record_id), epoch, false);
                    out[idx] = val;
                    counts[result.index()] += 1;
                }
            },
        );
        for &result in CacheLookupResult::ALL {
            metrics::cache_lookup_batch(PartitionKind::Record, result, counts[result.index()]);
        }
    }

    /// Looks up a batch of epoch-validated canonical `f32` `VectorRecord`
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
    /// Rejects immediately when `Internal`, `Leaf`, and `LeafCenter` leave no
    /// residual capacity; otherwise admits on 1st touch while free space
    /// remains and requires a 2nd doorkeeper touch once full.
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
    /// [`Self::should_admit_record`], evicting strictly within `Record`.
    pub(crate) fn install_admitted_record_batch(&self, items: Vec<CachedRecordInstall>) {
        if items.is_empty() {
            return;
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(std::iter::repeat_n(PartitionKind::Record, items.len()));
            return;
        }

        let mut oversized = 0_u64;
        let non_record = self.non_record_bytes();
        let mut slots = Vec::with_capacity(items.len());
        for item in items {
            let bytes = record_entry_bytes(item.record_id.len(), item.record.len());
            if bytes > self.capacity_bytes {
                oversized += 1;
                continue;
            }
            if non_record.saturating_add(bytes) > self.capacity_bytes {
                continue;
            }
            let key =
                RecordKey::from_parts(item.index, item.tree_id, item.partition, item.record_id);
            slots.push(Some(SlotItem {
                key,
                epoch: item.epoch,
                bytes,
                value: item.record,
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
        if s.installed > 0 {
            // Lift protection rather than ever evicting higher-priority tiers.
            trim_tier_protected(&self.records, cap, &total, &s, &mut evicted);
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
            s.skipped_stale,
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
    #[cfg(test)]
    pub(super) fn install_record_batch(&self, items: Vec<CachedRecordInstall>) {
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
            let bytes = record_entry_bytes(item.record_id.len(), item.record.len());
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
            self.install_admitted_record_batch(admitted);
        }
    }

    #[cfg(test)]
    pub(super) fn leaf_shard(
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
    ) -> usize {
        shard_index::<NUM_SHARDS>(BodyKey::hash_ref((index, tree_id, partition)))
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
        assert_eq!(
            self.current_total_bytes(),
            self.internal.used_bytes()
                + self.leaves.used_bytes()
                + self.records.used_bytes()
                + self.leaf_centers.used_bytes()
        );
        assert!(self.current_total_bytes() <= self.capacity_bytes);
        assert!(self.leaf_centers.used_bytes() <= self.leaf_center_capacity_bytes);
        assert_eq!(self.internal_flights.active_len(), 0);
    }
}

#[cfg(test)]
mod tree_directory_tests {
    use super::*;
    use crate::storage::test_support::{empty_tree_key, i64_tree_key, id, pk, tid};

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
}
