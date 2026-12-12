//! Byte-bounded 16-way sharded S3-FIFO store for [`super::PartitionCache`].
//!
//! Entries are isolated into four intrusive queues:
//! - [`QueueKind::Internal`]: internal routing bodies and HNSW graphs, evicted
//!   only after every lower-priority queue has no unprotected victim.
//! - [`QueueKind::Small`] / [`QueueKind::Main`]: `Leaf` bodies and persisted
//!   `Synopsis` entries managed by S3-FIFO with per-shard ghost history.
//! - [`QueueKind::Record`]: validated canonical `f32` rerank vectors using only
//!   residual capacity left after `Internal`, `Leaf`, and `Synopsis` entries,
//!   evicted first via 2-bit second-chance and gated by a lock-free
//!   two-generation doorkeeper once capacity is full so one-hit rerank misses
//!   never trigger 16-shard write-lock storms or pollute `Small`/`ghost_set`.

use std::collections::{HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::api::{LogicalIndexId, PartitionKey};
use crate::observe::labels::{CacheInstallResult, CacheLookupResult};
use crate::observe::metrics;
use crate::storage::keys::TreeKey;
use crate::storage::values::PartitionSynopsis;

use super::internal::{BodyEntries, CachedBody};

/// Number of cache-line-aligned shards partitioning `PartitionCache`.
pub(super) const NUM_SHARDS: usize = 16;

/// Stack-allocated link buffer limit for multi-item shard grouping, avoiding
/// heap allocation for common search/rerank batch waves without inflating stack
/// frames when `BODY_PREFETCH_BATCH` is larger.
const INLINE_SHARD_BATCH: usize = 64;

/// Sentinel for an absent intrusive queue link, hash bucket chain, or free list
/// inside a shard arena.
const NONE_IDX: u32 = u32::MAX;

/// Sentinel for an absent item link during multi-item shard grouping.
const GROUP_NONE: usize = usize::MAX;

/// Minimum arena length before sparse-shard compaction runs (`live * 2 < arena.len()`).
const COMPACT_MIN_ARENA: usize = 256;

/// The small queue's divisor of the non-internal byte capacity.
const SMALL_QUEUE_DIVISOR: u64 = 10;

/// The maximum value of a slot's 2-bit S3-FIFO frequency counter.
const MAX_FREQUENCY: u8 = 3;

/// Smallest per-generation doorkeeper bitset (`4,096` bits = `512 B`).
const DOORKEEPER_MIN_BITS: usize = 4_096;

/// Largest per-generation doorkeeper bitset (`4,194,304` bits = `512 KiB`,
/// `1 MiB` total across both generations).
const DOORKEEPER_MAX_BITS: usize = 4_194_304;

/// Cache capacity bytes per doorkeeper bit (`128 B/bit` ≈ `0.2%` total overhead
/// across both generations before capping at `1 MiB`).
const DOORKEEPER_BYTES_PER_BIT: u64 = 128;

/// Rotate the active doorkeeper generation after `num_bits / 8` marks so 2-probe
/// false-positive rates stay low (~5% worst case) without a cold cliff.
const DOORKEEPER_FILL_DIVISOR: usize = 8;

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
    /// leaf epoch.
    Record = 3,
}

impl PartitionKind {
    /// All [`PartitionKind`] variants in discriminant order.
    pub(crate) const ALL: [Self; 4] = [Self::Leaf, Self::Internal, Self::Synopsis, Self::Record];

    /// Derives the body kind from the snapshot Header level; leaves are level
    /// one.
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

    /// Whether a lookup returns an older cached epoch alongside `StaleMiss`.
    ///
    /// Only internal bodies advance incrementally (through their `ChildDelta`
    /// window); every other kind is usable only at its exact epoch.
    #[inline]
    const fn returns_stale(self) -> bool {
        matches!(self, Self::Internal)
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

    /// Creates a borrowed cache key for a leaf record vector without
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

    /// Creates the cache key for one leaf record vector.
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

/// Lock-free two-generation Bloom doorkeeper gating `PartitionKind::Record`
/// admission once the cache reaches capacity.
///
/// Checking two independent bit positions derived from the XXH3-64 key digest
/// requires zero locks and performs zero atomic writes on repeat hits. When the
/// active generation reaches its fill threshold, one non-blocking rotator
/// clears the older generation and flips `active` so recent history survives
/// rotation without a cold cliff.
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
        let words = num_bits / 64;
        let alloc_gen = || {
            (0..words)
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

    /// Returns `true` if `hash` was already observed in the active or previous
    /// generation, and marks `hash` in the active generation otherwise.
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

        let prev = cur ^ 1;
        let prev_gen = &self.gens[prev];
        let seen_in_prev = (prev_gen[w1].load(Ordering::Relaxed) & m1) != 0
            && (prev_gen[w2].load(Ordering::Relaxed) & m2) != 0;

        if (a1 & m1) == 0 {
            active_gen[w1].fetch_or(m1, Ordering::Relaxed);
        }
        if (a2 & m2) == 0 {
            active_gen[w2].fetch_or(m2, Ordering::Relaxed);
        }
        let marked = self
            .inserts
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        if marked >= self.reset_threshold {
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

/// One snapshot-validated persisted `PartitionSynopsis` ready for batch
/// installation into [`PartitionCache`].
pub(crate) struct CachedSynopsisInstall {
    pub(crate) index: LogicalIndexId,
    pub(crate) tree_key: TreeKey,
    pub(crate) partition: PartitionKey,
    pub(crate) epoch: u64,
    pub(crate) synopsis: Arc<PartitionSynopsis>,
}

/// One snapshot-validated canonical `f32` vector from a leaf, ready for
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
/// partition search bodies, persisted Partition Synopses, and canonical record
/// vectors.
///
/// Shards share one global `capacity_bytes`, `total_bytes`, and per-queue byte
/// counters (`Small`, `Main`, `Internal`, `Record`), so a single large
/// `InternalGraph` (`> capacity_bytes / NUM_SHARDS`) is never rejected by a
/// per-shard cap and S3-FIFO admission and eviction use consistent global queue
/// accounting across all shards. Each shard runs O(1) S3-FIFO over intrusive
/// doubly linked queues, an intrusive XXH3 hash table (zero SipHash or vtable
/// dispatch), and compact `u64` ghost-history digests reserved for `Leaf` and
/// `Synopsis` entries.
pub(crate) struct PartitionCache {
    capacity_bytes: u64,
    total_bytes: AtomicU64,
    /// Globally accounted bytes resident in each [`QueueKind`] across all shards.
    queue_bytes: [AtomicU64; 4],
    evict_cursor: AtomicUsize,
    doorkeeper: RecordDoorkeeper,
    shards: [ShardLock; NUM_SHARDS],
    #[cfg(test)]
    write_lock_acquisitions: AtomicUsize,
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
/// intrusive queues (`Small`, `Main`, `Internal`, and `Record` indexed by
/// [`QueueKind`]).
struct CacheShard {
    buckets: Vec<u32>,
    len: usize,
    arena: Vec<ArenaSlot>,
    free_head: u32,
    queues: [IntrusiveQueue; 4],
    /// Recent small-queue eviction history (`Leaf`/`Synopsis` only) as compact
    /// 64-bit XXH3 key digests.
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
            queues: [IntrusiveQueue::new(); 4],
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
        QueueKind::ALL[((self.0 >> 2) & 0b11) as usize]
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

/// Distinguishes probationary leaf/synopsis entries, graduated leaf/synopsis
/// entries, dedicated internal routing entries, and residual-capacity record
/// vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum QueueKind {
    Small = 0,
    Main = 1,
    Internal = 2,
    Record = 3,
}

impl QueueKind {
    const ALL: [Self; 4] = [Self::Small, Self::Main, Self::Internal, Self::Record];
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
    /// or decremented a referenced Main/Internal/Record entry
    /// (`graduated_small_bytes == 0`), recording the active queue's pre-step
    /// length so callers never cycle back onto the same slot in one lock hold.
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
    added: [u64; 4],
    removed: [u64; 4],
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
                .saturating_add(self.added[2])
                .saturating_add(self.added[3]),
            self.removed[0]
                .saturating_add(self.removed[1])
                .saturating_add(self.removed[2])
                .saturating_add(self.removed[3]),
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
/// Eviction drains `Record` entries first, then non-internal S3-FIFO leaf and
/// synopsis queues (`Small` and `Main`), and touches `Internal` routing entries
/// only when no unprotected lower-tier victim exists.
#[derive(Clone, Copy, Eq, PartialEq)]
enum EvictTier {
    /// Drain the residual-capacity `Record` queue before touching leaves or
    /// synopses.
    Record,
    /// Drain only the globally preferred leaf/synopsis S3-FIFO queue.
    PrimaryNonInternal,
    /// Drain either leaf/synopsis queue (`Small` or `Main`, preferred first).
    AnyNonInternal,
    /// Drain the `Internal` queue once lower-tier queues have no victim.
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
    /// Creates a cache holding at most `capacity_bytes` of decoded bodies,
    /// synopses, and record vectors across all shards combined.
    ///
    /// A zero capacity disables caching: lookups and installs skip locking and
    /// hashing completely.
    #[must_use]
    pub(crate) fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            total_bytes: AtomicU64::new(0),
            queue_bytes: std::array::from_fn(|_| AtomicU64::new(0)),
            evict_cursor: AtomicUsize::new(0),
            doorkeeper: RecordDoorkeeper::new(capacity_bytes),
            shards: std::array::from_fn(|_| ShardLock(RwLock::new(CacheShard::new()))),
            #[cfg(test)]
            write_lock_acquisitions: AtomicUsize::new(0),
        }
    }

    /// Returns the configured global byte capacity.
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[inline]
    fn queue_bytes(&self, kind: QueueKind) -> u64 {
        self.queue_bytes[kind as usize].load(Ordering::Acquire)
    }

    /// Globally accounted bytes held by non-record entries (`Internal` + `Leaf`
    /// + `Synopsis`).
    #[inline]
    fn non_record_bytes(&self) -> u64 {
        self.queue_bytes(QueueKind::Internal)
            .saturating_add(self.queue_bytes(QueueKind::Small))
            .saturating_add(self.queue_bytes(QueueKind::Main))
    }

    /// Global S3-FIFO small-queue byte target relative to non-internal capacity,
    /// shared consistently by admission and eviction across all shards.
    #[inline]
    fn small_target_bytes(&self) -> u64 {
        let internal = self.queue_bytes(QueueKind::Internal);
        self.capacity_bytes.saturating_sub(internal) / SMALL_QUEUE_DIVISOR
    }

    /// Computes unprotected bytes remaining in `Small` and `Main` alongside
    /// whether leaf/synopsis eviction should prefer `Small` over `Main`.
    #[inline]
    fn leaf_evict_state(
        &self,
        protected_bytes: &[u64; 4],
        respect_protected: bool,
    ) -> (bool, u64, u64) {
        let global_small = self.queue_bytes(QueueKind::Small);
        let global_main = self.queue_bytes(QueueKind::Main);
        let global_internal = self.queue_bytes(QueueKind::Internal);
        let prot_small = if respect_protected {
            protected_bytes[QueueKind::Small as usize]
        } else {
            0
        };
        let prot_main = if respect_protected {
            protected_bytes[QueueKind::Main as usize]
        } else {
            0
        };
        let avail_small = global_small.saturating_sub(prot_small);
        let avail_main = global_main.saturating_sub(prot_main);
        let small_target =
            self.capacity_bytes.saturating_sub(global_internal) / SMALL_QUEUE_DIVISOR;
        let prefer_small = avail_small > 0 && (global_small > small_target || avail_main == 0);
        (prefer_small, avail_small, avail_main)
    }

    /// Selects the lowest-priority tier that still holds unprotected bytes so
    /// `Internal`-full caches jump straight to [`EvictTier::Internal`] without
    /// scanning empty lower tiers across all shards.
    #[inline]
    fn initial_evict_tier(&self, protected_bytes: &[u64; 4], respect_protected: bool) -> EvictTier {
        let prot_record = if respect_protected {
            protected_bytes[QueueKind::Record as usize]
        } else {
            0
        };
        if self
            .queue_bytes(QueueKind::Record)
            .saturating_sub(prot_record)
            > 0
        {
            return EvictTier::Record;
        }
        let (_, avail_small, avail_main) =
            self.leaf_evict_state(protected_bytes, respect_protected);
        if avail_small > 0 || avail_main > 0 {
            EvictTier::PrimaryNonInternal
        } else {
            EvictTier::Internal
        }
    }

    /// Applies aggregated shard byte deltas to global atomic counters under the
    /// shard write lock, returning the resulting `total_bytes`.
    #[inline]
    fn apply_deltas(&self, deltas: QueueDeltas, added_total: u64, removed_total: u64) -> u64 {
        // Apply net additions before net removals so sums across queues never
        // transiently under-count during cross-queue replacements.
        for q in 0..4 {
            if deltas.added[q] > deltas.removed[q] {
                apply_atomic_delta(&self.queue_bytes[q], deltas.added[q], deltas.removed[q]);
            }
        }
        for q in 0..4 {
            if deltas.removed[q] > deltas.added[q] {
                apply_atomic_delta(&self.queue_bytes[q], deltas.added[q], deltas.removed[q]);
            }
        }
        apply_atomic_delta(&self.total_bytes, added_total, removed_total)
            .unwrap_or_else(|| self.total_bytes.load(Ordering::Acquire))
    }

    /// Looks up a batch of bodies, locking each touched shard at most once and
    /// emitting one batched `ktann.cache.lookup` counter increment per observed
    /// `(level, result)` pair.
    ///
    /// `req_at(i)` yields the key and snapshot `cache_epoch` of request `i`. An
    /// equal epoch is a hit. A cached older epoch reports `StaleMiss` under the
    /// shard read lock without taking the write lock; installation of the newer
    /// body or natural S3-FIFO eviction replaces it. An older `Internal` body is
    /// still returned so the caller can catch it up through `ChildDelta`;
    /// callers tell it apart from a hit by [`CachedBody::epoch`]. A cached newer
    /// epoch means the caller holds a historical snapshot and reports `Miss`.
    #[must_use]
    pub(crate) fn lookup_batch<'a>(
        &self,
        len: usize,
        req_at: impl Fn(usize) -> (CacheKeyRef<'a>, u64),
    ) -> Vec<Option<Arc<CachedBody>>> {
        self.lookup_payload_batch(len, req_at, CachePayload::as_body)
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
        self.install_payload_batch(
            items.into_iter().map(|(key, body)| {
                let epoch = body.epoch();
                let bytes = body_entry_bytes(key.tree_key.as_bytes().len(), body.bytes());
                InstallItem {
                    key,
                    epoch,
                    bytes,
                    payload: CachePayload::Body(body),
                }
            }),
            false,
        );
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
    /// Callers MUST supply each leaf's snapshot `PartitionHeader::cache_epoch()`
    /// (its Leaf Counter epoch), which advances with every Synopsis expansion.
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
        self.install_payload_batch(
            items.into_iter().map(|item| {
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
            }),
            false,
        );
    }

    /// Looks up a batch of epoch-validated canonical `f32` `VectorRecord`
    /// vectors for leaf candidates, locking each touched shard at most once
    /// and emitting batched `ktann.cache.lookup{level="record", ...}` metrics.
    ///
    /// When no `Record` entries are resident (`queue_bytes[Record] == 0`),
    /// bypasses hashing and all shard read locks entirely.
    ///
    /// Callers MUST supply the leaf's snapshot `PartitionHeader::cache_epoch()`.
    /// Any membership change to that leaf, in every state, strictly increments its
    /// monotonic `cache_epoch`, so `(index, tree_key, partition, record_id, epoch)`
    /// uniquely identifies the exact validated vector across all snapshots and
    /// processes.
    #[must_use]
    pub(crate) fn lookup_record_batch(
        &self,
        index: LogicalIndexId,
        requests: &[(&TreeKey, PartitionKey, &[u8], u64)],
    ) -> Vec<Option<Arc<[f32]>>> {
        if requests.is_empty() {
            return Vec::new();
        }
        if self.capacity_bytes == 0 || self.queue_bytes(QueueKind::Record) == 0 {
            metrics::cache_lookup_batch(
                PartitionKind::Record,
                CacheLookupResult::Miss,
                requests.len() as u64,
            );
            return vec![None; requests.len()];
        }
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

    /// Lock-free pre-decode admission gate for one `PartitionKind::Record` miss.
    ///
    /// Rejects immediately (without touching the doorkeeper or allocating an
    /// `Arc<[f32]>`) when non-record entries (`Internal` + `Leaf` + `Synopsis`)
    /// already leave no residual capacity for this record. Otherwise marks the
    /// lock-free doorkeeper and admits on 1st touch while `total_bytes +
    /// pending_bytes + estimated_bytes <= capacity_bytes`, requiring a 2nd
    /// touch once capacity is full so 1-hit rerank misses pay zero heap
    /// allocations and zero shard write locks.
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
        if self.non_record_bytes().saturating_add(estimated_bytes) > self.capacity_bytes {
            return false;
        }
        let seen = self.doorkeeper.check_and_mark(key.hash_u64());
        seen || self
            .total_bytes
            .load(Ordering::Acquire)
            .saturating_add(pending_bytes)
            .saturating_add(estimated_bytes)
            <= self.capacity_bytes
    }

    /// Publishes a batch of `Record` entries already admitted through
    /// [`Self::should_admit_record`], skipping redundant doorkeeper probing.
    pub(crate) fn install_admitted_record_batch(&self, items: Vec<CachedRecordInstall>) {
        self.install_payload_batch(
            items.into_iter().map(|item| {
                let bytes = record_entry_bytes(
                    item.tree_key.as_bytes().len(),
                    item.record_id.len(),
                    item.vector.len(),
                );
                InstallItem {
                    key: CacheKey::record(
                        item.index,
                        item.tree_key,
                        item.partition,
                        item.record_id,
                    ),
                    epoch: item.epoch,
                    bytes,
                    payload: CachePayload::Record(item.vector),
                }
            }),
            true,
        );
    }

    /// Publishes a batch of snapshot-validated canonical `f32` record vectors
    /// from leaves, gating 1-hit entries once capacity is full via
    /// [`Self::should_admit_record`] and evicting only within
    /// [`QueueKind::Record`].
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
    fn install_payload_batch(
        &self,
        mut items: impl ExactSizeIterator<Item = InstallItem>,
        record_only: bool,
    ) {
        if items.len() == 0 {
            return;
        }
        if self.capacity_bytes == 0 {
            emit_oversized_metrics(items.map(|item| item.key.kind));
            return;
        }
        if items.len() == 1 {
            self.install_slots(&mut [items.next()], record_only);
            return;
        }
        let mut slots: Vec<_> = items.map(Some).collect();
        self.install_slots(&mut slots, record_only);
    }

    /// Unified shard-batched install core for single-item and multi-item
    /// installs.
    ///
    /// Oversized items (and all items when `capacity_bytes == 0`, or record
    /// items when non-record entries leave no residual space) are dropped
    /// before hashing or acquiring any shard lock. Single-item installs bypass
    /// multi-item shard grouping and per-shard protection tables via
    /// [`for_each_shard_group`] and [`ProtectedSet::Single`]. Locks each
    /// touched shard once, runs bounded local eviction protecting newly
    /// installed slots, resolves any remaining global excess round-robin across
    /// shards, and drops evicted payloads and emits metrics outside every lock.
    fn install_slots(&self, slots: &mut [Option<InstallItem>], record_only: bool) {
        let batch_len = slots.len();
        if batch_len == 0 {
            return;
        }
        let mut counts = [[0_u64; CacheInstallResult::ALL.len()]; PartitionKind::ALL.len()];
        let mut evicted = Vec::new();
        let mut protected = ProtectedSet::None;
        let mut protected_bytes = [0_u64; 4];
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
                if record_only
                    && self.non_record_bytes().saturating_add(item.bytes) > self.capacity_bytes
                {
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
                let mut local_protected_bytes = [0_u64; 4];
                for (idx, hash) in group {
                    let Some(item) = slots[idx].take() else {
                        continue;
                    };
                    let kind_idx = item.key.kind.index();
                    let item_bytes = item.bytes;
                    if let Some((entry, queue)) = shard.insert_entry(
                        hash,
                        item,
                        small_target_bytes,
                        &mut deltas,
                        &mut evicted,
                    ) {
                        protected.record(s, entry, batch_len);
                        protected_bytes[queue as usize] =
                            protected_bytes[queue as usize].saturating_add(item_bytes);
                        local_protected_bytes[queue as usize] =
                            local_protected_bytes[queue as usize].saturating_add(item_bytes);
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
                        record_only,
                        &protected_bytes,
                        &local_protected_bytes,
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
                total_after = self.evict_global_excess(
                    defer,
                    record_only,
                    &protected,
                    &protected_bytes,
                    &mut evicted,
                );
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
                self.queue_bytes[queue as usize].fetch_sub(bytes, Ordering::AcqRel);
                *total = self.total_bytes.fetch_sub(bytes, Ordering::AcqRel) - bytes;
                Some(bytes)
            }
            EvictStep::Demoted {
                graduated_small_bytes,
                ..
            } if graduated_small_bytes > 0 => {
                // Increment `Main` before decrementing `Small` so `Small + Main`
                // never transiently dips below the true resident bytes.
                self.queue_bytes[QueueKind::Main as usize]
                    .fetch_add(graduated_small_bytes, Ordering::AcqRel);
                self.queue_bytes[QueueKind::Small as usize]
                    .fetch_sub(graduated_small_bytes, Ordering::AcqRel);
                None
            }
            EvictStep::Demoted { .. } | EvictStep::Empty => None,
        }
    }

    /// Evicts cold unprotected entries locally while holding `shard`'s write lock.
    ///
    /// Bounds local work to `net_added` when peer shards also hold entries so
    /// concurrent multi-shard installs do not drain shard 0 for peer excess.
    /// Respects tier isolation (`Record` -> `Small`/`Main` -> `Internal`), and
    /// steps `Internal` directly when no unprotected lower-tier entries exist.
    #[expect(
        clippy::too_many_arguments,
        reason = "local eviction borrows shard lock, running totals, tier mode, protection accounting, and evicted sink without intermediate wrappers"
    )]
    fn evict_local_shard(
        &self,
        shard: &mut CacheShard,
        mut total: u64,
        net_added: u64,
        record_only: bool,
        protected_bytes: &[u64; 4],
        local_protected_bytes: &[u64; 4],
        is_protected: &impl Fn(&CacheSlot) -> bool,
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        let mut freed = 0_u64;
        while total > self.capacity_bytes {
            let single_shard = shard.total_bytes() >= total;
            if !single_shard && freed >= net_added {
                break;
            }
            let (prefer_small, tier) = if record_only
                || self
                    .queue_bytes(QueueKind::Record)
                    .saturating_sub(protected_bytes[QueueKind::Record as usize])
                    > 0
            {
                (false, EvictTier::Record)
            } else {
                let (prefer_small, avail_small, avail_main) =
                    self.leaf_evict_state(protected_bytes, true);
                if avail_small == 0 && avail_main == 0 {
                    (false, EvictTier::Internal)
                } else {
                    let local_avail_small = shard
                        .queue(QueueKind::Small)
                        .bytes
                        .saturating_sub(local_protected_bytes[QueueKind::Small as usize]);
                    let local_avail_main = shard
                        .queue(QueueKind::Main)
                        .bytes
                        .saturating_sub(local_protected_bytes[QueueKind::Main as usize]);
                    let other_shards_have_primary = if prefer_small {
                        avail_small > local_avail_small
                    } else {
                        avail_main > local_avail_main
                    };
                    let tier = if other_shards_have_primary {
                        EvictTier::PrimaryNonInternal
                    } else {
                        EvictTier::AnyNonInternal
                    };
                    (prefer_small, tier)
                }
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
    /// Protects entries installed by the current batch across shards and starts
    /// directly at the lowest-priority tier that holds unprotected entries
    /// (`Record` -> `Small`/`Main` -> `Internal`), skipping empty lower tiers
    /// without acquiring wasted shard locks. When `record_only` is true, never
    /// evicts non-record queues, lifting protection on the batch's own records
    /// if concurrent non-record installs exhausted residual capacity.
    fn evict_global_excess(
        &self,
        defer_shard: Option<usize>,
        record_only: bool,
        protected: &ProtectedSet,
        protected_bytes: &[u64; 4],
        evicted: &mut Vec<CachePayload>,
    ) -> u64 {
        let mut shard_idx = self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (NUM_SHARDS - 1);
        if defer_shard == Some(shard_idx) {
            shard_idx = (shard_idx + 1) & (NUM_SHARDS - 1);
        }
        let mut visited = 0_usize;
        let mut empty_streak = 0_usize;
        let mut respect_protected = true;
        let mut tier = if record_only {
            EvictTier::Record
        } else {
            self.initial_evict_tier(protected_bytes, respect_protected)
        };

        let result = loop {
            let current = self.total_bytes.load(Ordering::Acquire);
            if current <= self.capacity_bytes {
                break current;
            }
            if record_only && self.queue_bytes(QueueKind::Record) == 0 {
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
                let prefer_small = matches!(
                    tier,
                    EvictTier::PrimaryNonInternal | EvictTier::AnyNonInternal
                ) && self.leaf_evict_state(protected_bytes, respect_protected).0;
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
                    if record_only {
                        if respect_protected {
                            respect_protected = false;
                        } else {
                            break self.total_bytes.load(Ordering::Acquire);
                        }
                    } else {
                        match tier {
                            EvictTier::Record => {
                                let (_, avail_small, avail_main) =
                                    self.leaf_evict_state(protected_bytes, respect_protected);
                                tier = if avail_small > 0 || avail_main > 0 {
                                    EvictTier::PrimaryNonInternal
                                } else {
                                    EvictTier::Internal
                                };
                            }
                            EvictTier::PrimaryNonInternal => tier = EvictTier::AnyNonInternal,
                            EvictTier::AnyNonInternal => tier = EvictTier::Internal,
                            EvictTier::Internal if respect_protected => {
                                respect_protected = false;
                                tier = self.initial_evict_tier(protected_bytes, false);
                            }
                            EvictTier::Internal => break self.total_bytes.load(Ordering::Acquire),
                        }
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
        #[cfg(test)]
        self.write_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        self.shards[idx]
            .0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Returns the total number of cached entries across all shards.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        (0..NUM_SHARDS).map(|s| self.read_shard(s).len).sum()
    }

    /// Returns the globally accounted bytes of all cached entries.
    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> u64 {
        self.total_bytes.load(Ordering::Acquire)
    }

    /// Returns the cumulative shard write-lock acquisitions since creation or
    /// the last reset.
    #[cfg(test)]
    pub(super) fn write_lock_acquisitions(&self) -> usize {
        self.write_lock_acquisitions.load(Ordering::Relaxed)
    }

    /// Resets the test write-lock acquisition counter to zero.
    #[cfg(test)]
    pub(super) fn reset_write_lock_acquisitions(&self) {
        self.write_lock_acquisitions.store(0, Ordering::Relaxed);
    }

    /// Returns `(live_slots, total_arena_slots, total_ghost_entries)` across
    /// all shards for memory-overhead assertions.
    #[cfg(test)]
    pub(super) fn arena_and_ghost_stats(&self) -> (usize, usize, usize) {
        let mut live = 0_usize;
        let mut arena = 0_usize;
        let mut ghost = 0_usize;
        for s in 0..NUM_SHARDS {
            let guard = self.read_shard(s);
            live += guard.len;
            arena += guard.arena.len();
            ghost += guard.ghost_set.len();
        }
        (live, arena, ghost)
    }

    /// Verifies every shard's intrusive links, hash table, free list, ghost
    /// history, and global per-queue byte accounting in tests.
    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        let mut sum_bytes = 0_u64;
        let mut sum_queue_bytes = [0_u64; 4];
        for shard_lock in &self.shards {
            let guard = shard_lock
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.assert_invariants();
            sum_bytes += guard.total_bytes();
            for (sum, queue) in sum_queue_bytes.iter_mut().zip(&guard.queues) {
                *sum += queue.bytes;
            }
        }
        assert_eq!(sum_bytes, self.total_bytes.load(Ordering::Acquire));
        for (sum, counter) in sum_queue_bytes.iter().zip(&self.queue_bytes) {
            assert_eq!(*sum, counter.load(Ordering::Acquire));
        }
        assert!(sum_bytes <= self.capacity_bytes);
    }
}

impl CacheShard {
    #[inline]
    const fn total_bytes(&self) -> u64 {
        self.queues[0].bytes + self.queues[1].bytes + self.queues[2].bytes + self.queues[3].bytes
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

    /// Performs a read-locked typed payload lookup at snapshot `epoch`.
    ///
    /// An equal epoch is a `Hit` and bumps the saturating 2-bit frequency. An
    /// older epoch is a `StaleMiss`, returning the payload only for kinds that
    /// catch up incrementally ([`PartitionKind::returns_stale`]). A newer epoch
    /// belongs to a later snapshot and is a `Miss`.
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
        if slot.epoch < epoch {
            let stale = if key.kind.returns_stale() {
                extract(&slot.payload)
            } else {
                None
            };
            return (stale, CacheLookupResult::StaleMiss);
        }
        (None, CacheLookupResult::Miss)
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

    /// Compacts `arena` and `buckets` once more than 50% of a large arena is
    /// vacant (or an arena over 64 slots drains completely empty), rebuilding
    /// dense FIFO queues without an auxiliary remap table and releasing RSS.
    fn maybe_compact(&mut self) {
        let sparse =
            self.arena.len() > COMPACT_MIN_ARENA && self.len.saturating_mul(2) < self.arena.len();
        if !sparse && !(self.len == 0 && self.arena.len() > 64) {
            return;
        }
        let mut old_arena = std::mem::take(&mut self.arena);
        let old_queues = std::mem::replace(&mut self.queues, [IntrusiveQueue::new(); 4]);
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
    /// and assigned [`QueueKind`] on install or `None` when skipped as stale.
    fn insert_entry(
        &mut self,
        hash: u64,
        item: InstallItem,
        small_target_bytes: u64,
        deltas: &mut QueueDeltas,
        evicted: &mut Vec<CachePayload>,
    ) -> Option<(ProtectedSlot, QueueKind)> {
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
                        if match (old.entries(), new.entries()) {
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
        // Internal routing bodies and graphs enter `Internal` so lower-tier
        // churn evicts `Record` and `Small`/`Main` first. Records enter
        // `Record` so they only consume residual capacity and never pollute
        // `Small` or `ghost_set`. Ghost hits and large leaves/synopses enter
        // `Main`; ordinary leaves and synopses enter `Small`.
        let queue = match key.kind {
            PartitionKind::Internal => QueueKind::Internal,
            PartitionKind::Record => QueueKind::Record,
            PartitionKind::Leaf | PartitionKind::Synopsis => {
                if self.ghost_set.contains(&hash) || bytes > small_target_bytes {
                    QueueKind::Main
                } else {
                    QueueKind::Small
                }
            }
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
        Some((
            ProtectedSlot {
                partition,
                hash,
                epoch,
            },
            queue,
        ))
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
            EvictTier::Record => self.pick_unprotected_head(QueueKind::Record, is_protected),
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
        let dest = match queue {
            QueueKind::Internal => QueueKind::Internal,
            QueueKind::Record => QueueKind::Record,
            QueueKind::Small | QueueKind::Main => QueueKind::Main,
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
    /// bounded relative to the shard's live leaf/synopsis count.
    fn ghost_insert(&mut self, hash: u64) {
        if self.ghost_set.insert(hash) {
            self.ghost_order.push_back(hash);
        }
        self.trim_ghost(false);
    }

    /// Bounds ghost history relative to live `Small + Main` entries, optionally
    /// shrinking oversized tables during arena compaction.
    fn trim_ghost(&mut self, shrink: bool) {
        let leaf_len = self.queues[QueueKind::Small as usize]
            .len
            .saturating_add(self.queues[QueueKind::Main as usize].len);
        let limit = leaf_len.saturating_mul(2).saturating_add(64);
        while self.ghost_set.len() > limit {
            let Some(front) = self.ghost_order.pop_front() else {
                break;
            };
            self.ghost_set.remove(&front);
        }
        let shrink_cap = limit.saturating_mul(2).max(128);
        if shrink && self.ghost_set.capacity() > shrink_cap {
            self.ghost_set.shrink_to(limit);
        }
        if shrink && self.ghost_order.capacity() > shrink_cap {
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
                match slot.flags.kind() {
                    PartitionKind::Internal => assert_eq!(kind, QueueKind::Internal),
                    PartitionKind::Record => assert_eq!(kind, QueueKind::Record),
                    PartitionKind::Leaf | PartitionKind::Synopsis => {
                        assert!(matches!(kind, QueueKind::Small | QueueKind::Main));
                    }
                }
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
