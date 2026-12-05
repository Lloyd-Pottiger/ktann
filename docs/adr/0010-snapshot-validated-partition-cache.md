# Cache decoded search bodies with snapshot validation

Ownership clarification (2026-11-08): each Runtime owns its shared Partition
Cache and byte capacity. The process-wide wording below describes process-local
sharing among that Runtime's operations; separate Runtimes have separate caches.

## Amendment (2026-12-05)

- **16-way sharded S3-FIFO with read-lock lazy stale misses**: `PartitionCache`
  is partitioned into `NUM_SHARDS = 16` cache-line-aligned S3-FIFO shards
  sharing one global `total_bytes: AtomicU64` capacity budget, replacing a
  single global lock and `dyn CacheKeyLike` / SipHash lookups with XXH3-64
  intrusive hash buckets, compact `u64` S3-FIFO ghost digests, and batched
  per-shard lookup/install APIs. Lookups take only the shard read lock: an older
  cached epoch is reported lazily as `StaleMiss` without acquiring a write lock
  and is superseded on install or eviction, while newer cached epochs survive
  historical reads as `Miss`.
- **Compact columnar SoA `LeafBody` and shared `Arc<InternalBody>`**: decoded
  leaves use columnar SoA storage (`src/search/cache/leaf.rs`: packed Record
  IDs with lazy `Bytes` cloning on admission, fused `i8` RaBitQ codes, L2-only
  `recon_norm_sq`, and typed columnar non-Tree-Key `LeafColumns` with lazy
  `NullBitmap`s). Internal bodies omit all-zero `dispersions` and share
  `Arc<InternalBody>` across `Internal -> InternalGraph` cache upgrades and
  maintenance transition plans without deep-cloning centroids.
- **Persisted `PartitionSynopsis` caching (`level = "synopsis"`)**: the original
  statement that Synopses are never cached is superseded for persisted KV
  synopses of non-draining leaves (`header.state() != ReceivingSplit`, keyed by
  `header.cache_epoch`) under `PartitionKind::Synopsis`, strictly from persisted
  KV rows and never synthesized from cached `LeafBody` entries. Level-1
  `ReceivingSplit` leaves treat predicates conservatively as `MayMatch` without
  reading `DrainSynopsis` or caching merged synopses.
- **`Ready`-leaf `VectorRecord` raw LE vector caching (`level = "record"`)**:
  the original statement that Vector Records are never cached is superseded for
  validated canonical raw little-endian vector bytes (`dim * 4` bytes; never
  `OpaquePayload`, never filter fields) of candidates residing in `Ready`
  leaves (`header.state() == PartitionState::Ready`). Entries are keyed by
  `(index_id, tree_key, partition_key, record_id)` and validated against the
  `Ready` leaf's monotonic `PartitionHeader::cache_epoch` within the same
  shared `partition_cache_bytes` budget (`0` disables all caching). Snapshot
  consistency holds across all snapshots and processes (including distributed
  FoundationDB) because every Foreground Mutation touching a `Ready` leaf
  strictly increments `cache_epoch` (and split completion sets
  `primary + drain + 1`). Non-`Ready` leaves bypass record caching, corrupt
  `VectorRecord`s fail closed and are never cached, and cache warmth never
  changes `SearchHit`s, distances, or `SearchBudgetUsage::exact_rerank_candidates`.
  See [Search Design §8](../design/search.md#8-partition-cache).

Search and foreground preparation share a process-wide byte-bounded cache of immutable decoded partition bodies. Internal entries contain Child Partition Key and full-f32 centroid, while leaf entries contain Record ID, RaBitQ7 search data, and exact filter fields. Empty bodies are cached too. State, Header, Synopsis, Vector Record, and Payload are never cached with the body.

Header carries a checked u64 cache epoch. Every transaction that changes the search body increments it exactly once, including Child or Leaf Entry addition, replacement, deletion or movement, body-kind/level changes, target creation, and root promotion. State timestamps or other non-body State changes and Synopsis-only changes do not increment it; overflow is Corruption rather than wraparound. A search first reads the snapshot-visible Header and then looks up the cache. Equal epoch is a hit; a cached older epoch is a miss and is evicted; a cached newer epoch means the query is using a historical snapshot, so it misses without evicting the useful newer entry. Header I/O does not itself consume the distinct logically visited-partition budget.

On miss, the same search transaction scans and decodes the complete body and checks its exact entry count against the initial Header before publishing the entry. The backend's consistent snapshot guarantees that the Header and body belong to the same committed state. It never fills from a separate latest snapshot. Concurrent misses are allowed to duplicate work and race to install equal or newer epochs; KTANN deliberately has no per-key singleflight waiter/cancellation state. Eviction uses one global byte capacity, no pinned roots, and benchmark-selected internal policy. The policy may change without affecting persistent format or public behavior; cache warmth never changes logical search-budget accounting.

Foreground cache use follows [ADR 0023](0023-committed-internal-routing-cache.md).
Graph-aware maintenance can also publish a complete prepared body after known
successful commit, under its committed Header epoch. Uncommitted or
unknown-outcome data never enters the cache. Every consumer still validates the
body against its own snapshot Header; cache publication is not write authority.
