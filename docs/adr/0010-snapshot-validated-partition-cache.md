# Cache decoded search bodies with snapshot validation

Each `Runtime` owns a byte-bounded `PartitionCache` organized as typed 2-bit
Clock tiers sharing one global `capacity_bytes` budget (`Internal + Leaf +
Record + LeafCenter <= capacity_bytes`): 1-shard `Internal` (so large routing
bodies never hit per-shard caps), 16-shard `Leaf`, 16-shard residual `Record`
gated by a lock-free doorkeeper, and 16-shard immutable `LeafCenter` (capped at
`(capacity_bytes / 16).clamp(16 KiB, 16 MiB).min(capacity_bytes)`) for
foreground writes and drains under strict `Internal` > `Leaf` / `LeafCenter` >
`Record` eviction priority. It stores immutable decoded `Leaf` bodies, shared
`Arc<InternalBody>` projections, leaf canonical `Arc<[f32]>` record vectors,
and immutable `LeafCenter`s. Every partition view carries a checked monotonic
`cache_epoch` advanced on every membership or body change (a leaf's lives in
its commutative Leaf Counter); consumers read snapshot Headers first and reuse
cached entries only on exact kind and epoch match.

Lookups take only shard read locks: older cached epochs report lazy `StaleMiss`
without lock upgrades, while newer epochs remain `Miss` so historical snapshots
never evict useful newer data. `Leaf` misses load independently without
singleflight; committed `InternalBody` cold, expired, and `ChildDelta` catch-up
misses coalesce per `(index, tree, partition, epoch)` through drop-safe
singleflight when caching is enabled (cancelling a leader transfers leadership
cleanly; errors are never cached or cross-propagated; every follower validates
the shared body against its own snapshot Header). Corruption is never cached,
and cache warmth never alters search results or logical budget accounting. See
[Search](../design/search.md#8-partition-cache).
