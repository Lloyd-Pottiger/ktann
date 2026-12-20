# Cache decoded search bodies with snapshot validation

Each `Runtime` owns a byte-bounded `PartitionCache` organized as independent
typed Clock tiers: `Internal`, `Leaf`, and `Record` share one global
`capacity_bytes` budget under strict `Internal > Leaf > Record` eviction
priority so high-fanout routing bodies are never displaced by leaf or record
churn, while immutable `LeafCenter`s use an independent clamped metadata
budget (disabled when `capacity_bytes == 0`) to avoid cross-tier eviction
cascades. Every partition view carries a checked monotonic `cache_epoch`
advanced on every membership or body change; consumers read snapshot headers
first and reuse cached entries only on exact kind and epoch match.

Lookups take only shard read locks: older cached epochs report lazy `StaleMiss`
without lock upgrades, while newer epochs remain `Miss` so historical snapshots
never evict useful newer data. `Leaf` misses load independently without
singleflight; committed `InternalBody` misses coalesce through drop-safe
singleflight (cancelling a leader transfers leadership cleanly; errors are
never cached or cross-propagated; every follower validates the shared body
against its own snapshot Header). Corruption is never cached, and cache warmth
never alters search results or logical budget accounting. Tier sharding,
doorkeeper gating, and `ChildDelta` catch-up live in
[Search](../design/search.md#8-partition-cache).
