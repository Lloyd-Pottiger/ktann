# Cache decoded search bodies with snapshot validation

Each `Runtime` owns a byte-bounded `PartitionCache` storing immutable decoded
`Leaf` bodies, shared `Arc<InternalBody>` / `InternalGraphBody` projections,
persisted non-draining leaf `PartitionSynopsis` values, and `Ready`-leaf
canonical `Arc<[f32]>` record vectors. Every `PartitionHeader` carries a
checked monotonic `cache_epoch` incremented on every membership or body change;
consumers read snapshot Headers first and reuse cached entries only on exact
kind and epoch match.

Lookups take only shard read locks without singleflight waiters: older cached
epochs report lazy `StaleMiss` without lock upgrades, while newer epochs remain
`Miss` so historical snapshots never evict useful newer data. Corruption is
never cached, and cache warmth never alters search results or logical budget
accounting. See [Search](../design/search.md#8-partition-cache).
