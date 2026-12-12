# Decouple asynchronous local graph maintenance and epoch-log catch-up

Synchronous transactional graph patching forced leaf splits and merges to lock,
scan, rebuild, and commit full parent HNSW payloads inside the same transaction
as Child Entry edits, creating severe write amplification, parent-headroom
blocking, and separate graph-aware topology state machines.

Instead, KTANN decouples partition-local HNSW maintenance from tree topology
transitions while keeping every committed state searchable and every search
result independent of `PartitionCache` warmth:

- **Unified topology engine**: Internal and leaf splits/merges always run the
  same single `split` / `merge` state machine and update only Child Entries,
  internal `PartitionHeader` metadata (`cache_epoch += 1` per membership
  commit, `child_edits += added + removed`, and a 16-byte commutative
  homomorphic `child_digest`), and a bounded key-only `ChildDelta` epoch log
  (`CHILD_DELTA_WINDOW = 256`). Topology transitions never synchronously rewrite
  persisted graphs.
- **Independent asynchronous graph commits, including for split targets**:
  `Ready` internal partitions build, drift-rebuild
  (`child_edits - graph_edits >= graph_drift_soft`), or drop stale `< GRAPH_MIN_NODES`-entry
  graphs asynchronously under livelock-free monotonic `graph_epoch < build_epoch`
  fencing without bumping `cache_epoch` or writing a `ChildDelta`. Internal
  split targets are promoted at `graph_epoch = 0` and built afterwards like any
  other `Ready` partition: building a wide target costs seconds of CPU
  (about 1.3-2.3 s for 13k children at `M = 16`, `ef_construction = 200`),
  which would hold the three-body `DrainingSplit` window open, while routing a
  graphless target exactly costs only about a millisecond per visit until its
  build commits.
- **Chunked `base_keys` and cache-warmth deterministic bridging**: Each
  persisted graph embeds its sorted `base_keys` inside its chunked payload and
  binds them offline via `GraphDescriptor::binding`, so graphs remain
  self-verifying even after base children are deleted. Both warm remote readers
  (`BaseInternalBody + Overlay` updated via `ChildDelta` catch-up) and cold
  readers (`base_to_body` alignment) never score tombstoned base nodes, bridge
  around tombstones deterministically via 1-hop layer-0 CSR traversal, score
  live `added` children deterministically, and fall back to exact routing once
  drift exceeds `Δ_hard`.

See [Partition-local HNSW](../design/partition-local-hnsw.md),
[Storage](../design/storage.md), [Search](../design/search.md#8-partition-cache),
and [Maintenance](../design/maintenance.md#7-decoupled-asynchronous-local-graph-maintenance).
