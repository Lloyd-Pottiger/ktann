# Sharded, direct-loading, and collaborative Bulk Build

## Context

Monolithic offline whole-index artifacts and single-lane sequential loading
created high disk amplification, peak memory, and serial KV bottlenecks while
blocking multi-worker collaboration on large (`10M–10B`) builds.

## Decision

1. **Segment immutable `InputSnapshot` files and emit serving KVs directly.**
   `InputSnapshotWriter` writes bounded checksummed segments sealed by
   `segments.bin` and `InputManifest`; Bulk Build streams canonical serving KVs
   directly into the hidden `Building` index across fenced pipelined writer
   lanes without intermediate whole-index serving files.
2. **Partition work with a deterministic `ShardPlan` and run one unified
   resident-or-workspace pipeline.** A strided full-segment sample defines
   quantile Record-ID buckets for global deduplication and Coarse Shards (shared
   via `plan-e{epoch}.bin` in collaborative builds). Single-worker builds fitting in
   `memory_bytes` stay resident with zero workspace disk I/O; constrained or
   multi-worker builds spill checksummed shard files into a `BuildWorkspace`.
3. **Coordinate multi-worker builds through `open_bulk_build` + `complete` and
   compact `BuildUnit` leases.** Workers claim absent `BuildUnit` keys with
   renewable leases, take over expired leases cleanly, and commit `Complete`
   counts and digests without a built-in scheduler daemon.
4. **Verify exact conservation via 512-bit `LtHash` digests and publish
   atomically.** Internal homomorphic multiset digests prove global ID
   uniqueness, `RecordLocation == LeafEntry` membership, and
   `Partition == ChildEntry` tree closure before sealing `Loaded`. Activation flips
   `Building -> Active` atomically (with opt-in pre-activation frozen backend
   validation verified against cryptographic SHA-512 `LtHash::from_kv`).

See [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).
