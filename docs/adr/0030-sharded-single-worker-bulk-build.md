# Sharded, direct-loading, single-worker Bulk Build

## Context

Monolithic offline whole-index artifacts and single-lane sequential loading
created high disk amplification, peak memory, and serial KV bottlenecks on large
(`10M–10B`) builds. An embedded multi-worker scheduler over KV-leased units and a
shared POSIX workspace did not scale either: at `10B` it relied on cross-host
`flock`, durable shared scratch of the input's size, and per-unit lease traffic,
while still concentrating whole-tree upper-level planning on one worker.

## Decision

1. **Segment immutable `InputSnapshot` files and emit serving KVs directly.**
   `InputSnapshotWriter` writes bounded checksummed segments sealed by
   `segments.bin` and `InputManifest`; Bulk Build streams canonical serving KVs
   directly into the hidden `Building` index across fenced pipelined writer
   lanes without intermediate whole-index serving files.
2. **Partition work with a deterministic `ShardPlan` and run one unified
   resident-or-spill pipeline in one worker.** A strided full-segment sample
   defines quantile Record-ID buckets for global deduplication and Coarse
   Shards. Builds that fit `memory_bytes` stay resident with zero filesystem
   I/O; larger builds spill checksummed shard files into a process-private
   local directory. Upper-tree planning holds at most a `memory_bytes`-derived
   number of leaf centroids, planning level 2 per spatially coherent group of
   Coarse Shards for larger trees.
3. **Keep distributed coordination out of the embedded library.** A worker
   claims a fresh epoch by installing a random writer token that every serving
   write conflict-protects; a restart re-runs from the snapshot in a new epoch.
   Distributing one build across machines belongs to external engines (for
   example Spark or Ray) through stage-level primitives, not to an embedded
   scheduler, lease protocol, or shared-filesystem workspace.
4. **Verify exact conservation via 512-bit `LtHash` digests and publish
   atomically.** Internal homomorphic multiset digests prove global ID
   uniqueness, `RecordLocation == LeafEntry` membership, and
   `Partition == ChildEntry` tree closure before sealing `Loaded`. Activation
   flips `Building -> Active` atomically.

See [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).
