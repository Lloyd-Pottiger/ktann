# Sharded Bulk Build as deterministic stage primitives

## Context

Monolithic offline whole-index artifacts and single-lane sequential loading
created high disk amplification, peak memory, and serial KV bottlenecks on large
(`10M–10B`) builds. An embedded multi-worker scheduler over KV-leased units and a
shared POSIX workspace did not scale either: at `10B` it relied on cross-host
`flock`, durable shared scratch of the input's size, and per-unit lease traffic,
while still concentrating whole-tree upper-level planning on one worker.
Requiring every distributed worker to mount a bespoke POSIX snapshot directory
also conflicted with cloud-native storage (Parquet/Iceberg/S3/GCS) and added
single-threaded pre-staging overhead.

Distributing a build without a full pre-activation scan of the serving range
(tens of TiB at `10B`) needs another argument that no stray KV survives: a
retried, speculative, or superseded worker must not leave keys that the final
index does not account for.

## Decision

1. **Consume source-agnostic record streams and emit serving KVs directly.**
   External engines pass native record streams directly into `plan_from_sample`
   and `ingest_bucket` without staging or mounting a POSIX snapshot directory,
   reading the source once after planning. The local driver accepts a re-iterable record source and
   runs zero-disk when resident or through a 2-level bounded-FD `ShuffleStore`
   (`<= 4,096` local partitions, `<= 64` open FDs) when spilling. Serving KVs
   stream directly into the hidden `Building` index across fenced pipelined
   writer lanes without whole-index serving files.
2. **Expose the pipeline as stage primitives, not a scheduler.** Pure stages
   (`plan_from_sample`, `merge_summaries`, `shard_map`) and Build Units exchange
   opaque Stage Artifacts that carry a format version, plan binding, and
   checksum and are rejected on mismatch; their layouts are not a public
   contract. External engines (Spark, Ray, Kubernetes jobs) schedule and shuffle
   them and repartition/sort source records natively by `BuildPlan::id_bucket`.
   KTANN keeps no scheduler, lease protocol, or shared-filesystem workspace.
3. **Ingest ID-first, then fix work with a deterministic Shard Map and
   bit-partitioned keys.** Wave 0 `IngestBucket` units, one per Record-ID bucket
   of the Build Plan, write every record and reject duplicate Record IDs before
   any clustering spends CPU or KV writes; their routing counts determine the
   Shard Map. Record-ID buckets, Coarse Shards, `BulkBuildOptions`, per-shard
   Partition Key slices (`SHARD_KEY_STRIDE = 2^24`), and the Build Units
   (`IngestBucket`, then `EmitShard`, then `EmitTreeTop` + `EmitLocations`) are
   deterministic functions of the build inputs and the plan's pinned memory
   budget. `EmitLocations` writes each bucket's Record Locations as sorted runs
   because scattered per-shard location writes measured `~6x` slower on
   FoundationDB. Multi-shard heavy trees above the
   3-level threshold emit shard-local level-2 partitions directly inside
   `EmitShard`, keeping level-2 construction single-pass without persisting
   intermediate shard state across waves. Every attempt of a Build Unit writes the same key set with the same
   bytes. A claimed monotonic epoch binds the Build Plan digest under
   `get_for_update` and later the Shard Map digest, and every write
   conflict-protects `(IndexManifest, BuildState)` against that epoch and its
   grant's digest, so stale writers cannot commit.
4. **Publish from opaque Unit Receipts.** Each unit returns an opaque canonical
   receipt carrying its Record-ID interval, Partition Key spans, Tree Manifest
   roots, counts, and 128-bit homomorphic multiset membership and
   closure digests. Publication requires one receipt per unit of the claimed
   epoch, disjoint intervals and spans, one `ROOT` per tree covered by a written
   partition span, exact `expected_items` counts, and both conservation
   equations, then initializes the index-wide `KeyAllocator` to the
   maximum allocated `TreeId` or `PartitionKey` and flips `Building -> Active` atomically.
   Receipts carry no MAC: a caller that could forge one can already write the
   backend; the checks catch driver and builder errors.
5. **Run the single-machine build as a local driver over the same
   primitives.** `complete` passes typed values directly when resident, but
   shares stage code, unit planning, fencing, receipts, and publication
   verification with external drivers.

## Consequences

- Byte determinism of every stage under any parallelism and machine is a
  correctness invariant, not an optimization, and is tested directly.
- Pure-stage outputs survive a failed epoch; a driver holding its grants re-runs
  only units without receipts, and `IngestBucket` units stay re-runnable for the
  whole epoch because their output is input-fixed.
- Bit-partitioned per-shard Partition Key slices (`2 + shard * 2^24`),
  `TREE_TOP_KEY_BASE`, and per-shard `SelfContained` `TreeId` slices
  (`1 + MAX_TOTAL_SHARDS + (shard << 32)`) leave valid gaps below the
  `KeyAllocator` high-water mark.
- External engines partition/sort their native records by `BuildPlan::id_bucket`
  and shuffle `ScatterRows` and `ShardLocations` artifacts by
  `ShardMap::consumers` without any POSIX mount or random `pread`.

See [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
