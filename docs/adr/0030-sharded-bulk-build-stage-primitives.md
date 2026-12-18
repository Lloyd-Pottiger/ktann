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
   (or distributed two-stage `plan_coarse` / `route_plan_sample`),
   `scatter_records`, and `emit_records` without staging or mounting a POSIX
   snapshot directory. The local driver accepts a re-iterable record source and
   runs zero-disk when resident or through a 2-level bounded-FD `ShuffleStore`
   (`<= 4,096` local partitions, `<= 64` open FDs) when spilling. Serving KVs
   stream directly into the hidden `Building` index across fenced pipelined
   writer lanes without whole-index serving files.
2. **Expose the pipeline as backend-free pure stages plus typed Build Unit
   primitives, not a scheduler.** A driver exports a compact, serializable
   `BuildSpec` (`IndexManifest` + `HardLimits`) so stateless external workers
   (Spark, Ray, Kubernetes jobs) run all pure stages (`plan_from_sample` or
   two-stage `plan_coarse` / `route_plan_sample` / `train_plan_bucket` /
   `finish_plan`, plus `scatter_records`, `merge_summaries`, `shard_map`)
   synchronously with zero `Runtime` or storage-adapter dependency. At `1B–10B`
   scale (`<= 65,536` Coarse Shards), two-stage planning splits the `128 * k`
   training sample across up to `256` parallel L1 bucket workers (`~100 MiB`
   worker RAM, `<= 256 MiB` driver RAM) and still emits one standard `BuildPlan`
   without altering downstream stages. `BuildPlan` stores coarse centers and
   optional super-centers as canonical `i8` centroid codes (~4x smaller than
   `f32`), handles exact and tangential `i8`-collapsing duplicate spikes at plan
   time via multi-shard Record-ID hash salting (`shard_offsets`) in a single
   Scatter pass rather than a post-Scatter sub-scatter wave, and routes scatter
   batches with the shared exact-integer SIMD centroid dot kernel.
   `route_plan_sample` and `scatter_records` stream plain self-delimiting,
   concatenable rows in O(1) scratch memory, and `emit_shard` returns plain
   concatenable per-bucket location slices plus an optional `ShardUpper`,
   eliminating hundreds of millions of per-`(shard, bucket)` /
   per-`(split, shard)` framed artifacts at 10B scale while compact barrier and
   upper-centroid tokens (`BuildSpec`, `CoarsePlan`, `PlanBucket`, `BuildPlan`,
   `ScatterSummary`, `ShardMap`, `ShardUpper`, `WriterGrant`, `UnitReceipt`)
   share one versioned, checksummed `to_bytes`/`from_bytes` frame whose layout
   is not a public contract. External engines schedule and shuffle rows by
   `ShardMap`'s typed routing accessors (`remap_shard`, `shard_unit`,
   `tree_top_unit`, `records_unit`) and repartition/sort source records natively
   by `ShardMap::id_bucket`. KTANN keeps no scheduler, lease protocol, or
   shared-filesystem workspace.
3. **Fix work with a deterministic Shard Map and bit-partitioned keys.**
   Record-ID buckets, Coarse Shards, `BulkBuildOptions`, contiguous quantile
   light Tree Key intervals, per-shard `Light` `TreeId` slices
   (`LIGHT_TREE_ID_STRIDE = 2^32`) and multi-shard heavy `PartitionKey` slices
   (`SHARD_KEY_STRIDE = 2^24`), and two-wave Build Units (`EmitShard`,
   then `EmitTreeTop` + `EmitRecords`) are deterministic functions of the build
   inputs and the plan's pinned memory budget. Multi-shard heavy trees above the
   3-level threshold emit shard-local level-2 partitions directly inside
   `EmitShard`, keeping level-2 construction single-pass without persisting
   intermediate shard state across waves. A claimed monotonic epoch binds the
   Shard Map digest and `map_epoch` under `get_for_update` (re-claiming the
   same map preserves `map_epoch` and existing units while fencing older
   writers; switching maps bumps `map_epoch = epoch` and atomically clears
   serving data and `UnitAttempt` keys inside the claim transaction). Each unit
   attempt claims a monotonic per-unit `UnitAttempt` (`0x09`) counter before
   emitting, clears its disjoint key slice on retries (`attempt > 1`), and
   conflict-protects `(IndexManifest, BuildState, UnitAttempt(unit))` on every
   chunk and clear transaction, so stale writers and losing speculative copies
   cannot commit and partial retries leave no orphans.
4. **Publish from O(1)-size opaque Unit Receipts.** Emitters verify unit-local
   root binding before flushing final tails, self-contained units verify tree
   edge closure when building their receipt tally, and each unit returns an
   opaque canonical O(1)-size role-tagged receipt bound to `(map_epoch,
   shard_map, unit, attempt)`. Publication checks the complete receipt set in
   O(units) memory per the
   [publication equations](../design/bulk-build.md#35-unit-receipts-and-publication)
   (selecting the highest attempt per unit), range-protects and verifies exact
   `0..units` agreement against stored `UnitAttempt` rows, initializes the
   index-wide `KeyAllocator`, clears `BuildState` and `UnitAttempt`, and flips
   `Building -> Active` atomically. Receipts carry no MAC: a caller that could
   forge one can already write the backend; the checks catch driver and builder
   errors.
5. **Run the single-machine build as a local driver over the same
   primitives.** `complete` passes typed values directly when resident, but
   shares stage code, unit planning, fencing, receipts, and publication
   verification with external drivers.

## Consequences

- Per-unit `UnitAttempt` fencing, per-unit retry slice clearing, and
  publication-time `protect_range` verification eliminate orphan KVs from
  interrupted, speculative, or retried attempts without scanning serving data
  or depending on cross-attempt byte determinism.
- Pure-stage outputs survive a failed epoch, and re-claiming the same Shard Map
  preserves already-completed units while fencing stale writers, so a recovered
  driver runs only units without current receipts.
- Bit-partitioned per-shard `PartitionKey` and `Light` `TreeId` slices plus
  contiguous quantile light Tree Key splitters
  ([§3.2](../design/bulk-build.md#32-deterministic-shard-map-and-bit-partitioned-keys))
  guarantee disjoint serving key ownership across shards while leaving valid
  gaps below the `KeyAllocator` high-water mark.
- External engines execute pure stages on stateless workers via `BuildSpec`,
  shuffle plain concatenable `ScatterRows` and `ShardLocations` bytes plus
  `<= 65,536` `ShardUpper` frames via `ShardMap`'s routing accessors, and
  partition/sort their native records by `ShardMap::id_bucket` without any
  POSIX mount or random `pread`.

See [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
