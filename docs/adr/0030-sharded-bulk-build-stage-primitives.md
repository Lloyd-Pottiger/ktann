# Sharded Bulk Build as deterministic stage primitives

## Context

Monolithic offline whole-index artifacts and single-lane sequential loading
incur high disk amplification, peak memory, and serial KV bottlenecks on large
(`10M–10B`) builds. An embedded multi-worker scheduler over KV-leased units and a
shared POSIX workspace does not scale either: at `10B` it requires cross-host
`flock`, durable shared scratch of the input's size, and per-unit lease traffic,
while concentrating whole-tree upper-level planning on one worker. Requiring
distributed workers to mount a bespoke POSIX snapshot directory also conflicts
with cloud-native storage (Parquet/Iceberg/S3/GCS) and adds single-threaded
pre-staging overhead.

Distributing a build without a full pre-activation scan of the serving range
(tens of TiB at `10B`) requires proving that no retried, speculative, or
superseded worker can leave stray KVs behind.

## Decision

1. **Consume source-agnostic record streams and emit serving KVs directly.**
   External engines pass native record streams directly into the planning,
   scatter, and record-emission primitives without staging a POSIX snapshot
   directory. The local driver accepts a re-iterable record source, runs
   zero-disk when resident or through a bounded-FD `ShuffleStore` when
   spilling, and streams serving KVs directly across fenced pipelined writer
   lanes without whole-index serving files.
2. **Expose the pipeline as backend-free pure stages plus typed Build Unit
   primitives, not a scheduler.** A serializable `BuildSpec` lets stateless
   external workers (Spark, Ray, Kubernetes jobs) run all pure stages
   synchronously with zero `Runtime` or adapter dependency, including
   distributed two-stage planning when the training sample exceeds single-driver
   RAM. `BuildPlan` persists compact quantized `i8` coarse centers and handles
   exact/near-duplicate spikes at plan time via multi-shard Record-ID hash
   salting in one Scatter pass. Row shuffles stream as plain self-delimiting,
   concatenable bytes while compact barrier tokens share one versioned,
   checksummed wire frame. KTANN embeds no scheduler, lease protocol, or shared
   workspace.
3. **Fix work with a deterministic Shard Map, bit-partitioned keys, and
   per-unit attempts.** Record-ID buckets, Coarse Shards, contiguous light Tree
   Key intervals, bit-partitioned `TreeId`/`PartitionKey` slices, and two-wave
   Build Units are deterministic functions of the build inputs and pinned memory
   budget. Multi-shard heavy trees emit shard-local level-2 partitions directly
   inside `EmitShard` without cross-wave shard state. A claimed epoch binds the
   Shard Map generation (`map_epoch`, clearing serving data and attempt rows on
   map switch); each unit claims a monotonic per-unit `UnitAttempt` fence,
   clears its disjoint slice on retry, and conflict-protects its manifest,
   build state, and unit attempt on every write.
4. **Publish from fixed-size opaque Unit Receipts.** Like online mutations,
   publication trusts the transactional durability of the serving writes its
   fenced units committed rather than rescanning them; offline
   [`Index::verify`](0019-fail-closed-and-verify-offline.md) audits persistent
   invariants on demand. Unit-local emitters verify
   root binding and self-contained edge closure before returning flat fixed-size
   role-tagged receipts. Publication validates the complete receipt set in one
   `O(units)` pass against per-role counts and 128-bit membership/edge
   conservation deltas, range-protects and verifies exact `UnitAttempt`
   agreement in the activation transaction, initializes `KeyAllocator`, deletes
   build metadata, and flips `Building -> Active` atomically. Receipts carry no
   MAC because any caller able to forge one can already write the backend.
5. **Run the single-machine build as a local driver over the same primitives.**
   `complete` passes typed values directly when resident while sharing stage
   code, unit planning, fencing, receipts, and publication verification with
   external drivers. Filesystem scratch cannot commit atomically with KV
   transactions, so spill scratch is process-private: one directory per
   attempt under the caller's workspace root, read by no other attempt or
   process and removed when the attempt ends. It needs no KV ledger, lock,
   `fsync`, or redundant checksums; only a process crash leaves a directory for
   the caller to delete, and caller-owned workspace roots are never removed.

## Consequences

- Per-unit `UnitAttempt` fencing, per-unit retry slice clearing, and
  publication-time range protection eliminate orphan KVs from interrupted,
  speculative, or retried attempts without scanning serving data or depending
  on cross-attempt byte determinism.
- Pure-stage outputs survive a failed epoch, and re-claiming the same Shard Map
  reuses completed units while fencing stale writers.
- Bit-partitioned per-shard identifier slices guarantee disjoint serving key
  ownership while leaving valid gaps below `KeyAllocator`.

Exact stage signatures, sizing limits, bit strides, and publication equations
live in [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
