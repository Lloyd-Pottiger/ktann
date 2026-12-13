# Sharded Bulk Build as deterministic stage primitives

## Context

Monolithic offline whole-index artifacts and single-lane sequential loading
created high disk amplification, peak memory, and serial KV bottlenecks on large
(`10M–10B`) builds. An embedded multi-worker scheduler over KV-leased units and a
shared POSIX workspace did not scale either: at `10B` it relied on cross-host
`flock`, durable shared scratch of the input's size, and per-unit lease traffic,
while still concentrating whole-tree upper-level planning on one worker. One
machine, however memory-bounded, still writes `~2 x 10^10` serving KVs alone.

Distributing a build without a full pre-activation scan of the serving range
(tens of TiB at `10B`) needs another argument that no stray KV survives: a
retried, speculative, or superseded worker must not leave keys that the final
index does not account for.

## Decision

1. **Segment immutable `InputSnapshot` files and emit serving KVs directly.**
   Bulk Build streams canonical serving KVs into the hidden `Building` index
   across fenced pipelined writer lanes without whole-index serving files.
2. **Expose the pipeline as stage primitives, not a scheduler.** Pure stages
   (plan, scatter, shard map, leaves, unit plan) exchange opaque Stage
   Artifacts that carry a format version, plan binding, and checksum and are
   rejected on mismatch; their layouts are not a public contract. External
   engines (Spark, Ray, Kubernetes jobs) schedule and shuffle them. KTANN keeps
   no scheduler, lease protocol, or shared-filesystem workspace.
3. **Fix work with a deterministic Unit Plan.** Record-ID buckets, Coarse
   Shards, Partition Key spans, and upper-tree groups are pure functions of the
   build identity and the plan's pinned memory budget, so every attempt of a
   Build Unit writes the same key set with the same bytes. A claimed monotonic
   epoch binds the Unit Plan digest under `get_for_update`, and every write
   conflict-protects `(IndexManifest, BuildState)` against that epoch and plan
   digest, so stale writers cannot commit.
4. **Publish from opaque Unit Receipts.** Each unit returns an opaque canonical
   receipt carrying its Record-ID interval, Partition Key spans, Tree Manifest
   high-water marks, counts, and 128-bit wrapping `xxh3_128` membership and
   closure digests. Publication requires one receipt per unit of the claimed
   epoch, disjoint intervals and spans, one `ROOT` per tree under its
   high-water mark, and both conservation equations, then flips
   `Building -> Active` atomically. Receipts carry no MAC: a caller that could
   forge one can already write the backend; the checks catch driver and builder
   errors.
5. **Run the single-machine build as a local driver over the same
   primitives.** `complete` passes typed values instead of bytes when
   resident, but shares stage code, unit planning, fencing, receipts, and
   publication verification with external drivers.

## Consequences

- Byte determinism of every stage under any parallelism and machine is a
  correctness invariant, not an optimization, and is tested directly.
- Pure-stage outputs survive a failed epoch, so an engine re-runs only
  emission; a driver holding its grant re-runs only units without receipts.
- Grouped heavy trees reserve level-2 Partition Keys per group, leaving valid
  gaps below the Tree Manifest high-water mark.
- The Scatter-to-Leaves and Scatter/Leaves-to-Records exchanges are engine
  shuffles; Records units need random read access to the `InputSnapshot`.

See [Bulk Build](../design/bulk-build.md) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).
