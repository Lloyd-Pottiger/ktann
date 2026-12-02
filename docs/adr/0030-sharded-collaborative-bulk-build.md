# ADR 0030: Sharded, direct-loading, and collaborative Bulk Build

Status: Accepted (partially superseded). Supersedes monolithic offline
artifacts, single-lane loading/validation cursors, and retained post-activation
build records in [ADR 0027](0027-bulk-workspace-and-publication.md), and
supersedes built-in KV scheduling in
[ADR 0028](0028-automatic-bulk-scheduling.md). Cross-shard halo refinement and
`max_halo_leaves` in items 2 and 5 are superseded by
[ADR 0031](0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md).
Authoritative API, pipeline, and wire details live in
[Public API](../design/api.md#72-bulk-build),
[Bulk Build](../design/bulk-build.md), and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).

## Context

Monolithic offline files (`ForestArtifact`, `ServingArtifact`), whole-tree
resident refinement, and single-lane sequential loading/validation cursors
created prohibitive disk amplification, peak memory, and serial KV transaction
bottlenecks, while preventing multiple workers from collaborating on one large
index build (`10M–10B` vectors).

## Decision

1. **Segment immutable `InputSnapshot` files and emit serving KVs directly.**
   `InputSnapshotWriter` rolls bounded checksummed segment files sealed by
   `segments.bin` and `InputManifest` so workers sample and ingest segments in
   parallel. Bulk Build emits canonical serving KVs directly into the hidden
   `Building` index with no intermediate whole-index topology or serving files.
2. **Partition work with a deterministic `ShardPlan`.** A bounded uniform
   strided full-segment sample defines quantile Record-ID buckets for global
   deduplication and Coarse Shards (with two-level super-centroid routing for
   large heavy trees) plus a layout-binding halo leaf cap (`max_halo_leaves`).
   Collaborative workers share the plan via `plan.bin` in the workspace so local
   worker budgets need not match across peers.
3. **Run one unified sharded pipeline in resident (`Memory`) or workspace
   (`Disk`) mode.** Single-worker builds that fit in `memory_bytes` keep native
   shard state in memory with zero workspace filesystem I/O and no
   `BuildWorkspace` KV record (`BulkWorkerOptions::workspace` defaults to
   `None`). Constrained-memory and multi-worker builds spill checksummed
   coarse-shard files into a token-owned workspace backed by a minimal
   namespace `BuildWorkspace` ledger.
4. **Coordinate multi-worker builds through caller-driven `open_bulk_build` +
   `complete` and compact `BuildUnit` leases.** One index-scoped `BuildState`
   embeds the immutable request identity alongside execution phase, attempt
   epoch, writer fence token, counts, and optional validation digest. Absent
   `BuildUnit` keys are implicitly unclaimed; workers claim compact `Leased`
   rows with renewable leases, take over expired leases cleanly, and commit
   `Complete` digests without a built-in scheduler daemon.
5. **Bound refinement neighborhoods and defer `RaBitQ7` quantization to leaf
   emission.** Halo refinement caps per-shard neighborhood residency and slices
   cross-shard outbound moves by recipient; upper-tree internal partitions build
   local HNSW graphs directly from in-memory child slices under a worker-wide
   `graph_memory_bytes` ceiling.
6. **Load across fenced pipelined writer lanes and verify with homomorphic
   multiset digests (`LtHash`).** Serving emission pipelines strictly key-sorted
   batches across up to 8 concurrent commit lanes per worker fenced on
   `(IndexManifest, BuildState.writer_token)`. Internal 512-bit `LtHash`
   conservation equations prove global ID uniqueness, exact `RecordLocation ==
   LeafEntry` membership, and exact `Centroid == ChildEntry` closure before
   sealing `Loaded`. By default, publication activates `Loaded -> Active`
   atomically (deleting `BuildState` and reclaiming `BuildUnit` keys inline when
   supported); callers may opt into pre-activation frozen backend slice
   validation (`validate_before_activate = true`) verified against a
   cryptographic SHA-512 `LtHash::from_kv` digest.

## Consequences

- Ample-memory single-machine builds perform zero workspace disk I/O and load
  across pipelined multi-lane batches; tight-memory builds stay within bounded
  RSS and produce bit-identical layouts for identical shard plans.
- Multiple processes collaborate on one build and recover from crashes via
  renewable `BuildUnit` leases without a central coordinator or daemon.
- Exact membership, tree closure, fail-closed integrity, atomic `Active`
  visibility, and exclusive-lock workspace cleanup (guarded against active
  collaborative leases) hold across Memory, RocksDB, and FoundationDB.
