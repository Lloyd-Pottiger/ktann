# ADR 0030: Sharded, direct-loading, and collaborative Bulk Build

Status: Accepted; amended 2026-11-30. Supersedes the monolithic
`ForestArtifact`/`ServingArtifact` files and single-lane sequential
load/validation cursors in [ADR 0027](0027-bulk-workspace-and-publication.md).
Multi-worker collaboration runs directly via caller-driven `open_bulk_build` +
`complete` + `BuildUnit` leases ([ADR 0028](0028-automatic-bulk-scheduling.md)
was subsequently superseded).

## Context

The initial Bulk Build implementation (ADRs 0026–0028) serialized every dataset
through two whole-index offline files (`ForestArtifact` and `ServingArtifact`),
held an entire tree's leaf centroids and candidate HNSW graph in memory during
refinement, re-decoded and re-encoded partition bodies when building local HNSW
graphs, loaded serving KVs sequentially through a single `1 MiB` checkpointed
cursor (`~54,000` serial write transactions on Cohere 1M), and re-read the
entire serving artifact sequentially against backend pages before activation.
On Cohere 1M (`768D`), this required `431 s` of optimize time, `17.25 GiB` of
local scratch writes plus a `3.45 GiB` serving artifact, and `> 9.5 GiB` of
admitted refinement memory, while preventing multiple workers from collaborating
on one large build (`10M–10B` vectors).

## Decision

1. **Remove public monolithic offline artifacts (`ForestArtifact`, `ServingArtifact`,
   `load_serving`) and segment `InputSnapshot`.** `InputSnapshotWriter` rolls
   immutable checksummed segment files (`seg-{i:08x}.bin`, `16,384` items or
   `64 MiB`) indexed by `segments.bin` and sealed by the 90-byte `InputManifest`.
   `storage::FORMAT_VERSION` remains `1` (KTANN has no prior stable release).
2. **Partition work with a deterministic `ShardPlan`.** A bounded uniform strided
   full-segment sample (scaling up to `131,072` items within working memory)
   defines quantile Record-ID buckets (`<= 4,096`) and Coarse Shards (`<= 65,536`,
   with a two-level super-centroid index and 3-nearest candidate lists when a
   heavy tree has `>= 32` coarse shards).
3. **Execute a single sharded pipeline over a typed `StageStore`
   (`Memory` vs `Disk`) and collaborative `BuildUnit`s.** One unified stage graph
   (`Plan -> Scatter -> Dedup -> Leaves -> [Halo Refine] -> Emit`) handles both
   resident and out-of-core execution with identical layout semantics:
   single-worker builds that fit in `memory_bytes` keep native intermediate
   structures in `StageStore::Memory` (`0` workspace scratch bytes and no
   intermediate codec round-trips), while constrained-memory and multi-worker
   builds (`distributed_workers > 1`) persist checksummed per-unit files
   (`shard-*`, `centers-*`, `loc-*`, `ids-*`, `idref-*`, `prop-*`, `out-*`) via
   `StageStore::Disk` and coordinate `LogicalKey::BuildUnit` /
   `BuildScheduleSlot` leases in the KV backend. Both modes emit serving KVs in
   ascending keyspace order (`[0x01 RecordGroup] -> [0x03/0x04]`).
4. **Bound refinement neighborhoods (`max_halo_leaves <= 32,768`) and defer
   `RaBitQ7` quantization to leaf emission.** No worker holds whole-tree leaf
   metadata above `32,768` leaves (`~100 MiB`), cross-shard outbound moves are
   sliced per recipient so donor shards are read once, and scatter/refinement
   buffers avoid carrying `RaBitQ7` codes. Upper-tree internal partitions build
   local HNSW graphs directly from in-memory `&[ChildEntry]` slices.
5. **Load across up to 8 pipelined writer tasks per worker fenced on
   `BuildWorkspace.writer_token` and validate frozen slices across the full
   `index_range` in parallel with 512-bit SHA-512 `LtHash` + full `ValueCodec`
   decoding.** Serving writes batch up to `4 MiB` / `5,000` mutations (capped at
   `8 MiB` estimated FoundationDB affected bytes) across up to 8 concurrent
   writer tasks per worker when `distributed_workers > 1` or when the backend
   supports `transactional_clear_range` (and 1 lane for single-worker builds on
   Memory/RocksDB), with read-conflict-protected `BuildWorkspace.writer_token`
   fencing that conflicts only when epoch ownership changes or validation freezes
   writers.
   Three 512-bit homomorphic multiset equations verify global ID uniqueness,
   `RecordLocation == LeafEntry` equality, and `Centroid == ChildEntry` closure;
   `publish` freezes writers by clearing `BuildWorkspace.writer_token`, scans
   `1..=256` disjoint slices spanning `index_range(id)` collaboratively via
   short-lived `ReadTxn`s, decodes every index key/value through `ValueCodec`,
   and checks exact serving count and `expected_kv_lthash` before flipping
   `Building -> Active` and reclaiming transient `[0x07..0x08)` build unit
   metadata.

## Consequences

- Single-machine ample-memory builds eliminate workspace disk I/O and cut KV
  write transactions by `~50x`; `512 MiB` constrained builds complete Cohere 1M
  within bounded RSS and `< 3.6 GiB` scratch writes while producing bit-identical
  layouts when `ShardPlan` selects the same shard count.
- Multiple threads and multiple `Runtime` processes (`distributed_workers > 1`)
  collaborate on one `BulkBuildJob` and recover from worker crashes via `unit_lease`
  takeover without a central coordinator.
- Exact membership, tree closure, fail-closed frozen validation (`Corruption` on
  any missing, extra, or altered backend byte), atomic visibility, and
  namespace-owned workspace reclamation are preserved across Memory, RocksDB,
  and FoundationDB.

## Amendment (2026-11-30)

- **Caller-driven collaboration**: Removed the built-in KV scheduler daemon,
  `BuildSchedule`, `BuildScheduleSlot`, and `BulkSchedulerOptions` (superseding
  [ADR 0028](0028-automatic-bulk-scheduling.md)). Multi-worker collaboration uses
  `Runtime::open_bulk_build` + `BulkBuildJob::complete` over a shared workspace
  coordinated by `BuildUnit` leases, and `cleanup()` checks `[0x07..0x08)` for
  unexpired `BuildUnit` leases before deleting `{workspace}/{token}`.
- **True zero-disk `in_memory_mode` and `BuildProgress` fencing**: Resident
  single-worker builds skip workspace canonicalization, `.ktann-build-lock`,
  directory creation/`fsync`, and `BuildWorkspace` KV writes. `writer_token` and
  terminal `failure` moved from `BuildWorkspace` to `BuildProgress` (enforcing
  `(phase == Validating) == (writer_token == [0; 32])`), and `BuildWorkspace`
  dropped adapter hard-limit snapshots to store only disk options and token.
- **Implicitly unclaimed `BuildUnit`s and lock-free chunk fanout**: Removed
  eager per-stage `BuildUnit` pre-materialization; absent `BuildUnit` keys are
  implicitly unclaimed. Chunk commits read-protect `BuildProgress.writer_token`
  and the active `BuildUnit` key under a unit read lock without rewriting
  `BuildUnit` on every chunk.
- **Pipeline and digest streamlining**: Removed the unused location-emission
  stage (`STAGE_EMIT_LOCS`), the redundant per-record `LtHash` ID-set digest
  (global ID uniqueness is enforced directly by sorted `STAGE_DEDUP` plus record
  counts and `RecordLocation == LeafEntry` membership digests), and the distinct
  `refinement_rounds = Some(0)` refresh branch (`Some(0)` now skips refinement
  identically to `None`).
- **Activation reclamation and public job surface**: `activate()` atomically
  deletes `BuildDescriptor` (`0x05`) and `BuildProgress` (`0x06`) with the
  `Building -> Active` Manifest put and reclaims `BuildUnit` (`0x07`) keys inline
  via `clear_range` (or exact-budget point deletes for single-worker
  non-`clear_range` builds), deferring remaining `0x07` cleanup to `cleanup()`
  only on `LimitExceeded` or multi-worker builds. `open_bulk_build` rejects
  `Active` indexes (`InvalidArgument`), and low-level phase hooks
  (`run_worker*`, `publish*`, `index_manifest`, `descriptor`) are gated to
  tests/`test-support`.
