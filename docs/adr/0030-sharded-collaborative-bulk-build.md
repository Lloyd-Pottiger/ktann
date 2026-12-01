# ADR 0030: Sharded, direct-loading, and collaborative Bulk Build

Status: Accepted; amended 2026-11-30 and 2026-12-01. Supersedes the monolithic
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
  coordinated by `BuildUnit` leases, and `cleanup()` runs a read-only ownership
  pre-check (including verifying no unexpired `BuildUnit` lease in `[0x06..0x07)`
  for collaborative builds) before deleting `{root}/{token}` and removing
  `BuildWorkspace` in a single write transaction.
- **KV metadata consolidation (`BuildState` `0x05`, compact tagged `BuildUnit`
  `0x06`, minimal `BuildWorkspace`)**: Collapsed `BuildDescriptor` and
  `BuildProgress` into unified `LogicalKey::BuildState` (`0x05`, value `0x0d`,
  enforcing `epoch == 0` vs `epoch >= 1` and
  `(phase == Validating) == (writer_token == [0; 32])`). Shifted
  `LogicalKey::BuildUnit` to `0x06` (value `0x10`) as a compact fail-closed
  tagged enum (`Leased` ~50 B / `Complete` ~266 B); absent keys remain
  implicitly unclaimed. Slimmed `BuildWorkspace` (`[0x00, 0x02] || id`, value
  `0x0f`) to the minimal disk-scratch ledger `{ root, token, collaborative }`,
  written only when disk scratch is created (resident single-worker builds skip
  workspace canonicalization, `.ktann-build-lock`, directory creation/`fsync`,
  and `BuildWorkspace` KV writes). Removed local `memory_bytes` and tuning
  equality gates on `BuildWorkspace` by binding `max_halo_leaves` alongside
  `target_shard_rows` inside `plan.bin` (`KTANNPL2`).
- **Public builder API, `Option<PathBuf>` workspace, and progress cleanup**:
  Aligned `BulkBuildOptions`, `BulkWorkerOptions`, `BulkBuildStatus`,
  `BulkCleanupPage`, and `BulkBuildReport` with `docs/design/api.md`
  (`#[non_exhaustive]`, private fields, validated `with_*` builders, and
  getters). Removed `BulkLoadOptions` (folded onto
  `BulkWorkerOptions::with_txn_limits`), changed `BulkWorkerOptions.workspace`
  to `Option<PathBuf>` (`None` = zero-disk resident-only), and removed
  fabricated entry estimates and per-unit loading-progress hot-key writes
  (`BulkBuildStatus::Loading` is a unit variant; `BuildState` transitions
  `Preparing -> Loading` once on emit entry).
- **Pipeline, refinement, codec, and runtime consolidation**:
  - Removed the unused location-emission stage, the redundant per-record ID-set
    `LtHash` digest, the distinct `refinement_rounds = Some(0)` branch, and
    redundant `leafkeys.bin` persistence (deriving deterministic `LeafPlan`
    directly in memory from `centers-*`).
  - Unified light-shard refinement (`refine_single_light_shard`) and heavy-tree
    proposal arbitration (`arbitrate_tree_proposals`) onto `src/refinement.rs`,
    streamed internal-graph encoding directly to `(Bytes, Bytes)`, unified
    scratch codecs (`ScratchWriter`/`ScratchCursor`), and replaced hardcoded
    wire offsets with fail-closed `LeafEntry`/`ChildEntry`/`PartitionCentroid`
    slice accessors.
  - Decomposed `run_pipeline` into `PipelineContext` per-stage methods, cleanly
    separated resident `Memory` mode (`Arc<ShardState>` / per-slot arrays without
    disk-spill emulation) from `Disk` mode, replaced error-swallowing
    peer-reclaim races with deterministic single-owner barrier-gated scratch
    reclamation, and consolidated `controlled_compute`, shared range-clear
    (`prepare_range_clear_step`), single authoritative fencing
    (`check_in_flight_fence`/`check_txn_fence`/`open_fenced_read`), and
    single-snapshot `complete` dispatch.
- **Activation reclamation and public job surface**: `activate()` atomically
  deletes `BuildState` (`0x05`) with the `Building -> Active` Manifest put and
  reclaims `BuildUnit` (`0x06`) keys inline via `clear_range` (or exact-budget
  point deletes for single-worker non-`clear_range` builds), deferring remaining
  `0x06` cleanup to `cleanup()` only on `LimitExceeded` or multi-worker builds.
  `open_bulk_build` rejects `Active` indexes (`InvalidArgument`), and low-level
  phase hooks (`run_worker*`, `publish*`, `index_manifest`, `descriptor`) are
  gated to tests/`test-support`.

## Amendment (2026-12-01)

- **Opt-in pre-activation frozen validation (`validate_before_activate`,
  default `false`)**: Added
  `BulkWorkerOptions::with_validate_before_activate(bool)` (default `false`).
  When `false`, emission skips `LtHash::from_kv` SHA-512 hashing (persisting
  `BuildState.expected_kv_lthash = None`), and publication transitions
  `Loaded -> Active` directly via `activate_direct` (atomically deleting
  `BuildState` `0x05`, flipping `Manifest -> Active` to fence late writers, and
  clearing `BuildUnit` `0x06` when supported; falling through seamlessly if a
  concurrent publisher already froze `Validating`). When `true`, emission
  computes cryptographic SHA-512 `expected_kv_lthash` (`Option<LtHash>` tagged
  `0`/`1` + 64 bytes on `BuildState`, required `None` at `epoch == 0` and
  required `Some` in `Validating`; requesting `validate_before_activate = true`
  on a `Loaded` build without it or joining a non-validating collaborative
  epoch fails closed with `ErrorKind::InvalidArgument` without poisoning
  `BuildState.failure`), and `STAGE_VALIDATE` scans `serving_data_range(id)`
  (`[0x01..0x05)`) using `LeafPlan`-exact `minimal_separator_prefix` split
  keys, `4 MiB` / `2 s` frozen snapshot rotation, and 12-variant serving-key
  whitelisting + `LtHash::from_kv` without redundant serving-value `ValueCodec`
  decoding.
- **`InputSnapshot` segment framing (`KIND_SEGMENT_DATA = 2`) and `LtHash`
  trust-boundary split**: Updated immutable segment files to kind byte `2` with
  8-byte big-endian `xxh3_64` per-frame checksums (rejecting legacy kind `0`
  fail-closed), still backed by whole-segment SHA-256 in `segments.bin` and
  `InputManifest` (kind `0`). `STAGE_EMIT_RECORDS` uses a persistent LRU
  `SegmentFileReader` with `with_verify_segments(false)` so whole-segment
  SHA-256 is not re-hashed after `STAGE_SCATTER` while per-frame `xxh3_64`
  still validates every read. Split `LtHash` so `from_kv` retains cryptographic
  SHA-512 when validation is enabled, whereas internal stage conservation
  (`from_membership`, `from_edge`) uses four seeded `xxh3_128` evaluations (512
  bits, 512-byte stack fast-path).
- **Planning, clustering, scratch I/O, and pipelined KV writes**:
  - Updated `plan.bin` to `KTANNPL3`, persisting each heavy tree's two-level
    `super_index` (`super_centers` and `super_children`, validated fail-closed
    on load) so collaborative peers skip rebuilding it; added parallel center
    training (`train_centers_with_parallelism`), deterministic margin-based
    cluster rebalancing (`rebalance_by_margin`, preserving `[min, n - ceil(n/4)]`
    with permutation-invariant `(margin ASC, dst ASC, cmp_tie ASC)` ordering),
    parallel recursive partitioning (`build_shard_leaves_with_parallelism`,
    `plan_upper_tree_with_parallelism`) with dynamic work-stealing
    `parallel_chunks`, packed `CompactMeta` fields, and zero-clone moves.
  - Added `ScratchQuota::with_fsync(collaborative)` so single-worker disk-spill
    builds skip per-file `sync_all` and parent-directory `fsync` (prior epoch
    scratch is wiped on restart), while collaborative builds retain durable
    `fsync`, and wired a thread-safe LRU `IndexedFileCache` into `DiskStore`
    (invalidated on scratch reclamation).
  - Replaced `BTreeMap`/dead-`read_cache` emission writes with
    `WriteLogicalTxn::apply_sorted_blind_puts` fed by a bounded
    `ChunkCommitPipeline` across `parallelism.clamp(1, 8)` commit lanes on all
    backends (including single-worker RocksDB and Memory), and upgraded
    collaborative stage driving to continuous `drive_collaborative_stage` with
    targeted `batch_get` refreshes of peer-held units and full deadline /
    cancellation responsiveness.
