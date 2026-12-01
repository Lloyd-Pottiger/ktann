# Sharded and Collaborative Bulk Build

Bulk Build constructs one new Logical Index from a finite immutable segmented
`InputSnapshot`. It does not replace an existing Active index. Serving records,
locations, partitions, synopses, and optional partition-local HNSW graphs are
encoded and loaded directly into a hidden `Building` Logical Index across
fenced pipelined writer lanes, verified against internal 512-bit homomorphic
exact-membership and tree-closure conservation digests, and transitioned
atomically `Building -> Active` (by default directly from `Loaded` via
`activate_direct`, or after an opt-in pre-activation frozen backend scan via
`BulkWorkerOptions::with_validate_before_activate(true)`).

Persistent keys and encodings belong to [Storage](storage.md#6-persistent-values).
Architectural rationale is recorded in [ADR 0026](../adr/0026-building-reservations.md),
[ADR 0027](../adr/0027-bulk-workspace-and-publication.md), and
[ADR 0030](../adr/0030-sharded-collaborative-bulk-build.md).

## 1. Segmented Input Snapshot

1. `InputSnapshotWriter` streams full `Record`s, including optional `OpaquePayload`s,
   into a newly created caller-owned directory. Configuration validation and
   canonical source framing happen during `append`.
2. Segment files (`seg-{i:08x}.bin`, active unsealed segment `data.partial`) roll
   at `16,384` items or `64 MiB` of framed data so downstream workers can sample
   and ingest segments in parallel without a sequential scan bottleneck.
3. Each segment begins with `KTANNBF`, big-endian `storage::FORMAT_VERSION`, kind
   byte `2` (`KIND_SEGMENT_DATA = 2`; legacy kind `0` is rejected fail-closed
   with `Corruption`), and a 32-byte schema binding over dimension and ordered
   field schemas. Every record frame carries a big-endian `u32` byte length,
   payload bytes, and an 8-byte big-endian `xxh3_64` per-frame checksum, backed
   by the whole-segment SHA-256 recorded in `segments.bin` and sealed by
   `InputManifest` (kind `0`).
4. `seal` syncs the final segment, writes `segments.bin` (kind `1`, binding every
   segment's item count, byte length, and whole-segment SHA-256), and atomically
   writes the 90-byte `manifest.bin` (`InputManifest`). Plain snapshots preserve
   arrival order and retain duplicate Record IDs; Bulk Build ingestion rejects
   duplicates globally across all segments and Tree Keys.
5. `InputSnapshot::open(directory, config, expected_manifest)` verifies schema
   binding, `manifest.bin`, `segments.bin`, and segment lengths before returning
   the handle; exhausting `InputReader`, calling `verify()`, or scanning during
   `STAGE_SCATTER` checks every frame's `xxh3_64` checksum and whole-segment
   SHA-256. During `STAGE_EMIT_RECORDS`, random-offset frame reads use a
   persistent LRU `SegmentFileReader` configured with
   `with_verify_segments(false)` so the whole-segment SHA-256 is not re-hashed
   after `STAGE_SCATTER`, while per-frame `xxh3_64` still validates every read.
   Unsupported format versions return `UnsupportedFormat`; altered, truncated,
   extended, or reordered bytes return `Corruption`.

## 2. Reservation and Worker Options

Call `Runtime::start_bulk_build(name, &input, options)` with
`BulkBuildOptions::new()` (a `#[non_exhaustive]` struct with private fields,
validated `with_sample_items` / `with_refinement_rounds` builders, and getters;
`sample_items >= 2` sets the minimum deterministic training sample floor, scaled
up to `max(sample_items, desired_shards * 2)` within `131,072` rows and
`memory_bytes / 2`; `refinement_rounds` in `0..=5`, where both `None` and
`Some(0)` skip halo refinement and preserve constructed leaf centroids).
Reservation atomically allocates a never-reused Logical Index ID, reserves
`name`, and persists a `Building` `IndexManifest` and an initial reserved
`BuildState` (`0x05`, `epoch = 0`, `phase = Preparing`, `writer_token = [0; 32]`,
embedding the immutable source path, `InputManifest`, and `BulkBuildOptions`).
Repeating an identical request recovers that `BulkBuildJob`; `open_bulk_build(name)`
recovers an in-flight `Building` job without source I/O and rejects an
already-`Active` index with `InvalidArgument` (callers use `open_index` once
published). Ordinary `open_index`, reads, and mutations reject `Building`
indexes with `IndexBuilding`.

`BulkWorkerOptions::new()` (likewise `#[non_exhaustive]` with private fields,
validated consuming `with_*` builders, and getters) configures execution:

| Setting | Default | Meaning |
| --- | --- | --- |
| `workspace` (`with_workspace`) | `None` (`Option<PathBuf>`) | `None` enforces resident-only zero-disk execution (`LimitExceeded` if spill is required, `InvalidArgument` if `distributed_workers > 1`). `Some(dir)` supplies an existing absolute directory for token-owned disk scratch state (`{dir}/{hex_token}`) when spilling or collaborating; untouched on disk in `in_memory_mode` |
| `parallelism` (`with_parallelism`) | `available_parallelism` (`1..=256`, default capped at `32`) | Local CPU and async unit concurrency per worker |
| `distributed_workers` (`with_distributed_workers`) | `1` | Maximum concurrent worker processes collaborating on this job (`1..=256`; `> 1` requires `with_workspace`) |
| `unit_lease` (`with_unit_lease`) | `30 s` | Renewable KV lease duration per `BuildUnit` (`10 ms ..= 365 days`) |
| `memory_bytes` (`with_memory_bytes`) | `512 MiB` | Per-worker working-memory budget (`> 0`, bounded per row/leaf at runtime) |
| `graph_memory_bytes` (`with_graph_memory_bytes`) | `256 MiB` | Worker-wide concurrent local HNSW build memory ceiling (`> 0`) |
| `scratch_bytes` (`with_scratch_bytes`) | `64 GiB` | Per-build simultaneous workspace disk ceiling (`> 0`) |
| `max_txn_mutations` / `max_txn_bytes` (`with_txn_limits`) | `5,000` mutations / `4 MiB` | Max KV mutations (`>= 2`) and logical KV bytes (`> 0`) per write transaction |
| `validate_before_activate` (`with_validate_before_activate`) | `false` | Opt-in pre-activation frozen backend scan (`STAGE_VALIDATE`). When `false`, emission skips `LtHash::from_kv` SHA-512 hashing and `publish` transitions `Loaded -> Active` directly via `activate_direct`. When `true`, emission computes cryptographic SHA-512 `expected_kv_lthash` and `publish` scans `serving_data_range` in parallel before activation |

`job.complete(options)` (plus `complete_with_control` and `complete_with_report`,
returning a `#[non_exhaustive]` `BulkBuildReport` with getters) dispatches from
a single `(IndexManifest, BuildState)` snapshot, executes preparation/loading
when needed, runs direct atomic activation (or opt-in frozen `STAGE_VALIDATE`
validation when `validate_before_activate = true` or a concurrent publisher
already froze `Validating`), and attempts workspace and transient metadata
reclamation. `job.status()`, `job.cleanup()`,
and `job.abort()` (with `_with_control` variants) expose lifecycle inspection,
reclamation (`BulkCleanupPage`), and cancellation. `BulkBuildStatus::Loading`
is a unit variant (`BuildState` flips `Preparing -> Loading` once at emit entry
without per-unit progress writes or fabricated entry estimates); `Loaded { entries }`
and `Validating { verified_entries, total_entries }` report exact sealed and
verified serving entry counts.

## 3. Pipeline Architecture

### 3.1 Deterministic `ShardPlan`

From a uniform strided full-segment sample across all segments (using
`sample_items` as a minimum floor via
`sample_items.max(desired_shards * 2).min(131_072).min(mem_sample_cap)`,
selected deterministically by `xxh3_128(id)` min-sketch),
`ShardPlan` computes:

- **Quantile Record-ID splitters (`id_bounds`)** partitioning the ID space into
  non-overlapping buckets (`~16,384` records/bucket, up to `4,096` buckets) for
  global duplicate detection and sorted `RecordLocation` emission.
- **Coarse Shards (`total_shards <= 65,536`, default target `16,384` rows/shard, lowered when `memory_bytes` requires smaller shards)**:
  - `allocate_shard_budgets` enforces `heavy_sum + light <= 65,536`,
    `light >= 1` iff light shards are needed, and `>= 2` shards per heavy tree
    in sorted `tree_key` order.
  - *Heavy Tree Keys* (`estimated_rows > target_shard_rows`): split across `k`
    deterministic K-means coarse centers in serving routing space (trained via
    `train_centers_with_parallelism`, bit-identical to sequential execution and
    bounded by worker `parallelism`), globally bounded so all heavy and light
    shards fit within `65,536`. When `k >= 32`, a two-level coarse
    super-centroid index (`ceil(sqrt(k))` super-centers with 3-nearest candidate
    lists) keeps routing per vector at $O(\sqrt{k} \cdot D)$ instead of
    $O(k \cdot D)$.
  - *Light Tree Keys*: hashed by `xxh3_64(tree_key)` into shared light Coarse
    Shards (scaling proportionally up to the remaining `65,536` shard budget) so
    every light tree's records land in one shard without creating one file per
    tenant.
- **Halo refinement cap (`max_halo_leaves`)**: bounded deterministically at plan
  time (`1..=32,768`, derived from `memory_bytes / 2` and per-leaf centroid
  memory) and persisted right after `target_shard_rows` in `plan-e{epoch}.bin`.

In collaborative mode (`distributed_workers > 1`), `plan-e{epoch}.bin`
(`KTANNPL3`) is published create-if-absent atomically under `ScratchQuota` in
the token-owned workspace (and any concurrent cold-start peer that loses the
race reloads the winning plan), persisting each heavy tree's two-level
`super_index` (`super_centers` and `super_children`, validated fail-closed on
load for bounds, strict ordering, full center coverage, and `< 32` vs. `>= 32`
invariants) so peers avoid rebuilding super-indexes while sharing bit-identical
bucket, shard, and `max_halo_leaves` boundaries regardless of local
`memory_bytes`. Single-worker disk mode computes `ShardPlan` directly in memory
without writing `plan-e{epoch}.bin`.

### 3.2 Unified Pipeline (`Memory` vs. `Disk`)

One decomposed stage pipeline (`PipelineContext` in
`src/runtime/bulk_pipeline.rs`) executes across both ample-memory single-worker
builds (`Memory` mode, `in_memory_mode = true`) and constrained-memory or
multi-worker builds (`Disk` mode, `in_memory_mode = false`). Resident in-memory
storage is separated cleanly from disk scratch storage: `Memory` mode stores
resident shards in `Arc<ShardState>` / per-slot arrays without emulating disk
spills, whole-shard deep clones, or intermediate byte codecs, and performs zero
workspace filesystem I/O — skipping workspace path canonicalization,
`.ktann-build-lock`, `{workspace}/{token}` directory creation/`fsync`,
`BuildWorkspace` KV writes, and intermediate `BuildUnit` KV writes (only
`BuildState`, and frozen `STAGE_VALIDATE` `BuildUnit`s when
`validate_before_activate` is enabled, touch the KV backend alongside serving
KVs). In `Disk` mode, checksummed per-unit scratch files use unified
`ScratchWriter`/`ScratchCursor` codecs, a thread-safe LRU `IndexedFileCache`
for repeated indexed slice/count reads across `STAGE_DEDUP`, `STAGE_LEAVES`,
and `STAGE_EMIT_RECORDS` (invalidated whenever scratch files are reclaimed),
`ScratchQuota::with_fsync(collaborative)` (skipping per-file `sync_all` and
parent-directory `fsync` on single-worker disk spills because prior epoch
scratch is wiped on restart, while retaining durable `fsync` for collaborative
multi-worker workspaces), and deterministic single-owner, barrier-gated scratch
reclamation (unit 0 / post-stage barrier) so genuine `Corruption` or I/O errors
propagate fail-closed rather than being swallowed by peer-reclaim races:

1. **`STAGE_SCATTER (1)`**: Reads immutable `InputSnapshot` segments (verifying
   whole-segment SHA-256 and per-frame `xxh3_64` checksums; collaborative runs
   derive `(segs_per_run, scatter_units)` strictly from shared
   `(seg_count, plan.target_shard_rows)`), validates adapter key/value limits,
   projects `TreeKey`, routes rotated `f32` vectors to Coarse Shards, and
   partitions `(id, SourceFrameRef)` offsets into Record-ID buckets, storing
   indexed `ids-*` and `vec-*` (with per-shard row counts in the index header,
   consumed in a single pass by `compute_non_empty_runs_by_shard`).
2. **`STAGE_DEDUP (2)`**: Each Record-ID bucket sorts by canonical escaped ID,
   rejects any duplicate across segments or Tree Keys with `RecordAlreadyExists`,
   persists `idref-*` (in `Disk` mode) or keeps bucketed references resident,
   and reclaims scatter ID runs once the stage barrier completes.
3. **`STAGE_LEAVES (3)`**: Underfull heavy-tree shards (`0 < rows < min_leaf`)
   remap deterministically into their nearest sibling center (`compute_shard_remap`),
   each Coarse Shard builds recursive multi-center leaves
   (`build_shard_leaves_with_parallelism`, using margin-based cluster
   rebalancing `rebalance_by_margin` that migrates boundary points in ascending
   relative distance margin `d(x, c_alt) - d(x, c_cur)` with permutation-invariant
   `(margin ASC, dst ASC, cmp_tie ASC)` tie-breaking to maintain
   `[min, n - ceil(n / 4)]`, parallel recursive partitioning with dynamic
   work-stealing `parallel_chunks` preserving exact output order, and packed
   `CompactMeta` fields) and refines light-tree shards locally
   (`refine_single_light_shard`, unified onto `src/refinement.rs`'s
   `refine_leaves` with dirty-leaf tracking), produces self-contained
   `shard-e{epoch}-r0-*`, `centers-e{epoch}-r0-*`, and bucketed `(id, local_leaf)`
   indices (`loc-e{epoch}-r0-*`), and reclaims scatter vector runs at the
   post-stage barrier.
4. **Optional Halo Refinement (`Propose = 10+3r`, `Extract = 11+3r`, `Apply = 12+3r`)**:
   Both `None` and `Some(0)` skip refinement (constructed leaf centroids are
   already exact means from `build_shard_leaves`). For `1..=5`
   rounds on heavy trees, each shard scores its bounded halo neighborhood
   (`score_halo_shard`, capped by `plan.max_halo_leaves <= 32,768`)
   in canonical ascending shard order; `arbitrate_tree_proposals` selects
   positive-gain capacity-safe moves via `refinement::accept_moves` preserving
   deterministic `(gain DESC, id ASC)` tie-breaking, `STAGE_REFINE_EXTRACT`
   packs cross-shard outbound rows into indexed `out-e{epoch}-r{r}-*` slices so
   recipients never re-read whole donor shards, and `apply_round_shard` consumes
   round `r` shards, applies inbound slices via zero-clone moves, compacts rows,
   and recomputes dirty `f64` centroids into round `r + 1` before single-owner
   barrier-gated reclamation of round `r`.
5. **Serving KV Emission (`STAGE_EMIT_RECORDS = 30` -> `STAGE_EMIT_TREES = 31` -> `STAGE_EMIT_LEAVES = 32`)**:
   - Deterministic `PartitionKey`s (`LeafPlan`) are derived directly in memory
     from `centers-*` (`1` for a single-leaf root; otherwise
     `2 ..= 1 + total_leaves` for leaves and `1` for the upper root) with no
     separate persisted leaf-key scratch file.
   - `BuildState` transitions once from `Preparing` to `Loading` at emission
     entry (no per-unit progress rewrites).
   - All three emission stages produce strictly key-sorted serving KV batches
     and compute `LtHash::from_kv` only when `validate_before_activate == true`
     (skipping SHA-512 KV hashing completely when `false`).
   - `STAGE_EMIT_RECORDS` emits `[index, 0x01, escaped_id]` (`VectorRecord`,
     `RecordLocation`, and `OpaquePayload`) first in strict ascending ID-bucket
     and Record-ID order, reading `InputSnapshot` frames at exact frame offsets
     in per-segment order through a persistent LRU `SegmentFileReader` with
     `with_verify_segments(false)` (relying on `STAGE_SCATTER`'s verified
     whole-segment SHA-256 plus per-frame `xxh3_64` checks on every read) and
     reclaiming `idref-*` and `loc-*` at the post-stage barrier.
   - `STAGE_EMIT_TREES` partitions trees across `trees.len().clamp(1, 64)`
     non-empty `tree_buckets`, reads non-root leaf centroids directly from
     resident state or `centers-*` (opening only shards with multi-leaf trees in
     the target bucket), groups internal levels bottom-up via
     `plan_upper_tree_with_parallelism`, builds partition-local HNSW graphs
     gated by a worker-wide dynamic `graph_memory_bytes` budget so one large
     internal node can use up to the full ceiling while concurrent smaller nodes
     share it in parallel, and streams strictly key-sorted encoded `(Bytes, Bytes)`
     (bundling `[0x03]` `TreeManifest` + `[0x04]` internal partition KVs in
     bounded node batches without an intermediate `Vec<(LogicalKey, PersistentValue)>`).
   - `STAGE_EMIT_LEAVES` expands `PartitionSynopsis` inline, emits strictly
     key-sorted `[0x04]` leaf `Header`, `Synopsis`, `State`, `Centroid`, and
     `LeafEntry` KVs in ascending `(tree_key, leaf_pk)` order (using fail-closed
     `LeafEntry`/`ChildEntry`/`PartitionCentroid` wire slice accessors for
     conservation digests), and reclaims final shard state at the post-stage
     barrier.

When `distributed_workers > 1`, stages do not pre-materialize unclaimed
`BuildUnit` keys: an absent `LogicalKey::BuildUnit { index, stage, unit }` (`0x06`)
is implicitly unclaimed. Workers run continuous `drive_collaborative_stage`:
after one initial stage scan, concurrent worker tasks continuously claim local
queue items as compact tagged `Leased` rows (~50 bytes) with renewable
`unit_lease` ownership (`unit_lease / 3` heartbeats) and commit `Complete` rows
(~266 bytes) with counts and digests, using serialized targeted `batch_get`
refreshes only for remaining peer-held units (waiting passively without RPCs
while remaining units run locally, and honoring `OperationOptions` cancellation
and deadlines). Peer processes drain disjoint units concurrently and take over
expired leases cleanly; when `distributed_workers == 1`, construction and
emission stages run in-process with zero intermediate `BuildUnit` KV writes.

### 3.3 Transaction Sizing and Pipelined Writer Fencing

`BulkWorkerOptions::new()` defaults to `5,000` mutations and `4 MiB` of logical
KV bytes per write transaction (configured via `with_txn_limits`), additionally
capped at `8 MiB` of estimated FoundationDB affected bytes
(`3 * key_bytes + value_bytes + 64` per mutation plus conflict ranges) and the
adapter's `AdmissionBudget`. Serving emission overlaps CPU KV encoding with
backend commit RTTs through a bounded `ChunkCommitPipeline` across
`parallelism.clamp(1, 8)` concurrent commit lanes across all backends (including
single-worker RocksDB, Memory, and FoundationDB), writing pre-encoded strictly
key-sorted batches via `WriteLogicalTxn::apply_sorted_blind_puts` (which
validates strict ascending key order, uniqueness, hard limits, mutation/byte and
affected-bytes budgets, and invalidates any overlapping `read_cache` entries
without rebuilding a `BTreeMap` or populating dead `read_cache` entries). Every
writer validates and read-protects `(IndexManifest, BuildState)` through the
single authoritative fencing layer (`check_in_flight_fence` / `check_txn_fence`
/ `open_fenced_read`) against `BuildState.writer_token` (and, in collaborative
mode, the claimed `BuildUnit` key under a unit read lock coordinated with lease
renewal/completion, without rewriting `BuildUnit` on every chunk) with
read-before-write warming so concurrent async writers never conflict with one
another or serialize on a hot progress key. Blocking CPU and disk work runs
through the shared `controlled_compute` / `drop_guarded_options` boundary,
retaining typed `CpuAdmission<B>` until task exit.

## 4. Homomorphic Multiset Verification and Publication

Bulk Build enforces exact record-count inventory alongside two algebraic 512-bit
homomorphic multiset equations (`LtHash` over `(Z / 2^64 Z)^8`) before sealing
`Loaded`:

1. **Global Record Inventory**: sorted `STAGE_DEDUP` rejects any duplicate Record
   ID globally (`RecordAlreadyExists`), and exact counts verify
   $\text{count}_{\text{scatter}} = \text{count}_{\text{dedup}} = \text{count}_{\text{location}} = \text{descriptor.items}$.
2. **Exact Leaf Membership (`RecordLocation == LeafEntry`)**:
   $\sum_{\text{leaves}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields\_bytes}) = \sum_{\text{locations}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields\_bytes})$.
3. **Exact Tree Closure (`Centroid == ChildEntry`)**:
   $\sum_{\text{non-root definitions}} \text{LtHash}_{\text{fast}}(tk, pk, \text{centroid\_bytes}) = \sum_{\text{parent references}} \text{LtHash}_{\text{fast}}(tk, child\_pk, \text{centroid\_bytes})$.

`LtHash` splits cryptographic and internal conservation hashing by trust
boundary:

- **Internal stage conservation (`LtHash::from_membership`, `LtHash::from_edge`)**:
  always computed during emission using four independent seeded `xxh3_128`
  evaluations over canonical domain-separated bytes (8 `u64` lanes, 512 bits
  total, with a 512-byte stack fast-path).
- **Serving KV inventory (`LtHash::from_kv`)**: uses cryptographic
  domain-separated `Sha512` and is computed only when
  `validate_before_activate == true` (skipped completely when `false`).

`seal_loaded` transitions `BuildState` to `BuildPhase::Loaded`, storing the
expected serving `total_entries`, `expected_kv_lthash: Option<LtHash>` (`Some`
sum of `LtHash::from_kv` when `validate_before_activate == true`, `None` when
`false`), and `validation_split_keys` (`0..=255` compact
`minimal_separator_prefix` splitters strictly inside `serving_data_range(id)`
`[0x01..0x05)` computed from exact per-tree leaf counts in `LeafPlan`, defining
`1..=256` balanced slices).

Publication (`src/runtime/bulk_publish.rs`, driven by `job.complete*`) supports
two activation paths:

1. **Default direct activation (`validate_before_activate = false`, and build
   not already `Validating`)**: `activate_direct` atomically validates the
   `Building` Manifest and `Loaded` `BuildState` (request descriptor, epoch,
   `total_records`, and `validation_split_keys`), deletes `BuildState` (`0x05`),
   flips the Manifest lifecycle to `Active` (permanently fencing any late writer
   transaction), and clears `BuildUnit` (`0x06`) keys via `clear_range` when
   supported (deferring remaining `0x06` keys to `cleanup()` if `LimitExceeded`
   or unsupported). If a concurrent publisher already froze the build into
   `Validating`, `activate_direct` falls through seamlessly to complete the
   frozen validation path below.
2. **Opt-in frozen backend validation (`validate_before_activate = true`, or
   build already in `Validating`)**: If `BuildState.expected_kv_lthash` is
   `None` (i.e. the index was loaded with `validate_before_activate = false`, or
   a peer attempts to join a non-validating collaborative epoch with
   `validate_before_activate = true`), publication fails closed with
   `ErrorKind::InvalidArgument` without poisoning `BuildState.failure`.
   Otherwise:
   - **Freeze writers**: `begin_validation` atomically transitions `BuildState`
     to `Validating` and clears `BuildState.writer_token` to `[0; 32]`
     (permanently fencing any late writer transaction). `STAGE_VALIDATE (40)`
     slices (`0..slices`) are implicitly unclaimed until a worker claims them.
   - **Collaborative slice verification**: Workers claim incomplete
     `STAGE_VALIDATE (40)` slices (taking over expired slice leases cleanly),
     scan disjoint `[split_i, split_{i+1})` ranges spanning
     `serving_data_range(id)` (`[0x01..0x05)`) via short-lived frozen
     `ReadLogicalTxn`s rotated at `4 MiB` (`VALIDATION_BATCH_BYTES`) or `2 s`
     (`READ_SNAPSHOT_ROTATE_INTERVAL`) and dropped before CPU work, decode each
     key via `keys::decode_key`, whitelist the 12 valid serving `LogicalKey`
     variants (omitting redundant serving-value `ValueCodec` decode because
     cryptographic SHA-512 `LtHash::from_kv` proves byte-exact equality with
     the canonical bytes emitted during `STAGE_EMIT_*`), and commit serving
     entry counts and `LtHash::from_kv` on each `BuildUnit` without contending
     on `BuildState`. Any malformed, unexpected non-serving, missing, extra, or
     modified byte in `serving_data_range(id)` fails closed with
     `ErrorKind::Corruption`.
   - **Atomic activation**: Once all `slices` `STAGE_VALIDATE` `BuildUnit`s are
     complete with $\sum_{\text{slices}} \text{count} = \text{total\_entries}$
     and $\sum_{\text{slices}} \text{kv\_lthash} = \text{expected\_kv\_lthash}$,
     one final transaction verifies the `Building` Manifest and `BuildState`
     request descriptor identities, deletes `BuildState` (`0x05`), flips the
     Manifest lifecycle to `Active`, and reclaims `BuildUnit` (`0x06`) keys
     inline via `clear_range` (on adapters with `transactional_clear_range`) or
     exact-budget point deletes of `STAGE_VALIDATE` units (for single-worker
     builds on non-`clear_range` backends), deferring remaining `0x06` cleanup
     to `cleanup()` only on `LimitExceeded` or multi-worker builds.

## 5. Collaborative Multi-Worker Execution

Multiple worker processes can collaborate on one `BulkBuildJob` without a
built-in scheduler daemon:

1. One caller reserves the index with `Runtime::start_bulk_build(name, &input, options)`.
2. Up to `distributed_workers` participating processes sharing the same Backend
   Namespace and shared filesystem/object-store mount for `InputSnapshot` and
   `workspace` open the reservation via `Runtime::open_bulk_build(name)` and
   invoke `job.complete(worker_options)` (configured with
   `with_workspace(shared_dir)` and `with_distributed_workers(n)` for `n > 1`).
   Resume and peer joining validate matching workspace `root` and `collaborative`
   mode on `BuildWorkspace` without requiring identical local `memory_bytes` or
   tuning budgets, because `target_shard_rows` and `max_halo_leaves` are bound
   in `plan.bin`.
3. Workers coordinate exclusively through `BuildState` (`0x05`) and implicitly
   unclaimed compact tagged `BuildUnit` (`0x06`) leases (`unit_lease` renewal
   and expired-lease takeover), drain all construction, emission, and validation
   stages in parallel, and converge on the single published `Active` index.

## 6. Abort and Cleanup

`abort` (`job.abort` / `abort_with_control`) transitions an unpublished
`Building` Manifest to `Dropping` (conflict-aborting in-flight writers through
their update-protected Manifest read), clears the index prefix via
`drop_index_bound`, and attempts best-effort workspace reclamation (returning
`Ok(())` if `cleanup` reports `BulkBuildBusy`, so a later `job.cleanup()` or
`Runtime::cleanup_bulk_builds` can finish removal once active IO exits). Active
indexes are never aborted.

Post-publication or post-abort `cleanup` (`job.cleanup` /
`Runtime::cleanup_bulk_builds`):

- When a namespace `BuildWorkspace` record exists (disk or collaborative builds),
  acquires the exclusive advisory lock on `{root}/.ktann-build-lock`, runs a
  read-only ownership pre-check verifying that the index is not `Building`,
  (for `collaborative` builds) that no `BuildUnit` in `[0x06..0x07)` holds an
  unexpired `Leased` entry (`expires_ms > now`), and that `BuildWorkspace` still
  matches, deletes `{root}/{token}` and `fsync`s its parent directory outside
  any KV transaction, and then deletes `BuildWorkspace` in a single write
  transaction.
- On an `Active` index, reclaims any deferred transient `[0x06..0x07)`
  `BuildUnit` keys in bounded transactions using the shared
  `prepare_range_clear_step` helper. (`BuildState` `0x05` is already deleted
  atomically on activation; `Index::verify` rejects leftover `0x05` while
  tolerating transient `0x06` keys until `cleanup` completes.)

## 7. 10-Billion-Vector Scale Resource and Communication Model

For a `10^10`-record, `768`-dimensional `f32` dataset (`8`-byte IDs, one scalar
filter field, cosine metric, local HNSW enabled):

| Dimension | Bound / Formula | `10B` (`768D`) Value |
| --- | --- | --- |
| **Input Snapshot** | `610,352` segments (`16,384` rows, `~49 MiB` each); `segments.bin` = `29.3 MiB` | `~30.1 TiB` immutable segments; `O(1)`-FD segment reads |
| **`ShardPlan` memory & I/O** | Uniform strided full-segment sample scaling up to `131,072` rows; `65,536` Coarse Shards (`~152,588` rows/shard) with `256` super-centers (`3` candidate lists, `~512` distance evals/vector) + `4,096` ID buckets | `~410 MiB` max sample RAM; `plan.bin` = `201 MiB` (read once per worker) |
| **Per-worker RAM (`W` workers, `P` threads/worker)** | Scatter/Leaf/Emit hold at most `P` Coarse Shards (`152,588 * ~3,200 B ≈ 488 MiB`/shard); `STAGE_LEAVES` falls back to $O(\text{coarse\_shards})$ (`<= 256 KiB`) on-demand run scanning when the sparse run-shard map exceeds `memory_bytes / 4`; Halo scoring caps at `max_halo_leaves = 32,768` (`~26` shards, `~105 MiB` centroids + HNSW) + `1` active shard (`~488 MiB`). *Current limit*: per-round heavy-tree proposal arbitration (`arbitrate_round`) holds one heavy tree's proposals in RAM bounded by `memory_bytes` (returning `LimitExceeded` if exceeded), so `10B` single-tree builds require `refinement_rounds = None` (or `Some(0)`) or future sharded/streaming arbitration. | `2–4 GiB` RAM per worker for Scatter/Leaves/Emit (`O(1)` in $N$); multi-round single-tree halo arbitration bounded by `memory_bytes` |
| **Intermediate coarse-shard storage** | Scatter (`vec-*` + `ids-*`): `~31.4 TiB`, consolidated into `65,536` self-contained `shard-*`, `centers-*`, outbound donor slices `out-*`, and final-round compact `(id, local_leaf)` `loc-*` files (`vec-*` immediately deleted after `STAGE_LEAVES`) | Peak simultaneous scratch `~32–34 TiB` on shared object/file store (`~1.05x–1.15x` raw vectors) |
| **Inter-worker coordination & KV metadata** | Workers share zero direct RPCs; coordination uses lazily created KV `BuildUnit` claims (absent units are implicitly unclaimed; `610k` scatter + `4k` dedup + `65.5k` leaf + `65.5k * 3R` refine + `70k` emit + optional `256` validate when `validate_before_activate = true` $\approx 1.14 \times 10^6$ units for `R = 2`, `< 330 MiB` transient KV metadata reclaimed on activation/cleanup) | `< 350` lease/claim txns/sec across `64` workers (`30 s` lease) |
| **Serving KV write transactions** | `~2.08 \times 10^{10}` serving KV records (`~64 TiB` logical bytes) batched at `4 MiB` / `5,000` mutations across up to 8 pipelined `ChunkCommitPipeline` lanes per worker via `apply_sorted_blind_puts` | `~1.6 \times 10^7` write txns total (`~250k` txns/worker across `64` workers), zero whole-index serial bottleneck |
| **Upper-tree & HNSW construction** | `~1.0 \times 10^8` leaf centroids (`~307 GiB` across trees in `centers-*`, partitioned across `64` `tree_buckets`); for a single `10B` tree (`level 2`: `~15.6k` internal nodes of `~6,400` children; `level 3`: `1` root of `~15.6k` children), each internal node's local HNSW builds independently in `< 64 MiB` | Parallelized across `tree_buckets` and worker threads without global graph residency |

## 8. Verification

- `tests/bulk_artifacts.rs`: segmented `InputSnapshot` rollover
  (`KIND_SEGMENT_DATA = 2`, 8-byte `xxh3_64` per-frame checksums, legacy kind
  `0` rejection), restart reopen, quota enforcement, frame/segment digest
  tamper rejection, and format version checks.
- `tests/bulk_serving.rs` (`complete`, `filtered`, `graphs`, `load`, `routing`):
  default `validate_before_activate = false` direct activation (`activate_direct`,
  skipping `STAGE_VALIDATE` and `LtHash::from_kv`), fail-closed `InvalidArgument`
  when requesting `validate_before_activate = true` on a build loaded without
  `expected_kv_lthash`, opt-in `validate_before_activate = true` frozen backend
  byte tamper detection (`extra`, `missing`, `different`), zero-disk resident
  mode vs. `512 MiB` constrained disk mode bit-exact layout parity, multi-worker
  collaborative `BuildUnit` execution, crashed-worker lease takeover mid-stage,
  unknown commit outcomes, activation metadata reclamation, `Index::verify`
  before/after `cleanup`, cancellation, abort, and cleanup.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen, collaborative completion, `Index::verify`, and workspace cleanup.
