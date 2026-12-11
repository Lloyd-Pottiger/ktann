# Sharded and Collaborative Bulk Build

Bulk Build constructs one new Logical Index from a finite immutable segmented
`InputSnapshot`. It does not replace an existing `Active` index. Serving
records, locations, partitions, synopses, and optional partition-local HNSW
graphs are encoded and loaded directly into a hidden `Building` Logical Index
across fenced pipelined writer lanes, verified against 512-bit homomorphic
exact-membership and tree-closure conservation digests, and transitioned
atomically `Building -> Active` (directly by default, or after an opt-in
pre-activation frozen backend scan).

Public types, builders, defaults, and job methods belong to
[Public API](api.md#72-bulk-build). Persistent KV keys, value codecs, and binary
file formats belong to
[Storage](storage.md#63-build-metadata-and-bulk-file-formats). Architectural
rationale is recorded in [ADR 0026](../adr/0026-building-reservations.md),
[ADR 0027](../adr/0027-bulk-workspace-and-publication.md),
[ADR 0030](../adr/0030-sharded-collaborative-bulk-build.md), and
[ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md).

## 1. Input snapshot lifecycle

1. `InputSnapshotWriter` streams full `Record`s (including optional
   `OpaquePayload`s) into a newly created caller-owned directory, validating
   index configuration and canonical framing during `append` and rolling
   segments so downstream workers can sample and ingest in parallel.
2. `seal` syncs the final segment, writes `segments.bin`, and atomically writes
   `manifest.bin` (`InputManifest`). Plain snapshots preserve arrival order and
   may contain duplicate Record IDs; Bulk Build ingestion rejects duplicates
   globally across all segments and Tree Keys.
3. `InputSnapshot::open(directory, config, expected_manifest)` checks schema
   binding, `manifest.bin`, `segments.bin`, and segment lengths before returning
   the handle. Whole-segment SHA-256 and per-frame checksums are verified during
   `verify()`, `InputReader` exhaustion, and initial scatter; subsequent
   random-offset reads during record emission verify every read frame's
   per-frame checksum through a bounded open-segment LRU cache without
   re-hashing whole segments.

## 2. Reservation and execution modes

Reservation (`Runtime::start_bulk_build`) atomically allocates a never-reused
Logical Index ID, claims the Index Name, and persists a `Building`
`IndexManifest` alongside an initial unclaimed `BuildState` (`epoch = 0`,
`phase = Preparing`). Repeating an identical request recovers that handle;
`Runtime::open_bulk_build` recovers an in-flight `Building` reservation without
source I/O and rejects an already-`Active` index with `InvalidArgument`.

`BulkBuildJob::complete` (and its control/report variants) dispatches from one
consistent `(IndexManifest, BuildState)` snapshot across one unified stage
pipeline operating in two storage modes:

- **Resident (`Memory`) mode** (`in_memory_mode = true`): selected for
  single-worker builds fitting within `memory_bytes` (and enforced when
  `workspace = None`). Intermediate shard state stays in memory with zero
  workspace filesystem I/O and zero intermediate `BuildUnit` KV writes.
- **Workspace (`Disk`) mode** (`in_memory_mode = false`): used when a build
  spills beyond `memory_bytes` or collaborates across processes
  (`distributed_workers > 1`), backed by a token-owned directory under
  `workspace` and a namespace `BuildWorkspace` ledger. Single-worker disk spills
  skip per-file scratch `fsync` (prior epoch scratch is wiped on restart), while
  collaborative workspaces retain durable `fsync`. Indexed scratch reads fetch
  only the requested slice's index entry and `xxh3_64`-verified body through a
  bounded LRU of open file handles (no cached index tables) that drops
  reclaimed paths; reclamation is single-owner and barrier-gated so genuine
  corruption or I/O errors fail closed.

## 3. Sharded pipeline

### 3.1 Deterministic `ShardPlan`

From a uniform strided full-segment sample across all segments (at least
`max(sample_items, desired_shards * 128)`, capped at `131,072` rows and
`memory_bytes / 2`, selected deterministically by hashed ID order), `ShardPlan`
computes:

- **Quantile Record-ID buckets** (`<= 4,096`, targeting `~16,384` rows/bucket)
  for global duplicate detection fused into key-sorted record emission.
- **Coarse Shards** (`<= 65,536`, targeting `16,384` rows/shard or fewer under
  tight `memory_bytes`):
  - *Heavy Tree Keys* split across `k >= 2` coarse centers in serving routing
    space under [`VectorKernel::clustering_metric`](../../src/search/numeric.rs)
    using deterministic uniform without-replacement seeding (`xxh3_64` hash
    selection over the sample, avoiding outlier-heavy $D^2$ seeds) and
    fixed-order eight-chain non-FMA `f32` Lloyd passes with exact `f64`
    centroid updates, failing closed to `f64` if magnitudes exceed safe `f32`
    bounds. When `k > 64`, centers are trained hierarchically per
    super-bucket (super-centers sample 64 rows per center), then two global
    Lloyd passes refine them across super-buckets: exact over all centers for
    `k <= 512`, and by probing each row's nearest super-buckets for larger `k`.
  - Non-final Lloyd rounds apply deterministic donor-split revival to empty
    and starved clusters (`count < max(2, floor(0.2 * n / k))` when
    `n >= 2 * k`, otherwise only empty clusters), splitting dense donors
    (`count >= 2 * threshold`) by an exact `1 ± 2^-7` perturbation. In the
    bucket-probing global passes, donors come only from the target's own
    super-bucket so revived centers stay reachable by bucket-probing
    assignment. The final Lloyd round never revives, so every non-empty
    returned centroid is an exact `f64` mean.
  - Scatter scores `k < 256` directly in 64-row batches; for `k >= 256`, a
    two-level `super_index` (`ceil(sqrt(k))` super-centers with 3-nearest
    candidate lists, probing top 2) keeps routing at $O(\sqrt{k} \cdot D)$.
  - *Light Tree Keys* hash into shared light Coarse Shards so each light tree
    resides in one shard without creating one file per tenant.

In collaborative mode, `plan-e{epoch}.bin` (`KTANNPL4`) is published
create-if-absent in the shared workspace so peers share bit-identical bucket and
shard boundaries regardless of local `memory_bytes`.

### 3.2 Stages

1. **Scatter (`stage = 1`)**: reads immutable segments (verifying whole-segment
   SHA-256 and per-frame checksums), validates adapter key/value limits,
   projects Tree Keys, batches rotated vectors (64 rows/batch) through
   `ShardPlan` into Coarse Shards, and partitions `(id, frame_ref)` offsets
   into Record-ID buckets. These ID runs stay in place until Records emission.
2. **Leaves (`stage = 3`)**: deterministically remaps underfull heavy-tree
   shards (`0 < rows < min_leaf`) into their nearest sibling center (in `f64`
   under `clustering_metric`), builds recursive multi-center leaves in parallel
   (farthest-first seeding with fixed-order eight-chain `f32` Lloyd, revival
   of strictly empty clusters only so genuine small leaf clusters survive,
   and deterministic margin-based rebalancing), runs `refinement_rounds` (`0..=5`,
   default `4`) of **intra-shard flat balanced Lloyd** for every shard under
   `clustering_metric` (keeping unnormalized arithmetic mean centroids for
   `InnerProduct`), and reclaims scatter vector runs at the stage barrier:
   - Intra-shard neighbor discovery runs in pure safe Rust: exhaustive for
     `L_s <= 64`, exact fixed-order `f32` top-48 for `64 < L_s <= 4,096`, and
     2-level coarse bucketing for `L_s > 4,096` (buckets trained with the
     same uniform seeding and starved revival as `ShardPlan`).
   - Each round scores active leaves against packed `[src, neighbors...]`
     centers, verifies positive exact `f64` gain on candidate movers, applies
     Pass 1 capacity-safe greedy moves (best `d1`, fallback `d2`) followed by
     Pass 2 capacity-neutral 2-way mutual swaps (`g_a + g_b > 0`), updates
     ownership and dirty `f64` centroids in place, skips clean leaves after
     round `0`, and stops early below `0.1%` moved rows.

   Leaves runs before Record IDs are known to be unique. Duplicate IDs only
   compare equal in its ID tie-breaks, so they cannot panic or unbound its
   work; Records emission then rejects them.
3. **Serving KV Emission (`stages 30 -> 31 -> 32`)**: derives deterministic
   `PartitionKey`s from leaf center summaries, transitions `BuildState` to
   `Loading`, and streams strictly key-sorted serving KV batches:
   - *Records (`30`)*: per Record-ID bucket, gathers the bucket's
     `(id, frame_ref)` entries from every scatter ID run, sorts them by
     canonical escaped ID, and rejects any duplicate across segments or Tree
     Keys with `RecordAlreadyExists` before sending any of the bucket's KVs. It
     then emits `VectorRecord`, `RecordLocation`, and `OpaquePayload` in
     ascending ID-bucket and Record-ID order from segment frame offsets,
     reclaiming scatter ID runs and location scratch at the barrier.

     A duplicate is a terminal failure: it is recorded in `BuildState`, fences
     every later write, and blocks `Loaded` and publication. Records already
     committed for other buckets stay hidden in the `Building` index until
     `abort` removes the index prefix; a single worker that restarts before
     the failure is recorded clears stale serving data in its new epoch and
     detects the same duplicate deterministically, and collaborative peers
     never complete the failing unit. Checking at emission rather than in a
     separate stage wastes Scatter and Leaves work only on invalid input, while
     every valid build saves one stage barrier and a full scratch write and
     read of all ID/frame references.
   - *Trees (`31`)*: partitions multi-leaf trees across up to `64` buckets,
     groups upper internal levels bottom-up in parallel, builds partition-local
     HNSW graphs under `graph_memory_bytes` from in-memory child slices, and
     emits `TreeManifest` and internal partition keys (`Header` with exact
     `parent_hint`, `ChildEntry`, and graph records; no `State` or steady-state
     `Centroid` keys).
   - *Leaves (`32`)*: quantizes each leaf centroid once into its
     `LeafCenter`, computes center-relative 1-bit sign `RaBitQ` codes inline
     (and non-Tree-Key `PartitionSynopsis` when tracked), emits leaf `Header`
     (with exact `parent_hint`), `LeafCounter` (exact count), optional
     `Synopsis`, `LeafCenter`, and `LeafEntry` keys in ascending
     `(tree_key, partition_key)` order, and reclaims final shard state.

### 3.3 Transaction sizing and fenced pipelining

Serving writes respect `BulkWorkerOptions` transaction limits, an `8 MiB`
estimated FoundationDB affected-bytes cap, and the adapter's `AdmissionBudget`.
CPU encoding overlaps backend commit RTTs across `parallelism.clamp(1, 8)`
pipelined commit lanes via `WriteLogicalTxn::apply_sorted_blind_puts`. Every
write transaction validates and read-protects `(IndexManifest, BuildState)`
against `BuildState.writer_token` (and, in collaborative mode, the claimed
`BuildUnit` lock). Blocking CPU/disk work runs off the async executor under
cooperative cancellation and retains runtime admission until exit.

## 4. Homomorphic multiset verification and publication

Before sealing `Loaded`, Bulk Build verifies exact record inventory and two
512-bit homomorphic multiset equations (`LtHash` over `(Z / 2^64 Z)^8`):

1. **Global Record Inventory**: sorted Records emission rejects duplicate
   Record IDs globally, and exact counts match
   $\text{count}_{\text{scatter}} = \text{count}_{\text{records}} = \text{count}_{\text{location}} = \text{descriptor.items}$.
2. **Exact Leaf Membership (`RecordLocation == LeafEntry`)**:
   $\sum_{\text{leaves}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields}) = \sum_{\text{locations}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields})$.
3. **Exact Tree Closure (`Partition == ChildEntry`)**:
   $\sum_{\text{non-root}} \text{LtHash}_{\text{fast}}(tk, pk, \text{centroid}) = \sum_{\text{parents}} \text{LtHash}_{\text{fast}}(tk, child\_pk, \text{centroid})$.

Sealing `Loaded` records `total_entries`, compact validation split keys
partitioning `serving_data_range(id)` into `1..=256` slices, and
`expected_kv_lthash` (`Some` sum of cryptographic SHA-512 `LtHash::from_kv`
when `validate_before_activate` is `true`, or `None` when `false`).

Publication supports two paths:

1. **Direct activation (default, `validate_before_activate = false`)**:
   atomically validates the `Building` Manifest and `Loaded` `BuildState`,
   deletes `BuildState`, flips `IndexManifest` to `Active` (permanently fencing
   any late writer), and clears `BuildUnit` keys via `clear_range` when
   supported (deferring remaining units to `cleanup` otherwise). If a peer
   already entered `Validating`, direct activation joins frozen validation.
2. **Opt-in frozen backend validation (`validate_before_activate = true` or
   already `Validating`)**: requires `expected_kv_lthash = Some` (otherwise
   fails closed with `InvalidArgument` without setting `BuildState.failure`):
   - Transitions `BuildState` to `Validating` and zeroes `writer_token`.
   - Collaboratively scans all `STAGE_VALIDATE (40)` slices across
     `serving_data_range(id)` using short-lived snapshots rotated every `4 MiB`
     or `2 s`, rejects any key that is not a legal serving `LogicalKey` variant, and
     accumulates exact counts and SHA-512 `LtHash::from_kv` (missing, extra,
     malformed, or altered bytes fail closed as `Corruption`).
   - Once slices match `total_entries` and `expected_kv_lthash`, atomically
     deletes `BuildState`, activates `IndexManifest`, and reclaims `BuildUnit`
     keys inline when supported (or via budgeted point deletes on single-worker
     builds).

## 5. Collaborative multi-worker execution

Multiple processes collaborate without a built-in scheduler daemon:

1. One caller reserves the index via `Runtime::start_bulk_build`.
2. Up to `distributed_workers` processes sharing the Backend Namespace and
   shared storage mounts for `InputSnapshot` and `workspace` call
   `Runtime::open_bulk_build` and `BulkBuildJob::complete` with matching
   `workspace` root (`plan-e{epoch}.bin` fixes shard layout independently of local
   `memory_bytes`).
3. Absent `BuildUnit` keys are unclaimed. Workers claim units with renewable
   `unit_lease` ownership (`unit_lease / 3` heartbeats), commit `Complete`
   digests, poll peer-held units via bounded targeted batch reads, take over
   expired leases cleanly, and converge on the single published `Active` index.

## 6. Abort and cleanup

`BulkBuildJob::abort` transitions an unpublished `Building` Manifest to
`Dropping` (fencing writers via their update-protected Manifest read), removes
the index prefix, and runs best-effort workspace reclamation (returning `Ok(())`
on `BulkBuildBusy` so `cleanup` or `Runtime::cleanup_bulk_builds` can finish
later). `Active` indexes cannot be aborted.

`cleanup` and `Runtime::cleanup_bulk_builds` acquire the exclusive advisory lock
on `{root}/.ktann-build-lock`, verify a non-`Building` Manifest, no unexpired
collaborative `BuildUnit` lease, and matching `BuildWorkspace`, delete
`{root}/{token}` and `fsync` its parent outside KV transactions, delete
`BuildWorkspace`, and reclaim any deferred `BuildUnit` keys on `Active` indexes.

## 7. 10-billion-vector scale model

For a `10^10`-record, `768`-dimensional `f32` dataset (`8`-byte IDs, one scalar
filter field, cosine metric, local HNSW enabled):

| Dimension | Bound / Formula | `10B` (`768D`) Value |
| --- | --- | --- |
| **Input Snapshot** | `610,352` segments (`16,384` rows, `~49 MiB` each); `segments.bin` = `29.3 MiB` | `~30.1 TiB` immutable segments; `O(1)`-FD reads |
| **`ShardPlan`** | Uniform strided sample up to `131,072` rows; `65,536` Coarse Shards (`~152,588` rows/shard) with `256` super-centers (`3` candidate lists) + `4,096` ID buckets | `~410 MiB` max sample RAM; collaborative `plan-e{epoch}.bin` = `201 MiB` |
| **Per-worker RAM** | Scatter/Leaves/Emit hold at most `P` shards (`~488 MiB`/shard); sparse run maps fall back to `O(shards)` scanning if `> memory_bytes / 4`; Stage 3 intra-shard flat balanced Lloyd operates strictly within each active shard (`~12 MiB`/shard scratch for `~152k` rows) | `2–4 GiB` RAM/worker (`O(1)` in $N$) across all stages including default `refinement_rounds = 4` |
| **Workspace scratch** | Scatter (`~31.4 TiB`) consolidated into `65,536` shard/center/location files with immediate post-stage reclamation | `~32–33 TiB` peak shared scratch (`~1.05x–1.10x` raw vectors) |
| **Coordination KV** | Zero inter-worker RPCs; lazily created `BuildUnit` claims across Scatter, Leaves, and Emit (`~750k` units total, `< 220 MiB` transient metadata) | `< 250` claim/lease txns/sec across `64` workers (`30 s` lease) |
| **Serving writes** | `~2.08 x 10^10` KVs (`~64 TiB`) batched at `4 MiB` / `5,000` mutations across up to `8` commit lanes/worker | `~1.6 x 10^7` write txns (`~250k`/worker across `64` workers) |
| **Upper trees & HNSW** | `~1.0 x 10^8` leaf centroids across `64` tree buckets; each internal node (`~6.4k–15.6k` children) builds HNSW in `< 64 MiB` | Parallelized across buckets without global graph residency |

## 8. Verification

- `tests/bulk_build/artifacts.rs`: segmented `InputSnapshot` rollover, restart reopen,
  quota enforcement, frame/segment digest tamper rejection, and format version
  checks.
- `tests/bulk_build/` (`parity.rs`, `complete.rs`, `graphs.rs`, `load.rs`,
  `mips.rs`, `routing.rs`, `routing_verify.rs`): default direct activation,
  opt-in frozen backend validation (including tamper detection and fail-closed
  `InvalidArgument` without `expected_kv_lthash`), resident vs. constrained
  disk layout parity, multi-worker collaborative execution and crashed-worker
  lease takeover, unknown commits, metadata reclamation, `Index::verify`
  before/after `cleanup`, graph publication and serving, MIPS geometry,
  filtered multi-level routing, cancellation, abort, and cleanup.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen, collaborative completion, `Index::verify`, and workspace cleanup.
