# Sharded and Collaborative Bulk Build

Bulk Build constructs one new Logical Index from a finite immutable segmented
`InputSnapshot`. It does not replace an existing Active index. Serving records,
locations, partitions, synopses, and optional partition-local HNSW graphs are
encoded and loaded directly into a hidden `Building` Logical Index across
fenced pipelined writer lanes, verified against 512-bit homomorphic
exact-membership and tree-closure conservation digests, and transitioned
atomically `Building -> Active` (directly by default, or after an opt-in
pre-activation frozen backend scan).

Public types, builders, defaults, and job methods belong to
[Public API](api.md#72-bulk-build). Persistent KV keys, value codecs, and binary
file formats belong to
[Storage](storage.md#63-build-metadata-and-bulk-file-formats). Architectural rationale is recorded in
[ADR 0026](../adr/0026-building-reservations.md),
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
  single-worker builds that fit within `memory_bytes`. Intermediate shard state
  remains native in memory with zero workspace filesystem I/O (no advisory lock,
  scratch directory, `fsync`, or `BuildWorkspace` KV record) and zero
  intermediate `BuildUnit` KV writes. `BulkWorkerOptions::default()` sets
  `workspace = None`, enforcing resident-only execution.
- **Workspace (`Disk`) mode** (`in_memory_mode = false`): used when a build
  spills beyond `memory_bytes` or collaborates across processes
  (`distributed_workers > 1`), backed by a token-owned directory under
  `workspace` and a namespace `BuildWorkspace` ledger. Single-worker disk spills
  skip per-file scratch `fsync` (prior epoch scratch is wiped on restart), while
  collaborative workspaces retain durable `fsync`. Repeated indexed scratch
  reads share a bounded LRU file cache invalidated on scratch reclamation;
  reclamation is single-owner and barrier-gated so genuine corruption or I/O
  errors fail closed.

## 3. Sharded pipeline

### 3.1 Deterministic `ShardPlan`

From a uniform strided full-segment sample across all segments (at least
`max(sample_items, desired_shards * 32)`, capped at `131,072` rows and
`memory_bytes / 2`, selected deterministically by hashed ID order), `ShardPlan`
computes:

- **Quantile Record-ID buckets** (`<= 4,096`, targeting `~16,384` rows/bucket)
  for global duplicate detection and key-sorted record emission.
- **Coarse Shards** (`<= 65,536`, targeting `16,384` rows/shard or fewer under
  tight `memory_bytes`):
  - *Heavy Tree Keys* split across `k >= 2` coarse centers in serving routing
    space under [`VectorKernel::clustering_metric`](../../src/search/numeric.rs)
    (squared Euclidean `L2` for both `L2` and `InnerProduct`, negated dot
    product for `Cosine`) using deterministic K-means++ seeding (medoid closest
    to global `f64` mean followed by `xxh3_64` $D^2$-weighted draws) and
    fixed-order eight-chain non-FMA `f32` Lloyd passes with exact `f64`
    centroid updates (unnormalized arithmetic means for `L2`/`InnerProduct`,
    unit-normalized for `Cosine`, plus two global Lloyd passes when `k > 64`,
    failing closed to `f64` if inputs exceed safe `f32` bounds). When `k < 256`, scatter scores all coarse centers
    directly in 64-row batches; when `k >= 256`, a two-level super-centroid
    index (`ceil(sqrt(k))` super-centers with 3-nearest candidate lists,
    probing the top 2 super-centers at scatter time) keeps per-vector routing
    at $O(\sqrt{k} \cdot D)$.
  - *Light Tree Keys* hash into shared light Coarse Shards so each light tree
    resides in one shard without creating one file per tenant.

In collaborative mode, `plan-e{epoch}.bin` (magic `KTANNPL4`, including each
heavy tree's optional two-level `super_index`) is published create-if-absent in
the shared workspace so all peers share bit-identical bucket and shard
boundaries regardless of local `memory_bytes`.

### 3.2 Stages

1. **Scatter (`stage = 1`)**: reads immutable segments (verifying whole-segment
   SHA-256 and per-frame checksums), validates adapter key/value limits,
   projects Tree Keys, batches rotated vectors (64 rows/batch) through
   `ShardPlan` into Coarse Shards, and partitions `(id, frame_ref)` offsets
   into Record-ID buckets.
2. **Dedup (`stage = 2`)**: sorts each Record-ID bucket by canonical escaped ID,
   rejects any duplicate across segments or Tree Keys with
   `RecordAlreadyExists`, and reclaims scatter ID runs at the stage barrier.
3. **Leaves (`stage = 3`)**: deterministically remaps underfull heavy-tree
   shards (`0 < rows < min_leaf`) into their nearest sibling center (in `f64`
   under `clustering_metric`),
   builds recursive multi-center leaves in parallel (farthest-first seeding
   with fixed-order eight-chain `f32` Lloyd and deterministic margin-based
   rebalancing to preserve balanced leaf fill and capacity bounds), runs
   `refinement_rounds` (`0..=5`, default `4`) rounds of **intra-shard flat
   balanced Lloyd** for every shard (both heavy and light) under
   `clustering_metric` (keeping unnormalized arithmetic mean centroids for
   `InnerProduct` MIPS queries), and reclaims scatter vector runs at the stage
   barrier.
   - Intra-shard neighbor discovery runs in pure safe Rust with no native HNSW:
     exhaustive for `L_s <= 64`, exact fixed-order `f32` top-48 for
     `64 < L_s <= 4,096`, and pure-Rust 2-level coarse bucketing for
     `L_s > 4,096`.
   - Each round scores active leaves against packed `[src, neighbors...]`
     centers with fixed-order eight-chain `f32` (falling back to `f64` when
     magnitudes exceed safe `f32` bounds), verifies positive exact `f64` gain
     on candidate movers,
     applies Pass 1 capacity-safe greedy moves (trying best target `d1`, then
     fallback `d2`) followed by Pass 2 capacity-neutral 2-way mutual swaps
     (`g_a + g_b > 0`), updates in-place ownership and dirty `f64` centroids,
     skips clean leaves in `round >= 1`, and stops early if moved fraction falls
     below `0.1%`.
4. **Serving KV Emission (`stages 30 -> 31 -> 32`)**: derives deterministic
   `PartitionKey`s directly in memory from leaf center summaries, transitions
   `BuildState` once from `Preparing` to `Loading`, and streams strictly
   key-sorted serving KV batches:
   - *Records (`30`)*: emits `VectorRecord`, `RecordLocation`, and
     `OpaquePayload` in ascending ID-bucket and Record-ID order from exact
     segment frame offsets, then reclaims ID/location scratch at the barrier.
   - *Trees (`31`)*: partitions multi-leaf trees across up to `64` buckets,
     groups upper internal levels bottom-up in parallel, builds partition-local
     HNSW graphs under the worker-wide `graph_memory_bytes` ceiling directly
     from in-memory child slices, and emits `TreeManifest` and internal
     partition keys.
   - *Leaves (`32`)*: computes 8-byte-header contiguous `i8` `RaBitQ` codes
     inline (and synopsis-tracked non-Tree-Key `PartitionSynopsis` when the
     schema declares at least one non-Tree-Key field with `MinMax` or
     `MinMaxBloom`, excluding `SynopsisConfig::None`), emits leaf `Header`,
     optional `Synopsis`, `State`, `Centroid`, and `LeafEntry` (persisting only
     non-Tree-Key fields) keys in ascending `(tree_key, partition_key)` order,
     and reclaims final shard state at the barrier.

### 3.3 Transaction sizing and fenced pipelining

Serving writes respect `BulkWorkerOptions` transaction limits, an `8 MiB`
estimated FoundationDB affected-bytes cap, and the adapter's `AdmissionBudget`.
CPU encoding overlaps backend commit RTTs across `parallelism.clamp(1, 8)`
pipelined commit lanes on all backends via
`WriteLogicalTxn::apply_sorted_blind_puts`. Every write transaction validates
and read-protects `(IndexManifest, BuildState)` against
`BuildState.writer_token` (and, in collaborative mode, the claimed `BuildUnit`
under a unit read lock coordinated with lease renewal/completion). Blocking CPU
and disk work runs off the async executor under cooperative cancellation and
retains runtime admission until task exit.

## 4. Homomorphic multiset verification and publication

Before sealing `Loaded`, Bulk Build verifies exact record inventory and two
512-bit homomorphic multiset equations (`LtHash` over `(Z / 2^64 Z)^8`):

1. **Global Record Inventory**: sorted Dedup rejects duplicate Record IDs
   globally, and exact counts match
   $\text{count}_{\text{scatter}} = \text{count}_{\text{dedup}} = \text{count}_{\text{location}} = \text{descriptor.items}$.
2. **Exact Leaf Membership (`RecordLocation == LeafEntry`)**:
   $\sum_{\text{leaves}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields}) = \sum_{\text{locations}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields})$.
3. **Exact Tree Closure (`Centroid == ChildEntry`)**:
   $\sum_{\text{non-root}} \text{LtHash}_{\text{fast}}(tk, pk, \text{centroid}) = \sum_{\text{parents}} \text{LtHash}_{\text{fast}}(tk, child\_pk, \text{centroid})$.

Sealing `Loaded` records exact `total_entries`, compact validation split keys
partitioning `serving_data_range(id)` (`[0x01..0x05)`) into `1..=256` balanced
slices, and `expected_kv_lthash` (`Some` sum of cryptographic SHA-512
`LtHash::from_kv` when `validate_before_activate` is `true`; `None` when
`false`, skipping SHA-512 KV hashing during emission).

Publication supports two paths:

1. **Direct activation (default, `validate_before_activate = false`)**:
   atomically validates the `Building` Manifest and `Loaded` `BuildState`,
   deletes `BuildState`, flips the Manifest to `Active` (permanently fencing any
   late writer), and clears `BuildUnit` keys via `clear_range` when supported
   (deferring remaining `BuildUnit` keys to `cleanup` otherwise). If a
   concurrent publisher already entered `Validating`, direct activation joins
   and completes frozen validation below.
2. **Opt-in frozen backend validation (`validate_before_activate = true` or
   already `Validating`)**: requires `expected_kv_lthash = Some` (otherwise
   fails closed with `InvalidArgument` without poisoning `BuildState.failure`):
   - Transitions `BuildState` to `Validating` and zeroes `writer_token`,
     permanently fencing all writers.
   - Collaboratively scans all `STAGE_VALIDATE (40)` slices across
     `serving_data_range(id)` using short-lived read snapshots rotated every
     `4 MiB` or `2 s`, validates every key against the 12 legal serving
     `LogicalKey` variants, and accumulates entry counts and cryptographic
     SHA-512 `LtHash::from_kv`. Any missing, extra, malformed, or altered byte
     fails closed with `Corruption`.
   - Once all slices match `total_entries` and `expected_kv_lthash`, atomically
     deletes `BuildState`, flips `IndexManifest` to `Active`, and reclaims
     `BuildUnit` keys inline via `clear_range` (or exact-budget point deletes
     for single-worker non-`clear_range` builds), deferring remaining units to
     `cleanup` only on `LimitExceeded` or multi-worker builds.

## 5. Collaborative multi-worker execution

Multiple processes collaborate on one build without a built-in scheduler daemon:

1. One caller reserves the index via `Runtime::start_bulk_build`.
2. Up to `distributed_workers` processes sharing the Backend Namespace and
   shared storage mounts for `InputSnapshot` and `workspace` call
   `Runtime::open_bulk_build` and `BulkBuildJob::complete` with
   `distributed_workers > 1` and matching `workspace` root. Local `memory_bytes`
   and worker tuning need not match across peers because layout parameters are
   bound in `plan.bin`.
3. Absent `BuildUnit` keys are implicitly unclaimed. Workers continuously claim
   unclaimed units with renewable `unit_lease` ownership (`unit_lease / 3`
   heartbeats), commit `Complete` digests on finish, poll remaining peer-held
   units via bounded targeted batch reads, take over expired leases cleanly, and
   converge on the single published `Active` index.

## 6. Abort and cleanup

`BulkBuildJob::abort` transitions an unpublished `Building` Manifest to
`Dropping` (fencing in-flight writers via their update-protected Manifest read),
removes the index prefix via bound drop, and runs best-effort workspace
reclamation (returning `Ok(())` on `BulkBuildBusy` so a later `cleanup` or
`Runtime::cleanup_bulk_builds` can finish once active I/O exits). Active indexes
cannot be aborted.

`cleanup` and `Runtime::cleanup_bulk_builds`:

- For workspace-backed builds, acquire the exclusive advisory lock on
  `{root}/.ktann-build-lock`, run a read-only ownership pre-check verifying a
  non-`Building` Manifest, no unexpired `BuildUnit` lease (for collaborative
  builds), and matching `BuildWorkspace`, delete `{root}/{token}` and `fsync`
  its parent outside KV transactions, then delete `BuildWorkspace` in one write
  transaction.
- On an `Active` index, reclaim any deferred `BuildUnit` keys in bounded
  transactions. (`BuildState` is deleted atomically on activation;
  `Index::verify` rejects leftover `BuildState` while tolerating deferred
  `BuildUnit` keys until `cleanup` completes.)

## 7. 10-billion-vector scale model

For a `10^10`-record, `768`-dimensional `f32` dataset (`8`-byte IDs, one scalar
filter field, cosine metric, local HNSW enabled):

| Dimension | Bound / Formula | `10B` (`768D`) Value |
| --- | --- | --- |
| **Input Snapshot** | `610,352` segments (`16,384` rows, `~49 MiB` each); `segments.bin` = `29.3 MiB` | `~30.1 TiB` immutable segments; `O(1)`-FD reads |
| **`ShardPlan`** | Uniform strided sample up to `131,072` rows; `65,536` Coarse Shards (`~152,588` rows/shard) with `256` super-centers (`3` candidate lists) + `4,096` ID buckets | `~410 MiB` max sample RAM; `plan.bin` = `201 MiB` |
| **Per-worker RAM** | Scatter/Leaves/Emit hold at most `P` shards (`~488 MiB`/shard); sparse run maps fall back to `O(shards)` scanning if `> memory_bytes / 4`; Stage 3 intra-shard flat balanced Lloyd operates strictly within each active shard (`~12 MiB`/shard scratch for `~152k` rows, zero cross-shard halo or arbitration state) | `2–4 GiB` RAM/worker (`O(1)` in $N$) across all stages including default `refinement_rounds = 4` |
| **Workspace scratch** | Scatter (`~31.4 TiB`) consolidated into `65,536` shard/center/location files with immediate post-stage reclamation (no cross-shard refinement scratch) | `~32–33 TiB` peak shared scratch (`~1.05x–1.10x` raw vectors) |
| **Coordination KV** | Zero inter-worker RPCs; lazily created `BuildUnit` claims across Scatter, Dedup, Leaves, and Emit (`~750k` units total, independent of `refinement_rounds`, `< 220 MiB` transient metadata) | `< 250` claim/lease txns/sec across `64` workers (`30 s` lease) |
| **Serving writes** | `~2.08 x 10^10` KVs (`~64 TiB`) batched at `4 MiB` / `5,000` mutations across up to `8` commit lanes/worker | `~1.6 x 10^7` write txns (`~250k`/worker across `64` workers) |
| **Upper trees & HNSW** | `~1.0 x 10^8` leaf centroids across `64` tree buckets; each internal node (`~6.4k–15.6k` children) builds HNSW in `< 64 MiB` | Parallelized across buckets without global graph residency |

## 8. Verification

- `tests/bulk_artifacts.rs`: segmented `InputSnapshot` rollover, restart reopen,
  quota enforcement, frame/segment digest tamper rejection, and format version
  checks.
- `tests/bulk_serving.rs` (`complete`, `filtered`, `graphs`, `load`, `routing`):
  default direct activation, opt-in frozen backend validation (including tamper
  detection and fail-closed `InvalidArgument` without `expected_kv_lthash`),
  resident vs. constrained disk layout parity, multi-worker collaborative
  execution and crashed-worker lease takeover, unknown commits, metadata
  reclamation, `Index::verify` before/after `cleanup`, cancellation, abort, and
  cleanup.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen, collaborative completion, `Index::verify`, and workspace cleanup.
