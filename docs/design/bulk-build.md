# Sharded Bulk Build

Bulk Build constructs one new Logical Index from a finite immutable segmented
`InputSnapshot`. It does not replace an existing `Active` index. One worker
encodes serving records, locations, partitions, synopses, and optional
partition-local HNSW graphs and loads them directly into a hidden `Building`
Logical Index across fenced pipelined writer lanes, checks them against 512-bit
homomorphic exact-membership and tree-closure conservation digests, and
transitions the index atomically `Building -> Active`.

Public types, builders, defaults, and job methods belong to
[Public API](api.md#72-bulk-build). Persistent KV keys, value codecs, and binary
file formats belong to
[Storage](storage.md#63-build-metadata-and-bulk-file-formats). Architectural
rationale is recorded in [ADR 0026](../adr/0026-building-reservations.md),
[ADR 0027](../adr/0027-bulk-workspace-and-publication.md),
[ADR 0030](../adr/0030-sharded-single-worker-bulk-build.md), and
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

## 2. Reservation, claims, and execution modes

Reservation (`Runtime::start_bulk_build`) atomically allocates a never-reused
Logical Index ID, claims the Index Name, and persists a `Building`
`IndexManifest` alongside an initial unclaimed `BuildState` (`epoch = 0`,
`phase = Preparing`). Repeating an identical request recovers that handle;
`Runtime::open_bulk_build` recovers an in-flight `Building` reservation without
source I/O and rejects an already-`Active` index with `InvalidArgument`.

`BulkBuildJob::complete` (and its control/report variants) reads one consistent
`(IndexManifest, BuildState)` snapshot. A `Loaded` build publishes directly
(§4). Otherwise the worker **claims** a fresh epoch: one transaction sets
`epoch + 1`, `phase = Loading`, and a new random `writer_token`. Every later
serving write transaction conflict-protects `(IndexManifest, BuildState)` and
checks that epoch and token, so a newer claim, `abort`, or publication fences out
any earlier writer. A claim beyond epoch `1` first clears serving data an earlier
epoch may have left. Progress is not resumable within an epoch: a restart re-runs
the pipeline from the immutable snapshot.

The worker selects one storage mode for intermediate state:

- **Resident** (`in_memory_mode = true`): selected when the estimated working set
  fits `memory_bytes`. Intermediate shard state stays in memory with zero
  filesystem I/O.
- **Spill** (`in_memory_mode = false`): otherwise. The attempt creates a
  process-private `ktann-bulk-{id}-{random}` directory under `workspace`
  (`LimitExceeded` without one) and writes bounded `xxh3_64`-checksummed scratch
  files there under `scratch_bytes`, without temporary renames or `fsync`
  because no other attempt reads them. Indexed scratch reads fetch only the
  requested slice through a bounded LRU of open file handles that drops
  reclaimed paths. The attempt removes the directory when it ends, including on
  error or cancellation; only a process crash leaves one behind.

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
     `abort` removes the index prefix; a worker that restarts before the
     failure is recorded clears stale serving data in its new epoch and detects
     the same duplicate deterministically. Checking at emission rather than in
     a separate stage wastes Scatter and Leaves work only on invalid input,
     while every valid build saves one stage barrier and a full scratch write
     and read of all ID/frame references.
   - *Trees (`31`)*: heavy trees run one at a time with full parallelism,
     then light Coarse Shards (each holding whole light trees) run
     concurrently with one thread each. Each tree groups internal levels
     bottom-up by recursive balanced K-means, builds partition-local HNSW
     graphs under `graph_memory_bytes`, and emits `TreeManifest` and internal
     partition keys (`Header` with exact `parent_hint`, `ChildEntry`, and graph
     records; no `State` or steady-state `Centroid` keys) in sorted batches of
     at most `64` partitions. A plan holds at most `G = max(2 *
     max_internal_partition_entries, memory_bytes / 4 / (4 * dim + 64))` leaf
     centroids. A heavy tree with more leaves first groups its Coarse Shards by
     recursive balanced K-means over their coarse centers into groups of about
     `G` leaves, plans level 2 within each group (keeping only node centroids
     and child keys), plans levels `>= 3` over the level-2 centroids, and then
     reloads each group to emit its level-2 partitions. Partition Keys and
     outputs depend only on the input, options, and `memory_bytes`.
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
against the claimed epoch and `BuildState.writer_token`. An emit stage always
drains its commit lanes before returning, reporting a unit's error ahead of a
lane's. Blocking CPU/disk work runs off the async executor under cooperative
cancellation and retains runtime admission until exit.

## 4. Verification and publication

Before sealing `Loaded`, Bulk Build verifies exact record inventory and two
512-bit homomorphic multiset equations (`LtHash` over `(Z / 2^64 Z)^8`):

1. **Global Record Inventory**: sorted Records emission rejects duplicate
   Record IDs globally, and exact counts match
   $\text{count}_{\text{scatter}} = \text{count}_{\text{records}} = \text{count}_{\text{location}} = \text{descriptor.items}$.
2. **Exact Leaf Membership (`RecordLocation == LeafEntry`)**:
   $\sum_{\text{leaves}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields}) = \sum_{\text{locations}} \text{LtHash}_{\text{fast}}(tk, pk, id, \text{fields})$.
3. **Exact Tree Closure (`Partition == ChildEntry`)**:
   $\sum_{\text{non-root}} \text{LtHash}_{\text{fast}}(tk, pk, \text{centroid}) = \sum_{\text{parents}} \text{LtHash}_{\text{fast}}(tk, child\_pk, \text{centroid})$,
   with exactly one `TreeManifest` per Tree Key.

These digests detect builder bugs, not adversarial writers. Sealing `Loaded`
records the record, tree, partition, and serving-entry counts.

Publication atomically validates the `Building` Manifest and the `Loaded`
`BuildState` for the handle's descriptor, deletes `BuildState`, and flips
`IndexManifest` to `Active`, permanently fencing any late writer. It trusts the
transactional durability of the serving KVs its fenced epoch committed and never
re-reads them; [`Index::verify`](runtime-operations.md#6-verification) audits
persistent invariants offline. Publishing a build that is still `Preparing` or
`Loading` returns `BulkBuildBusy` without failing it; a repeated or concurrent
publication returns the same `Active` identity.

## 5. Abort and failure

`BulkBuildJob::abort` transitions an unpublished `Building` Manifest to
`Dropping` (fencing writers via their update-protected Manifest read) and
removes the index prefix. Caller-owned `InputSnapshot` and workspace root
directories are never removed. `Active` indexes cannot be aborted.

Terminal input, integrity, and resource failures (`Corruption`,
`InvalidArgument`, `LimitExceeded`, `RecordAlreadyExists`, and similar) are
recorded in `BuildState` for the failing epoch and require `abort` and a new
build. Cancellation, deadlines, contention, and superseded ownership leave the
build restartable.

## 6. Scale model

Memory per stage is bounded by `memory_bytes`, `parallelism`, and shard size, not
by $N$, except for compact per-leaf metadata:

| Stage | Working set |
| --- | --- |
| `ShardPlan` | Sample of up to `131,072` rows (`<= memory_bytes / 2`); up to `65,536` Coarse Shards and `4,096` ID buckets |
| Scatter / Leaves | At most the concurrent shards' rows and refinement scratch (`~12 MiB` per `~152k`-row shard) |
| Leaf plan | `16 B` per leaf (Partition Key assignment) plus `(Tree Key, count)` runs per shard |
| Trees | At most `G` leaf centroids per plan or shard group, plus level-2 centroids and `8 B` per leaf of parent hints for trees deeper than two levels |
| Records / Leaves emission | One Record-ID bucket's references or the concurrent shards' leaves |

At `10^10` `768`-dimensional records with the default `64..512`-entry leaves
(about `3 x 10^7` leaves), the per-leaf metadata is about `0.5 GiB` of leaf plan
and `0.25 GiB` of parent hints, while upper-tree centroids never exceed `G` at
a time. Serving writes (`~2 x 10^10` KVs) and segment reads remain linear in
$N$ on one worker; distributing them across machines belongs to external
engines ([ADR 0030](../adr/0030-sharded-single-worker-bulk-build.md)).

## 7. Verification

- `tests/bulk_build/artifacts.rs`: segmented `InputSnapshot` rollover, restart reopen,
  quota enforcement, frame/segment digest tamper rejection, and format version
  checks.
- `tests/bulk_build/` (`parity.rs`, `complete.rs`, `graphs.rs`, `load.rs`,
  `mips.rs`, `routing.rs`, `routing_verify.rs`): direct activation, resident vs.
  spill layout parity, memory-bounded grouped upper trees, writer fencing and
  takeover, unknown commits, spill-directory removal on success, failure, and
  cancellation, graph publication and serving, MIPS geometry, filtered
  multi-level routing, and abort.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen, completion, `Index::verify`, and spill-directory removal.
