# Sharded Bulk Build

Bulk Build constructs one new Logical Index from a finite immutable segmented
`InputSnapshot`. It does not replace an existing `Active` index. The build is a
fixed graph of deterministic **stage primitives**: pure stages (Plan, Scatter,
Leaves) exchange opaque, versioned Stage Artifacts without backend writes; a
deterministic Unit Plan partitions serving emission into Build Units with fixed
key ownership; a claimed epoch fences every unit's writes; each unit returns a
plain Unit Receipt; and publication verifies the complete receipt set and
transitions the hidden index atomically `Building -> Active`.

`BulkBuildJob::complete` is the local driver over these primitives on one
machine. External engines (for example Spark, Ray, or Kubernetes jobs) drive the
same primitives across machines; KTANN embeds no scheduler, lease, or shared
workspace.

Public types, builders, defaults, and job methods belong to
[Public API](api.md#72-bulk-build). Persistent KV keys, value codecs, and binary
file formats belong to
[Storage](storage.md#63-build-metadata-and-bulk-file-formats). Architectural
rationale is recorded in [ADR 0026](../adr/0026-building-reservations.md),
[ADR 0027](../adr/0027-bulk-workspace-and-publication.md),
[ADR 0030](../adr/0030-sharded-bulk-build-stage-primitives.md), and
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

## 2. Reservation, epochs, and drivers

Reservation (`Runtime::start_bulk_build`) atomically allocates a never-reused
Logical Index ID, claims the Index Name, and persists a `Building`
`IndexManifest` alongside an initial unclaimed `BuildState` (`epoch = 0`).
Repeating an identical request recovers that handle;
`Runtime::open_bulk_build` recovers an in-flight `Building` reservation without
source I/O and rejects an already-`Active` index with `InvalidArgument`.

A build runs in three phases:

1. **Pure stages** (§3.2, §4.1): `plan`, `scatter`, `shard_map`, `leaves`, and
   `unit_plan` read the `InputSnapshot` and Stage Artifacts and return Stage
   Artifacts. They never write the backend, do not depend on any epoch, and
   are byte-deterministic (§4.2), so their outputs stay reusable across epochs
   and drivers.
2. **Epoch and emission** (§4.3, §4.4): `claim(unit_plan)` installs a fresh
   monotonic epoch bound to the Unit Plan digest; Build Units then write serving
   KVs fenced by that epoch and plan digest and return opaque Unit Receipts.
3. **Publication** (§4.5): `publish(receipts)` verifies the receipt set against
   the claimed epoch and atomically flips the index to `Active`.

`BulkBuildStatus` stays `Building` while `BuildState` exists (whether `epoch = 0`
unclaimed or `epoch >= 1` claimed); there is no sealed intermediate phase.
Publication deletes `BuildState`, which permanently fences every late writer.

## 3. Sharded pipeline

### 3.1 Deterministic `ShardPlan`

From a uniform strided full-segment sample across all segments
(`max(sample_items, desired_shards * 128)` rows, capped only by
`memory_bytes / 2`, selected deterministically by hashed ID order), `ShardPlan`
computes the following. Fewer samples per coarse center make Coarse Shards
unbalanced and lower recall, so large builds should pin a `memory_bytes` that
holds the full sample.

- **Quantile Record-ID buckets** (targeting `~16,384` rows/bucket up to `4,096`
  buckets, raised so one bucket's Records working set, estimated from the mean
  sampled Record ID length, fits `memory_bytes / 4`, and capped by the sample's
  distinct IDs) for global duplicate detection fused into key-sorted record
  emission.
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

The pipeline's algorithms are shared by every driver; §4 defines how they are
cut into primitives, artifacts, and units.

1. **Plan**: builds the `ShardPlan` (§3.1) and the scatter layout. The plan
   pins `memory_bytes`, which sizes Coarse Shards, scatter units, and upper-tree
   groups; later calls never re-derive these from their own options.
2. **Scatter** (one call per scatter unit, a fixed contiguous segment range):
   reads immutable segments (verifying whole-segment SHA-256 and per-frame
   checksums), validates adapter key/value limits, projects Tree Keys, batches
   rotated vectors (64 rows/batch) through `ShardPlan` into Coarse Shards, and
   partitions `(id, frame_ref)` offsets into Record-ID buckets.
3. **Shard map** (barrier): from merged per-shard row counts, deterministically
   remaps underfull heavy-tree shards (`0 < rows < min_leaf`) into their
   nearest sibling center (in `f64` under `clustering_metric`), so each
   destination shard's Leaves call consumes the rows of its source shards.
4. **Leaves** (one call per destination Coarse Shard): concatenates the shard's
   rows in (scatter unit, source shard) order, builds recursive multi-center
   leaves (farthest-first seeding with fixed-order eight-chain `f32` Lloyd,
   revival of strictly empty clusters only so genuine small leaf clusters
   survive, and deterministic margin-based rebalancing), and runs
   `refinement_rounds` (`0..=5`, default `4`) of **intra-shard flat balanced
   Lloyd** under `clustering_metric` (keeping unnormalized arithmetic mean
   centroids for `InnerProduct`):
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
5. **Unit plan** (barrier): assigns Leaf Partition Keys from every shard's
   `(Tree Key, leaf count)` runs and fixes the Build Units (§4.2).
6. **Emission** (Build Units, §4.3) streams strictly key-sorted serving KV
   batches:
   - *Records*: per Record-ID bucket, gathers the bucket's `(id, frame_ref)`
     entries and record locations, sorts them by canonical escaped ID, and
     rejects any duplicate across segments or Tree Keys with
     `RecordAlreadyExists` before sending any of the bucket's KVs. It then
     emits `VectorRecord`, `RecordLocation`, and `OpaquePayload` in ascending
     Record-ID order from segment frame offsets. A duplicate is a terminal
     failure (§5). Checking at emission rather than in a separate stage
     wastes Scatter and Leaves work only on invalid input, while every valid
     build saves one barrier and a full pass over all ID/frame references.
   - *Trees*: each tree groups internal levels bottom-up by recursive balanced
     K-means, builds partition-local HNSW graphs under `graph_memory_bytes`,
     and emits `TreeManifest` (pointing to `PartitionKey(1)`) and internal
     partition keys (`Header` with exact `parent_hint`, `ChildEntry`, and graph
     records) in sorted batches of at most `64`
     partitions. One plan holds at most `G = max(2 *
     max_internal_partition_entries, memory_bytes / 4 / (4 * dim + 64))` leaf
     centroids. A heavy tree with more leaves groups its Coarse Shards by
     recursive balanced K-means over their coarse centers into groups of
     about `G` leaves, plans level 2 within each group (keeping only node
     centroids and child keys), plans levels `>= 3` over all level-2
     centroids, and then reloads each group to emit its level-2 partitions.
   - *Leaves*: quantizes each leaf centroid once into its `LeafCenter`,
     computes center-relative 1-bit sign `RaBitQ` codes inline, and emits leaf
     `Header` (with exact `parent_hint`), `LeafCounter` (exact count),
     `LeafCenter`, and `LeafEntry` keys in ascending `(tree_key, partition_key)`
     order; each unit's `LeafCounter` family keys lead its sorted batches.

### 3.3 Transaction sizing and fenced pipelining

Serving writes respect `BulkWorkerOptions` transaction limits, an `8 MiB`
estimated FoundationDB affected-bytes cap, and the adapter's `AdmissionBudget`.
Within one call, CPU encoding overlaps backend commit RTTs across
`parallelism.clamp(1, 64)` pipelined commit lanes via
`WriteLogicalTxn::apply_sorted_blind_puts`. Every write transaction validates
and read-protects `(IndexManifest, BuildState)` against the grant's epoch and
Unit Plan digest. A unit always drains its commit lanes
before returning, reporting its own error ahead of a lane's, and returns its
receipt only after every chunk committed. Chunk boundaries may differ between
attempts; the unit's KV set and bytes may not (§4.2). An unknown commit outcome
retries the same blind puts, which is idempotent. Blocking CPU/disk work runs
off the async executor under cooperative cancellation and retains runtime
admission until exit.

## 4. Stage primitives

### 4.1 Stage Artifacts

Every value exchanged between calls is a **Stage Artifact**: opaque bytes with a
`KTANNBF` header (format version, artifact kind), the SHA-256 digest of the
Build Plan that produced it, a public routing key, and a trailing `xxh3_64`
checksum. Layouts are not a public contract and change freely with the format
version. Decoding rejects a version mismatch with `UnsupportedFormat`, a bad
checksum, unknown kind, truncation, trailing bytes, or noncanonical content
with `Corruption`, and an artifact of another plan or the wrong routing key
with `InvalidArgument`.

| Producer | Artifact key | Content | Consumer |
| --- | --- | --- | --- |
| `plan` | `BuildPlan` | `ShardPlan`, scatter layout, pinned `memory_bytes`, build identity | every call |
| `scatter(i)` | `ScatterRows { scatter: i, shard }` | that shard's rows in input order | `leaves(shard_map.route(shard))` |
| `scatter(i)` | `ScatterIds { scatter: i, bucket }` | `(id, frame_ref)` in input order | `Records(bucket)` |
| `scatter(i)` | `ScatterSummary` | per-shard rows, per-bucket IDs, scatter-unit set | `merge_summaries`, `shard_map` |
| `shard_map` | `ShardMap` | remap, expected rows per shard and IDs per bucket | `leaves`, `unit_plan` |
| `leaves(d)` | `ShardState { shard: d }` | rows and final leaves | `Leaves(d)` |
| `leaves(d)` | `ShardCenters { shard: d }` | `(Tree Key, centroid)` per leaf | tree units |
| `leaves(d)` | `ShardLocations { shard: d, bucket }` | `(id, leaf ordinal)` | `Records(bucket)` |
| `leaves(d)` | `ShardSummary` | `(Tree Key, leaf count)` runs, shard set | `merge_summaries`, `unit_plan` |
| `unit_plan` | `UnitPlan` | Leaf Partition Keys, trees, groups, Build Units | `claim`, every unit |
| tree units | `LeafParents { shard }` | exact `parent_hint` per leaf of the shard | `Leaves(shard)` |
| `Level2Plan(h, g)` | `Level2 { tree: h, group: g }` | level-2 keys, centroids, child keys | `TreeTop(h)`, `Level2Emit(h, g)` |
| `TreeTop(h)` | `Level2Parents { tree: h }` | parent of every level-2 node | `Level2Emit(h, *)` |

`merge_summaries` combines summaries associatively so engines can tree-reduce
the `O(scatter units x shards)` counts before the driver; it rejects a scatter
unit or shard counted twice, and `shard_map`/`unit_plan` reject a set missing
any. `ShardMap::route` and `UnitPlan::consumers` map every artifact key to the
calls that consume it, so an engine shuffles artifacts by key without knowing
their content. A consumer orders its inputs by routing key, accepts exact
duplicates once, rejects two different artifacts with one key as
`Corruption`, and rejects missing inputs before any write: `leaves` and
Records units compare row and Record-ID counts with the `ShardMap` and
`UnitPlan`, and other units require every input key the `UnitPlan` routes to
them.

Workers open the `InputSnapshot` themselves (any mount path) and the primitive
checks its `InputManifest` against the reservation. Scatter and Records read it.
Scatter validates keys and values against the job backend's hard limits.

### 4.2 Deterministic Unit Plan

Every artifact byte and every serving KV byte is a fixed function of the
**build identity**: the `InputManifest`, the Index Manifest (Logical Index ID,
configuration, rotation seed, format), `BulkBuildOptions`, and the plan's pinned
`memory_bytes`. Parallelism, `graph_memory_bytes`, transaction limits,
residency, worker identity, scheduling order, and retries change none of them.
Every artifact, Unit Plan, Writer Grant, and Unit Receipt frame carries
`storage::FORMAT_VERSION` ([ADR 0018](../adr/0018-version-the-persistent-index-format.md)),
and decoding rejects another format version with `UnsupportedFormat`.

The rules that fix unit boundaries and key ownership:

1. **Scatter units** cover segments `[i * k, min((i + 1) * k, S))`, where
   `k = max(ceil(S / 2,048), 1)` is further capped so one unit's rows fit
   `memory_bytes / 2`.
2. **Record-ID buckets** are the half-open raw-byte ranges between the
   `ShardPlan` splitters; Records unit `b` owns exactly the Record IDs in
   bucket `b`.
3. **Shards**: Leaves unit `d` owns every row the Shard Map routes to `d`, in
   `(scatter unit, source shard)` order, and its leaves in shard-local order.
4. **Leaf Partition Keys**: trees are ordered by Tree Key bytes. A tree with
   one leaf uses `ROOT`; otherwise leaves take keys `2..=L + 1` in (destination
   shard, shard-local leaf) order, so each shard owns one contiguous key span
   per tree.
5. **Tree units**: a light Coarse Shard's trees belong to `LightTrees(d)`. A
   heavy tree with `L <= G` leaves or one leaf-bearing shard belongs to
   `HeavyTree(h)`, which allocates internal keys from `L + 2`. A larger heavy
   tree's leaf-bearing shards are grouped (§3.2) into groups `g` with `L_g`
   leaves. Group `g` reserves level-2 keys
   `[L + 2 + sum(L_g' : g' < g), L + 1 + sum(L_g' : g' <= g)]` (a level-2 node
   has at least one child, so `L_g` always suffices); `TreeTop(h)` allocates
   `TreeTop(h)` allocates levels `>= 3` from `2L + 2` and writes `PartitionKey(1)`
   as root and the `TreeManifest` (recording `root = PartitionKey(1)`), while
   its Unit Receipt reports the tree's `high_water` (largest allocated key) so
   publication initializes the index-wide `PartitionKeyAllocator`. Unused
   reserved keys are valid gaps.
6. **Unit IDs** are dense in this order: `Records(b)`, `HeavyTree(h)`,
   `Level2Plan(h, g)`, `LightTrees(d)`, `TreeTop(h)`, `Leaves(d)`,
   `Level2Emit(h, g)`, each ascending by its indices, omitting empty buckets
   and leafless shards.

The Unit Plan digest is SHA-256 of its bytes; claiming binds it (§4.4).

### 4.3 Build Units

| Unit | Wave | Inputs | Serving KVs written | Output artifacts |
| --- | --- | --- | --- | --- |
| `Records(b)` | 0 | `ScatterIds { *, b }`, `ShardLocations { *, b }`, snapshot | `VectorRecord`, `OpaquePayload`, `RecordLocation` of bucket `b` | — |
| `HeavyTree(h)` | 0 | `ShardCenters` of the tree's shards | `TreeManifest`, all internal partitions | `LeafParents` per shard |
| `Level2Plan(h, g)` | 0 | `ShardCenters` of the group | none | `Level2 { h, g }`, `LeafParents` per group shard |
| `LightTrees(d)` | 0 | `ShardCenters { d }` | `TreeManifest`s and internal partitions of `d`'s trees | `LeafParents { d }` |
| `TreeTop(h)` | 1 | `Level2 { h, * }` | `TreeManifest`, partitions at levels `>= 3` | `Level2Parents { h }` |
| `Leaves(d)` | 1 | `ShardState { d }`, `LeafParents { d }` | every leaf partition of shard `d` | — |
| `Level2Emit(h, g)` | 2 | `ShardCenters` of the group, `Level2 { h, g }`, `Level2Parents { h }` | level-2 partitions of group `g` | — |

A unit may run once every unit of a lower wave that produces one of its inputs
has returned. Every unit, including the write-free `Level2Plan`, returns a Unit
Receipt, so completeness is one check over all unit IDs. A unit writes nothing
outside its row of this table; with §4.2, any two attempts of the same unit
write the same KV set with the same bytes.

### 4.4 Epochs and fencing

`claim(unit_plan)` requires a Unit Plan derived for this job's Logical Index
(else `InvalidArgument`), then runs one transaction that requires a `Building`
manifest and `BuildState` under `get_for_update` and sets `epoch + 1`, the Unit
Plan digest, and the unit count. Its commit outcome is not retried when unknown
(a retry claims again). If `epoch > 1`, the claim then clears the serving range
under the new epoch, because an earlier epoch may have committed units of a
different plan. The returned `WriterGrant` (epoch and Unit Plan digest) is what
an engine ships to workers.

`run_unit(grant, unit_plan, unit, inputs, ...)` checks the Unit Plan against
the grant, decodes and validates its inputs before writing, and runs every
write transaction under the fence of §3.3. A newer claim or publication makes
every later transaction of the old grant fail with `BulkBuildSuperseded`, and an
abort with `IndexNotFound`; nothing from it commits afterwards.

### 4.5 Unit Receipts and publication

A **Unit Receipt** is an opaque, canonically encoded token (`to_bytes`/`from_bytes`
plus read-only `epoch`, `unit_plan`, `unit`, `records`, `leaf_entries`, `kvs`
getters); it carries no MAC because any caller able to forge one can already
write the backend. Internally each receipt carries:

| Field | Meaning |
| --- | --- |
| `epoch`, `unit_plan`, `unit` | Claimed epoch, Unit Plan digest, unit ID |
| `record_ids` | Closed `[first, last]` Record-ID interval written (`Records` only) |
| `records`, `leaf_entries`, `kvs` | Vector Records, Leaf Entries, and total serving KVs written |
| `partitions` | Closed Partition Key spans `(Tree Key, first, last)` written; `ROOT` is the span `[1, 1]` |
| `tree_manifests` | `(Tree Key, root)` of every `TreeManifest` written |
| `location_digest`, `entry_digest` | 128-bit wrapping `xxh3_128` sums of `RecordLocation` and `LeafEntry` membership `(tk, pk, id, fields)` |
| `partition_digest`, `child_digest` | 128-bit wrapping `xxh3_128` sums of non-root partition centroids `(tk, pk, centroid)` and of Child Entries `(tk, child_pk, centroid)` |

Digests are 128-bit homomorphic multiset hashes (wrapping `u128` sums of
domain-separated `xxh3_128`, matching `PartitionHeader::child_digest`) and
detect builder bugs, not adversarial writers.

`publish(receipts)` reads `BuildState` (`S`, with `N = S.descriptor.items`),
sorts the receipts, and requires, before any write:

1. **Binding**: every receipt has `epoch = S.epoch` and
   `unit_plan = S.unit_plan`.
2. **Completeness**: receipts with the same unit ID are byte-identical
   (duplicates collapse), and the unit IDs are exactly `0..S.units`.
3. **Records**: sorted by `first`, every interval has `first <= last` and ends
   strictly before the next begins, so no Record ID is written by two units;
   $\sum \text{records} = \sum \text{leaf\_entries} = N$.
4. **Partitions**, per Tree Key: spans are pairwise disjoint; exactly one
   receipt carries the tree's `root`, and one span contains it; the Tree Keys
   with spans equal those with manifests.
5. **Conservation**: $\sum \text{location\_digest} = \sum \text{entry\_digest}$
   (exact leaf membership) and
   $\sum \text{partition\_digest} = \sum \text{child\_digest}$ (tree closure).

Failures of 1–2 return `InvalidArgument` (the driver can re-run units or
supply the right set); failures of 3–5 return `Corruption`. Neither is
persisted, and the build stays `Building`. On success, one transaction
update-protects the Manifest and `BuildState`, re-checks epoch and digest,
initializes `PartitionKeyAllocator` to the maximum allocated `PartitionKey`
across all receipts (or `1` for an empty build), flips the manifest to
`Active`, and deletes `BuildState`. A repeated
or concurrent publication returns the same `Active` identity. Publication
never re-reads serving data; [`Index::verify`](runtime-operations.md#6-verification)
audits persistent invariants offline.

**No uncovered KV.** After publication the serving range holds exactly
$\bigcup_u \text{Out}(u)$, the planned output of every unit: (a) the claim
cleared older epochs' data, and older-epoch transactions conflict on
`BuildState`; (b) every transaction committed in the epoch belongs to some unit
of the bound Unit Plan and, by §4.2, writes a subset of that unit's `Out(u)`;
(c) every unit has a receipt, so some attempt committed all of `Out(u)`.
Equations 3–5 then check that the union is one consistent index. Byte
determinism is the load-bearing invariant: a nondeterministic unit whose
partial attempt wrote keys a later attempt did not would leave orphans the
receipts cannot see, so determinism is tested directly (§7).

### 4.6 Fault model

| Fault | Outcome |
| --- | --- |
| Pure-stage worker crash or retry | Re-run the call; identical bytes, consumers keep one copy |
| Speculative duplicate of a pure call | Identical artifacts collapse; different bytes for one key fail as `Corruption` |
| Lost artifact | Consumer fails on its expected counts; re-run the producer |
| Emit worker crash mid-unit | Committed chunks are a subset of `Out(u)`; re-run the unit in the same epoch |
| Speculative duplicate of an emit unit | Same KV bytes; identical receipts collapse |
| Lost receipt | `publish` fails completeness; re-run that unit in the same epoch |
| Different receipts for one unit | `publish` fails (`InvalidArgument`) |
| Old-epoch writer | Its transactions fail the fence; its receipts fail binding |
| Unit Plan not matching the grant | `run_unit` fails before writing |
| Driver crash | Re-run pure stages or reuse stored artifacts; either keep the stored grant and re-run units without receipts, or claim a new epoch and re-run all units |
| Input/integrity unit failure (`RecordAlreadyExists`, `Corruption`, `UnsupportedFormat`, `IdExhausted`) | Returned to the driver without a receipt (so `publish` cannot succeed); build stays `Building` until aborted |
| Worker resource or environment failure in a unit (`LimitExceeded` from that worker's graph memory or transaction limits, `Other`) | Returned, not persisted; re-run the unit on an adequate worker |
| Failure in a pure stage | Returned to the driver, not persisted; the driver retries or aborts |

### 4.7 Local driver

`BulkBuildJob::complete` returns the index if it is already `Active`;
otherwise it runs the pure stages in process, claims a new epoch, runs units
wave by wave with bounded local concurrency, and publishes its receipts. A
restart repeats everything in a new epoch.

Every stage and unit is one crate-internal function over typed inputs that
returns typed outputs and its receipt. The public primitives decode artifacts
into those inputs and encode the outputs; the local driver passes typed values
directly when resident and uses the same artifact codecs when spilling. Unit
planning, fencing, receipt construction, and publication verification are the
same code in both paths.

The local driver selects one storage mode after `Plan`, using the opened
snapshot's segment layout, actual plan footprint, and sampled resident row
metadata bytes (including non-Tree-Key filter fields and excluding
`OpaquePayload`):

- **Resident** (`in_memory_mode = true`): selected when the estimated working set
  fits `memory_bytes`. Artifacts stay in memory as typed values with zero
  filesystem I/O.
- **Spill** (`in_memory_mode = false`): otherwise. The attempt creates a
  process-private `ktann-bulk-{id}-{random}` directory under `workspace`
  (`LimitExceeded` without one) and writes checksummed scratch there under
  `scratch_bytes`, without temporary renames or `fsync` because no other
  attempt reads it. All-to-all shuffles (`vec`, `ids`, `loc`) flow through
  bounded-fan-out (`<= 64` simultaneous open files) sequential group files split
  recursively into per-partition files (`O(shards + buckets)` opens), `shard-*`
  bodies stream on both write and read, derived `LeafParents` and `Level2`
  outputs spill and unlink on final consumption, `BuildPlan` and `ShardPlan`
  drop before emission, and stage concurrency scales to actual shard and bucket
  working bytes. The attempt removes the directory when it ends, including on
  error or cancellation; only a process crash leaves one behind.

## 5. Abort and failure

`BulkBuildJob::abort` atomically range-clears an unpublished `Building` index
prefix (including its Manifest and `BuildState`, fencing writers via their
update-protected Manifest read) and removes its Index Name mapping in one
transaction. Caller-owned `InputSnapshot` and workspace root directories are
never removed. `Active` indexes cannot be aborted.

Unit and pure-stage errors — including duplicate Record IDs, corrupt or
unsupported input, exhausted identifiers, worker resource limits, environment
errors, cancellation, deadlines, contention, superseded ownership, invalid
primitive arguments, and failed receipt verification — are returned without
being persisted in `BuildState`. Because a failed unit returns no receipt,
`publish` cannot succeed; any serving data already committed stays hidden under
`Building` until a retry succeeds or `abort` removes the index prefix.

## 6. Scale model

Memory per call is bounded by the plan's `memory_bytes`, `parallelism`, and shard
size, not by $N$, except for compact per-leaf and per-tree metadata:

| Call | Working set |
| --- | --- |
| `plan` | Sample of `128` rows per Coarse Shard (`<= memory_bytes / 2`); up to `65,536` Coarse Shards and the ID-bucket splitters |
| `scatter` / `leaves` | One unit's rows, or one shard's rows plus refinement scratch (`~12 MiB` per `~152k`-row shard) |
| `unit_plan` | `(Tree Key, count)` runs per shard and per-tree, per-group, and per-unit entries |
| Tree units | At most `G` leaf centroids, or the level-2 centroids of one tree |
| `Records` / `Leaves` units | One Record-ID bucket's references and locations (`<= memory_bytes / 4` in expectation), or one shard's state |
| `publish` | One receipt per unit plus one span per (unit, tree) |

The Build Plan holds up to `65,536` coarse centers (up to `192 MiB` at `768`
dimensions) and is broadcast to every worker. At `10^10` `768`-dimensional
records with the default `64..512`-entry leaves (about `3 x 10^7` leaves), a
single tree splits into roughly `memory_bytes`-sized groups whose `Level2Plan`
and `Level2Emit` units run in parallel, and only `TreeTop` holds all level-2
centroids (about `10^5`). Serving writes (`~2 x 10^10` KVs) and segment reads
spread across `Records` and `Leaves` units on as many machines as the engine
provides; the Scatter-to-Leaves and Scatter/Leaves-to-Records exchanges are
shuffles of `O(scatter units x shards)` and `O(shards x buckets)` keyed
fragments that the engine moves. Scatter units hold their rows in memory, so a
larger pinned `memory_bytes` means fewer, larger units and fragments: at `10^10`
rows, `16 GiB` gives about `3,900` scatter units and up to about `2.6 x 10^8`
row fragments of about `40` rows each (`512 MiB` gives about `6 x 10^9`
fragments of one or two rows), which engines should store grouped per scatter
unit (as sort-based shuffles do) rather than as individual objects.

Coarse Shards are the exception to memory-bounded calls: once `N` exceeds
`65,536 x 16,384` rows, shards grow as `N / 65,536` (about `152k` rows on
average at `10^10`). The largest shard is a few times the average with the full
`128`-row-per-center sample; when `memory_bytes / 2` cannot hold that sample
(about `25 GiB` at `65,536` 768-dimensional centers), fewer samples per center
widen that spread.

## 7. Verification

- `src/bulk/{artifact,receipt,spill}.rs` unit tests: artifact and receipt codecs
  (tamper, version, and noncanonical rejection), every publication equation
  against forged receipt sets, and bounded-fan-out spill splitting (`<= 64`,
  2-level, 3-level, remapping, `> 65,536` partitions, ordering, checksum tamper,
  and quota release).
- `tests/bulk_build/artifacts.rs`: segmented `InputSnapshot` rollover, restart
  reopen, quota enforcement, frame/segment digest tamper rejection, and format
  version checks.
- `tests/bulk_build/distributed.rs` with the reference engine in
  `tests/support/bulk_driver.rs` (concurrent workers with separate Runtimes
  over one backend that exchange only artifact, grant, and receipt bytes):
  byte-identical serving KVs to `complete` for light and grouped heavy trees
  across workers of different parallelism with duplicated and interrupted
  units; lost receipts blocking publication until units re-run; a new claim
  clearing an old epoch and fencing its writers; a foreign Unit Plan refused
  before writing; misrouted, missing, double-counted, conflicting, tampered,
  and foreign-version artifacts rejected without failing the build; and, before
  `Active`, receipts with a Record ID claimed twice (with balanced counts and
  digests), overlapping Partition Keys, missing or duplicate `ROOT`, stale
  `high_water`, another epoch or Unit Plan, conflicting duplicates, or missing
  units.
- `tests/bulk_build/` (`parity.rs`, `complete.rs`, `graphs.rs`, `load.rs`,
  `mips.rs`, `routing.rs`, `routing_verify.rs`): direct activation, resident vs.
  spill layout parity, memory-bounded grouped upper trees, writer fencing and
  takeover, unknown commits, spill-directory removal on success, failure, and
  cancellation, graph publication and serving, MIPS geometry, filtered
  multi-level routing, and abort.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen of a claimed epoch, idempotent unit re-runs, receipt publication,
  `Index::verify`, and spill-directory removal.
