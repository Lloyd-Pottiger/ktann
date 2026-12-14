# Sharded Bulk Build

Bulk Build constructs one new Logical Index from finite, source-agnostic record
streams. It does not replace an existing `Active` index. The build is a fixed
graph of deterministic **stage primitives** exchanging opaque, versioned Stage
Artifacts: a pure `plan_from_sample` fixes the Build Plan (Coarse Shards and
Record-ID buckets); a claimed epoch fences every write; Wave 0 `IngestBucket`
units write each Record-ID bucket's records ID-first, rejecting duplicate Record
IDs before any clustering, and route their rows; the pure `shard_map` derives the
deterministic **Shard Map**, which the epoch binds and which partitions the
remaining emission into Waves 1-2 of Build Units with disjoint bit-partitioned
key ownership; each unit returns an opaque Unit Receipt; and publication
verifies the complete receipt set and transitions the hidden index atomically
`Building -> Active`.

`BulkBuildJob::complete` is the local driver over a caller-provided re-iterable
record source on one machine. External engines (for example Spark, Ray, or
Kubernetes jobs) drive the same primitives directly over native splits (Parquet,
Iceberg, S3, GCS) across machines with no POSIX snapshot mount; KTANN embeds no
scheduler, lease, or shared workspace.

Public types, builders, defaults, and job methods belong to
[Public API](api.md#72-bulk-build). Persistent KV keys, value codecs, and binary
artifact formats belong to
[Storage](storage.md#63-build-metadata-and-bulk-artifact-formats). Architectural
rationale is recorded in [ADR 0026](../adr/0026-building-reservations.md),
[ADR 0027](../adr/0027-bulk-workspace-and-publication.md),
[ADR 0030](../adr/0030-sharded-bulk-build-stage-primitives.md), and
[ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md).

## 1. Reservation, epochs, and drivers

Reservation (`Runtime::start_bulk_build(name, config, expected_items, request_id)`)
atomically allocates a never-reused Logical Index ID, claims the Index Name, and
persists a `Building` `IndexManifest` alongside an initial unclaimed `BuildState`
(`request_id`, `expected_items`, `epoch = 0`). Repeating an identical request
recovers that handle; `Runtime::open_bulk_build` recovers an in-flight `Building`
reservation without source I/O and rejects an already-`Active` index with
`InvalidArgument`. Source streams remain completely caller-owned and may contain
duplicate Record IDs; Bulk Build rejects duplicates globally across all splits
and Tree Keys before committing bucket records.

A build runs in three phases:

1. **Planning** (§2.1, §3.1): the pure `plan_from_sample` consumes a
   caller-provided record sample and returns the Build Plan. Pure stages
   (`plan_from_sample`, `merge_summaries`, `shard_map`) never write the backend,
   do not depend on any epoch, and are byte-deterministic (§3.2).
2. **Epoch and emission** (§3.3, §3.4): `claim(plan)` installs a fresh monotonic
   epoch bound to the Build Plan digest; Wave 0 `IngestBucket` units
   (`ingest_bucket`) write records and output routed rows; `shard_map` derives the
   Shard Map from their summaries and `bind_shard_map` binds it to the epoch; then
   Waves 1-2 (`EmitShard`, then `EmitTreeTop` and `EmitLocations`, via
   `run_unit`) write the remaining serving KVs. Every unit returns an opaque Unit
   Receipt.
3. **Publication** (§3.5): `publish(receipts)` verifies the receipt set against
   the claimed epoch and `expected_items`, and atomically flips the index to
   `Active`.

`BulkBuildStatus` stays `Building` while `BuildState` exists (whether `epoch = 0`
unclaimed or `epoch >= 1` claimed); there is no sealed intermediate phase.
Publication deletes `BuildState`, which permanently fences every late writer.

## 2. Sharded pipeline

### 2.1 Deterministic `ShardPlan`

From a caller-provided sample stream (`max(sample_items, desired_shards * 128)`
rows kept via a bounded `BinaryHeap` ordered by
`(xxh3_128(id, SAMPLE_SEED), id)`, capped only by `memory_bytes / 2`),
`ShardPlan` computes the following. Fewer samples per coarse center make Coarse
Shards unbalanced and lower recall, so large builds should pin a `memory_bytes`
that holds the full sample.

- **Quantile Record-ID buckets** (targeting `~16,384` rows/bucket up to `4,096`
  buckets, raised so one `IngestBucket` unit's routed rows and ID copies,
  estimated from the sampled dimension, row metadata, and Record ID lengths, fit
  `memory_bytes / 4`, and capped by the sample's distinct IDs). They are the
  `IngestBucket` units: global duplicate detection runs per bucket before any
  clustering, fused into key-sorted record emission. Both `BuildPlan::id_bucket`
  and `ShardMap::id_bucket` expose this partitioning publicly so external engines
  can bucket and sort records natively.
- **Coarse Shards** (`<= 65,536`, targeting `16,384` rows/shard for light pools
  and 2-level heavy trees, or `max(4 * min_internal * max_leaf, target_shard_rows)`
  capped by `memory_bytes` for heavy trees above the 3-level row threshold
  `T3 = max_internal * max(max_leaf / 2, min_leaf)`). Each shard of such a tree
  emits one shard-local level-2 node, so when the tree's estimated rows `n` fit
  three levels (`ceil(n / (3/4 * max_internal)) <= T3`), its shards grow to
  `ceil(n / (3/4 * max_internal))` rows so that its level-2 nodes fit under one
  root. Growth happens only if the memory cap still leaves at most
  `max_internal` shards; otherwise shards keep the memory-bounded target, since
  larger units without removing a level buy nothing. With default capacities,
  `10^9` rows build 3 levels with `>= ~4 GiB` worker memory instead of 4 levels
  from `131,072`-row shards, while trees above `~3.2 x 10^9` rows need 4 levels
  regardless:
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

### 2.2 Stages

The pipeline's algorithms are shared by every driver; §3 defines how they are
cut into primitives, artifacts, and units.

1. **Plan** (`plan_from_sample`): builds `ShardPlan` (§2.1) and embeds
   `BulkBuildOptions`, `memory_bytes`, and `id_bounds` into `BuildPlan`; its
   Record-ID buckets are the `IngestBucket` units.
2. **Ingest** (*Wave 0 — `IngestBucket(b)`*, one unit per Record-ID bucket of the
   plan, unit ID `b`): consumes exactly bucket `b`'s records in strictly ascending
   Record-ID order (engines repartition and sort natively by `BuildPlan::id_bucket`;
   the local driver buckets its source), rejecting a repeated Record ID with
   `RecordAlreadyExists` — before any shard is clustered — and an unsorted stream or
   foreign record with `InvalidArgument`. It validates each `Record` against schema
   and backend `HardLimits`, streams sorted `VectorRecord` and `OpaquePayload` KVs
   in sub-batches bounded by `memory_bytes / 2`, projects Tree Keys, and batches
   rotated vectors (64 rows/batch) through `ShardPlan` into `ScatterRows`
   artifacts and one `ScatterSummary` (per-shard rows and the bucket's record
   count).
3. **Shard map** (barrier): from merged per-shard row counts and per-bucket record
   counts, deterministically classifies each heavy tree against the 3-level row
   threshold `max_internal * max(max_leaf / 2, min_leaf)`, remaps underfull
   heavy-tree shards into their nearest sibling center (in `f64` under
   `clustering_metric`) using floor `min_internal * max_leaf` for 3+-level heavy
   trees (guaranteeing `>= min_internal` leaves per surviving shard so
   shard-local level-2 nodes never underflow) and `min_leaf` otherwise, copies
   `BulkBuildOptions` from `BuildPlan`, and fixes the three-wave Build Unit
   schedule (§3.2). Binding it to the epoch (`bind_shard_map`) admits Waves 1-2.
4. **Emission** (Build Unit Waves 1-2, §3.3) streams strictly key-sorted
   serving KV batches:
   - *Wave 1 — `EmitShard(d)`* (one unit per non-empty destination Coarse
     Shard): builds recursive multi-center leaves (order-independent of row
     arrival order via ID-ordered sampling, tie-breaking, and leaf sorting;
     farthest-first seeding with fixed-order eight-chain `f32` Lloyd, revival of
     strictly empty clusters only so genuine small leaf clusters survive, and
     deterministic margin-based rebalancing), runs `refinement_rounds` (`0..=5`,
     default `4`) of **intra-shard flat balanced Lloyd** under
     `clustering_metric` (keeping unnormalized arithmetic mean centroids for
     `InnerProduct`), and emits serving KVs directly in one pass without
     persisting shard state across waves:
     - Intra-shard neighbor discovery runs in pure safe Rust: exhaustive for
       `L_s <= 64`, exact fixed-order `f32` top-48 for `64 < L_s <= 4,096`, and
       2-level coarse bucketing for `L_s > 4,096` (buckets trained with the
       same uniform seeding and starved revival as `ShardPlan`).
     - Each refinement round scores active leaves against packed
       `[src, neighbors...]` centers, verifies positive exact `f64` gain on
       candidate movers, applies Pass 1 capacity-safe greedy moves (best `d1`,
       fallback `d2`) followed by Pass 2 capacity-neutral 2-way mutual swaps
       (`g_a + g_b > 0`), updates ownership and dirty `f64` centroids in place,
       skips clean leaves after round `0`, and stops early below `0.1%` moved
       rows.
     - *Self-contained shards* (light shards or single-shard heavy trees) plan
       each tree's complete internal levels (`level >= 2`) locally, emit
       `TreeManifest`, `TreeReverse`, `ROOT`, leaves (with exact `parent_hint`),
       and non-root internal partitions in strictly ascending key order, and
       emit no `ShardUpper`.
     - *2-level multi-shard heavy trees* emit leaves into shard `d`'s
       bit-partitioned slice `[shard_key_base(d), ...)` with
       `parent_hint = Some(INITIAL_ROOT)` and output leaf
       `(PartitionKey, TrainedCentroid)` pairs in `ShardUpper`.
     - *3+-level multi-shard heavy trees* group shard `d`'s leaves locally into
       one or more level-2 internal partitions (`min_internal <= children <=
       max_internal`), emit the leaves (with exact local level-2 `parent_hint`)
       followed immediately by the local level-2 partitions (with
       `parent_hint = Some(INITIAL_ROOT)`)
       inside shard `d`'s contiguous slice `[shard_key_base(d), ...)`, and
       output only those compact level-2 `(PartitionKey, TrainedCentroid)` pairs
       in `ShardUpper`.
     - Every leaf quantizes its centroid once into its `LeafCenter`, computes
       center-relative dimension-adaptive `RaBitQ` codes inline, and emits
       `Header`, `LeafCounter`, `LeafCenter`, and `LeafEntry` keys in ascending
       `(tree_id, partition_key)` order. Every shard outputs per-bucket final
       `(Record ID, Tree ID, Leaf Partition Key)` locations in
       `ShardLocations`.
   - *Wave 2 — `EmitTreeTop(h)`* (one unit per multi-shard heavy tree): reads
     all `ShardUpper { tree: h, shard }` artifacts, plans internal levels
     bottom-up from level `3` (for 3+-level heavy trees) or level `2` (for
     2-level heavy trees, automatically growing to 3+ levels if skewed leaves
     overflow `max_internal`) with non-root keys allocated from
     `TREE_TOP_KEY_BASE` and emits `TreeManifest` (pointing to
     `(heavy_tree_id(h), PartitionKey(1))`), `TreeReverse`, and upper internal
     partitions in sorted batches of at most `64` partitions.
   - *Wave 2 — `EmitLocations(b)`* (one unit per non-empty Record-ID bucket):
     gathers the bucket's `ShardLocations`, verifies their exact count against
     the bucket's record count, sorts them by Record ID, and emits the bucket's
     `RecordLocation` KVs as contiguous ascending runs. `EmitShard` does not
     write them directly: a shard's rows span the whole Record-ID space, and
     on FoundationDB (4-process `ssd-redwood-1`, `3M` `3 KB` records) such
     scattered location writes ran `~6x` slower (`~10k` vs. `~61k` KV/s) than
     per-bucket sorted runs.

### 2.3 Transaction sizing and fenced pipelining

Serving writes respect `BulkWorkerOptions` transaction limits, an `8 MiB`
estimated FoundationDB affected-bytes cap, and the adapter's `AdmissionBudget`.
Within one call, CPU encoding overlaps backend commit RTTs across
`parallelism.clamp(1, 64)` pipelined commit lanes via
`WriteLogicalTxn::apply_sorted_blind_puts`. Every write transaction validates
and read-protects `(IndexManifest, BuildState)` against the grant's epoch and
Shard Map digest. A unit always drains its commit lanes before returning,
reporting its own error ahead of a lane's, and returns its receipt only after
every chunk committed and `Backend::sync_commits` made the chunks durable
(chunk commits are sorted-run-only, so RocksDB acknowledges them before its
WAL sync). Chunk boundaries may differ between attempts; the unit's
KV set and bytes may not (§3.2). An unknown commit outcome retries the same
blind puts, which is idempotent. Blocking CPU/disk work runs off the async
executor under cooperative cancellation and retains runtime admission until
exit.

## 3. Stage primitives

### 3.1 Stage Artifacts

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
| `plan_from_sample` | `BuildPlan` | `ShardPlan`, `BulkBuildOptions`, `id_bounds`, pinned `memory_bytes` | `claim`, `ingest_bucket`, `merge_summaries`, `shard_map` |
| `IngestBucket(b)` | `ScatterRows { scatter: b, shard }` | that shard's rows from bucket `b` | `EmitShard(dst)` via `shard_map.consumers` |
| `IngestBucket(b)` | `ScatterSummary` | per-shard rows, bucket `b`'s record count, bucket bitset | `merge_summaries`, `shard_map` |
| `shard_map` | `ShardMap` | remap, heavy-tree roles, `BulkBuildOptions`, ID splitters, counts, Build Units | `bind_shard_map`, every later unit |
| `EmitShard(d)` | `ShardUpper { tree: h, shard: d }` | `(PartitionKey, TrainedCentroid)` of shard `d`'s leaves (2-level) or local level-2 nodes (3+-level) | `EmitTreeTop(h)` |
| `EmitShard(d)` | `ShardLocations { shard: d, bucket }` | `(id, tree_id, leaf_pk)` of shard `d`'s rows in `bucket` | `EmitLocations(bucket)` |

`merge_summaries` combines `ScatterSummary` artifacts associatively so engines
can tree-reduce the `O(buckets x shards)` counts before the driver; it rejects a
bucket counted twice, and `shard_map` rejects a set missing any.
`ShardMap::consumers` maps every shuffle artifact key (`ScatterRows`,
`ShardUpper`, `ShardLocations`) to the Build Units that consume it, so an engine
shuffles artifacts by key without knowing their content. A consumer orders its
inputs by routing key, accepts exact duplicates once, rejects two different
artifacts with one key as `Corruption`, and rejects missing inputs before any
write: `EmitShard` and `EmitLocations` verify exact row and Record-ID counts
against `ShardMap`, and `EmitTreeTop` requires every active shard's `ShardUpper`.

### 3.2 Deterministic Shard Map and bit-partitioned keys

Every serving KV byte is a fixed function of the **build inputs**: the finite
record set, the `IndexManifest` (Logical Index ID, configuration, rotation seed,
format), `BulkBuildOptions`, the sample kept by `plan_from_sample`, and the
plan's pinned `memory_bytes`. `IngestBucket` output involves no floating-point
choices at all. Parallelism, transaction
limits, residency, worker identity, split boundaries, scheduling order, and
retries change none of them. Every artifact, Shard Map, Writer Grant, and Unit
Receipt frame carries `storage::FORMAT_VERSION`
([ADR 0018](../adr/0018-version-the-persistent-index-format.md)), and decoding
rejects another format version with `UnsupportedFormat`.

The rules that fix unit boundaries and disjoint key ownership:

1. **Record-ID buckets** (up to `1,000,000`, `0` iff `expected_items == 0`) are
   the half-open raw-byte ranges between the `ShardPlan` splitters embedded in
   `BuildPlan` and `ShardMap`; `IngestBucket(b)` owns the `VectorRecord` and
   `OpaquePayload` keys and `EmitLocations(b)` the `RecordLocation` keys of exactly
   the Record IDs in bucket `b`.
2. **Unit order inside Record Groups**: `Record`, `Location`, and `Payload` of one
   Record ID are adjacent keys owned by two units, so neither may range-clear
   Record IDs; both write input-fixed key sets and are overwrite-safe.
3. **Coarse Shards**: `EmitShard(d)` owns every row `ShardMap::remap` routes to
   `d`; leaf building and refinement are order-independent of row arrival order.
4. **Bit-partitioned `TreeId`s and Partition Keys**:
   - Deterministic `TreeId` assignment guarantees disjointness across shards
     without coordination: multi-shard heavy tree `h` uses
     `heavy_tree_id(h) = h + 1` (so zero-Tree-Key builds always use `TreeId(1)`
     and all heavy trees live in `[1, 65,536]`); a `SelfContained` shard `d`
     assigns its trees (in canonical `TreeKey` order, `local_index >= 0`) from
     its disjoint `2^32`-wide slice
     `1 + 65,536 + (d << 32) + local_index` (or `TreeId(1)` when zero-Tree-Key).
   - In a `SelfContained` shard (light shard or single-shard heavy tree), each
     tree is owned exclusively by that shard: a single-leaf tree uses
     `PartitionKey(1)`, and a multi-leaf tree places leaves at `2..=1 + L`,
     non-root internal nodes from `2 + L`, and root at `PartitionKey(1)`.
   - In a multi-shard heavy tree, shard `d` (`0 <= d < 65,536`) owns the
     disjoint slice `[shard_key_base(d), shard_key_base(d) + SHARD_KEY_STRIDE)`
     where `SHARD_KEY_STRIDE = 1 << 24` and
     `shard_key_base(d) = 2 + d * SHARD_KEY_STRIDE`: leaves occupy
     `base..base + L_d` and (for 3+-level heavy trees) shard-local level-2 nodes
     occupy `base + L_d..base + L_d + k_d`.
   - `EmitTreeTop(h)` owns `PartitionKey(1)` (`INITIAL_ROOT`), `TreeManifest`,
     `TreeReverse`, and any non-root upper partitions allocated from
     `TREE_TOP_KEY_BASE = 2 + 65,536 * SHARD_KEY_STRIDE`. Unused IDs in shard
     slices are valid gaps (Invariant 9).
5. **Unit IDs** are dense in wave order: Wave 0 `IngestBucket(b)` with unit ID
   `b` for every bucket (fixed by the Build Plan alone), Wave 1 `EmitShard(d)`
   ascending by `d`, then Wave 2 `EmitTreeTop(h)` ascending by `h` and
   `EmitLocations(b)` ascending by `b`, omitting empty shards, single-shard heavy
   trees, and empty buckets.

The Build Plan and Shard Map digests are SHA-256 of their bytes; the epoch binds
the plan at `claim` and the map at `bind_shard_map` (§3.4).

### 3.3 Build Units

| Unit | Wave | Primitive | Inputs | Serving KVs written | Output artifacts |
| --- | --- | --- | --- | --- | --- |
| `IngestBucket(b)` | 0 | `ingest_bucket` | bucket `b`'s sorted record stream | `VectorRecord`, `OpaquePayload` of bucket `b` | `ScatterRows { b, * }`, `ScatterSummary` |
| `EmitShard(d)` | 1 | `run_unit` | `ScatterRows` routed to `d` | Leaves of shard `d`; plus local level-2 partitions (3+-level heavy) or complete trees, `TreeManifest`s, and `TreeReverse`s (self-contained) | `ShardLocations { d, * }`; `ShardUpper { h, d }` for multi-shard heavy trees |
| `EmitTreeTop(h)` | 2 | `run_unit` | `ShardUpper { h, * }` | `TreeManifest`, `TreeReverse`, `ROOT`, and upper internal partitions of heavy tree `h` | — |
| `EmitLocations(b)` | 2 | `run_unit` | `ShardLocations { *, b }` | `RecordLocation` of bucket `b` | — |

A unit may run once every lower-wave unit producing one of its inputs has
returned; Waves 1-2 also require the bound Shard Map. Every unit returns a Unit Receipt, so completeness is one
check over all unit IDs. A unit writes nothing outside its row of this table;
with §3.2, any two attempts of the same unit write the same KV set with the same
bytes.

### 3.4 Epochs and fencing

`claim(plan)` requires a Build Plan derived for this job's Logical Index and
`expected_items` (else `InvalidArgument`), then runs one transaction that requires
a `Building` manifest and `BuildState` under `get_for_update` and sets `epoch + 1`,
the Build Plan digest, a zero Shard Map digest, and the `IngestBucket` count. Its
commit outcome is not retried when unknown (a retry claims again). If
`epoch > 1`, the claim then clears the serving range under the new epoch, because
an earlier epoch may have committed units of a different plan. The returned
plan-bound `WriterGrant` is what an engine ships to `IngestBucket` workers.

`bind_shard_map(grant, shard_map)` requires a map derived from the epoch's plan,
sets the Shard Map digest and the full unit count, and returns the map-bound
grant of Waves 1-2; binding the same map again is idempotent and another map is
`InvalidArgument`. A plan-bound grant stays valid for the whole epoch, so a lost
`IngestBucket` receipt is recovered by re-running the unit, which rewrites the
same input-fixed bytes.

`ingest_bucket` and `run_unit` check the plan or Shard Map against the grant,
decode and validate their inputs before writing, and run every write transaction
under the fence of §2.3 (`BuildState` epoch plus the grant's plan or Shard Map
digest). A newer claim or publication makes every later transaction of the old
grant fail with `BulkBuildSuperseded`, and an abort with `IndexNotFound`; nothing
from it commits afterwards.

### 3.5 Unit Receipts and publication

A **Unit Receipt** is an opaque, canonically encoded token (`to_bytes`/`from_bytes`
plus read-only `epoch`, `shard_map`, `unit`, `records`, `leaf_entries`, `kvs`
getters); it carries no MAC because any caller able to forge one can already
write the backend. Internally each receipt carries:

| Field | Meaning |
| --- | --- |
| `epoch`, `binding`, `unit` | Claimed epoch, the grant's Build Plan (`IngestBucket`) or Shard Map digest, unit ID |
| `record_ids` | Closed `[first, last]` Record-ID interval of the records written (`IngestBucket` only) |
| `records`, `leaf_entries`, `kvs` | Vector Records, Leaf Entries, and total serving KVs written |
| `partitions` | Closed Partition Key spans `(TreeId, first, last)` written; `ROOT` is the span `[1, 1]` |
| `tree_manifests` | `(TreeKey, TreeId, root)` of every `TreeManifest` + `TreeReverse` pair written |
| `record_digest`, `entry_digest` | Multiset digests of `VectorRecord` membership `(tree_key, id, fields)` plus `RecordLocation` `(tree_id, leaf_pk, id)`, and of both elements of every `LeafEntry` |
| `partition_digest`, `child_digest` | Multiset digests of non-root partition centroids `(tree_id, pk, centroid)` and of Child Entries `(tree_id, child_pk, centroid)` |

Digests are the shared 128-bit
[multiset digest](storage.md#homomorphic-multiset-digest) and detect builder
bugs, not adversarial writers.

`publish(receipts)` reads `BuildState` (`S`, with `N = S.request.expected_items`),
returns `BulkBuildBusy` until a Shard Map is bound, sorts the receipts, and
requires, before any write:

1. **Binding**: every receipt has `epoch = S.epoch` and binds `S.plan` or
   `S.shard_map`, with every plan-bound unit ID below every map-bound one.
2. **Completeness**: receipts with the same unit ID are byte-identical
   (duplicates collapse), and the unit IDs are exactly `0..S.units`.
3. **Records**: sorted by `first`, every interval has `first <= last` and ends
   strictly before the next begins, so no Record ID is written by two units;
   $\sum \text{records} = \sum \text{leaf\_entries} = N$.
4. **Partitions**, per `TreeId`: spans are pairwise disjoint; `TreeId`s are
   unique across all `tree_manifests`; exactly one receipt carries each tree's
   `root`, and one span contains it; the `TreeId`s with spans equal those with
   manifests.
5. **Conservation**: $\sum \text{record\_digest} = \sum \text{entry\_digest}$
   (every record and its location match exactly one Leaf Entry) and
   $\sum \text{partition\_digest} = \sum \text{child\_digest}$ (tree closure).

Failures of 1–2 return `InvalidArgument` (the driver can re-run units or
supply the right set); failures of 3–5 return `Corruption`. Neither is
persisted, and the build stays `Building`. On success, one transaction
update-protects the Manifest and `BuildState`, re-checks epoch and digest,
initializes `KeyAllocator` to the maximum allocated `TreeId` or `PartitionKey`
across all receipts (or `1` for an empty build), flips the manifest to
`Active`, and deletes `BuildState`. A repeated or concurrent publication returns
the same `Active` identity. Publication never re-reads serving data;
[`Index::verify`](runtime-operations.md#6-verification) audits persistent
invariants offline.

**No uncovered KV.** After publication the serving range holds exactly
$\bigcup_u \text{Out}(u)$, the planned output of every unit: (a) the claim
cleared older epochs' data, and older-epoch transactions conflict on
`BuildState`; (b) every transaction committed in the epoch belongs to some unit
of the bound Shard Map and, by §3.2, writes a subset of that unit's `Out(u)`;
(c) every unit has a receipt, so some attempt committed all of `Out(u)`.
Equations 3–5 then check that the union is one consistent index. Byte
determinism is the load-bearing invariant for Waves 1-2 (Wave 0 output is
input-fixed): a nondeterministic unit whose
partial attempt wrote keys a later attempt did not would leave orphans the
receipts cannot see, so determinism is tested directly (§6).

### 3.6 Fault model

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
| Shard Map or Build Plan not matching the grant | `run_unit` / `ingest_bucket` fails before writing |
| Driver crash | Re-run pure stages or reuse stored artifacts; either keep the stored grants and re-run units without receipts, or claim a new epoch and re-run all units |
| Input/integrity unit failure (`RecordAlreadyExists`, `Corruption`, `UnsupportedFormat`, `IdExhausted`) | Returned to the driver without a receipt (so `publish` cannot succeed); build stays `Building` until aborted |
| Worker resource or environment failure in a unit (`LimitExceeded` from that worker's transaction limits, `Other`) | Returned, not persisted; re-run the unit on an adequate worker |
| Failure in a pure stage | Returned to the driver, not persisted; the driver retries or aborts |

### 3.7 Local driver and `ShuffleStore`

`BulkBuildJob::complete` accepts a finite, immutable, re-iterable record source
(`Fn() -> impl Iterator<Item = Result<Record>>`) and reads it twice. It returns
the index immediately without reading `source` if the index is already `Active`;
otherwise it samples `source()` in Pass 1, selects `InMemory` or `Spilled` mode
for its unified [`ShuffleStore`](../../src/bulk/spill.rs), claims a new epoch
bound to the plan, buckets Pass 2 `source()` by Record ID into `rec`, runs
Wave 0 (`IngestBucket`, appending routed rows to `vec`), derives and binds the
Shard Map, drops `BuildPlan` and `ShardPlan`, runs Wave 1 (`EmitShard`, emitting
`loc` and `upper`) and Wave 2 (`EmitTreeTop` and `EmitLocations`), and publishes
its receipts. A restart repeats everything in a new epoch.

Every stage and unit is one crate-internal function over typed inputs that
returns typed outputs and its receipt. The public primitives decode artifacts
into those inputs and encode the outputs; the local driver passes typed values
directly in `InMemory` mode and uses unchecksummed 2-level scratch files in
`Spilled` mode. Fencing, receipt construction, and publication verification are
the same code in both paths.

The local driver selects one `ShuffleStore` mode after Pass 1 using the actual
plan footprint and sampled row metadata and raw record footprints (including
non-Tree-Key filter fields and `OpaquePayload`):

- **Resident** (`in_memory_mode = true`): selected when the larger of Wave 0
  (bucketed `rec` turning into `vec`) and Wave 1 (`vec + loc + upper +
  refinement scratch`) fits `memory_bytes`. All shuffles stay in memory as
  typed collections with zero filesystem I/O.
- **Spill** (`in_memory_mode = false`): otherwise. The attempt creates a
  process-private `ktann-bulk-{id}-{random}` directory under `workspace`
  (`LimitExceeded` without one, or when local shards/ID buckets exceed
  `4,096` — datasets requiring `> 4,096` partitions use external engines) and
  writes unchecksummed scratch there under `ScratchQuota` (`scratch_bytes`),
  without temporary renames, `fsync`, or per-frame/per-file `xxh3_64` hashing
  because no other attempt reads it and `publish` verifies end-to-end
  conservation. All-to-all shuffles (`rec`, `vec`, `loc`) flow through a 2-level
  bounded-FD layout (`<= 64` direct per-partition files, `65..=4,096` one split
  pass, strictly `<= 64` simultaneous open FDs across every phase); each `rec`
  bucket (sized to fit `memory_bytes / 4`) is read sequentially, sorted by
  Record ID in memory (rejecting duplicates), and streamed in sub-batches bounded by
  `memory_bytes / 2`; compact `upper-*` files unlink when
  `EmitTreeTop` consumes them; and `ScratchDir` removes the directory when the attempt ends, including
  on error or cancellation (only a process crash leaves one behind).

## 4. Abort and failure

`BulkBuildJob::abort` atomically range-clears an unpublished `Building` index
prefix (including its Manifest and `BuildState`, fencing writers via their
update-protected Manifest read) and removes its Index Name mapping in one
transaction. Caller-owned workspace root directories are never removed. `Active`
indexes cannot be aborted.

Unit and pure-stage errors — including duplicate Record IDs, corrupt or
unsupported input, exhausted identifiers, worker resource limits, environment
errors, cancellation, deadlines, contention, superseded ownership, invalid
primitive arguments, and failed receipt verification — are returned without
being persisted in `BuildState`. Because a failed unit returns no receipt,
`publish` cannot succeed; any serving data already committed stays hidden under
`Building` until a retry succeeds or `abort` removes the index prefix.

## 5. Scale model

Memory per call is bounded by the plan's `memory_bytes`, `parallelism`, and shard
size, not by $N$, except for compact per-shard upper centroids and per-unit
metadata:

| Call | Working set |
| --- | --- |
| `plan_from_sample` | Sample of `128` rows per Coarse Shard (`<= memory_bytes / 2`); up to `65,536` Coarse Shards and the ID-bucket splitters |
| `IngestBucket` | One bucket's routed rows (bucket count sized so they fit `memory_bytes / 4`) plus one streamed record sub-batch (`<= memory_bytes / 2`) |
| `shard_map` | Per-shard row counts, per-bucket ID counts, heavy-tree metadata, and ID-bucket splitters (`< 1 MiB` even at `10^10`) |
| `EmitShard` | One shard's rows, leaves, refinement scratch (`~12 MiB` per `~152k`-row shard), and local level-2 nodes |
| `EmitTreeTop` | One heavy tree's `ShardUpper` centroids (at most `<= 16,384` leaves for 2-level, or `~65,536` level-2 centroids at `10^10`) |
| `EmitLocations` | One Record-ID bucket's `ShardLocations` |
| `publish` | One receipt per unit plus one span per (unit, tree) |

The Build Plan holds up to `65,536` coarse centers (up to `192 MiB` at `768`
dimensions) and is broadcast to scatter workers, then dropped before Wave 0. At
`10^10` `768`-dimensional records with the default `64..512`-entry leaves (about
`3 x 10^7` leaves), every Coarse Shard builds its leaves and shard-local level-2
nodes in one pass without spilling shard state to disk, and `EmitTreeTop` holds
only the `~65,536` level-2 centroids (`~200 MiB`). Serving writes
(`~2 x 10^10` KVs) and native dataset reads spread across `EmitShard` and
`IngestBucket` and `EmitLocations` units on as many machines as the engine
provides; engines repartition/sort source records natively by
`BuildPlan::id_bucket` (one source scan) and shuffle `ScatterRows` and
`ShardLocations` artifacts by `ShardMap::consumers`.

Coarse Shards are the exception to memory-bounded calls: once `N` exceeds
`65,536 x 16,384` rows, shards grow as `N / 65,536` (about `152k` rows on
average at `10^10`). The largest shard is a few times the average with the full
`128`-row-per-center sample; when `memory_bytes / 2` cannot hold that sample
(about `25 GiB` at `65,536` 768-dimensional centers), fewer samples per center
widen that spread.

## 6. Verification

- `src/bulk/{artifact,receipt,spill}.rs` unit tests: artifact and receipt codecs
  (tamper, version, and noncanonical rejection), every publication equation
  against forged receipt sets, and unified 2-level `ShuffleStore` (`<= 64`
  direct, `<= 4,096` 2-level, `> 4,096` rejection, cross-group remapping,
  peak open FDs `<= 64`, sequential `rec` bucket loading with duplicate rejection and sorted
  streaming, and `ScratchQuota` enforcement and release).
- `tests/bulk_build/distributed.rs` with the reference external engine in
  `tests/support/bulk_driver.rs` (concurrent workers with separate Runtimes
  over one backend exchanging only artifact, grant, and receipt bytes over
  source-agnostic record streams): byte-identical serving KVs to `complete` for
  light and 3+-level heavy trees across workers of different parallelism with
  duplicated and interrupted units; lost receipts blocking publication until
  units re-run; a new claim clearing an old epoch and fencing its writers; a
  foreign Shard Map refused before writing; misrouted, missing, double-counted,
  conflicting, tampered, and foreign-version artifacts rejected without failing
  the build; and incomplete or stale-epoch receipts rejected before `Active`.
- `tests/bulk_build/` (`parity.rs`, `complete.rs`, `load.rs`, `mips.rs`,
  `routing.rs`): direct activation, duplicate Record IDs rejected in Wave 0
  before any partition is written, resident vs. 2-level spill layout parity,
  multi-level single-pass shard-local level-2 trees, writer fencing and
  takeover, unknown commits, spill-directory removal on success, failure, and
  cancellation, MIPS geometry, filtered multi-level routing, and abort.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen of a claimed epoch, idempotent unit re-runs, receipt publication,
  `Index::verify`, and spill-directory removal.
