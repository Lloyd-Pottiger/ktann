# Sharded Bulk Build

Bulk Build constructs one new Logical Index from finite, source-agnostic record
streams. It does not replace an existing `Active` index. The build is a fixed
graph of deterministic **stage primitives**: pure stages (`BuildSpec::plan_from_sample`,
or the distributed two-stage planning primitives `BuildSpec::plan_coarse` /
`BuildSpec::route_plan_sample` / `BuildSpec::train_plan_bucket` /
`BuildSpec::finish_plan`, plus `BuildSpec::scatter_records`,
`BuildSpec::merge_summaries`, `BuildSpec::shard_map`)
run synchronously on stateless workers from a serialized `BuildSpec` without a
`Runtime` or backend connection, streaming plain self-delimiting rows to the
engine's shuffle and exchanging compact framed boundary tokens (`CoarsePlan`,
`PlanBucket`, `BuildPlan`, `ScatterSummary`, `ShardMap`); the deterministic **Shard Map**
partitions serving emission into two waves of Build Units with disjoint
bit-partitioned Partition Key and `Light` `TreeId` slices plus contiguous
quantile light Tree Key intervals; a claimed epoch fences every unit's
writes; each unit returns an opaque Unit Receipt; and publication verifies the
complete receipt set and transitions the hidden index atomically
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

Reservation (`Runtime::start_bulk_build(name, config)`)
atomically allocates a never-reused Logical Index ID, claims the Index Name, and
persists a `Building` `IndexManifest` alongside an initial unclaimed `BuildState`
(`epoch = 0`, `map_epoch = 0`, `shard_map = 0`, `units = 0`, `total_items = 0`).
Repeating `start_bulk_build` with the same `(name, config)` while the index is
`Building` recovers that handle (a different `config` or an already-`Active`
index returns `IndexAlreadyExists`); `Runtime::open_bulk_build` recovers an
in-flight `Building` reservation without source I/O and rejects an
already-`Active` index with `InvalidArgument`. Source streams remain completely
caller-owned and may contain duplicate Record IDs; Bulk Build rejects duplicates
globally across all splits and Tree Keys before committing bucket records.

A build runs in three phases:

1. **Pure stages** (§2.2, §3.1): `BulkBuildJob::build_spec()` exports a
   self-contained, serializable `BuildSpec` (`IndexManifest` + `HardLimits`).
   `BuildSpec::plan_from_sample` (or distributed two-stage `plan_coarse` ->
   `route_plan_sample` -> `train_plan_bucket` -> `finish_plan`),
   `BuildSpec::scatter_records`, `BuildSpec::merge_summaries`, and
   `BuildSpec::shard_map` run synchronously with no `Runtime` or backend
   connection, streaming plain self-delimiting rows into the caller's shuffle
   and returning typed framed tokens (`CoarsePlan`, `PlanBucket`, `BuildPlan`,
   `ScatterSummary`, `ShardMap`). They never write the backend, do not depend on
   any epoch, and are byte-deterministic (§3.2), so their outputs stay reusable
   across epochs and drivers.
2. **Epoch, attempts, and emission** (§3.3, §3.4): `claim(shard_map)` installs
   a fresh monotonic writer-fencing `epoch` bound to `(map_epoch, shard_map,
   units, total_items)` (preserving `map_epoch` and completed units on same-map
   re-claims, or bumping `map_epoch = epoch`, updating `(shard_map, units,
   total_items)`, and atomically clearing serving data and `UnitAttempt` keys on
   a map switch); two waves of Build Units (`EmitShard` via `emit_shard`, then
   `EmitTreeTop` via `emit_tree_top` and `EmitRecords` via `emit_records`) each
   claim a monotonic per-unit `UnitAttempt` (`0x09`) counter (clearing the
   unit's disjoint key slice on retries `attempt > 1`), write serving KVs fenced
   by `(IndexManifest, BuildState, UnitAttempt(unit))`, and return opaque Unit
   Receipts.
3. **Publication** (§3.5): `publish(receipts)` verifies the receipt set against
   the active `map_epoch`, `shard_map`, `units`, and `total_items`,
   range-protects and scans `0x09` `UnitAttempt` rows to verify exact `0..units`
   attempt agreement, deletes `BuildState` and clears `UnitAttempt`, and
   atomically flips the index to `Active`.

`BulkBuildStatus` stays `Building` while `BuildState` exists (whether `epoch = 0`
unclaimed or `epoch >= 1` claimed); there is no sealed intermediate phase.
Publication deletes `BuildState` and clears `UnitAttempt`, which permanently
fences every late writer.

## 2. Sharded pipeline

### 2.1 Deterministic `ShardPlan`

From a caller-provided sample stream and optional `estimated_items: Option<u64>`,
`ShardPlan` retains `max(sample_items, desired_shards * 128)` rows via a bounded
`BinaryHeap` ordered by `(xxh3_128(id, SAMPLE_SEED), id)`, capped only by
`memory_bytes / 2`. The stream admits rows below a fixed hash threshold
`2 * 128 / base_target` up to `sample_cap_for(u64::MAX)` (with a floor of
`sample_cap_for(est.max(1))` for `Some(est)` or `max(sample_items, 256)` for
`None`) and trims at EOF to the exact target size for `est.max(seen)` (or `seen`
when `None`) — so both `None` (including `complete` Pass 1) and underestimated
`Some(est < seen)` match `Some(seen)` byte-identically without rotating the full
dataset into the heap. Fewer samples per coarse center make Coarse
Shards unbalanced and lower recall, and a skewed or narrow sample skews light
Tree Key quantile splitters (multi-tree external callers should provide a
representative multi-tenant sample), so large builds should pin a `memory_bytes`
that holds the full sample.

- **Quantile Record-ID buckets** (targeting `~16,384` rows/bucket up to `4,096`
  buckets, raised so one bucket's Records working set, estimated from the mean
  sampled Record ID length, fits `memory_bytes / 4`, and capped by the sample's
  distinct IDs) for global duplicate detection fused into key-sorted record
  emission. Both `BuildPlan::id_bucket` and `ShardMap::id_bucket` expose this
  partitioning publicly so external engines can bucket and sort records natively.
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
  - Trained heavy-tree coarse centers and optional `super_index` centers are
    quantized into canonical `i8` codes (`CentroidFormat::I8`, `8 + D` bytes per
    center, ~4x smaller than `f32`) in `BuildPlan`. After quantization, exact
    `i8`-identical centers (from exact duplicate spikes or tangential
    near-duplicates collapsing within `1/127` of the scale) are deduplicated and
    their shard budgets summed; when `k >= 2` and `n_train >= 8 * k`, any center
    whose post-quantization training mass reaches `max(4 * n_train / k, 64)`
    recursively sub-splits distinct points (filtering stray `< 1 / (4 * budget)`
    clusters) or receives a multi-shard **salted span** (`shard_span > 1`,
    allocated proportionally with `allocate_spans` and stored as optional
    `shard_offsets` in `BuildPlan`). During Scatter, a center with
    `shard_span > 1` routes records uniformly across its `shard_span` Coarse
    Shards via `xxh3_64(record_id, SHARD_SALT_SEED) % shard_span` in one Scatter
    pass with no extra shuffle wave; centers with `shard_span == 1` pay zero
    overhead. Scatter scores `centers.len() < 256` directly in 64-row batches
    with the shared `i8` centroid SIMD dot kernel (`AVX-512 VNNI` / `AVX2` /
    `ARM64 NEON sdot` / portable) under `clustering_metric` (zero-allocation
    per-row query quantization); for `centers.len() >= 256`, a two-level
    `super_index` (`ceil(sqrt(centers.len()))` quantized super-centers with
    strictly ascending 3-nearest candidate lists, probing top 2,
    merge-deduplicating their lists, and scoring via the 4-way indexed `i8` dot
    kernel) keeps routing at $O(\sqrt{k} \cdot D)$ with exact cross-ISA integer
    dots.
  - *Distributed two-stage planning* (`plan_coarse` -> `route_plan_sample` ->
    `train_plan_bucket` -> `finish_plan`) removes the single-driver `128 * k`
    sample-memory bottleneck at `1B–10B` scale while outputting the exact same
    `BuildPlan` contract:
    - **Stage 0a (`plan_coarse`, driver)**: retains at most `min(65,536,
      clamp(256 MiB / row_bytes, 256, 65,536), memory_bytes / 2 / row_bytes)`
      rows (`<= 256 MiB` at `768D`), builds `id_bounds`, `light_pool`, and any
      heavy tree already holding `>= max(sample_items, 128 * k)` Stage 0a rows
      directly, and for every larger heavy tree trains `K_1 =
      clamp(min(ceil(sqrt(k)), stage0a_rows / 64, k / 2), 1, 256)` (`1` when
      `k <= 128`) quantized `i8` L1 super-centers with density-proportional
      per-bucket shard budgets `sub_k[g] >= 1` (`sum == k`), returning a compact
      `CoarsePlan` (plus `should_sample_id`, a deterministic `~2x`-oversampled
      hash predicate over `xxh3_128(id, SAMPLE_SEED)` for split scanning).
    - **Stage 0b (`route_plan_sample` -> `train_plan_bucket`, parallel
      workers)**: map workers stream a representative distributed sample through
      `route_plan_sample`, emitting plain self-delimiting `(record_id,
      rotated_vector)` rows per global L1 bucket `0..plan_buckets` in $O(1)$
      scratch memory; reduce workers run `train_plan_bucket` per bucket,
      pinning the reservoir cap from `coarse`'s `memory_bytes`
      (`min(pinned_memory_bytes / 2 / row_bytes, max(128 * sub_k, sample_items))`
      and returning `LimitExceeded` if the calling worker's `memory_bytes`
      cannot hold it) via deterministic `xxh3_128(id, SAMPLE_SEED)` reservoir
      sampling, sorting by `Record ID` in place for arrival-order independence,
      training `sub_k[g]` quantized `i8` coarse centers (with the same post-`i8`
      collapse/overload salting, skipping global super-Lloyd passes), and
      returning one compact `PlanBucket`.
    - **Stage 0c (`finish_plan`, driver)**: validates complete bucket coverage
      (collapsing byte-identical speculative duplicates and rejecting conflicts
      as `Corruption`), concatenates each two-stage heavy tree's centers and
      salted spans, reuses Stage 0a's `i8` super-centers for `super_index`
      candidate lists when `centers.len() >= 256` and
      `super_centers.len() >= max(2, ceil(sqrt(centers.len()) / 2))` (building a
      fresh `super_index` only when Stage 0a super-centers fall below that
      threshold), and outputs a standard `BuildPlan`. When
      `coarse.plan_buckets() == 0`, Stage 0b is skipped and
      `finish_plan(&coarse, &[])` returns `BuildPlan` directly.
  - *Light Tree Keys* partition across shared contiguous light Coarse Shards
    via row-weighted quantile light Tree Key splitters over the sampled light
    trees (including any heavy candidates demoted by shard-budget allocation),
    so each light shard `d` owns `[lo(d), hi(d)) \ heavy_trees` with contiguous
    `TreeManifest` key ranges instead of creating one file per tree or
    hash-interleaving across light shards.

### 2.2 Stages

The pipeline's algorithms are shared by every driver; §3 defines how they are
cut into primitives, artifacts, and units.

1. **Plan** (`BuildSpec::plan_from_sample`, or distributed two-stage
   `plan_coarse` -> `route_plan_sample` -> `train_plan_bucket` -> `finish_plan`):
   builds `ShardPlan` (§2.1) from a sample stream and optional
   `estimated_items`, and embeds `scatter_units`, `BulkBuildOptions`, and
   `id_bounds` into `BuildPlan` (`CoarsePlan` additionally pins `memory_bytes`
   for Stage 0b bucket reservoir parity).
2. **Scatter** (`BuildSpec::scatter_records`, one call per split
   `0..scatter_units`): validates each `Record` against schema and `HardLimits`,
   projects Tree Keys, counts per-bucket Record IDs, routes rotated vectors
   through `ShardPlan`, streams each encoded self-delimiting row
   directly to the caller's `emit_row(source_shard, row_bytes)` callback in
   $O(1)$ scratch memory, and returns one `ScatterSummary`. Each row carries its
   record fingerprint (below), which covers payload presence and bytes, so
   Scatter must receive every record with its payload exactly as `EmitRecords`
   later receives it; an engine that strips payloads before Scatter fails, with
   `InvalidArgument`, every `EmitRecords` unit whose bucket holds a record with
   a payload.
3. **Shard map** (barrier, `BuildSpec::merge_summaries` + `BuildSpec::shard_map`):
   from merged per-shard row counts and per-bucket ID counts, normalizes
   `total_rows == 0` to the canonical empty `ShardMap` (`units = 0`,
   `total_rows = 0`), otherwise deterministically classifies each heavy tree
   against the 3-level row threshold `max_internal * max(max_leaf / 2, min_leaf)`,
   remaps underfull heavy-tree shards into their nearest sibling center (over
   the plan's quantized `i8` centers under `clustering_metric`, coalescing into
   the lightest active sibling sharing the same salted center first so underfull
   salted siblings pack into balanced groups) using floor
   `min_internal * max_leaf` for 3+-level heavy trees (guaranteeing
   `>= min_internal` leaves per surviving shard so shard-local level-2 nodes
   never underflow) and `min_leaf` otherwise, copies `BulkBuildOptions` from
   `BuildPlan`, and fixes the two-wave Build Unit schedule (§3.2).
4. **Emission** (two Build Unit waves, §3.3) streams strictly key-sorted
   serving KV batches:
   - *Wave 0 — `EmitShard(d)`* (one unit per non-empty destination Coarse
     Shard): validates every input row's Tree Key against the Shard Map's
     ownership (`heavy_trees[h]` for heavy roles, `[lo(d), hi(d)) \ heavy_trees`
     for `Light`) before clustering, builds recursive multi-center leaves
     (order-independent of row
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
     - *Self-contained shards* (`Light` shards owning `[lo(d), hi(d)) \
       heavy_trees`, or `HeavySingleShard` shards collapsed to one surviving
       shard of a heavy tree) plan each tree's complete internal
       levels (`level >= 2`) locally, stream `TreeManifest`, `TreeReverse`,
       `LeafCounter`, and partition bodies (`ROOT`, leaves with exact
       `parent_hint`, and non-root internal partitions) through bounded
       per-family sorted chunk buffers, and emit no `ShardUpper`.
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
       center-relative dimension-adaptive `RaBitQ` codes inline, and streams
       partition body KVs (`Header`, `LeafCenter`, and `LeafEntry`, plus
       interleaved self-contained or local level-2 internal partitions) and
       `LeafCounter` (and, on self-contained shards, `TreeManifest` and
       `TreeReverse`) KVs in separate transaction-budget-sized sorted chunks
       (flushing before exceeding `AdmissionBudget` or `8 MiB` affected bytes,
       with small remaining tails coalesced in ascending family order at unit
       completion so small shards do not split into extra commits). Every shard
       outputs per-bucket packed plain location chunks `(bucket, Bytes)` of
       final `(Record ID, Tree ID, Leaf Partition Key, record fingerprint)`
       records (in `ShardOutput::locations`, backed by one shared buffer sliced
       per non-empty bucket), where the record fingerprint is the `xxh3_64` of
       the source record's length-prefixed encoded `OpaquePayload` value (empty
       without a payload) followed by its encoded `VectorRecord` value, carried
       from Scatter because the coded vector is rotated. Leaf emission writes
       each row's Scatter-encoded leaf field bytes into its `LeafEntry` value
       without re-encoding them; rows read from streamed `ScatterRows` chunks or
       spill scratch have those bytes validated as they are decoded.
     - `EmitShard` runs before Record IDs are known to be unique; duplicate IDs
       compare equal in tie-breaks and are rejected by `EmitRecords`.
   - *Wave 1 — `EmitTreeTop(h)`* (one unit per multi-shard heavy tree): reads
     all `ShardUpper` tokens for heavy tree `h`, plans internal levels
     bottom-up from level `3` (for 3+-level heavy trees) or level `2` (for
     2-level heavy trees, automatically growing to 3+ levels if skewed leaves
     overflow `max_internal`) with non-root keys allocated from
     `TREE_TOP_KEY_BASE` and streams `TreeManifest` (pointing to
     `(heavy_tree_id(h), PartitionKey(1))`), `TreeReverse`, and upper internal
     partitions (encoded in child-bounded batches of at most `64` partitions
     and `4,096` child entries) through the shared streaming batch emitter
     (coalescing tails so small tree tops commit in one transaction).
   - *Wave 1 — `EmitRecords(b)`* (one unit per non-empty Record-ID bucket):
     decodes the bucket's streamed `ShardLocations` chunks (validating that
     every decoded Record ID falls within bucket `b`'s `id_bounds`) and sorts
     them by Record ID, rejecting any duplicate across splits or Tree Keys with
     `RecordAlreadyExists` before sending any of the bucket's KVs. It then joins
     the sorted locations in lockstep against the bucket's `Record` stream (each
     record must match its location's Record ID and record fingerprint, which
     covers its vector, fields (so its Tree Key and leaf fields), and payload,
     else `InvalidArgument` before its KVs are sent; since the locations
     strictly ascend, so must the stream) and streams `VectorRecord`,
     `RecordLocation`, and `OpaquePayload` directly through a transaction-budget
     `ChunkBuffer` (`<= min(max_mutation_bytes, 8 MiB)`) in ascending Record-ID
     order without splitting partial tails across sub-batches.

### 2.3 Transaction sizing and fenced pipelining

Serving writes respect `BulkWorkerOptions` transaction limits, an `8 MiB`
estimated FoundationDB affected-bytes cap, and the adapter's `AdmissionBudget`.
Within one call, CPU encoding overlaps backend commits across
`parallelism.clamp(1, 64)` pipelined commit lanes. Every emitted family starts
in an inline `ChunkBuffer` packed to one transaction budget so small shards and
trailing families (`LeafCounter`, `TreeManifest`, `TreeReverse`) coalesce into
one `WriteLogicalTxn::apply_sorted_blind_puts` commit. When a family in
`EmitShard` or `EmitRecords` overflows its first inline chunk and
`Backend::begin_bulk_run` returns a native `BulkRunWriter` (RocksDB SST
staging), the buffer promotes that family out of band—draining its buffered
chunk and streaming all subsequent KVs into `BulkRunWriter` (rolling at the
adapter's target SST size, `64 MiB` on RocksDB) for atomic ingestion via
`WriteLogicalTxn::ingest_bulk_run`. `EmitTreeTop` stays on inline chunks
because tree tops are compact and their `INITIAL_ROOT` (`pk = 1`) plus
`TREE_TOP_KEY_BASE..` keys bracket every heavy shard slice.

Before emitting batches, each unit
claims a monotonic `UnitAttempt(unit)` counter (attempt `1` skips clears;
retries `>= 2` clear the unit's disjoint serving slice, packing clear
operations into the bump transaction and spilling any remainder into
`UnitAttempt`-guarded follow-up transactions within the effective transaction
budget). Every chunk or bulk-run commit validates and read-protects
`(IndexManifest, BuildState, UnitAttempt(unit))` in one batched
`warm_for_update` round trip against the grant's `(epoch, map_epoch,
shard_map)` and the attempt number. A unit always drains its commit lanes
before returning, reporting the error of a lane that failed first (and so
stopped the unit) ahead of the unit's own, and returns its receipt only after
every batch committed and `Backend::sync_commits` made any unsynced sorted-run
chunks durable (`UnitAttempt`, clear, and bulk-run ingestion commits are
already durable on return). An unknown commit outcome on an inline chunk
retries the same blind puts (idempotent under its fixed attempt), whereas an
unknown commit outcome on `ingest_bulk_run` surfaces `CommitOutcomeUnknown` so
a unit retry bumps `UnitAttempt` and clears rather than reusing a moved SST; an
unknown outcome on `begin_unit_attempt` retries safely by bumping to the next
attempt and clearing the unit's slice. Blocking CPU/disk work (including SST
file construction) runs off the async executor under cooperative cancellation
and retains runtime admission until exit.

## 3. Stage primitives

### 3.1 Boundary tokens and plain row shuffles

Stage primitives split exchange data into two layers:

- **Typed framed boundary tokens (`KTANNBF`)**: `BuildSpec`, `CoarsePlan`,
  `PlanBucket`, `BuildPlan`, `ScatterSummary`, `ShardMap`, `ShardUpper`,
  `WriterGrant`, and `UnitReceipt`. Each exposes `to_bytes` / `from_bytes`,
  carries a `KTANNBF` header (format version, kind) and trailing `xxh3_64`
  checksum (`PlanBucket` binds the `CoarsePlan` digest; `BuildPlan`,
  `ScatterSummary`, `ShardMap`, and `ShardUpper` bind the `BuildPlan` digest).
  Layouts are not a public contract and change freely with
  `storage::FORMAT_VERSION`. Decoding rejects a version mismatch with
  `UnsupportedFormat`, a bad checksum, unknown kind, truncation, trailing bytes,
  or noncanonical content with `Corruption`, and a token belonging to another
  plan or unit with `InvalidArgument`.
- **Plain self-delimiting row shuffles**: `PlanSampleRows` (emitted row-by-row
  by `BuildSpec::route_plan_sample`, consumed as an iterator of `Bytes` chunks
  by `BuildSpec::train_plan_bucket`), `ScatterRows` (emitted row-by-row by
  `BuildSpec::scatter_records`, consumed as an iterator of `Bytes` chunks by
  `BulkBuildJob::emit_shard`), and `ShardLocations` (returned as per-bucket
  `(bucket, Bytes)` slices in `ShardOutput::locations`, consumed as an iterator
  of `Bytes` chunks by `BulkBuildJob::emit_records`). All three streams have no
  framing headers, count prefixes, or trailing checksums: engines concatenate
  or re-chunk rows freely across shuffle partitions on whole-row boundaries
  (splitting a row mid-record fails decoding with `Corruption`), while
  `EmitShard` Tree Key ownership validation, `EmitRecords` bucket-bound and
  record-fingerprint validation, and `publish` multiset-digest conservation
  verify end-to-end integrity.

| Producer | Exchange value | Content | Consumer |
| --- | --- | --- | --- |
| `BulkBuildJob::build_spec` | `BuildSpec` (token) | `IndexManifest` + `HardLimits` | Stateless pure-stage workers |
| `BuildSpec::plan_coarse` | `CoarsePlan` (token) | Stage 0a `id_bounds`, `light_pool`, ready heavy trees, two-stage L1 `i8` super-centers & `sub_k` budgets, pinned `memory_bytes`, `should_sample_id` threshold | `route_plan_sample`, `train_plan_bucket`, `finish_plan` |
| `BuildSpec::route_plan_sample` | `PlanSampleRows` (plain stream) | self-delimiting `(record_id, rotated_vector)` rows tagged with `bucket` | `train_plan_bucket(bucket)` |
| `BuildSpec::train_plan_bucket(g)` | `PlanBucket` (token) | bucket `g`'s quantized `i8` coarse centers and optional salted spans | `finish_plan` |
| `BuildSpec::plan_from_sample` or `finish_plan` | `BuildPlan` (token) | `ShardPlan`, `scatter_units`, `BulkBuildOptions`, `id_bounds` | `scatter_records`, `merge_summaries`, `shard_map` |
| `BuildSpec::scatter_records(i)` | `ScatterRows` (plain stream) | self-delimiting rotated rows tagged with `source_shard` | `emit_shard(dst)` via `ShardMap::remap_shard` / `shard_unit` |
| `BuildSpec::scatter_records(i)` | `ScatterSummary` (token) | per-shard rows, per-bucket IDs, scatter-unit bitset | `merge_summaries`, `shard_map` |
| `BuildSpec::shard_map` | `ShardMap` (token) | remap, heavy-tree roles, light Tree Key splitters, `BulkBuildOptions`, ID splitters, counts, Build Units | `claim`, every unit |
| `BulkBuildJob::emit_shard(d)` | `ShardUpper` (token) | `(PartitionKey, TrainedCentroid)` of shard `d`'s leaves (2-level) or local level-2 nodes (3+-level) | `emit_tree_top(h)` via `ShardMap::tree_top_unit` |
| `BulkBuildJob::emit_shard(d)` | `ShardLocations` (plain `(bucket, Bytes)`) | self-delimiting `(id, tree_id, leaf_pk, record fingerprint)` rows | `emit_records(bucket)` via `ShardMap::records_unit` |

`BuildSpec::merge_summaries` combines `ScatterSummary` tokens associatively so
engines can tree-reduce the `O(scatter units x shards)` counts before the
driver; it rejects a scatter unit counted twice, and `shard_map` rejects a set
missing any. `ShardMap` exposes typed routing accessors (`remap_shard`,
`shard_unit`, `tree_top_unit`, `records_unit`, `id_bucket`) so an engine routes
rows, `ShardUpper` tokens, location chunks, and source records without parsing
internal formats. `EmitShard` and `EmitRecords` verify exact row and Record-ID
counts against `ShardMap` before writing; `EmitTreeTop` sorts `ShardUpper`
tokens by shard, collapses exact duplicates, rejects two conflicting
`ShardUpper` tokens for one `(tree, shard)` as `Corruption`, and requires every
active shard's `ShardUpper` before writing.

### 3.2 Deterministic Shard Map and bit-partitioned keys

Every serving KV byte is a fixed function of the **build inputs**: the finite
record set, the `IndexManifest` (Logical Index ID, configuration, rotation seed,
format), `BulkBuildOptions`, the sample kept by planning, and the
`memory_bytes` used to build the plan (pinned in `CoarsePlan` for Stage 0b). Parallelism, transaction
limits, residency, worker identity, split boundaries, scheduling order, and
retries change none of them. Every artifact, Shard Map, Writer Grant, and Unit
Receipt frame carries `storage::FORMAT_VERSION`
([ADR 0018](../adr/0018-version-the-persistent-index-format.md)), and decoding
rejects another format version with `UnsupportedFormat`.

The rules that fix unit boundaries and disjoint key ownership:

1. **Scatter units** (`0..scatter_units`, up to `1,000,000`; `0` for an empty
   sample or empty dataset) are chosen by the engine to match its native input
   splits. If a non-empty `BuildPlan` produces `0` scattered rows across all
   splits (for example after filtering), `BuildSpec::shard_map` normalizes the
   result to the canonical empty `ShardMap` (`units = 0`, `total_rows = 0`).
2. **Record-ID buckets** are the half-open raw-byte ranges between the
   `ShardPlan` splitters embedded in `BuildPlan` and `ShardMap`;
   `EmitRecords(b)` owns exactly the Record IDs in bucket `b`.
3. **Coarse Shards and contiguous light Tree Key intervals**: `EmitShard(d)`
   owns every row `ShardMap::remap` routes to `d`; leaf building and refinement
   are order-independent of row arrival order. Multi-tree indexes place all
   non-heavy trees into a contiguous **light pool** of `Light` shards after the
   heavy shards, partitioned by strictly ascending row-weighted quantile Tree
   Key splitters (excluding heavy Tree Keys and capped by `memory_bytes / 16`
   splitter bytes) into disjoint half-open intervals `[lo, hi)`. Every `Light`
   shard validates its rows fall inside `[lo, hi) \ heavy_trees` before
   clustering, guaranteeing disjoint `TreeManifest` and `TreeReverse` ownership
   across all shards.
4. **Bit-partitioned `TreeId`s and Partition Keys**:
   - Deterministic `TreeId` assignment guarantees disjointness across shards
     without coordination: every heavy tree `h` (both multi-shard and
     remap-collapsed `HeavySingleShard`) uses `heavy_tree_id(h) = h + 1` (so
     zero-Tree-Key heavy builds always use `TreeId(1)` and all heavy trees live
     in `[1, 65,536]`); each `Light` shard `d` assigns its trees (in canonical
     `TreeKey` order, `local_index >= 0`) from its disjoint `2^32`-wide slice
     `light_tree_id(d, local_index) = 1 + 65,536 + (d << 32) + local_index` (or
     `TreeId(1)` when zero-Tree-Key).
   - In a self-contained shard (`Light` shard or `HeavySingleShard`), each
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
5. **Unit IDs** are dense in wave order: Wave 0 `EmitShard(d)` ascending by `d`,
   then Wave 1 `EmitTreeTop(h)` ascending by `h` and `EmitRecords(b)` ascending
   by `b`, omitting empty shards, single-shard heavy trees, and empty buckets.

The Shard Map digest is SHA-256 of its bytes; claiming binds it (§3.4).

### 3.3 Build Units

| Unit | Wave | Primitive | Inputs | Serving KVs written | Output |
| --- | --- | --- | --- | --- | --- |
| `EmitShard(d)` | 0 | `emit_shard` | Plain `ScatterRows` chunks routed to `d` | Leaves of shard `d`; plus local level-2 partitions (3+-level heavy) or complete trees, `TreeManifest`s, and `TreeReverse`s (self-contained) | `ShardOutput`: receipt, per-bucket plain `(bucket, Bytes)` locations, optional `ShardUpper` for multi-shard heavy trees |
| `EmitTreeTop(h)` | 1 | `emit_tree_top` | `Vec<ShardUpper>` for heavy tree `h` | `TreeManifest`, `TreeReverse`, `ROOT`, and upper internal partitions of heavy tree `h` | `UnitReceipt` |
| `EmitRecords(b)` | 1 | `emit_records` | Plain `ShardLocations` chunks for bucket `b`, sorted bucket `Record` stream | `VectorRecord`, `OpaquePayload`, `RecordLocation` of bucket `b` | `UnitReceipt` |

A Wave 1 unit may run once every Wave 0 `EmitShard` unit producing one of its
inputs has returned. Every unit returns a Unit Receipt, so completeness is one
check over all unit IDs. A unit writes nothing outside its row of this table
(its disjoint serving slice in §3.2); retries clear that exact slice before
emitting under a fresh `UnitAttempt` (§3.4).

### 3.4 Epochs, per-unit attempts, and fencing

`claim(shard_map)` requires a Shard Map derived for this job's Logical Index
(else `InvalidArgument`), then runs one atomic transaction that requires a
`Building` manifest and `BuildState` under `get_for_update` and advances
`epoch = existing.epoch + 1`:

- **Initial claim (`existing.epoch == 0`)**: sets `epoch = 1`, `map_epoch = 1`,
  `shard_map`, `units`, and `total_items = shard_map.total_rows()` with no clear
  needed.
- **Same-map re-claim (`existing.epoch > 0 && existing.shard_map == digest`)**:
  verifies `existing.units == units` and `existing.total_items == total_items`
  (else `Corruption`), and advances `epoch` (fencing every older `WriterGrant`)
  while preserving `map_epoch`, existing serving KVs, and `UnitAttempt` rows so
  already-completed units remain publishable and a recovered driver only runs
  remaining units.
- **Different-map re-claim (`existing.epoch > 0 && existing.shard_map != digest`)**:
  sets `map_epoch = epoch` (strictly greater than every earlier `map_epoch`,
  preventing `M -> M' -> M` ABA receipt reuse), updates `shard_map`, `units`,
  and `total_items`, and atomically range-clears both
  `LogicalRange::serving_data` (`[0x01..0x06)`) and
  `LogicalRange::unit_attempts` (`[0x09..0x0A)`) inside the same claim
  transaction.

`claim`'s commit outcome is not retried when unknown (a retry claims again; if
a different-map claim had already applied, the retry sees the new map already
cleared). The returned `WriterGrant` (`epoch`, `map_epoch`, and Shard Map
digest) is what an engine ships to workers.

`emit_shard`, `emit_tree_top`, and `emit_records` check the Shard Map against
the grant and the unit kind against the method, decode and validate their inputs
(including `ShardTreeOwnership` + leaf building for `emit_shard`, `ShardUpper`
validation/dedup for `emit_tree_top`, and bucket-bound checks + global
Record-ID uniqueness for `emit_records`) before touching `UnitAttempt`, then
claim a monotonic per-unit attempt counter via `begin_unit_attempt`:

- **Attempt `1` (`UnitAttempt(unit)` absent -> `1`)**: verifies the grant fence
  and writes `UnitAttempt(unit) = 1` with zero clears.
- **Retry (`UnitAttempt(unit) = k -> k + 1`)**: atomically bumps
  `UnitAttempt(unit)` (fencing out any older concurrent attempt of the same
  unit) and clears every serving key inside `unit`'s exact disjoint slice before
  emitting any chunk:
  - `MultiShardHeavy`: `clear_range` `[shard_key_base(d), +SHARD_KEY_STRIDE)` in
    `LeafCounter` (`0x02`) and `Partition` (`0x05`).
  - `HeavySingleShard`: `clear_range` `tree_leaf_counters` (`0x02`) and
    `tree_partitions` (`0x05`) for `heavy_tree_id(h)` plus point `delete` of
    `TreeManifest` (`0x03`) and `TreeReverse` (`0x04`).
  - `Light` (zero-Tree-Key): same 4 ops on `TreeId::INITIAL` and empty `TreeKey`.
  - `Light` (keyed): `clear_range` `[light_tree_id(d, 0), +LIGHT_TREE_ID_STRIDE)`
    in `0x02`, `0x04`, and `0x05`, plus `0x03` `TreeManifest` `[lo(d), hi(d))`
    split around interior `heavy_trees` via `successor(tree_manifest_key(h))`
    (safe because canonical `TreeKey`s of one schema are prefix-free).
  - `EmitTreeTop`: point `delete` of `TreeManifest` and `TreeReverse` plus
    `clear_range` of `INITIAL_ROOT` (`PartitionKey(1)`) and
    `[TREE_TOP_KEY_BASE, end)` in `0x05`.
  - `EmitRecords`: `clear_range` of bucket `b`'s `RecordGroup` (`0x01`) slice on
    escaped `id_bounds`.
  Clear operations pack into the bump transaction up to the worker's effective
  transaction budget and spill any remainder into follow-up transactions guarded
  by `(IndexManifest, BuildState, UnitAttempt(unit) == attempt)`.

Every chunk commit validates and read-protects `(IndexManifest, BuildState,
UnitAttempt(unit))`. A newer claim, a newer attempt of the same unit, or
publication makes every later transaction of an older writer fail with
`BulkBuildSuperseded`, and an abort with `IndexNotFound`; nothing from it
commits afterwards.

### 3.5 Unit Receipts and publication

A **Unit Receipt** is an opaque, canonically encoded token (`to_bytes`/`from_bytes`
plus read-only `map_epoch`, `shard_map`, `unit`, `attempt`, `records`,
`leaf_entries`, `kvs` getters); it carries no MAC because any caller able to
forge one can already write the backend. Every receipt carries `(map_epoch,
shard_map, unit, attempt)` plus a role-tagged body so cross-role fields are
unrepresentable:

| Variant | Unit role | O(1) fields carried |
| --- | --- | --- |
| `Records` | Wave 1 `EmitRecords` | Closed `[first_id, last_id]`, `records`, `kvs`, `location_digest` |
| `HeavySlice` | Wave 0 `MultiShardHeavy` `EmitShard` | Heavy `tree_id`, contiguous non-root `[min_partition_key, max_partition_key]` (`min >= 2`), `leaf_entries`, `kvs`, `entry_digest`, `partition_digest`, `child_digest` |
| `TreeTop` | Wave 1 `EmitTreeTop` | Heavy `tree_key`, `tree_id`, optional non-root `upper_partitions` (`[min, max]`, `min >= 2`; `INITIAL_ROOT` is implicit), `kvs`, `partition_digest`, `child_digest` |
| `CompleteTrees` | Wave 0 `HeavySingleShard` or `Light` `EmitShard` | `TreeKeyBounds` (`Heavy(tree_key)` or closed `LightRange [first, last]`), contiguous `[min_tree_id, max_tree_id]`, `partitions`, `max_partition_key`, `leaf_entries`, `kvs`, `entry_digest` |

Digests are the shared 128-bit
[multiset digest](storage.md#homomorphic-multiset-digest) (`BulkMembership` for
`location_digest`/`entry_digest`, binding each record's vector, fields, and
payload via the per-location record fingerprint `EmitRecords` checks; `BulkEdge`
for `partition_digest`/`child_digest`). Unit-local `TreeManifest <-> root Header`
binding (`BulkRoot`) is verified inside `TreeBatchEmitter::finish` before
flushing final tails, and self-contained `CompleteTrees` edge closure is
verified when building the unit tally, so receipts carry only cross-unit
conservation digests. Digests detect builder bugs, not adversarial writers.

`publish(receipts)` reads `BuildState` (`S`, with `N = S.total_items`),
rejecting an unclaimed build (`S.epoch == 0`) with `BulkBuildBusy` and an invalid
`BuildState` binding (`S.shard_map == 0`, `N == 0` with `S.units != 0`, or
`N > 0` with `S.units < 2`) with `Corruption`. It then sorts the receipts and
requires, before any write:

1. **Binding**: every receipt has `map_epoch = S.map_epoch` and
   `shard_map = S.shard_map`.
2. **Completeness**: receipts for the same unit ID select the highest `attempt`
   (identical duplicates collapse; two different receipts claiming the same
   `(unit, attempt)` fail with `InvalidArgument`), every `attempt >= 1`, and the
   resulting unit IDs are exactly `0..S.units`.
3. **Records and membership**: sorted by `first_id`, every `Records` interval has
   `first_id <= last_id` (`first_id == last_id` iff `records == 1`, `first_id < last_id`
   iff `records > 1`) and ends strictly before the next begins, so no Record ID
   is written by two units; $\sum \text{records} = \sum \text{leaf\_entries} = N$;
   $\sum \text{location\_digest} = \sum \text{entry\_digest}$ (exact leaf
   membership); and when $N > 0$, $1 \le \text{trees} \le N$.
4. **Trees, identifiers, and heavy pairing**: per-role structural checks hold
   (valid closed spans, non-root `PartitionKey >= 2`, contiguous `TreeId` spans,
   bounded `CompleteTrees` `max_partition_key`, and `max_key_id < u64::MAX` for
   `KeyAllocator` headroom). Across units:
   - `[min_tree_id, max_tree_id]` spans of all `TreeTop` and `CompleteTrees`
     units are pairwise disjoint.
   - Every `HeavySlice` pairs with a `TreeTop` of the same `tree_id`, every
     `TreeTop` has at least two `HeavySlice` units whose `[min_partition_key,
     max_partition_key]` spans are pairwise disjoint from each other and from
     any `TreeTop.upper_partitions`, and each multi-shard heavy tree
     individually satisfies
     $\sum \text{partition\_digest} = \sum \text{child\_digest}$ (per-tree
     closure).
   - `Heavy` Tree Keys are pairwise distinct, `LightRange` intervals are pairwise
     disjoint (`w[0].last < w[1].first`), no `Heavy` key collides with any
     `LightRange` endpoint (interior heavy keys are excluded by `EmitShard`
     against `ShardMap`), every Tree Key bound decodes canonically under the
     index's Tree Key schema, and zero-Tree-Key indexes emit exact
     `trees == (N > 0)` with `max_tree_id <= 1`.

Failures of 1–2 return `InvalidArgument` (the driver can re-run units or
supply the right set); failures of 3–4 return `Corruption`. Neither is
persisted, and the build stays `Building`. On success, one transaction
update-protects the Manifest and `BuildState`, re-checks `map_epoch` and
`shard_map` (`BulkBuildSuperseded` on mismatch) and `units` and `total_items`
(`Corruption` on mismatch), calls
`protect_range` over `0x09` `UnitAttempt`, and scans `0x09` in bounded pages to
verify that the stored keys are strictly `0..S.units` with exact attempt
equality against the verified receipts (`actual > expected` returns
`BulkBuildSuperseded`; missing or `actual < expected` returns `InvalidArgument`;
out-of-range or malformed rows return `Corruption`). It then atomically
initializes `KeyAllocator` to the maximum allocated `TreeId` or `PartitionKey`
across all receipts (or `1` for an empty build), deletes `BuildState`,
range-clears `0x09` `UnitAttempt`, and flips the manifest to `Active`. A
repeated or concurrent publication returns the same `Active` identity.
Publication never re-reads serving data;
[`Index::verify`](runtime-operations.md#6-verification) audits persistent
invariants offline.

**No uncovered KV.** After publication the serving range holds exactly
$\bigcup_u \text{Out}(u, a_u)$, the output of each unit's verified winning
attempt $a_u$: (a) switching Shard Maps atomically cleared older maps' serving
data and `UnitAttempt` rows and bumped `map_epoch`, while older-grant writers
conflict on `BuildState`; (b) every serving write in `map_epoch` belongs to one
unit $u$'s disjoint slice (§3.2) under an explicit attempt $a$, conflict-protected
on `UnitAttempt(u) == a`; (c) any retry $a' > a$ cleared $u$'s entire slice
after bumping `UnitAttempt(u)` to $a'$ (fencing out any late write of $a$); and
(d) publication range-protected `0x09` and verified every `UnitAttempt(u) == a_u`
in the activation transaction, so no concurrent retry or partial slice clear
could overlap activation. Together with the unit-local emitter checks
(`TreeBatchEmitter::finish` and `EmitShard` Tree Key ownership validation),
equations 3–4 verify that the union is one consistent index without requiring
cross-attempt byte determinism to avoid partial-attempt orphans.

### 3.6 Fault model

| Fault | Outcome |
| --- | --- |
| Pure-stage worker crash or retry | Re-run the call from `BuildSpec`; identical bytes; engine shuffle drops failed-attempt partitions |
| Speculative duplicate of a pure call | Engine shuffle keeps one split attempt; duplicate `ShardUpper` tokens collapse if identical and fail as `Corruption` if conflicting |
| Lost shuffle partition or `ShardUpper` | Consumer fails on its expected counts or missing shard before writing; re-run the producer |
| Emit worker crash mid-unit | Next attempt bumps `UnitAttempt(u)`, clears `u`'s disjoint slice, and re-emits cleanly |
| Speculative duplicate of an emit unit | Higher `UnitAttempt(u)` fences the losing copy (`BulkBuildSuperseded`); if sequential, `publish` selects the highest attempt |
| Concurrent unit retry during `publish` | `protect_range(0x09)` aborts activation; retry observes `actual > expected` and returns `BulkBuildSuperseded` while index stays `Building` |
| Lost receipt | `publish` fails completeness (`InvalidArgument`); re-run that unit under the active grant |
| Different receipts for one `(unit, attempt)` | `publish` fails (`InvalidArgument`) |
| Old-grant writer | Its transactions fail the `BuildState.epoch` fence (`BulkBuildSuperseded`) |
| Different-map re-claim | Atomically bumps `map_epoch` and wipes serving data and `UnitAttempt` keys; old receipts fail binding (`InvalidArgument`, preventing `M -> M' -> M` ABA) |
| Shard Map not matching the grant | `emit_shard` / `emit_tree_top` / `emit_records` fails before writing |
| Driver crash | Re-run pure stages or reuse stored artifacts; re-claim the same Shard Map to fence old writers while reusing completed units (`map_epoch` preserved) and run only missing units, or claim a different Shard Map to start fresh |
| Input/integrity unit failure (`RecordAlreadyExists`, `Corruption`, `UnsupportedFormat`, `IdExhausted`) | Returned to the driver without a receipt (and before bumping `UnitAttempt` for input-validation failures); build stays `Building` until aborted |
| Worker resource or environment failure in a unit (`LimitExceeded` from that worker's transaction limits, `Other`) | Returned, not persisted; re-run the unit on an adequate worker |
| Failure in a pure stage | Returned to the driver, not persisted; the driver retries or aborts |

### 3.7 Local driver and `ShuffleStore`

`BulkBuildJob::complete` accepts a finite, immutable, re-iterable
[`BulkSource`](api.md#72-bulk-build) (any `Fn() -> impl Iterator<Item = Result<Record>>`
implements `BulkSource` with full-scan Pass 1 sampling, while sources returning
`Some((sample, estimated_items))` from `BulkSource::sample`—such as
`SampledSource`—supply a bounded Pass 1 sample and approximate total record
count). It returns the index immediately without reading `source` (neither
`sample` nor `records`) if the index is already `Active`. Otherwise Pass 1
builds `ShardPlan` from either the caller-supplied sample (`estimated_items == 0`,
an empty sample, or any malformed sample record fails closed with
`InvalidArgument`) or a full scan of `source.records()`, selects `InMemory` or
`Spilled` mode for its unified [`ShuffleStore`](../../src/bulk/spill.rs),
scatters Pass 2 into `vec`, drops `BuildPlan` and `ShardPlan`, claims a new
epoch, runs Wave 0 (`EmitShard`, emitting `loc` and `upper`), runs Wave 1a
(`EmitTreeTop`), buckets Pass 3 `source.records()` into `rec` (after `vec` is
freed), runs Wave 1b (`EmitRecords`), and publishes its receipts. A non-empty
caller sample paired with an empty `source.records()` normalizes to the
canonical empty `ShardMap` (`units = 0`, `total_rows = 0`), matching
`BuildSpec::shard_map`. A restart repeats everything in a new epoch. A source
that changes between passes fails in both modes: in full-scan mode Pass 2 must
match Pass 1's exact count, and in both modes Pass 3 must match Pass 2's exact
count and every Record ID (including one repeated only in Pass 3), Tree Key,
vector, field, or payload must agree with Wave 0's `ShardLocations`, failing
with `InvalidArgument` before or during Wave 1b and before the changed record is
written; a Record ID repeated in Pass 2 fails as `RecordAlreadyExists`.
Publication conservation (§3.5, equations 3–4) is then only a check against
builder bugs. External engines have the same contract: the records streamed to
`emit_records` must equal, payloads included, those streamed to
`scatter_records`. Because `EmitRecords` writes blind puts and never deletes,
this is what keeps a failed attempt from leaving an `OpaquePayload` that a later
attempt of the same epoch does not write.

Every stage and unit is one crate-internal function over typed inputs that
returns typed outputs and its receipt. The public primitives decode artifacts
into those inputs and encode the outputs; the local driver passes typed values
directly in `InMemory` mode and uses unchecksummed 2-level scratch files in
`Spilled` mode. Fencing, receipt construction, and publication verification are
the same code in both paths.

The local driver selects one `ShuffleStore` mode after Pass 1 using the actual
plan footprint, `estimated_items.max(sample_seen)` (or exact Pass 1 `seen`),
and sampled row metadata and raw record footprints (including non-Tree-Key
filter fields and `OpaquePayload`):

- **Resident** (`in_memory_mode = true`): selected when the larger of Wave 0
  (`vec + loc + upper + refinement scratch + BuildPlan/ShardPlan + ShardMap`)
  and Wave 1 (`rec + loc + upper + ShardMap`, after `vec` and `BuildPlan` are
  freed) fits `memory_bytes`. All shuffles stay in memory as typed collections
  with zero filesystem I/O. When Pass 1 used a caller-supplied sample, Pass 2
  enforces the resident row, `vec`-byte, and Wave 1 `rec`/payload-byte bounds
  per chunk: if the actual source exceeds them, `ShuffleStore` flushes
  already-buffered `vec` shards in bounded frames into a newly created
  `ScratchDir` and promotes in place to `Spilled` mode without re-reading
  `source` (failing fast with `LimitExceeded` if no `workspace` is configured
  or local partitions exceed `4,096`), and Wave 0/1 concurrency and
  `BulkBuildReport::in_memory_mode` reflect the promoted mode.
- **Spill** (`in_memory_mode = false`): otherwise. The attempt creates a
  process-private `ktann-bulk-{id}-{random}` directory under `workspace`
  (`LimitExceeded` without one, or when local shards/ID buckets exceed
  `4,096` — datasets requiring `> 4,096` partitions use external engines) and
  writes unchecksummed scratch there under `ScratchQuota` (`scratch_bytes`),
  without temporary renames, `fsync`, or per-frame/per-file `xxh3_64` hashing
  because no other attempt reads it and `publish` verifies end-to-end
  conservation. `rec` frames hold each record's serving bytes (`VectorRecord`
  and `OpaquePayload` values, plus leaf field bytes when a Tree Key splits
  them from the record's fields), which `EmitRecords` validates in place and
  writes without re-encoding. Malformed frames fail as `Corruption`; a changed
  record or payload fails the record fingerprint (`InvalidArgument`), and a
  changed leaf-field copy, which feeds only the location digest, fails
  `publish` conservation (`Corruption`). All-to-all shuffles (`vec`,
  `loc`, `rec`) flow through a 2-level bounded-FD layout (`<= 64` direct
  per-partition files, `65..=4,096` one split pass, strictly `<= 64`
  simultaneous open FDs across every phase); `rec` is
  indexed by Record ID and streamed directly through a transaction-budget
  `ChunkBuffer` (`<= min(max_mutation_bytes, 8 MiB)`); compact `upper-*` files
  unlink when `EmitTreeTop` consumes
  them; and `ScratchDir` removes the directory when the attempt ends, including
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
| `plan_from_sample` | Single-driver sample of `128` rows per Coarse Shard (`<= memory_bytes / 2`); up to `65,536` Coarse Shards, ID-bucket splitters, and light Tree Key splitters (`~1.26 GiB` at `10^9` zero-Tree-Key `768D`, `~25 GiB` at `10^10` if run single-driver) |
| `plan_coarse` (Stage 0a) | Bounded driver sample `<= min(65,536 rows, 256 MiB, memory_bytes / 2)`; trains `<= 256` `i8` L1 super-centers per two-stage heavy tree (`~200 MiB` at `768D`, independent of $N$) |
| `route_plan_sample` (Stage 0b map) | $O(1)$ scratch memory (`64`-row `i8` scoring batch) over one split's sampled rows |
| `train_plan_bucket` (Stage 0b reduce) | One L1 bucket's bounded reservoir (`128 * sub_k` rows, `<= memory_bytes / 2`; `~32k` rows / `~100 MiB` per bucket at `10^10`, `K_1 = 256`, `768D`) |
| `finish_plan` (Stage 0c) | Assembles up to `65,536` `i8` centers (`~48.5 MiB` at `768D`) and Stage 0a `super_index` into `BuildPlan` (`<= ~150 MiB` peak driver RAM) |
| `scatter_records` | One engine split's rows |
| `shard_map` | Per-shard row counts, per-bucket ID counts, heavy-tree metadata, ID-bucket splitters, and light Tree Key splitters (`<= 65,536` shards) |
| `EmitShard` | One shard's rows, leaves, refinement scratch (`~12 MiB` per `~152k`-row shard), local level-2 nodes, and bounded transaction-sized KV chunk buffers |
| `EmitTreeTop` | One heavy tree's `ShardUpper` centroids (at most `<= 16,384` leaves for 2-level, or `~65,536` level-2 centroids at `10^10`) |
| `EmitRecords` | One Record-ID bucket's `ShardLocations` (`<= memory_bytes / 4` in expectation) plus one transaction-budget streaming KV chunk buffer (`<= min(max_mutation_bytes, 8 MiB)`) |
| `publish` | One O(1)-size receipt per unit (`O(units)` RAM, independent of tree count) |

The Build Plan holds up to `65,536` quantized `i8` coarse centers (about
`48.5 MiB` at `768` dimensions, plus `~1 MiB` for super-centers and candidate
lists) and is broadcast to scatter workers, then dropped before Wave 0. At
`10^10` `768`-dimensional records with the default `64..512`-entry leaves (about
`3 x 10^7` leaves), every Coarse Shard builds its leaves and shard-local level-2
nodes in one pass without spilling shard state to disk, and `EmitTreeTop` holds
only the `~65,536` level-2 centroids (`~200 MiB`). Serving writes
(`~2 x 10^10` KVs) and native dataset reads spread across `EmitShard` and
`EmitRecords` units on as many machines as the engine provides; engines shuffle plain `ScatterRows` and `ShardLocations` bytes via
`ShardMap::{remap_shard, shard_unit, records_unit}`, route `ShardUpper` tokens
via `ShardMap::tree_top_unit`, and repartition/sort source records natively by
`ShardMap::id_bucket`.

Coarse Shards are the exception to memory-bounded calls: once `N` exceeds
`65,536 x 16,384` rows, shards grow as `N / 65,536` (about `152k` rows /
`~550 MiB` in `EmitShard` on average at `10^10`, keeping `MAX_TOTAL_SHARDS =
65,536` so `BuildPlan` stays `~49.5 MiB`, `EmitTreeTop` stays `~200 MiB`, and
shard-local level-2 nodes remain well above `min_internal`). Distributed
two-stage planning (`plan_coarse` -> `route_plan_sample` -> `train_plan_bucket`
-> `finish_plan`) supplies the full `128`-row-per-center training sample at
`10^10` across up to `256` parallel workers (`~100 MiB`/worker, `<= 256 MiB`
driver RAM) without requiring a `25 GiB` single-driver sample, while
plan-time post-`i8` collapse/overload salting spreads duplicate and tangential
near-duplicate spikes across multiple Coarse Shards in one Scatter pass so
worker memory stays bounded even under extreme data skew.

## 6. Verification

- `src/api/bulk.rs`,
  `src/bulk/{artifact,spec,stage,plan,plan_two_stage,sharded,receipt,spill}.rs`,
  and `src/runtime/bulk_pipeline.rs` unit tests:
  `SampledSource` and `BulkBuildOptions::recommended_sample_items` bounds,
  `BuildSpec`, boundary token (`CoarsePlan`, `PlanBucket`, `BuildPlan`,
  `ScatterSummary`, `ShardMap`, `ShardUpper`, `WriterGrant`, `UnitReceipt`), and
  receipt codecs (tamper, version, redaction, and noncanonical rejection),
  stateless `BuildSpec` pure stages including filtered-empty normalization,
  unknown-`N` threshold reservoir sampling parity, zero-Tree-Key 1B
  `sample_cap_for` sizing, 1B/10B two-stage plan sizing and memory bounds,
  two-stage arrival-order determinism and Stage 0a/0b fallbacks, post-`i8`
  exact/tangential-near-duplicate collapse salting and sibling-first shard
  remap, concatenable plain row/location chunk decoding and truncation
  rejection, every publication equation against forged receipt sets,
  `ConcurrencyLimits::max_resident_items`, and unified 2-level `ShuffleStore`
  (`<= 64` direct, `<= 4,096` 2-level, `> 4,096` rejection, cross-group
  remapping, peak open FDs `<= 64`, mid-scatter `InMemory -> Spilled` promotion
  and quota-failure scratch cleanup, `SortedSpillRecords` sorted streaming, and
  `ScratchQuota` enforcement and release).
- `src/storage/values/source.rs` `record_fingerprint_matches_serving_parts`:
  Scatter and `EmitRecords` (direct and spill-frame) fingerprints agree and
  change with the vector, a Tree Key or leaf field, or payload presence or
  bytes, and malformed spill frames fail as `Corruption`.
- `tests/bulk_build/distributed.rs` with the reference external engine in
  `tests/support/bulk_driver.rs` (pure stages executed purely from serialized
  `BuildSpec` bytes with zero `Runtime`, and concurrent emit workers with
  separate Runtimes over one backend exchanging plain shuffle rows and
  serialized `ShardUpper`/grant/receipt bytes over source-agnostic record
  streams): byte-identical serving KVs to `complete` for light and 3+-level
  heavy trees across workers of different parallelism with duplicated and
  interrupted units; lost receipts blocking publication until units re-run; a
  new claim clearing an old epoch, switching `total_items`, and fencing its
  writers; filtered-empty builds; a foreign Shard Map refused before writing;
  misrouted, missing, truncated, double-counted, conflicting, tampered, wrong-
  unit-kind, and foreign-version inputs rejected without failing the build;
  incomplete or stale-epoch receipts rejected before `Active`; and Tree Key,
  vector, and payload drift in `emit_records` streams failing with
  `InvalidArgument` before writing (where
  `payload_drift_fails_and_leaves_no_stale_payload` also shows a failed retry
  bumps `UnitAttempt` and a clean retry wipes any stale `OpaquePayload`);
  per-unit retry orphan cleanup across all six roles (`MultiShardHeavy`,
  `HeavySingleShard`, keyed `Light` with an interior heavy tree, zero-Tree-Key
  `Light`, `EmitTreeTop`, `EmitRecords`) without touching siblings; tight-budget
  multi-transaction chunked clearing with mid-clear preemption; `publish`
  `protect_range` write-skew abort against a concurrent unit retry;
  same-map re-claim reuse plus `M -> M' -> M` ABA rejection; and
  `distributed_two_stage_plan_builds_verifies_and_bounds_skewed_shards`
  exercising end-to-end distributed two-stage planning (`Engine::prepare_two_stage`)
  with speculative duplicates, interrupted retries, `Index::verify`, and
  bounded salted shard distribution under 50% exact + 25% tangential near-duplicate skew;
  and `sampled_local_complete_matches_distributed_plan_from_sample_byte_for_byte`
  confirming local `SampledSource` matches distributed
  `BuildSpec::plan_from_sample` byte-for-byte.
- `tests/bulk_build/` (`parity.rs`, `complete.rs`, `load.rs`, `mips.rs`,
  `routing.rs`): direct activation, resident vs. 2-level spill layout parity,
  multi-level single-pass shard-local level-2 trees, writer fencing and
  takeover, unknown commits, spill-directory removal on success, failure, and
  cancellation, MIPS geometry, filtered multi-level routing, and abort;
  `source_drift_between_passes_fails_alike_in_resident_and_spill_modes` covers
  Pass 3 field, vector, payload, and repeated-Record-ID drift;
  `caller_supplied_sample_skips_pass_one_and_enforces_validation` and
  `underestimated_caller_sample_promotes_to_spill_or_fails_closed` cover
  `BulkSource` / `SampledSource` 2-pass execution, empty/zero-estimate/malformed
  sample rejection, filtered-empty normalization, and mid-scatter spill
  promotion / `LimitExceeded`.
- `tests/support/bulk_load_adapter.rs`: shared RocksDB and FoundationDB durable
  reopen of a claimed epoch, idempotent unit re-runs, receipt publication,
  `Index::verify`, and spill-directory removal.
