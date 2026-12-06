# Approximate Search and Partition Caching

This module owns vector numeric semantics, persistent contiguous `i8` RaBitQ
codes, budgeted Tree Key enumeration, bounded traversal, candidate selection,
exact reranking, and cache correctness.

Filter semantics, Tree Key range planning, and synopsis classification are
defined by [Filtering](filtering.md).

## 1. Vector and distance semantics

Stored and query vectors contain finite f32 components and have the Manifest
dimension. Routing preprocessing validates the vector, normalizes cosine in f64
and converts it to finite f32, leaves L2/inner-product unnormalized, then applies
the persisted rotation. Internal centroids are full-f32 routing vectors. Query
routing ranks a partition's Child Entries by the routing distance between the
preprocessed query and each persisted centroid: squared Euclidean distance for
L2, negated dot product for inner product, and negated dot product for cosine.
Under [ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md),
internal centroid routing and placement (`routing_distance_validated`,
`placement_distance_validated`) use the bit-deterministic fixed eight-chain
non-FMA `f32` reduction (two contiguous `[f32; 4]` SIMD accumulators), falling
back fail-closed to fixed eight-chain `f64` on overflow or subnormal-risk
magnitudes so all callers stay bit-identical across ISAs. For
cosine leaf selection, both Exact and HNSW query routing add `0.1 * sigma` to the
negated dot product. HNSW uses this score during navigation, not as a second
candidate rerank. `sigma = sqrt(clamp(1 - ||mean(unit members)||², 0, 1))` is
computed before normalizing a leaf centroid. Other metrics, internal partition
models, graph construction, and foreground write routing use the uncorrected
geometric distance. Exact record reranking is unchanged and stays strictly in
fixed eight-chain `f64`. Search beam width remains caller-controlled; no
workload-specific beam reduction is implicit.

Clustering and placement use [`VectorKernel::clustering_metric`](../../src/search/numeric.rs):
squared Euclidean distance (`||x - c||^2`) over unnormalized routing vectors
for both L2 and inner product, and negated dot product for cosine. For inner
product, minimizing Euclidean distortion with unnormalized arithmetic mean
centroids maximizes within-partition inner product without `-dot` hub collapse,
separates norm shells cleanly across Bulk Build, split training, foreground
write routing, draining, and merging, and preserves unnormalized means as exact
unbiased `-dot` estimators for query routing, RaBitQ screening, and exact
reranking.

The scalar is a training-snapshot model, not a live aggregate. Bulk Build and
split training compute it from the same members as the centroid. Ordinary insert/delete/relocation can make both stale; no per-record
aggregate writes or extra query IO are introduced. A zero scalar preserves the
original distance bits, including signed zero.

Cosine records are normalized during preprocessing and cosine split centroids
are normalized after their arithmetic mean is trained; a zero centroid remains
zero and has geometric distance zero before the leaf correction. Distance ties resolve to the smaller Partition Key. Scalar and batched routing
share the bit-deterministic fixed eight-chain `f32` (with `f64` fallback)
reduction in [`MetricKernel`](../../src/search/numeric.rs). Exact reranking uses
a separate `ExactQuery` kernel over the unrotated original vector, accumulates
strictly in fixed eight-chain `f64` (fusing canonical little-endian `f32`
validation directly over raw `VectorRecord` vector bytes), and defines:

- L2 ranking: squared distance `sum((q_i - x_i)^2)`, with public SearchHit
  returning its Euclidean square root;
- inner product: `-sum(q_i * x_i)` so smaller remains better;
- cosine: `1 - dot(q, x)` after validating both norms are finite and nonzero.

Any non-finite result derived from caller input is `InvalidArgument`. Non-finite
or inconsistent decoded persistent numeric state is Corruption. Exact hits sort
by the ranking value above, then unsigned lexicographic Record ID bytes.

## 2. Absolute RaBitQ format

Each Leaf Entry stores an absolute, centroid-independent code. A fixed seeded
orthogonal dyadic FWHT rotation is defined by the Persistent Format.
The storage design fixes its exact ChaCha8 sign-mask stream and randomized
butterfly protocol.

For each rotated component `x_i`, the codec stores one contiguous signed two's-complement
`i8` code `c_i` in `-127..=127` (1 byte per dimension). The value `-128` (`0x80`)
is forbidden and rejected fail-closed on encode and decode so magnitudes remain
symmetric (`0..=127`) and exact `i32` squared-norm and dot accumulation never
overflow up to `MAX_DIMENSION = 16,384` (`127^2 * 16,384 = 264,257,536 < i32::MAX`).
Initial quantization uses `max_abs / 127`, nearest rounding with ties away from
zero, clamping magnitude to `0..=127`, and applying the component sign (zero
magnitude encodes as `0`). With the integer codes fixed, f64 computes the
nonnegative least-squares scale:

```text
scale = max(0, sum(x_i * c_i) / sum(c_i * c_i))
```

`code_norm_squared` is the exact integer denominator. Scale is rounded to finite
non-negative f32 (`+0.0` canonical) for storage; reconstruction is
`x_hat_i = stored_scale * c_i`, with L2 squared reconstruction norm
`recon_norm_sq = scale^2 * code_norm_squared` (precomputed once on leaf decode
for `Metric::L2` and omitted for `Cosine` and `InnerProduct`). A zero vector has
an all-zero header and zero code bytes.

The payload is a fixed `8 + dimension` bytes: an 8-byte little-endian header
(`scale: f32`, `code_norm_squared: u32`) followed directly by `dimension`
contiguous `i8` code bytes. Dimension comes from the Manifest, so `LeafEntry`
carries no redundant `u32` RaBitQ byte-length prefix, and no
`reconstruction_error_upper` field is stored. Wrong length, any `-128` (`0x80`)
code byte, inconsistent norm, negative/non-finite metadata, or noncanonical zero
is `Corruption`. Decoding into a cached SoA `LeafBody` uses single-pass fused
validation (`decode_into`) writing signed `i8` codes directly into flat buffers
and truncating on corruption.

## 3. Query quantization and approximate scoring

Production scores each stored code with one exact integer dot. The rotated query
is quantized once per search into signed `i8` components (`RaBitQQuery`):
`s = max(abs(q_i)) / 127` (or `1.0` for a zero query) and
`a_i = clamp(round(q_i / s), -127, 127)`, stored as `Vec<i8>`. These components
and scale are query scratch; the persistent vector codec and exact reranking are
unchanged. For signed `i8` query and stored components both in `[-127, 127]`,
`S = sum(a_i * c_i)` is exact and overflow-free in `i32` up to
`MAX_DIMENSION = 16,384` (`127 * 127 * 16,384 = 264,257,536 <= i32::MAX`). The
inner kernels (`dot_i8_i8` and 4-way `dot_i8_i8_4`) hold hoisted `[i32; 8]`
accumulators in pure safe Rust so LLVM auto-vectorizes cleanly to ARM64 NEON
`sdot.4s` / x86 AVX2 `vpdpbusd` without inner-loop horizontal reductions. The
dot estimate is `D = f64(S) * query_scale * f64(code_scale)`.

| Metric | rough distance |
| --- | --- |
| Inner product | `-D` |
| Cosine | `1.0 - D` |
| Squared L2 | `max(0.0, norm(q)^2 + recon_norm_sq - 2.0 * D)` |

Conservative interval arithmetic and `reconstruction_error_upper` have been
removed; candidate ranking uses the rough score directly, and final Search Hit
distances always use exact `f64` reranking over original vectors.

### 3.1 Admission against the global rough-distance heap

Each eligible entry is scored once (4-way batched over flat SoA `LeafBody` codes
via `score_rough_batch4`). One global max-heap (`GlobalCandidatePool`, sized to
the engine-owned capacity `M = min(max(16, k + ceil(k / 4)), 65_536)`) retains
the best rough candidates using a local register cutoff: a full heap rejects a
rough score strictly greater than its current worst rough score before cloning
the Record ID `Bytes`. Equality remains eligible for Record ID tie-breaking (and
an identical Record ID colliding with the full heap root fails closed as
`Corruption`). Successful admissions can only improve the cutoff; the next entry
uses the updated value. Admitted `LeafCandidate`s from `Ready` leaves also carry
compact `(tree_index, partition_key, ready_epoch)` provenance for snapshot-safe
record vector caching during reranking. Per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), screened, rejected,
and evicted entries are not retained for whole-scan membership auditing.

## 4. Tree Key enumeration

[Filtering](filtering.md#4-conservative-tree-key-planning) derives exact Tree Key
sets (`TreeKeyPlan::ExactKeys`) or conservative disjoint directory ranges via
bounded DNF planning (`MAX_TREE_KEY_SCAN_RANGES = 1_024`). For zero-Tree-Key
indexes, search batches only `Manifest` and speculative root `Header`
(`PartitionKey::ROOT`) in one two-key `batch_get`, validating the `Manifest`
first via zero-allocation `expected_active_manifest_bytes` `memcmp` (falling
back to full decode on mismatch); the discarded empty `TreeManifest` read is
skipped on search startup and audited offline by `Index::verify` per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md). When planning yields
exact complete Tree Keys, enumeration fetches their `TreeManifest`s via point
`get` or bounded `batch_get`; otherwise it enumerates forward directory pages in
canonical order via `scan_raw_validated` (single range) or bounded
`batch_scan_raw_validated` waves (`DIRECTORY_BATCH_SCAN = 32`), counting every
present decoded Tree Key against one global budget. At most the budgeted
eligible keys are materialized, non-mixed filters share one
`TreePredicates::Shared` residual without per-tree AST cloning while mixed
filters specialize per tree, and enumeration finishes before partition traversal.
Empty trees and their Tree Manifests remain until index drop.

## 5. Filter integration

[Filtering](filtering.md#5-partition-synopsis-classification) defines exact
eligibility and conservative synopsis classification. Search uses `NoMatch` to
prune leaves and admits only entries that make the complete predicate TRUE,
before RaBitQ candidate selection. All pruning and evaluation use the same
snapshot as traversal and reranking.

## 6. Search algorithm

### 6.1 Snapshot and traversal order

Request validation, query preprocessing, predicate NNF compilation, and Tree Key
planning run once before snapshot execution in `PreparedSearch`. One consistent
snapshot then performs:

1. Active Manifest validation;
2. bounded Tree Key enumeration;
3. deterministic level-scaled beam traversal of every eligible tree under one
   global partition budget;
4. synopsis pruning and exact leaf predicate evaluation;
5. bounded RaBitQ candidate selection;
6. original Vector Record batch loading and exact reranking;
7. deterministic top-k ordering and budget report construction.

Transient `ErrorKind::RetryableAbort` failures during snapshot execution discard
the transaction and trigger bounded whole-read retry on a fresh snapshot (up to
`RetryPolicy`, returning `ContentionExhausted` when exhausted), reusing
`PreparedSearch` and any partitions already installed into `PartitionCache`.
Non-retryable errors — including FoundationDB `1007 transaction_too_old` (5s
snapshot expiry), which surfaces directly as `ErrorKind::Backend` — propagate
immediately without retry amplification (matching
[`storage.md`](storage.md#32-foundationdb)).

A leaf whose Synopsis proves `NoMatch` consumes a partition visit but loads no
body and counts no Leaf Entries. Otherwise the complete loaded body is decoded
and validated, and every Leaf Entry is counted before exact predicate filtering
and RaBitQ scoring. Rejected entries consume no scoring work; predicate rejection
cannot hide malformed entries in a loaded body.

`SearchOptions::routing_mode` defaults to `None` (automatic policy): graphless
indexes resolve to `RoutingMode::Exact`; graph-enabled indexes resolve to
`RoutingMode::PartitionLocalHnsw`. `SearchOptions::ef_search` is an independent
optional positive HNSW expansion parameter defaulting to `64` when routing via
`PartitionLocalHnsw`. Explicit `PartitionLocalHnsw` or explicit `ef_search` on a
graphless index, or explicit `Exact` paired with `ef_search`, fails closed with
`InvalidArgument` before foreground admission.

Filtered vs unfiltered traversal policy is strictly orthogonal to `RoutingMode`:

- Without a residual leaf predicate (including pure Tree Key filters that
  specialize to `MatchAll`), traversal uses level-scaled top-B selection: each
  parent contributes up to the full next-level `B`, followed by per-tree /
  per-level top-B merging.
- With a residual leaf predicate (under either `Exact` or `PartitionLocalHnsw`,
  whether selected automatically or explicitly, with default or custom
  `ef_search`), traversal uses `EffectiveLeaves` mode with `leaf_beam`
  (defaulting to `RuntimeConfig::default_leaf_beam_size`, 384) as an
  effective-leaf target **per Tree Key** under the shared visited-partition
  budget (default `DEFAULT_VISITED_PARTITIONS = 4_096`). A leaf counts when at
  least one entry passes the exact predicate, before rough candidate pruning.
  `NoMatch` and `MayMatch` leaves with zero true entries consume visits but no
  effective-leaf allowance. `EffectiveLeaves` retains unexpanded branches by
  `(level, tree)` (bounded by `V` nearest candidates per group so omitted tails
  cannot masquerade as natural exhaustion), sizes adaptive refill waves with a
  minimum floor `MIN_EFFECTIVE_LEAF_WAVE = 16` (clamped by `leaf_beam` and
  remaining visits) to prevent geometric wave collapse
  (`384 -> 192 -> 96 -> ... -> 1`) on moderate-selectivity filters, and enforces
  per-tree anti-starvation (`wasted_leaves_since_expand >= leaf_beam`) so a
  deeper subtree or root HNSW fallback cannot starve behind far leaves under an
  earlier branch. Completed trees cannot consume another tree's allowance.
  Ordinary root transition beam bypass remains in force (mandatory root-split
  targets are never early-stopped). Normal termination is only target
  completion, retained-work exhaustion, or shared visit-budget exhaustion.
  Reaching a quality target exactly on the visit cap is not budget truncation;
  pending mandatory split targets still require funding. Bounded working-state
  admission can independently return `LimitExceeded`.

Under `PartitionLocalHnsw` with `EffectiveLeaves`, each internal partition
routes via HNSW first (`effective_ef = min(n, max(ef_search, B))`), retaining a
compact `HnswFallbackParent` record (parent entry, snapshot Header, and sorted
`hnsw_emitted` child Partition Keys). Only if HNSW-selected leaves run dry
before a Tree Key reaches its effective-leaf target (or when anti-starvation
triggers upper-branch expansion) does traversal lazily fall back to an Exact
SoA scan of that parent — skipping the children already emitted by that same
parent's HNSW pass while still failing closed as `Corruption` on multi-parent
DAG duplicates from distinct parents or on corrupt persisted graphs. Per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), explicit
`RoutingMode::Exact` on graph-enabled indexes routes directly over the
partition's SoA Child Entries—reusing warm cached `InternalGraph` projections
(`Arc<InternalBody>`) without reading `GraphDescriptor` or `GraphChunk` records
or restoring flat-CSR HNSW topology; persisted graph integrity is audited by
`Index::verify` and HNSW queries.

Search is strictly 100% read-only: traversal performs zero storage writes and
never enqueues or acquires the process-local Fixup queue mutex. Pending
Structure Maintenance is recovered out-of-band via persistent index-scoped
`MaintenanceHint` keys (`0x07`).

Ties remain distance, Tree Key ordinal, and Partition Key; candidates use Record
ID as their final tie-break. Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
incoming-edge uniqueness and cycle detection run fail-closed on partitions
actually selected and pushed into the active frontier (roots, injected
root-split targets, and promoted beam/continuation children) without scanning
unvisited siblings; whole-index DAG and parent-uniqueness auditing belongs to
`Index::verify`. All work shares one snapshot and candidate pool, with one final
exact rerank. This is bounded ANN search, not a promise of equal recall across
filters or of returning `k` hits.

### 6.2 Bounded IO and prefetching

Traversal batches snapshot metadata reads via `ReadLogicalTxn::batch_get_raw`
(returning raw bytes directly without intermediate `LogicalKey`/`PersistentValue`
allocations) for a funded prefix of up to `PARTITION_METADATA_BATCH = 1_024`
non-root partitions — coalescing both leaves and non-root internal partitions
(including `PartitionLocalHnsw` internals) into
`VisitBatch::Prefetch` so their snapshot Headers are read in one batch. For
filtered leaf visits on schemas with synopsis-tracked fields:

- before issuing `batch_get_raw`, traversal probes
  `PartitionCache::has_synopsis_batch`; likely-warm synopses omit `Synopsis`
  from batch #1 and validate by epoch via `PartitionCache::peek_synopsis_batch`,
  while cold leaves place `(Header = 0x00, Synopsis = 0x01)` immediately
  adjacent so FoundationDB coalesces each pair into one range read;
- cold persisted synopses decode once via `PartitionSynopsis::decode_raw`,
  classify against the predicate, and batch-install into `PartitionCache` via
  `install_synopsis_batch` whenever caching is enabled (`capacity_bytes > 0`);
- any stale synopsis misses, filtered level-1 roots (resolved after reading
  their round-#1 Headers), and level-1 `ReceivingSplit` `DrainHeader = 0x08`
  sidecars coalesce into at most one follow-up `batch_get_raw` per wave in the
  same snapshot. Level-1 `ReceivingSplit` leaves fold `DrainHeader` for exact
  combined entry counts (`header.entry_count + drain.entry_count`) and
  strictly monotonic cache epochs (`header.cache_epoch + drain.cache_epoch`),
  treat predicates conservatively as `MayMatch`, and neither read
  `DrainSynopsis` nor cache merged synopses.

Pure-vector, Tree-Key-only, and all-`SynopsisConfig::None` schemas persist no
synopses and perform zero synopsis reads. During multi-tree fan-out, consecutive
guaranteed-funded roots (`VisitBatch::RootBatch`,
`2..=min(remaining_roots, remaining_visits / 3)`) batch root Headers in
round #1 (deferring any filtered level-1 root `Synopsis` resolution to the
batched round #2 cache peek / follow-up read so internal roots incur zero
speculative `Synopsis` reads) AND coalesce `Ready | Splitting` root body scans
together while visiting roots and any injected root-split targets in exact
deterministic order. Batching changes backend scheduling, not selected
partitions or recall policy.

For `PartitionLocalHnsw` internal bodies, warm pure-Rust
HNSW searches whose estimated work (`min(n, max(ef_search, beam) * m) * dim`)
fits within `INLINE_GRAPH_MAX_FLOATS` (`8 * 1024 * 1024` floats via
`should_run_hnsw_inline`) execute inline on the Tokio worker without
`spawn_blocking` thread hops; larger warm searches and fused cold restoration +
HNSW searches run through the runtime's admitted blocking pool without
transferring the query's observed-reference set across `spawn_blocking`. The
task checks operation control at bounded intervals (strided every 64 nodes);
failure aborts the search, and detached CPU work retains admission until exit.

Within each funded prefix, traversal validates metadata, applies Synopsis
pruning, and probes `PartitionCache::lookup_batch` before scanning body misses.
Cache hits do not scan. Cache misses are loaded by unified
`scan_bodies_lockstep`: up to `BODY_PREFETCH_BATCH = 64` misses per wave
(capped by soft decoded-byte budget `BODY_PREFETCH_MAX_BYTES = 16 MiB`; a single
larger partition always makes progress on its own) issue `batch_scan_raw_validated`
in lockstep across initial and continuation pages (`BODY_SCAN_LIMITS`: 256 items
/ 1 MiB per leg), validating complete body counts before batch-installing into
`PartitionCache` via `install_batch`.

Ordinary search uses `CoopBudget` (polling `Instant::now()` every
`COOP_TIME_CHECK_THRESHOLD = 65_536` work units and yielding at
`COOP_YIELD_INTERVAL = 350 µs` or `COOP_WORK_BUDGET = 1_000_000`) to yield
cooperatively between bounded CPU batches and synchronous multi-page ready-only
scans. Operation control is checked around yields; cancellation fails the whole
query and cannot publish an incomplete body. These scheduling boundaries do not
truncate an admitted leaf, change candidate order, or open another snapshot.

### 6.3 Candidate selection

Every predicate-eligible entry of every visited leaf is scored against the
quantized `i8` `RaBitQQuery`. One global max-heap (`GlobalCandidatePool`) owns
the engine-sized exact-rerank capacity
`M = min(max(16, k + ceil(k / 4)), 65_536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`)
and retains at most `M` entries ordered by rough distance and unsigned Record ID
bytes. There is no per-leaf quota, no conservative-interval exclusion pass, and
no `exact_rerank_candidates` exhaustion flag. Before reranking, the pool checks
that all `<= M` surviving candidates have distinct Record IDs, failing closed
with `Corruption` if a duplicate naturally appears among survivors (or collides
with the full heap root). Intra-leaf uniqueness is enforced by strictly
monotonic scan keys; per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
normal search does not retain screened, rejected, or evicted Record IDs merely
to audit whole-index membership, which belongs to `Index::verify`. The
exact-rerank stage reranks every admitted candidate; it does not apply a second
capacity limit.

Admitted `LeafCandidate`s retain only their Record ID, rough score, and optional
`Ready`-leaf `(tree_index, partition_key, ready_epoch)` provenance; decoded leaf
bodies, filter projections, and `RecordLocation` values are never pinned across
leaf visits. Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
exact reranking (`exact_rerank_validated`) trusts atomically maintained
projections and never reads `RecordLocation` or re-evaluates filter fields:

1. For candidates carrying `Ready`-leaf provenance (`ReadyLeafRef`), reranking
   first batch-probes `PartitionCache::lookup_record_batch` by
   `(index_id, tree_key, partition_key, record_id)` validated against
   `ready_epoch`. Cache hits compute exact `f64` ranking distance directly via
   `ExactQuery::distance_le_bytes(&cached_le_bytes)` with zero
   `LogicalKey::Record` KV read.
2. Cache misses and candidates from non-`Ready` leaves (`Splitting`,
   `ReceivingSplit`, `DrainingSplit`, `Merging`) batch-read only
   `LogicalKey::Record` from the same snapshot via `batch_get_raw_records`
   (single-slab key encoding, dimension-aware `record_load_batch`: `32..=1_024`
   records targeting 4 MiB raw payload). Each raw value passes full fail-closed
   `decode_vector_record_with` — validating the frame, zero-copy embedded Record
   ID equality, trailing filter fields, exact exhaustion, and fusing canonical
   little-endian `f32` validation directly with eight-chain `f64` ranking over
   raw vector bytes. Missing records, embedded Record ID mismatches, and
   malformed bytes fail closed as `Corruption` and are NEVER cached. For
   `Ready`-leaf misses, validated canonical raw LE vector bytes (`dim * 4`
   bytes; zero `OpaquePayload`, zero filter fields) are batch-installed into
   `PartitionCache` via `install_record_batch`.
3. Top-`k` selection uses `select_nth_unstable_by` + sort on `(ranking, id)`,
   deferring L2 square root to only the final `<= k` winners.

`SearchBudgetUsage::exact_rerank_candidates` counts all reranked candidates
identically cold vs warm. Candidate heap storage, retained Record IDs, and
transient selection scratch are bounded by `M` and charged to routing working
memory.

### 6.4 Intermediate topology

Intermediate traversal follows the persistent reference rules exactly:

- non-root Splitting/Draining sources and ReceivingSplit targets are visited
  only through current Child Entries;
- root Splitting searches the root body only;
- root DrainingSplit searches root and both target bodies;
- ReceivingSplit and Merging search like ordinary same-level partitions.

Physical bodies are deduplicated by `(TreeKey, PartitionKey)` and charged once.
Two distinct incoming Child Entries for one non-root partition are Corruption.

During split/merge, traversal follows every reference named by the persistent
state. Exact Record Location/Leaf Entry ownership prevents duplicate result
membership; duplicate Record IDs naturally encountered among surviving
candidates in one snapshot are Corruption rather than silently deduplicated,
while full cross-leaf and `Record`–`Location`–`Leaf` auditing belongs to
`Index::verify` ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).

## 7. Search budgets and response

Leaf Entry scans have no independent cap. Beam and the partition budget limit
which partitions are admitted; non-pruned partition sizes determine scan work.
Leaf Entry usage is a 64-bit counter, not an exhaustion dimension.

`SearchOptions` overrides nonzero bounds for `scanned_tree_keys` (default
`4,096`, cap `65,536`) and `visited_partitions` (default
`DEFAULT_VISITED_PARTITIONS = 4_096`, cap `16,384`), plus the leaf-level base
beam width (`DEFAULT_LEAF_BEAM = 384`, cap `16,384`). Exact-rerank candidate
capacity is strictly engine-owned: checked arithmetic computes
`min(max(16, k + ceil(k / 4)), 65_536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`).
There is no caller `exact_rerank_candidates` ceiling in `SearchBudgets` and no
`exact_rerank_candidates` flag in `SearchBudgetExhaustion`; `SearchOutcome`
reports `usage.exact_rerank_candidates` observationally alongside the two
exhaustion flags (`scanned_tree_keys`, `visited_partitions`).

The API deliberately has no `complete` boolean: ANN search is approximate even
when no logical budget is exhausted. It also has no quality score or
continuation token. Callers needing more traversal work may resubmit with
higher Tree Key or partition budgets, or a wider beam. Exact-rerank
sizing changes only with `k` or the engine policy. RaBitQ estimate distances
likewise stay internal: there is deliberately no estimate-only response mode or
skip-rerank switch. Focused selection tests protect the candidate policy, while
search reports observational exact-rerank usage and stage latency.

## 8. Partition cache

The Runtime owns a 16-way cache-line-aligned sharded S3-FIFO `PartitionCache`
(`NUM_SHARDS = 16`) sharing one global `total_bytes: AtomicU64` capacity budget,
with XXH3-64 intrusive hash buckets and compact `u64` S3-FIFO ghost digests. All
cached kinds share the Runtime's single `partition_cache_bytes` budget (`0`
disables all caching):

- **SoA `LeafBody` (`level = "leaf"`)**: compact columnar representation
  ([`src/search/cache/leaf.rs`](../../src/search/cache/leaf.rs)) storing packed
  Record IDs `(id_bytes, id_offsets)` (cloned into `Bytes` only on candidate
  admission), fixed-stride `i8` RaBitQ codes validated via flat SIMD scans
  before appending,
  `scales: Box<[f32]>`, L2-only precomputed `recon_norm_sq: Box<[f64]>` (0 bytes
  for Cosine/InnerProduct), and typed columnar non-Tree-Key `LeafColumns`
  (`Bool`, `I64`, `F64`, `String` with lazy `NullBitmap`s; 0 bytes on
  pure-vector and Tree-Key-only indexes). Complete body counts are validated
  before cache publication.
- **Shared `Arc<InternalBody>` / `InternalGraphBody` (`level = "internal"`)**:
  columnar child Partition Keys, contiguous centroid floats, and optional
  dispersions (omitted — 0 bytes — when all zero, as for L2/InnerProduct and
  non-leaf internals). `Internal -> InternalGraph` cache upgrades and
  maintenance `GraphTransitionSource` / `BodyPlan` share `Arc<InternalBody>`
  without deep clones or `ChildEntry` round-trips. Foreground preparation reuses
  committed internal bodies before staging internal changes under the same
  snapshot/epoch rules ([ADR 0023](../adr/0023-committed-internal-routing-cache.md)),
  using unified `scan_bodies_lockstep`. Graph-aware maintenance seeds complete
  immutable internal graph bodies only after known successful commit.
- **Persisted `PartitionSynopsis` (`level = "synopsis"`)**: caches decoded
  persisted synopses for non-draining leaves (`header.state() != ReceivingSplit`,
  keyed by `header.cache_epoch`). Synopses are cached strictly from persisted KV
  rows and are never synthesized from cached `LeafBody` entries
  ([ADR 0010](../adr/0010-snapshot-validated-partition-cache.md)).
- **`Ready`-leaf `VectorRecord` raw LE vectors (`PartitionKind::Record`,
  `level = "record"`)**: caches ONLY validated canonical little-endian vector
  bytes (`Arc<[u8]>`, `dim * 4` bytes; never `OpaquePayload`, never filter
  fields) keyed by `(index_id, tree_key, partition_key, record_id)` and
  validated against a `Ready` leaf's `PartitionHeader::cache_epoch`. Soundness
  holds across all snapshots and processes (including distributed FoundationDB)
  because every Foreground Mutation touching a `Ready` leaf strictly increments
  its monotonic `cache_epoch` (and split completion sets `primary + drain + 1`).
  Non-`Ready` leaves (`Splitting`, `ReceivingSplit`, `DrainingSplit`, `Merging`)
  bypass record caching, and corrupt `VectorRecord`s fail closed and are never
  cached.

An entry is reusable only when its kind and epoch match the query snapshot's
Header. Entries are immutable and never pinned. Lookups take only the shard read
lock, updating a saturating 2-bit atomic S3-FIFO frequency counter (saturated
hits perform no atomic write); an older cached epoch is reported lazily as
`StaleMiss` under the read lock without taking a write lock and is superseded
naturally on install or S3-FIFO eviction, while newer cached epochs survive
historical reads as `Miss`. Batch APIs (`lookup_batch`, `install_batch`,
`has_synopsis_batch`, `peek_synopsis_batch`, `install_synopsis_batch`,
`lookup_record_batch`, and `install_record_batch`) lock each touched shard once
per batch and emit `ktann.cache.lookup` / `ktann.cache.install` metrics outside
locks.
Concurrent misses may duplicate work and race to publish an equal or newer
epoch; there is no waiter/cancellation state. Items exceeding capacity are
served without installation. Eviction policy is an internal benchmark-driven
detail, not a persistent or public compatibility contract. Corruption is never
cached.

### Graph index bodies

The graph reader uses the complete query's existing validated logical
transaction and the snapshot Header already read by traversal. Per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md) and
[ADR 0029](../adr/0029-atomic-local-graph-updates.md), it probes
`PartitionCache` by `(index, tree, partition, Internal, cache_epoch)` first and
validates Header level, entry count, and epoch on warm `InternalGraph` hits
without issuing a `GraphDescriptor` KV read. On cache misses and projections-only
upgrades, it reads and validates `GraphDescriptor` and contiguous `GraphChunk`s
fail-closed; internal kind, exact count, epoch, configured capacity, and the
descriptor's source binding must agree. Missing or mismatched graphs are
Corruption; there is no exact fallback for `PartitionLocalHnsw` queries.
Ordinary indexes and `RoutingMode::Exact` queries do not request graph records.
On Local Graph Indexes, internal partitions with fewer than `GRAPH_MIN_NODES`
(64) Child Entries have no persisted graph and route via exact scan over SoA
Child Entries under both `RoutingMode::Exact` and `PartitionLocalHnsw`. Both
graph-enabled and graphless indexes allow every legal searchable state and skip
body loading for an exactly empty internal body (`header.entry_count == 0`)
after applying root split traversal.

On a miss, the reader pipelines the complete `ChildEntry` and contiguous
`GraphChunk` raw scans concurrently via `batch_scan_raw_validated` (2 RTTs
instead of 3) from that same transaction, then restores the persisted flat-CSR
graph (`restore_graph_from_bytes`). Per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), cold search load
enforces the descriptor envelope, epoch/count/exact length, XXH3-128 payload
checksum, and all structural CSR invariants fail-closed while deferring the
50 MiB centroid `identity()` hash and full layer-0 reachability DFS to
`Index::verify` and maintenance transitions. It never builds a graph or changes
its seed, construction parameters, adjacency or query distances. An
`InternalGraphBody` shares its `Arc<InternalBody>` Child Entries alongside its
immutable flat-CSR graph, descriptor metadata, and numeric kernel. An internal
cache entry may contain ordinary SoA projections (`Arc<InternalBody>`) or the
complete graph body (`InternalGraphBody`). Both foreground exact write routing
and `RoutingMode::Exact` / filtered `PartitionLocalHnsw` lazy fallback reuse SoA
projections from either representation. When projections were populated first,
the graph reader upgrades that same-epoch body sharing the existing
`Arc<InternalBody>` without deep-cloning centroids after loading and validating
the persisted graph. A late same-epoch projections-only fill cannot downgrade a
complete graph body; a newer epoch may replace it normally.
Cold reads retain unpublished entries and chunks until restoration succeeds,
then publish one complete shared body. Older snapshots cannot replace newer cached
epochs. Eviction does not invalidate handles still held by queries.

`RuntimeConfig::routing_working_bytes` (default 256 MiB) bounds one query's retained
routing state as well as graph work, independently of cache capacity.
Before adding a parent's children, admission includes selected-edge reference
hash growth, active and unified pending frontier capacities, `HnswFallbackParent`
retention under filtered `PartitionLocalHnsw`, tree counters, query inputs, and retained
candidate state. Before candidate admission from a filtered leaf, it
conservatively bounds candidate-pool growth up to the engine-sized exact-rerank
capacity `M` and retained Record IDs, without pinning decoded leaf bodies. This
is not a process RSS limit or an ordinary body-read buffer limit; body
decoding/prefetch retain their existing codec and batch bounds. Exceeding the
byte ceiling fails explicitly with `LimitExceeded`.

For graph bodies, unified `GraphMemoryModel` (`warm_search`, `cold_preflight`,
`cold_restore`, `restore_bytes`, `build_or_update`, `validate_only`) admits
coarse lifecycle bounds before loading entries or chunks. The caller reserves
other retained query state, including global candidate merging and
frontier-admitted identities. Warm hits charge only `warm_search` (resident
body, query workspace, and output overhead) without cold decode scratch.
Zero/insufficient cache capacity disables retention, not graph use; work
exceeding the routing ceiling returns `LimitExceeded`.

Each parent handle is consumed before loading the next. Warm pure-Rust HNSW
searches within `INLINE_GRAPH_MAX_FLOATS` run inline on the Tokio worker; larger
warm searches and fused cold restore + search run on the blocking pool, retain
foreground admission through actual task exit, and honor cancellation/deadlines.
Scratch (`QueryWorkspace`) is private to each query and reused across internal
visits; flat-CSR graphs are immutable and shared. Neither graph reads nor CPU
restoration open a new transaction: transient `ErrorKind::RetryableAbort`
triggers bounded whole-read retry on a fresh snapshot (up to `RetryPolicy`),
whereas FoundationDB `1007 transaction_too_old` (5s snapshot expiry) surfaces
directly as `ErrorKind::Backend` without retry amplification (matching
[`storage.md`](storage.md#32-foundationdb)). Traversal batches non-root internal
Headers in `VisitBatch::Prefetch`
and passes each already-read snapshot Header into the reader, avoiding duplicate
Header reads. `PartitionLocalHnsw` corruption never triggers a routing
fallback; under a residual filter, `PartitionLocalHnsw` falls back lazily to
Exact over the held `Arc<InternalBody>` only when valid HNSW leaves run dry. Incoming-edge
uniqueness and cycle detection run fail-closed on frontier-admitted children;
unvisited multi-parent DAG edges and full persisted graph integrity are audited
offline by `Index::verify`. Retained routing state, query inputs, and any leaf
candidates retained by shallower trees are charged before admitting the next
internal parent. Graph exploration consumes no logical partition visits; each
visited child body consumes its ordinary visit.

## 9. Validation

- Golden and property tests cover 8-byte-header signed `i8` code encoding,
  signed `i8` query quantization and overflow-free `i32` dot products, zero
  vectors, malformed payloads, ADR 0031 routing bit-determinism, and exact `f64`
  distance.
- Predicate properties compare compiled monomorphic evaluation and synopsis
  truth sets with a simple SQL three-valued oracle over boundary values and
  NULLs.
- Deterministic tests cover bounded DNF Tree Key planning, scan budgets,
  traversal ordering, filtered `PartitionLocalHnsw` lazy fallback, `EffectiveLeaves` wave floor and
  anti-starvation, every exhaustion dimension, and intermediate topology
  traversal.
- Cache histories prove snapshot epoch validation across `leaf`, `internal`,
  `synopsis`, and `Ready`-leaf `record` levels, multi-snapshot invalidation on
  same-leaf/cross-leaf upsert and delete, cold-vs-warm hit/usage parity, and
  fail-closed rejection of corrupt records without asserting a particular
  eviction algorithm.
- Recall and performance benchmarks compare brute force on fixed public and
  synthetic distributions and report all budget use; they establish baselines,
  not an unsupported SLA.
