# Approximate Search and Partition Caching

This module owns vector numeric semantics, contiguous `i8` RaBitQ codes,
budgeted Tree Key enumeration, bounded traversal, candidate selection, exact
reranking, and cache correctness.

Filter semantics, Tree Key range planning, and synopsis classification are
defined by [Filtering](filtering.md). Public defaults and caps live in
[Public API](api.md#42-runtime-configuration) and
[Search contract](api.md#5-search-contract).

## 1. Vector and distance semantics

Stored and query vectors contain finite `f32` components and have the Manifest
dimension. Routing preprocessing validates the vector, normalizes cosine in
`f64` and converts it to finite `f32`, leaves L2/inner-product unnormalized,
then applies the persisted ChaCha8 dyadic FWHT rotation
([Storage](storage.md#62-deterministic-persistent-algorithms)).

Internal centroids are full-`f32` routing vectors. Query routing ranks Child
Entries by the routing distance between the preprocessed query and each
persisted centroid: squared Euclidean distance (`||q - c||^2`) for L2, negated
dot product (`-dot(q, c)`) for inner product, and negated dot product for cosine.
Under [ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md),
internal centroid routing and placement (`routing_distance_validated`,
`placement_distance_validated`) use the bit-deterministic fixed eight-chain
non-FMA `f32` reduction (two contiguous `[f32; 4]` SIMD accumulators), falling
back fail-closed to fixed eight-chain `f64` on overflow or subnormal-risk
magnitudes so all callers stay bit-identical across ISAs.

For cosine leaf selection, both Exact and HNSW query routing add
`0.1 * sigma` to the negated dot product (`sigma = sqrt(clamp(1 - ||mean(unit members)||^2, 0, 1))`,
computed before normalizing a leaf centroid). HNSW uses this score during
navigation rather than as a second candidate rerank. Other metrics, internal
partition models, graph construction, and foreground write routing use the
uncorrected geometric distance. `sigma` is a training-snapshot model computed
from the same members as the centroid; a zero scalar preserves the original
distance bits, including signed zero.

Clustering and placement use [`VectorKernel::clustering_metric`](../../src/search/numeric.rs):
squared Euclidean distance (`||x - c||^2`) over unnormalized routing vectors for
both L2 and inner product, and negated dot product for cosine. Keeping
inner-product centroids as unnormalized arithmetic means separates norm shells
cleanly across Bulk Build, split training, foreground write routing, draining,
and merging while preserving unbiased `-dot` estimators for query routing.
Cosine split centroids are normalized after their arithmetic mean is trained; a
zero centroid remains zero. Distance ties resolve to the smaller Partition Key.

Exact reranking uses a separate `ExactQuery` kernel over the unrotated original
vector, accumulates strictly in fixed eight-chain `f64` (fusing canonical
little-endian `f32` validation directly over raw `VectorRecord` bytes or
cached `Arc<[f32]>` vectors), and defines:

- **L2**: squared distance `sum((q_i - x_i)^2)`, with `SearchHit::distance`
  returning its Euclidean square root;
- **Inner product**: `-sum(q_i * x_i)` so smaller remains better;
- **Cosine**: `1 - dot(q, x)` after validating both norms are finite and
  nonzero.

Any non-finite result derived from caller input is `InvalidArgument`;
non-finite or inconsistent decoded persistent numeric state is `Corruption`.
Exact hits sort by the ranking value above, then unsigned lexicographic Record
ID bytes.

## 2. Absolute RaBitQ format

Each Leaf Entry stores an absolute, centroid-independent code derived from the
preprocessed rotated vector `x`:

- **Wire layout (`8 + dimension` bytes)**: an 8-byte little-endian header
  (`scale: f32`, `code_norm_squared: u32`) followed directly by `dimension`
  contiguous signed two's-complement `i8` codes `c_i` in `-127..=127`. `-128`
  (`0x80`) is forbidden and rejected fail-closed so magnitudes remain symmetric
  (`0..=127`) and exact `i32` squared-norm/dot accumulation never overflows up to
  `MAX_DIMENSION = 16,384` (`127^2 * 16,384 = 264,257,536 < i32::MAX`).
  Dimension comes from the Manifest, so there is no redundant length prefix.
- **Encoding**: initial quantization uses `max_abs / 127` with nearest rounding
  (ties away from zero), clamping magnitude to `0..=127` and applying sign
  (zero magnitude encodes as `0`). With integer codes fixed, `f64` computes the
  nonnegative least-squares scale `scale = max(0, sum(x_i * c_i) / sum(c_i^2))`
  stored as finite non-negative `f32` (`+0.0` canonical). Zero vectors use an
  all-zero header and zero code bytes.
- **Decoding**: `decode_into` performs single-pass fused validation directly
  into flat SoA `LeafBody` buffers (precomputing `recon_norm_sq = scale^2 * code_norm_squared`
  once on decode for `Metric::L2` only). Wrong length, any `-128` code byte,
  inconsistent norm, negative/non-finite scale, or noncanonical zero is
  `Corruption`.

## 3. Query quantization and approximate scoring

The rotated query is quantized once per search into signed `i8` components
(`RaBitQQuery`): `s = max(abs(q_i)) / 127` (or `1.0` for a zero query) and
`a_i = clamp(round(q_i / s), -127, 127)`. Both query and stored codes lie in
`[-127, 127]`, so `S = sum(a_i * c_i)` is exact and overflow-free in `i32` up to
`MAX_DIMENSION = 16,384`. Query preparation selects one exact dot kernel by
runtime CPU detection: on `x86_64`, AVX-512 VNNI (`vpdpbusd` over codes biased
to `c + 128`, minus `128 * sum(a_i)`) or AVX2 (`vpmaddwd`); otherwise portable
safe Rust that auto-vectorizes (e.g., ARM64 NEON `sdot`). All kernels return the
same exact `S`, so scores are bit-identical across hosts. With
`D = f64(S) * query_scale * f64(code_scale)`:

| Metric | Rough distance |
| --- | --- |
| Inner product | `-D` |
| Cosine | `1.0 - D` |
| Squared L2 | `max(0.0, norm(q)^2 + recon_norm_sq - 2.0 * D)` |

### 3.1 Leaf sketch pre-screening

Leaf bodies of at least `MIN_SKETCH_ENTRIES = 16` entries decoded for a
`PartitionCache` with nonzero capacity also derive a `LeafSketch`: a centered
1-bit RaBitQ code of each entry, never persisted. Building one costs more than
one scan saves, so cache-disabled runtimes and tiny leaves scan without it. With
reconstruction `x̂ = scale * c_i` and the leaf's mean reconstruction `m`
(zero-padded `f32`), each entry keeps the sign bits of `r = x̂ - m` (`1` iff the
`f32` sign bit is clear, zero-padded to 64-bit words) and four `f32` factors:
`<m, r>`, `alpha = ||r||^2 / sum(|r_i|)`, `<m, 2b - 1>`, and the error scale
`eps * ||r|| * sqrt(1 - f^2) / (f * sqrt(D - 1))` with
`f = sum(|r_i|) / (sqrt(D) * ||r||)` and `eps = 2.5`. Entries with `r = 0`,
`f >= 1`, or non-finite `f32` factors (extreme magnitudes) get an infinite
error scale and are never screened.
Centering on the leaf itself keeps persistent codes centroid-independent
([ADR 0009](../adr/0009-rabitq-with-exact-reranking.md)); absolute sign codes
needed over ten times more exact fallbacks in a Cohere 1M simulation.

Per leaf, search computes `<q̂, m>` and `||q̂ - m||` for the dequantized query
`q̂ = s * a`. Per entry, the exact integer `sum(a_i)` over set bits `B` (AVX-512
VNNI masked `vpdpbusd`, else bit-plane popcounts; all kernels return the same
integer) yields the estimate
`<q̂, m> + <m, r> + alpha * (s * (2B - sum(a)) - <m, 2b - 1>)` of the `i8` dot
`D`, and adding `error_scale * ||q̂ - m||` gives an optimistic dot. Once the
candidate pool is full, an entry whose optimistic rough distance is worse than
the pool cutoff is skipped (a NaN bound never skips); every other entry is
scored exactly as above.
Screening therefore changes only which entries reach exact `i8` scoring, never
a score, and its loss is bounded by the estimator's tail probability.

## 4. Tree Key enumeration

[Filtering](filtering.md#4-conservative-tree-key-planning) derives exact Tree Key
sets (`TreeKeyPlan::ExactKeys`) or conservative disjoint directory ranges
(`MAX_TREE_KEY_SCAN_RANGES = 1_024`). For zero-Tree-Key indexes, search batches
only `Manifest` and speculative root `Header` (`PartitionKey::ROOT`) in one
two-key `batch_get`, validating `Manifest` via zero-allocation
`expected_active_manifest_bytes` `memcmp` (and falling back to full decode on
mismatch); the empty `TreeManifest` read is skipped on startup and audited
offline by `Index::verify` ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).

When planning yields `ExactKeys`, enumeration reads `TreeManifest`s via point
`get` or bounded `batch_get`; otherwise it scans forward directory pages in
canonical order via `scan_raw_validated` or bounded `batch_scan_raw_validated`
waves (`DIRECTORY_BATCH_SCAN = 32`), counting every decoded key against one
global `scanned_tree_keys` budget. Non-mixed filters share one
`TreePredicates::Shared` residual without per-tree AST cloning while mixed
filters specialize per tree. Enumeration finishes before partition traversal.

## 5. Filter integration

[Filtering](filtering.md#5-partition-synopsis-classification) defines exact
eligibility and conservative synopsis classification. Search uses `NoMatch` to
prune leaves, skips per-entry evaluation on `AllMatch`, and admits only entries
evaluating to SQL `TRUE` before rough RaBitQ scoring. All pruning and evaluation
share the query snapshot.

## 6. Search algorithm

### 6.1 Snapshot and traversal order

End-to-end search critical path (`src/runtime/search.rs` -> `src/search/plan.rs`
-> `src/search/traverse/` -> `src/search/candidates.rs` -> `src/search/rerank.rs`):

1. **Prepare**: Validate request, preprocess/rotate query, compile NNF predicate,
   and derive `TreeKeyPlan` once in `PreparedSearch` (an `Unsatisfiable` filter
   short-circuits with zero storage reads).
2. **Snapshot & Manifest**: Open one `ReadTxn` snapshot and validate the Active
   Manifest via `memcmp` (falling back to decode on mismatch).
3. **Tree Key Enumeration**: Materialize eligible trees within
   `scanned_tree_keys` (§4).
4. **Bounded Frontier Traversal**: Traverse eligible trees in deterministic
   order under the global `visited_partitions` budget (`DEFAULT_VISITED_PARTITIONS = 4_096`).
   Routing policy (`RoutingMode::Exact` vs `RoutingMode::PartitionLocalHnsw`,
   see [API](api.md#5-search-contract)) is strictly orthogonal to predicate
   policy:
   - **Unfiltered (`TopB`)**: Including pure Tree Key filters folding to
     `MatchAll`, each parent contributes up to the next-level beam `B`, merged
     per `(level, tree)`.
   - **Filtered (`EffectiveLeaves`)**: Under either `Exact` or
     `PartitionLocalHnsw`, `leaf_beam` (default `384`) targets leaves containing
     at least one SQL `TRUE` entry **per Tree Key** (before rough candidate
     pruning). `NoMatch` and zero-match `MayMatch` leaves consume visits but no
     effective-leaf allowance. Retained upper branches group by `(level, tree)`
     (bounded by `V` nearest candidates per group), adaptive refill waves keep a
     floor of `MIN_EFFECTIVE_LEAF_WAVE = 16` (clamped by `leaf_beam` and
     remaining visits), and per-tree anti-starvation triggers upper expansion
     when `wasted_leaves_since_expand >= leaf_beam`. Under
     `PartitionLocalHnsw`, internal partitions route via HNSW first
     (`effective_ef = min(n, max(ef_search, B))`), retaining
     `HnswFallbackParent` (sorted `hnsw_emitted` child keys) and lazily falling
     back per parent to Exact SoA scan (skipping `hnsw_emitted` children) only
     when HNSW leaves run dry before `leaf_beam` or anti-starvation fires.
     Corrupt persisted graphs always fail closed as `Corruption`.
5. **Synopsis Pruning & Candidate Screening**: Prune `NoMatch` leaves (1 visit,
   0 body reads/entries), decode/validate non-pruned leaf bodies, filter, and
   score via `GlobalCandidatePool` (§6.3).
6. **Exact Reranking**: Load original vectors for the `<= M` global candidates
   via `Ready`-leaf cache hits + batched `LogicalKey::Record` reads and compute
   exact `f64` distances (§6.3).
7. **Top-k Selection**: Select top `k` via `select_nth_unstable_by` + sort on
   `(ranking, RecordId)` (deferring L2 square root to final winners) and build
   `SearchOutcome`.

Search is **strictly read-only**: it performs no storage writes and makes no
`FixupQueue` offers or locks. Transient `RetryableAbort` restarts the attempt against a fresh
snapshot (reusing `PreparedSearch` and warm `PartitionCache` entries) under the
configured retry policy; non-retryable errors such as FoundationDB `1007
transaction_too_old` propagate immediately as `ErrorKind::Backend`.

Ties resolve by distance, Tree Key ordinal, and Partition Key. Following
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), incoming-edge
uniqueness and cycle detection run fail-closed on partitions actually selected
into the active frontier without scanning unselected siblings; whole-index DAG
audits belong to `Index::verify`.

### 6.2 Bounded IO and prefetching

Traversal batches snapshot metadata reads via `ReadLogicalTxn::batch_get_raw`
(zero intermediate key/value allocations) for up to `PARTITION_METADATA_BATCH = 1_024`
non-root partitions (`BatchKind::Beam`), coalescing leaves and non-root internals
together. For filtered leaf visits on schemas with synopsis-tracked fields:

- Before `batch_get_raw`, traversal probes `PartitionCache::has_synopsis_batch`;
  warm leaves omit `Synopsis` from round #1 and validate by epoch via
  `peek_synopsis_batch`, while cold leaves fetch `(Header = 0x00, Synopsis = 0x01)`
  adjacent so FoundationDB coalesces each pair into one range read.
- Cold synopses decode via `PartitionSynopsis::decode_raw` and batch-install into
  `PartitionCache` when caching is enabled.
- Stale synopsis misses, filtered level-1 roots (resolved after round-#1
  Headers), and level-1 `ReceivingSplit` `DrainHeader` (`0x08`) sidecars coalesce
  into at most one follow-up `batch_get_raw` per wave. Level-1 `ReceivingSplit`
  leaves fold `DrainHeader` (`header.entry_count + drain.entry_count`,
  `header.cache_epoch + drain.cache_epoch`), treat predicates conservatively as
  `MayMatch`, and neither read `DrainSynopsis` nor cache merged synopses.

Zero-synopsis schemas perform zero synopsis reads. During multi-tree fan-out,
guaranteed-funded roots (`BatchKind::Roots`) batch root Headers in round #1,
inspecting inline `DrainingSplit { left, right }` targets directly from the root
`Header` with zero follow-up state RTT, and coalesce `Ready` root body scans
while preserving deterministic visit order.

Cache body misses load via unified `scan_bodies_lockstep`: up to
`BODY_PREFETCH_BATCH = 256` misses per wave (soft byte cap
`BODY_PREFETCH_MAX_BYTES = 16 MiB`) issue `batch_scan_raw_validated` in lockstep
across continuation pages (`BODY_SCAN_LIMITS`: 256 items / 1 MiB per leg),
validating complete body counts before batch-installing into `PartitionCache`.
CPU work scheduling (`CoopBudget` yielding and inline vs blocking-pool HNSW
offload) is governed by [Runtime ownership](runtime-operations.md#1-runtime-ownership).

### 6.3 Candidate selection

Every SQL `TRUE` entry of every visited leaf is scored against the quantized
`i8` `RaBitQQuery` in 4-way batches (`score_rough_batch4`) over flat SoA
`LeafBody` codes, unless a full pool lets the leaf's sketch skip it
([§3.1](#31-leaf-sketch-pre-screening)). One global max-heap (`GlobalCandidatePool`) owns the
engine-sized capacity `M = min(max(16, k + ceil(k / 4)), 65_536)` with no
per-leaf quota:

- **Cutoff filtering**: A full heap rejects scores strictly worse than its root
  before cloning the Record ID `Bytes`; equality remains eligible for Record ID
  tie-breaking, and an identical Record ID colliding with the full heap root
  fails closed as `Corruption`. Screened/evicted IDs are not retained for
  whole-scan auditing ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Provenance & exact reranking (`exact_rerank_validated`)**: Admitted
  `LeafCandidate`s retain only Record ID, rough score, and optional `Ready`-leaf
  `(tree_index, partition_key, ready_epoch)` provenance (`ReadyLeafRef`), never
  pinning leaf bodies or reading `RecordLocation`:
  1. `ReadyLeafRef` candidates batch-probe `PartitionCache::lookup_record_batch`
     by `(index_id, tree_key, partition_key, record_id)` validated against
     `ready_epoch`; hits score via `ExactQuery::distance_validated` over cached
     `Arc<[f32]>` with zero KV read.
  2. Cache misses and non-`Ready` leaves (`ReceivingSplit`, `DrainingSplit`,
     `Merging`) batch-read `LogicalKey::Record` from the same
     snapshot via `batch_get_raw_records` (`record_load_batch`: `32..=1_024`
     records targeting `4 MiB`), running full fail-closed
     `decode_vector_record_with` (fused little-endian `f32` validation +
     eight-chain `f64` ranking, plus trailing field validation). Missing
     or corrupt records fail closed as `Corruption` and are never cached;
     validated `Ready`-leaf misses allocate `Arc<[f32]>` (`dim` floats; no
     payload or filter fields) and batch-install via `install_record_batch`.

### 6.4 Intermediate topology

Intermediate traversal follows persistent reference rules: non-root
`DrainingSplit` sources and `ReceivingSplit` targets are visited only through
current Child Entries; root `DrainingSplit` reads its `(left, right)` targets
inline from `Header(PartitionKey::ROOT)` and searches root plus both targets;
`ReceivingSplit` and `Merging` search like ordinary same-level partitions.
Physical bodies deduplicate by `(TreeKey, PartitionKey)` and charge once; two
distinct incoming Child Entries for one non-root partition are `Corruption`.

## 7. Search budgets and response

Leaf Entry scans have no independent cap and report usage via a 64-bit counter.
Caller-controllable ceilings and exhaustion flags cover `scanned_tree_keys` and
`visited_partitions` ([Public API](api.md#5-search-contract)).
`SearchBudgetUsage::exact_rerank_candidates` counts all reranked candidates
observationally (identical cold vs warm).

The API exposes no `complete` boolean, quality score, continuation token, or
estimate-only mode. Identical snapshot, codec, request, budgets, and partition-cache
enablement produce deterministic selection; enablement matters because only
cache-enabled runtimes screen with leaf sketches ([§3.1](#31-leaf-sketch-pre-screening)).

## 8. Partition cache

`Runtime` owns a 16-way cache-line-aligned sharded S3-FIFO `PartitionCache`
(`NUM_SHARDS = 16`) sharing one global `total_bytes: AtomicU64` capacity budget
(zero disables all caching), with XXH3-64 intrusive buckets and `u64` ghost
digests:

| `PartitionKind` | `level` label | Cached payload | Epoch validation / scope |
| --- | --- | --- | --- |
| `Leaf` | `"leaf"` | Columnar SoA `LeafBody` (packed IDs, flat `i8` RaBitQ, `scales`, L2-only `recon_norm_sq`, derived `LeafSketch`, columnar `LeafColumns`) | Validated against snapshot `Header::cache_epoch`; body counts verified before install |
| `Internal` / `InternalGraph` | `"internal"` | Shared `Arc<InternalBody>` (child keys, centroids, optional dispersions) or `InternalGraphBody` (`Arc<InternalBody>` anchor + `Arc<Graph>` with embedded `base_keys` + lightweight catch-up overlay) | Validated against snapshot `(Header::cache_epoch, Header::graph_epoch, Header::child_digest)`; supports O(delta) `ChildDelta` catch-up via `lookup_latest_internal` and sharing across `Internal -> InternalGraph` upgrades and maintenance ([ADR 0023](../adr/0023-committed-internal-routing-cache.md), [ADR 0029](../adr/0029-asynchronous-local-graph-maintenance.md)) |
| `Synopsis` | `"synopsis"` | Decoded `PartitionSynopsis` | Non-draining leaves (`state != ReceivingSplit`) keyed by `Header::cache_epoch`; never synthesized from `LeafBody` |
| `Record` | `"record"` | Validated `Arc<[f32]>` canonical vector (`dim` floats; no payload/fields) | `Ready` leaves only, keyed by `(index_id, tree_key, pk, record_id)` + `Header::cache_epoch` |

Entries are immutable and never pinned. Lookups take only the shard read lock
with saturating 2-bit atomic frequency counters (reporting older epochs lazily as
`StaleMiss` without a write lock, while newer epochs remain `Miss` for
historical snapshots). Batch APIs lock each touched shard once per batch and emit
`ktann.cache.lookup` / `ktann.cache.install` outside locks. Concurrent misses may
race to install; items exceeding capacity are served without installation;
corruption is never cached.

### Graph index bodies and `ChildDelta` catch-up

The graph reader reuses the query's validated transaction and snapshot Header.
`Header::graph_epoch` (`0` = no persisted graph; `> 0` = persisted graph
required) and `Header::cache_epoch` govern cache reuse and loading:

- **Exact cache hit (`cached.cache_epoch == snap.cache_epoch` and `cached.graph_epoch == snap.graph_epoch`)**:
  Skips `GraphDescriptor`, `GraphChunk`, `ChildDelta`, and `ChildEntry` reads
  ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Warm remote-reader `ChildDelta` catch-up (`cached.cache_epoch <= snap.cache_epoch` and `snap.cache_epoch - cached.cache_epoch <= CHILD_DELTA_WINDOW`)**:
  `PartitionCache::lookup_latest_internal` (and non-metric `peek_latest_internal`
  after an already-accounted batch probe) locates the latest cached internal
  body. When `cached.cache_epoch < snap.cache_epoch`, the reader scans
  `ChildDelta(P, cached_epoch + 1 ..= snap_epoch)`, verifies exact contiguous
  epochs fail-closed, replays into net `(added, removed)` canceling add-then-delete
  pairs, `batch_get`s `ChildEntry(P, net_added)`, updates the homomorphic
  `child_digest`, and asserts `== header.child_digest` fail-closed (`Corruption`
  on mismatch):
  - If `header.graph_epoch == cached.graph_epoch` (and `> 0`): shares the
    existing `Arc<InternalBody>` anchor and `Arc<Graph>` with zero `GraphChunk`
    reads and zero full-body copies, attaching only the updated overlay
    (`anchor_live` bitset + sorted `overlay_added` SoA) at `snap_epoch`.
  - If `header.graph_epoch > cached.graph_epoch`: fetches only the new
    `GraphDescriptor` + `GraphChunk`s (streamed via `ChunkAssembler`), compacts
    `InternalBody` from the cached body + deltas without scanning all
    `ChildEntry`s, aligns `graph.base_keys`, and attaches the new `Arc<Graph>`.
- **Cold load (or delta gap `> CHILD_DELTA_WINDOW`)**:
  Scans `ChildEntry`s (asserting `child_digest` == `header.child_digest`). When
  `header.graph_epoch > 0` under `PartitionLocalHnsw` (or write HNSW routing),
  pipelines `ChildEntry` and `GraphChunk` raw scans via `batch_scan_raw_validated`,
  restores the flat-CSR graph (`restore_graph_from_bytes`), verifies descriptor
  envelope, offline `base_keys` binding, XXH3-128 payload checksum, and
  structural CSR invariants fail-closed (missing or corrupt graphs when
  `graph_epoch > 0` fail closed as `Corruption`), and aligns `graph.base_keys`
  against the scanned `InternalBody` in one `O(n)` merge (`base_to_anchor` +
  `anchor_extra_ordinals`). Full layer-0 reachability DFS remains deferred to
  `Index::verify`. When `header.graph_epoch == 0`, routing falls back to exact
  scan over `InternalBody`.
- **Cache-warmth determinism**: Both warm (`Base + Overlay`) and cold
  (`base_to_anchor`) `InternalGraphBody` views execute bit-identical
  tombstone-bridged HNSW search (never scoring tombstoned base nodes),
  deterministic `added` child scoring, and snapshot-determined
  `Δ_hard = max(256, n_base / 8)` Exact fallback
  ([Partition-local HNSW](partition-local-hnsw.md#deterministic-1-hop-tombstone-bridging-and-hard-drift-fallback)).

`RuntimeConfig::routing_working_bytes` (default `256 MiB`) bounds one query's
retained routing state and graph work independently of cache capacity, admitted
before each parent expansion via unified `GraphMemoryModel` (`warm_search`,
`cold_restore_for_live`, `restore_bytes`, `build_or_update`, `validate_only`)
alongside frontier and fallback-parent state; the candidate pool's worst case
(rerank capacity × maximum Record ID size) is reserved and charged once at
traversal start. Exceeding it returns `LimitExceeded`. Each parent handle is
consumed before loading the next; `QueryWorkspace` scratch is private to each
query and reused across internal visits. Graph exploration consumes no logical
partition visits.

## 9. Validation

- Property and golden tests cover 8-byte signed `i8` RaBitQ codes, `i8` query
  quantization, `i32` dot and sketch bit-sum kernel parity, sketch bound
  coverage, zero vectors, malformed inputs, ADR 0031
  routing bit-determinism, and exact `f64` rerank distances.
- Predicate tests verify NNF evaluation and synopsis truth sets against a SQL
  three-valued oracle.
- Deterministic tests verify DNF planning, traversal ordering, filtered
  `EffectiveLeaves` wave floor/anti-starvation, lazy HNSW->Exact fallback, all
  exhaustion flags, and intermediate topology traversal.
- Cache tests prove snapshot-epoch validation across `leaf`, `internal`,
  `synopsis`, and `Ready`-leaf `record` levels, invalidation across upserts and
  deletes, cold-vs-warm parity, and fail-closed corruption handling.
- Benchmarks measure recall, latency, and budget usage on public and synthetic
  datasets without claiming an unsupported SLA.
