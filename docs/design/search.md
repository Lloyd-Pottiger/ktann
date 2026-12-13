# Approximate Search and Partition Caching

This module owns vector numeric semantics, center-relative 1-bit RaBitQ Leaf
Entry codes and leaf encoding centers, budgeted Tree Key enumeration, bounded
traversal, certified candidate selection, exact reranking, and cache
correctness.

Filter semantics, exact columnar evaluation, and Tree Key range planning are
defined by [Filtering](filtering.md). Public defaults and caps live in
[Public API](api.md#42-runtime-configuration) and
[Search contract](api.md#5-search-contract).

## 1. Vector and distance semantics

Stored and query vectors contain finite `f32` components and have the Manifest
dimension. Routing preprocessing validates the vector, normalizes cosine in
`f64` and converts it to finite `f32`, leaves L2/inner-product unnormalized,
then applies the persisted ChaCha8 dyadic FWHT rotation
([Storage](storage.md#62-deterministic-persistent-algorithms)).

Internal centroids persist as absolute `i8` centroid codes `ĉ = t * c`
(the [§2.1](#21-leaf-encoding-center) codec, `8 + D` bytes) of the trained
`f32` centroid. A routing vector `x` is quantized the same way once
(`x̂ = s * a`), and routing ranks Child Entries by the squared Euclidean
distance `max(0, ||x||^2 - 2 <x̂, ĉ> + ||ĉ||^2)` for L2 and the negated dot
product `-<x̂, ĉ>` for inner product and cosine, where
`<x̂, ĉ> = s * t * sum(a_i c_i)` is an exact integer dot (AVX-512 VNNI, AVX2,
or portable kernel) and `||ĉ||^2 = t^2 * sum(c_i^2)` is exact. Results are
bit-identical across ISAs. Search routing quantizes the preprocessed query once
per search; foreground write routing, split drain placement, and merge target
selection quantize each routing vector and use the clustering metric below;
local graph construction scores code pairs. Training (Bulk Build clustering and
split training) runs on `f32` centroids with the bit-deterministic fixed
eight-chain non-FMA `f32` kernel and `f64` fallback of
[ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md);
only its result is quantized for persistence, and internal splits train on the
dequantized child codes.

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
cached `Arc<[f32]>` vectors), and defines the rankings below. On `x86_64` the
same code is compiled under AVX2 when the CPU supports it; with no FMA
contraction and the fixed reduction order, rankings are bit-identical to the
portable path:

- **L2**: squared distance `sum((q_i - x_i)^2)`, with `SearchHit::distance`
  returning its Euclidean square root;
- **Inner product**: `-sum(q_i * x_i)` so smaller remains better;
- **Cosine**: `1 - dot(q, x)` after validating both norms are finite and
  nonzero.

Any non-finite result derived from caller input is `InvalidArgument`;
non-finite or inconsistent decoded persistent numeric state is `Corruption`.
Exact hits sort by the ranking value above, then unsigned lexicographic Record
ID bytes.

## 2. Leaf codes

Leaves store 1-bit RaBitQ codes relative to a per-leaf encoding center, so a
scan reads `20 + 8 * ceil(D / 64)` bytes per Leaf Entry (116 bytes at `D = 768`)
instead of a byte per dimension.

### 2.1 Leaf encoding center

Every leaf partition owns exactly one immutable `LeafCenter` (see
[Storage](storage.md)): an absolute `i8` RaBitQ code `8 + D` bytes long, an
8-byte little-endian header (`scale: f32`, `code_norm_squared: u32`) followed by
`D` signed codes in `-127..=127` (`-128` is rejected). Quantization uses
`max_abs / 127` with nearest rounding (ties away from zero) and the
least-squares `scale = max(0, sum(v_i * c_i) / sum(c_i^2))` computed in `f64`
and stored as finite non-negative `f32` (`+0.0` canonical); a zero vector encodes
as all zeros. The center is `ĉ_i = f64(scale) * c_i`, so
`||ĉ||^2 = scale^2 * code_norm_squared` is exact.

A center only needs to lie near its leaf's vectors: estimates stay valid for
any center, and a distant one only widens bounds. Bulk Build and splits use the
quantized (trained) leaf centroid, which is byte-identical to the leaf's Child
Entry code, and a new root leaf uses the first vector routed into its tree. Every relocation (split or merge) keeps a Leaf Entry's
field bytes and re-encodes its code against the target's center from the
planning snapshot's routing vector ([Maintenance](maintenance.md)).

### 2.2 Leaf Entry code

For the preprocessed rotated vector `x` and residual `r = x - ĉ` (`f64`), the
code holds five little-endian `f32` factors followed by `ceil(D / 64)`
little-endian `u64` sign words (bit `i % 64` of word `i / 64` is `1` iff
`r_i`'s sign bit is clear; padding bits are zero). With
`f = sum(|r_i|) / (sqrt(D) * ||r||)`:

| Factor | Value |
| --- | --- |
| `center_residual` | `<ĉ, r>` |
| `residual_norm` | `‖r‖` |
| `alpha` | `‖r‖² / sum(|r_i|)` |
| `center_signs` | `<ĉ, 2b - 1>` |
| `error_unit` | `‖r‖ sqrt(1 - f²) / (f sqrt(D - 1))` |

The estimate is exact (`error_unit = 0`) when `r = 0` (all other factors zero)
or every `|r_i|` is equal (`f >= 1`, including `D = 1`). An entry whose factors
overflow or lose `f32` relative precision (subnormal, or flushed to zero from a
nonzero value) is unscreenable: it stores zero factors and `error_unit = +inf`,
so search always scores it exactly. Decoding rejects wrong lengths, NaN, `-0.0`,
subnormals, other infinities, negative norms, `alpha`, or `error_unit`, factor
combinations encoding never produces, and nonzero padding bits as
`Corruption`.

## 3. Distance bounds

The rotated query `q` is kept in `f64` and quantized once per search into
symmetric `i8` components `a_i = clamp(round(q_i / s), -127, 127)` with
`s = max(|q_i|) / 127` (`1.0` for a zero query); `‖q - s a‖` is computed once.
Per leaf, search computes `<q, ĉ>` exactly and `‖q - ĉ‖`. Per entry, the exact
integer `B = sum(a_i)` over set bits yields the RaBitQ estimate

`<q, x> ≈ <q, ĉ> + center_residual + alpha * (s (2B - sum(a)) - center_signs)`

with statistical error `σ = ‖q - ĉ‖ * error_unit` and the deterministic slack
`‖q - s a‖ * residual_norm` plus `4 f32::EPSILON` times the estimate terms'
magnitudes. The optimistic bound adds `2 σ` (plus slack) to the dot and the
pessimistic bound subtracts it. Each dot maps to a ranking distance (`-dot`,
`1 - dot`, or `max(0, ‖q‖² + ‖x‖² - 2 dot)` with
`‖x‖² = ‖ĉ‖² + 2 center_residual + residual_norm²`), and unscreenable
entries get `(-inf, +inf)`.

Bounds are computed per FastScan block of 16 entries. When a leaf body is
decoded into the cache, its codes are transposed into blocks (the last
zero-padded) whose bytes hold row byte `p` of all 16 entries contiguously, and
the factors and per-entry set-bit counts become per-block columns; the
persistent per-entry code is unchanged. Kernels compute `B = sum(u_i) - 128 *
ones` over `u = a + 128`: AVX-512BW and AVX2 split `u = 16 h + l` and look up
per-nibble 16-entry tables of `sum(l)` and `sum(h)` with `vpshufb`, widening to
exact `u16` and `u32` sums; the portable kernel uses byte-plane popcounts.
Every kernel returns the same integers, and the bound arithmetic is the same
element-wise `f64` code (no FMA, fixed reduction order) compiled with the
selected kernel's target features, so bounds are bit-identical across kernels
and hosts.

## 4. Tree Key enumeration

[Filtering](filtering.md#4-conservative-tree-key-planning) derives exact Tree Key
sets (`TreeKeyPlan::ExactKeys`) or conservative disjoint directory ranges
(`MAX_TREE_KEY_SCAN_RANGES = 1_024`). For zero-Tree-Key indexes and single-key
`ExactKeys` plans, search coalesces `Manifest`, `TreeManifest`, and the
speculative root view (`Header` and `LeafCounter` of the Runtime's advisory
`RootHintCache` entry, defaulting to `PartitionKey(1)`) into one startup
`batch_get`, validating `Manifest` via zero-allocation
`expected_active_manifest_bytes` `memcmp` (and falling back to full decode on
mismatch). When the decoded `TreeManifest.root` matches the hinted root, the
prefetched root header is reused with zero extra round trips; on a stale hint
(after a root split), traversal fetches the authoritative root cleanly and
refreshes `RootHintCache`.

When planning yields multi-key `ExactKeys`, startup coalesces `Manifest`
validation with the first `TreeManifest` `batch_get` chunk (always validating
`Manifest` first before decoding any directory key); otherwise startup
coalesces `Manifest` validation with the first directory scan wave
(`DIRECTORY_BATCH_SCAN = 32`) via `batch_get_and_scan`, continuing remaining
pages with `scan_raw_validated` or `batch_scan_raw_validated` waves, capturing
each tree's authoritative `root` `PartitionKey` and counting every decoded key
against one global `scanned_tree_keys` budget. Non-mixed filters share one
`TreePredicates::Shared` residual without per-tree AST cloning while mixed
filters specialize per tree. Enumeration finishes before partition traversal.

## 5. Filter integration

[Filtering](filtering.md#5-search-integration-and-resource-behavior) defines
exact eligibility and columnar evaluation. Search admits only entries evaluating
to SQL `TRUE` before rough RaBitQ scoring; all filtering and evaluation share
the query snapshot.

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
     `MatchAll`, each parent contributes up to the fanout-aware next-level beam
     `B = beam_width(leaf_beam, child_level, max_internal)`, merged per
     `(level, tree)`. Level 1 uses `leaf_beam`; level 2 uses
     `min(max(1, leaf_beam / 2), max(isqrt(3 * leaf_beam / 2), ceil(leaf_beam / max(2, max_internal / 32))))`;
     levels `>= 3` halve from level 2 (`max(1, l2_beam >> (level - 2))`).
   - **Filtered (`EffectiveLeaves`)**: Under either `Exact` or
     `PartitionLocalHnsw`, `leaf_beam` (default `192`) targets
     `leaf_beam * CREDIT_SCALE` (`CREDIT_SCALE = 1_024`) fixed-point
     effective-leaf credit **per Tree Key** (before rough candidate pruning).
     Each scanned leaf with `m >= 1` SQL `TRUE` entries out of `n` entries
     earns deterministic integer concave credit
     `floor(1_024 * (m / denom)^(5/16))` via `u128::isqrt` (clamped to
     `[1, 1_024]`), where `denom = max(n, min_leaf_partition_entries, 1)`;
     leaves with at least 95% match density (`m * 20 >= denom * 19`) earn full
     `1_024` credit so high-selectivity queries complete in Wave 1, while
     sparse underfull leaves remain damped by `min_leaf_partition_entries`.
     Zero-match leaves consume visits and earn zero
     credit. Each visited leaf adds `1_024 - credit` to
     `wasted_credit_since_expand`, triggering per-tree anti-starvation upper
     expansion at `leaf_beam * 1_024`. Retained upper branches group by
     `(level, tree)` (bounded by `V` nearest candidates per group); initial
     upper descent (`leaf_visits == 0`) promotes the fanout-aware upper beam,
     while upper refills (`leaf_visits > 0`) promote
     `clamp(ceil(remaining_leaves / max(max_internal / 2, 1)), 2, upper_beam)`.
     Adaptive metadata refill waves size from observed credit-per-leaf with floor
     `MIN_EFFECTIVE_LEAF_WAVE = 16` (clamped by `leaf_beam` and remaining
     visits) and ceiling `PARTITION_METADATA_BATCH = 1_024` (or `leaf_beam`
     while unexpanded upper branches remain after partial matches so
     anti-starvation re-evaluates before draining one subtree), while `visit_beam`
     sub-batches charge unfiltered (`MatchAll`) trees full credit and filtered
     leaves the sub-batch-start observed credit-per-leaf (capped at
     `BODY_PREFETCH_BATCH = 256` leaves per wave, with `1_024` assumed on
     Wave 1) so cold body scans run in O(1) lockstep `batch_scan` waves
     independently of cache warmth. Under `PartitionLocalHnsw`, internal
     partitions route via HNSW first (`effective_ef = min(n, max(ef_search, B))`),
     retaining `HnswFallbackParent` (sorted `hnsw_emitted` child keys) and
     lazily falling back per parent to Exact SoA scan (skipping `hnsw_emitted`
     children) only when HNSW leaves run dry before `leaf_beam` or
     anti-starvation fires. Corrupt persisted graphs always fail closed as
     `Corruption`.
5. **Candidate Screening**: Decode/validate visited leaf bodies, evaluate exact
   columnar predicates, and score matching entries via `GlobalCandidatePool`
   (§6.3).
6. **Exact Reranking**: Load original vectors for the `<= M` global candidates
   via leaf record cache hits + batched `LogicalKey::Record` reads and compute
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
partitions, coalescing roots, leaves, and non-root internals into a single round
trip:

- A leaf proven by its referencing edge reads only its `LeafCounter`: its
  structure never affects a visit, and one point read per leaf in the dense
  counter family keeps metadata reads as cheap as a single-key header. Before
  issuing a leaf metadata wave, traversal probes `PartitionCache::has_leaf_batch`
  over the bounded prefix of leaf candidates (capped by `BODY_PREFETCH_BATCH`,
  `BODY_PREFETCH_MAX_BYTES.min(working_byte_limit)`, and under `EffectiveLeaves`
  the first sub-batch's credit ceiling): warm leaves read `LeafCounter` only,
  while cold leaves pipeline `LeafCounter` point gets and first-page
  `LeafCenter..LeafEntries` scans concurrently in one round trip via
  `ReadLogicalTxn::batch_get_and_scan_raw`. `LeafCounter` validation and
  `prepare_visit` still execute first in exact deterministic frontier order so
  fail-closed ordering and `SearchBudgetUsage` remain bit-identical to
  serialized loading; stale warm misses and multi-page leaves finish through
  `scan_bodies_lockstep`. Roots, whose level is unknown before reading, read
  the `(Header, LeafCounter)` pair in the same batch (reusing the
  startup-prefetched root header on single-tree queries); entries proven
  internal read `Header` only.

Because every tree root named by `TreeManifest` is always `Ready` and every
non-root partition is reached via its parent `ChildEntry`, traversal is
completely state-blind and coalesces multi-tree roots into the ordinary
metadata/body batching path while preserving deterministic visit order.

Cache body misses load via unified `scan_bodies_lockstep`: up to
`BODY_PREFETCH_BATCH = 256` misses per wave (soft byte cap
`BODY_PREFETCH_MAX_BYTES = 32 MiB`) issue `batch_scan_raw_validated` in lockstep
across continuation pages (`BODY_SCAN_LIMITS`: 2,048 items / 1 MiB per leg, so a whole default-capacity leaf is one page),
validating complete body counts before batch-installing into `PartitionCache`.
CPU work scheduling (`CoopBudget` yielding and inline vs blocking-pool HNSW
offload) is governed by [Runtime ownership](runtime-operations.md#1-runtime-ownership).

### 6.3 Candidate selection

Every SQL `TRUE` entry of every visited leaf contributes probabilistic (`2 σ`)
optimistic and pessimistic bounds ([§3](#3-distance-bounds)), computed per FastScan
block of the cached `LeafBody`. Entries whose optimistic bound exceeds `T` and
whose pessimistic bound is not below it at the start of the block cannot change
the pool and are skipped; the rest are admitted in entry order. Filtered scans
pass the predicate's eligibility bitmap, skip blocks without SQL `TRUE`
entries, and score every other block whole, charging its full work. One
`GlobalCandidatePool` screens, across every visited leaf, which entries may be
among the rank `M = min(max(16, k + ceil(k / 4)), 65_536)` nearest:

- **Certification**: the threshold `T` is the `M`-th smallest pessimistic bound
  seen so far (`+inf` before `M` finite ones); an entry is retained iff its
  optimistic bound is `<= T`, appending its Record ID to one per-search byte
  arena only then (no per-entry allocation). `T` only decreases, so retained
  entries are re-filtered, and the arena rewritten to the survivors, whenever
  the buffer reaches `1.25 * cap` and once more after the scan; survivors leave
  the pool as zero-copy arena slices, and only cache keys and the `<= k`
  returned hits copy their IDs out. Ties with `T` stay certified, so
  exact reranking breaks them by Record ID.
- **Cap and truncation**: at most `cap = min(M + 15 M scale, max(65_536, M))`
  candidates survive, where `scale = clamp(ceil(768 / D), 1, 8)` admits more
  candidates for low dimensions, whose 1-bit estimates are looser and whose
  record vectors are cheaper. Trimming beyond the cap keeps the smallest
  `(optimistic bound, Record ID)` and sets
  `SearchBudgetExhaustion::exact_rerank_candidates` when a trimmed bound still
  reaches the final threshold. Working memory charges `1.25 * cap` pending
  entries with twice their maximum-length Record IDs (the arena during a
  compaction rewrite) plus `cap` selected candidates.
- **Uniqueness**: duplicate Record IDs among the surviving candidates fail
  closed as `Corruption`; dropped IDs are not retained for whole-scan auditing
  ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Early-stopping exact reranking**: certified candidates are reranked in
  ascending `(optimistic bound, Record ID)` order, in chunks reordered by
  Record ID for KV locality (the first `min(record_load_batch, max(k, 32))`,
  later ones starting at `max(k / 2, 32)` and doubling up to
  `record_load_batch`),
  stopping before a chunk whose smallest optimistic bound exceeds the `k`-th
  exact ranking so far; `exact_rerank_candidates` counts the evaluated
  candidates.
- **Provenance & exact reranking (`exact_rerank_validated`)**: Certified
  `LeafCandidate`s retain only Record ID, optimistic bound, and their leaf's
  `(tree_index, partition_key, cache_epoch)` provenance (`LeafRef`), never
  pinning leaf bodies or reading `RecordLocation`:
  1. Candidates batch-probe `PartitionCache::lookup_record_batch` by
     `(index_id, tree_key, partition_key, record_id)` validated against the
     leaf's `cache_epoch`; hits score via `ExactQuery::distance_validated` over
     cached `Arc<[f32]>` with zero KV read. Every membership change, including
     a drain move or an in-place replacement, advances the leaf's epoch, so
     leaves in every state share the record cache.
  2. Cache misses batch-read `LogicalKey::Record` from the same
     snapshot via `batch_get_raw_records` (`record_load_batch`: `32..=1_024`
     records targeting `4 MiB`), running full fail-closed
     `decode_vector_record_with` (fused little-endian `f32` validation +
     eight-chain `f64` ranking, plus trailing field validation). Missing
     or corrupt records fail closed as `Corruption` and are never cached;
     before allocating `Arc<[f32]>`, misses check
     `PartitionCache::should_admit_record` (a lock-free residual-capacity and
     two-generation doorkeeper gate), taking the zero-allocation
     `distance_le_bytes` path for gated 1-hit misses and batch-installing
     admitted validated `Arc<[f32]>` vectors (`dim` floats; no payload or
     filter fields) via `install_admitted_record_batch`.

### 6.4 Intermediate topology

Traversal is completely state-blind: every tree's root named by `TreeManifest`
is `Ready`, and every non-root partition (including any `DrainingSplit` source,
`ReceivingSplit` target, or `Merging` partition) is visited uniformly through
its single incoming `ChildEntry`. Physical bodies deduplicate by
`(TreeKey, PartitionKey)` and charge once; two distinct incoming Child Entries
for one non-root partition are `Corruption`.

## 7. Search budgets and response

Leaf Entry scans have no independent cap and report usage via a 64-bit counter.
Caller-controllable ceilings and exhaustion flags cover `scanned_tree_keys` and
`visited_partitions` ([Public API](api.md#5-search-contract)).
`SearchBudgetUsage::exact_rerank_candidates` counts all reranked candidates
observationally (identical cold vs warm).

The API exposes no `complete` boolean, quality score, continuation token, or
estimate-only mode. Identical snapshot, codec, request, and budgets produce
deterministic selection.

## 8. Partition cache

`Runtime` owns a byte-bounded `PartitionCache` split into three independent
typed 2-bit Clock tiers sharing one global `capacity_bytes` budget (zero
disables all caching) — 1-shard `Internal`, 16-shard cache-line-aligned `Leaf`,
and 16-shard `Record` gated by a lock-free two-generation Bloom doorkeeper —
plus a bounded 16-shard immutable `LeafCenter` cache (`(capacity_bytes / 16).clamp(16 KiB, 16 MiB).min(capacity_bytes)`,
disabled when `capacity_bytes == 0`, evicted on index drop) that also falls
back to resident `LeafBody` centers so foreground writes and split drains reuse
immutable `LeafCenter`s without KV reads or disturbing `Internal > Leaf > Record`
eviction accounting. Each tier is backed by a dense `Vec` slot table with XXH3-64 intrusive buckets and
`swap_remove` eviction (zero sparse-arena fragmentation or ghost sets):

| `PartitionKind` | `level` label | Cached payload | Epoch validation / scope |
| --- | --- | --- | --- |
| `Leaf` | `"leaf"` | Columnar SoA `LeafBody` (packed IDs, decoded `LeafCenter`, sign codes and factor columns in 16-entry FastScan blocks, columnar `LeafColumns`), read in one range from the `LeafCenter` key through every Leaf Entry | Validated against the snapshot `LeafCounter` `cache_epoch`; body counts verified before install |
| `Internal` / `InternalGraph` | `"internal"` | Shared `Arc<InternalBody>` (child keys, centroids, optional dispersions) or `InternalGraphBody` (`Arc<InternalBody>` anchor + `Arc<Graph>` with embedded `base_keys` + lightweight catch-up overlay) | Validated against snapshot `(Header::cache_epoch, Header::graph_epoch, Header::child_digest)`; supports O(delta) `ChildDelta` catch-up from the stale body a lookup returns and sharing across `Internal -> InternalGraph` upgrades and maintenance ([ADR 0023](../adr/0023-committed-internal-routing-cache.md), [ADR 0029](../adr/0029-asynchronous-local-graph-maintenance.md)) |
| `Record` | `"record"` | Validated `Arc<[f32]>` canonical vector (`dim` floats; no payload/fields) | Keyed by `(index_id, tree_key, pk, record_id)` + the leaf's `LeafCounter` `cache_epoch` |

Entries are immutable and never pinned. Eviction strictly prioritizes
`Record` -> `Leaf` -> `Internal`, reclaiming lower tiers directly via per-tier
atomic byte counters so full-`Internal` installs evict inside the single
`Internal` lock without scanning `Leaf` or `Record` shards, and single large
`Internal` bodies fit up to full `capacity_bytes` without per-shard cap skew.
`Record` entries use only residual capacity remaining after `Internal` and
`Leaf`, bypass shard read locks when zero records are resident, and require a
second doorkeeper touch once capacity is full so 1-hit rerank churn never
displaces leaves or triggers 16-shard write-lock storms. `has_leaf_batch`
exposes a read-only presence probe without mutating frequency counters or
emitting lookup metrics. Lookups take only shard read locks with saturating
2-bit atomic frequency counters (reporting older epochs lazily as `StaleMiss`
without a write lock, while newer epochs remain `Miss` for historical
snapshots). A `StaleMiss` on an internal body also returns that body for
`ChildDelta` catch-up, so each visit records exactly one lookup. Batch APIs
lock each touched shard once per batch, drop evicted payloads outside locks,
and emit `ktann.cache.lookup` / `ktann.cache.install` outside locks. Concurrent
misses may race to install; items exceeding capacity are served without
installation; corruption is never cached.

### Graph index bodies and `ChildDelta` catch-up

The graph reader reuses the query's validated transaction and snapshot Header.
`Header::graph_epoch` (`0` = no persisted graph; `> 0` = persisted graph
required) and `Header::cache_epoch` govern cache reuse and loading:

- **Exact cache hit (`cached.cache_epoch == snap.cache_epoch` and `cached.graph_epoch == snap.graph_epoch`)**:
  Skips `GraphDescriptor`, `GraphChunk`, `ChildDelta`, and `ChildEntry` reads
  ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Warm remote-reader `ChildDelta` catch-up (`cached.cache_epoch <= snap.cache_epoch` and `snap.cache_epoch - cached.cache_epoch <= CHILD_DELTA_WINDOW`)**:
  The visit's single `PartitionCache::lookup_batch` probe returns the cached
  internal body whenever its epoch is at or below the snapshot epoch. When
  `cached.cache_epoch < snap.cache_epoch`, the reader scans
  `ChildDelta(P, cached_epoch + 1 ..= snap_epoch)`, verifies exact contiguous
  epochs fail-closed, replays into net `(added, removed)` canceling add-then-delete
  pairs, `batch_get`s `ChildEntry(P, net_added)`, updates the homomorphic
  `child_digest`, and asserts `== header.child_digest` fail-closed (`Corruption`
  on mismatch):
  - If `header.graph_epoch == cached.graph_epoch` (and `> 0`): shares the
    existing `Arc<InternalBody>` anchor and `Arc<Graph>` with zero `GraphChunk`
    reads and zero full-body copies, attaching only the updated overlay
    (`anchor_live` bitset + sorted `overlay_added` SoA) at `snap_epoch`.
  - If `header.graph_epoch > cached.graph_epoch`: scans only the new graph
    records (streamed via `ChunkAssembler`), compacts
    `InternalBody` from the cached body + deltas without scanning all
    `ChildEntry`s, aligns `graph.base_keys`, and attaches the new `Arc<Graph>`.
- **Cold load (or delta gap `> CHILD_DELTA_WINDOW`)**:
  Scans `ChildEntry`s (asserting `child_digest` == `header.child_digest`). When
  `header.graph_epoch > 0` under `PartitionLocalHnsw` (or write HNSW routing),
  pipelines the `ChildEntry` scan and one graph record scan (the
  `GraphDescriptor` key, which sorts immediately before the partition's
  `GraphChunk`s, through the last chunk) via `batch_scan_raw_validated`, so no
  point read precedes the first scan wave. Working memory is admitted before
  the descriptor arrives from Header-derived bounds: the base graph holds at
  most `min(16,386, entry_count + child_edits - graph_edits)` nodes, and its
  payload at most the connectivity-`M` encoded bound for that count; a
  descriptor exceeding either is `Corruption`. The load restores the flat-CSR
  graph (`restore_graph_from_bytes`), verifies descriptor envelope, offline
  `base_keys` binding, XXH3-128 payload checksum, and
  structural CSR invariants fail-closed (missing or corrupt graphs when
  `graph_epoch > 0` fail closed as `Corruption`), and aligns `graph.base_keys`
  against the scanned `InternalBody` in one `O(n)` merge (`base_to_anchor` +
  `anchor_extra_ordinals`). Full layer-0 reachability DFS remains deferred to
  `Index::verify`. When `header.graph_epoch == 0`, or when the parent is too
  small for the request's exploration width
  ([Query execution](partition-local-hnsw.md#query-execution-and-cache)),
  routing runs exact scan over `InternalBody` without graph reads.
- **Cache-warmth determinism**: Both warm (`Base + Overlay`) and cold
  (`base_to_anchor`) `InternalGraphBody` views execute bit-identical
  tombstone-bridged HNSW search (never scoring tombstoned base nodes),
  deterministic `added` child scoring, and snapshot-determined
  `Δ_hard = max(256, n_base / 8)` Exact fallback
  ([Partition-local HNSW](partition-local-hnsw.md#deterministic-1-hop-tombstone-bridging-and-hard-drift-fallback)).

`RuntimeConfig::routing_working_bytes` (default `512 MiB`) bounds one query's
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

- Property and golden tests cover `i8` leaf centers, sign-code canonicality,
  unscreenable markers, FastScan bit-sum and block-bound kernel parity, bound coverage across metrics
  and extreme magnitudes, malformed inputs, ADR 0031
  routing bit-determinism, and exact `f64` rerank distances.
- Predicate tests verify NNF and columnar evaluation against a SQL
  three-valued oracle.
- Deterministic tests verify DNF planning, traversal ordering, filtered
  `EffectiveLeaves` wave floor/anti-starvation, lazy HNSW->Exact fallback, all
  exhaustion flags, and intermediate topology traversal.
- Cache tests prove snapshot-epoch validation across `leaf`, `internal`, and
  leaf `record` levels, invalidation across upserts and
  deletes, cold-vs-warm parity, and fail-closed corruption handling.
- Benchmarks measure recall, latency, and budget usage on public and synthetic
  datasets without claiming an unsupported SLA.
