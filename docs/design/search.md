# Approximate Search and Partition Caching

This module owns vector numeric semantics, center-relative dimension-adaptive
1/2-bit RaBitQ Leaf Entry codes and leaf encoding centers, budgeted Tree Key
enumeration, bounded traversal, certified candidate selection, exact reranking,
and cache correctness.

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

Internal routing centroids (`ChildEntry`) persist as level- and
dimension-adaptive quantized codes `ĉ = t * g` of the trained `f32` centroid:

- **`i8`** (`D <= 256` at all levels, and upper internal levels `level >= 3` at
  all dimensions): the [§2.1](#21-leaf-encoding-center) codec (`8 + D` bytes,
  signed codes `c_i ∈ -127..=127`).
- **`u4`** (`level == 2 && D > 256`): `8 + ceil(D / 2)` bytes — little-endian
  `scale: f32` (finite, non-negative, `+0.0` canonical) and
  `code_norm_squared: u32`, followed by `D` unsigned 4-bit nibbles
  `u_i ∈ 0..=15` mapping to 16 symmetric odd levels
  `g_i = 2 u_i - 15 ∈ {-15, -13, ..., -1, +1, ..., +15}`. Quantization searches
  a deterministic 17-step RMS+`max_abs` clipping grid in `f64` to minimize
  reconstruction MSE with exact least-squares `scale = max(0, sum(v_i * g_i) / sum(g_i^2))`
  and packs nibbles in SIMD-native block-128 / 64 / 32 / sequential-pair order
  (low nibbles first half, high nibbles second half within each block; zero
  upper padding nibble when `D` is odd). The all-zero vector encodes as all
  zeros (`scale = +0.0`, `code_norm_squared = 0`, zero payload bytes).

A routing vector `x` is quantized once to `i8` (`x̂ = s * a`), and routing ranks
Child Entries by the squared Euclidean distance
`max(0, ||x||^2 - 2 <x̂, ĉ> + ||ĉ||^2)` for L2 and the negated dot product
`-<x̂, ĉ>` for inner product and cosine, where
`<x̂, ĉ> = s * t * sum(a_i g_i)` is an exact integer dot (`AVX-512 VNNI`,
`AVX2`, `ARM64 NEON`, or portable kernel; for `u4`,
`sum(a_i (2 u_i - 15)) = 2 * sum(a_i u_i) - 15 * sum(a_i)`, returning `0` when
`code_norm_squared == 0`) and `||ĉ||^2 = t^2 * code_norm_squared` is exact.
Results are bit-identical across ISAs. Search routing quantizes the preprocessed
query once per search and scores internal partitions in 64-child tiled `i8` or
`u4` batches; foreground write routing, split drain placement, and merge target
selection quantize each routing vector and use the clustering metric below.
Training (Bulk Build clustering and split training) runs on `f32` centroids with
the bit-deterministic fixed eight-chain non-FMA `f32` kernel and `f64` fallback of
[ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md);
only its result is quantized for persistence, and internal splits train on the
dequantized child codes.

For cosine leaf selection, query routing adds
`0.1 * sigma` to the negated dot product (`sigma = sqrt(clamp(1 - ||mean(unit members)||^2, 0, 1))`,
computed before normalizing a leaf centroid). Other metrics, internal
partition models, and foreground write routing use the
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
scoring `CachedRecord` entries reusing validated `Arc<[f32]>` vectors and
precomputed exact Cosine `f64` norms), and defines the rankings below. On
`x86_64`, single-accumulator paths compile safe Rust under AVX2 and
dual-accumulator paths (paired cached scoring and cold Cosine `(dot, norm_sq)`)
use explicit 4-wide non-FMA AVX2 `f64` intrinsics when the CPU supports AVX2;
with no FMA contraction and the fixed reduction order, rankings are
bit-identical to the portable path:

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

Leaves store center-relative RaBitQ codes whose bit-width `B` is determined by
vector dimension (`B = 2` for `D <= 256`, `B = 1` for `D > 256`), so a scan
reads `20 + B * 8 * ceil(D / 64)` bytes per Leaf Entry (`52` bytes at `D = 128`,
`116` bytes at `D = 768`) instead of a byte per dimension.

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
any center, and a distant one only widens bounds. Bulk Build and splits always
quantize each leaf's `LeafCenter` directly in `i8` from its trained `f32` leaf
centroid so center-relative RaBitQ residuals never inflate (even when the
leaf's level-2 `ChildEntry` uses `u4` at `D > 256`), and a new root leaf uses
the first vector routed into its tree. Every relocation (split or merge) keeps a Leaf Entry's
field bytes and re-encodes its code against the target's center from the
planning snapshot's routing vector ([Maintenance](maintenance.md)).

### 2.2 Leaf Entry code

For the preprocessed rotated vector `x` and residual `r = x - ĉ` (`f64`), let
`B = 2` when `D <= 256` and `B = 1` when `D > 256`. Each coordinate encodes as
an unsigned `B`-bit code `c_i ∈ {0, ..., 2^B - 1}` mapping to symmetric odd
levels `g_i = 2 c_i - (2^B - 1)`:

- **`B = 1` (`D > 256`)**: `g_i ∈ {-1, +1}` with `c_i = 1` iff `r_i`'s sign bit
  is clear.
- **`B = 2` (`D <= 256`)**: `g_i ∈ {-3, -1, +1, +3}` with sign matching `r_i`
  and magnitudes `|g_i| ∈ {1, 3}` chosen by an exact deterministic `O(D log D)`
  sweep over descending `(|r_i| / ||r||, ascending index)` maximizing
  `<r, g> / ||g||` (skipping the collinear all-3 assignment).

The wire payload holds five little-endian `f32` factors followed by `B`
contiguous bit-planes of `ceil(D / 64)` little-endian `u64` words each in
LSB-first plane order (plane `p` stores bit `p` of `c_i` at bit `i % 64` of
word `i / 64`; padding bits above `D` are zero in every plane). With
`f = <r, g> / (||r|| * ||g||)`:

| Factor | Value |
| --- | --- |
| `center_residual` | `<ĉ, r>` |
| `residual_norm` | `‖r‖` |
| `alpha` | `‖r‖² / <r, g>` |
| `center_signs` | `<ĉ, g>` |
| `error_unit` | `‖r‖ sqrt(1 - f²) / (f sqrt(D - 1))` |

The estimate is exact (`error_unit = 0`) when `r = 0` (all other factors zero)
or every `|r_i|` is equal (`f >= 1`, including `D = 1`). An entry whose factors
overflow or lose `f32` relative precision (subnormal, or flushed to zero from a
nonzero value) is unscreenable: it stores zero factors and `error_unit = +inf`,
so search always scores it exactly. Decoding rejects wrong lengths, NaN, `-0.0`,
subnormals, other infinities, negative norms, `alpha`, or `error_unit`, factor
combinations encoding never produces, and nonzero padding bits in any plane as
`Corruption`.

## 3. Distance bounds

The rotated query `q` is kept in `f64` and quantized once per search into
symmetric `i8` components `a_i = clamp(round(q_i / s), -127, 127)` with
`s = max(|q_i|) / 127` (`1.0` for a zero query); `‖q - s a‖` is computed once.
Per leaf, search computes `<q, ĉ>` exactly and `‖q - ĉ‖`. Per entry, the exact
integer `C = sum(a_i * c_i)` across the `B` bit-planes (with `M_B = 2^B - 1`)
yields the RaBitQ estimate

`<q, x> ≈ <q, ĉ> + center_residual + alpha * (s (2C - M_B * sum(a)) - center_signs)`

with statistical error `σ = ‖q - ĉ‖ * error_unit` and the deterministic slack
`‖q - s a‖ * residual_norm` plus `4 f32::EPSILON` times the estimate terms'
magnitudes. The optimistic bound adds `2 σ` (plus slack) to the dot and the
pessimistic bound subtracts it. Each dot maps to a ranking distance (`-dot`,
`1 - dot`, or `max(0, ‖q‖² + ‖x‖² - 2 dot)` with
`‖x‖² = ‖ĉ‖² + 2 center_residual + residual_norm²`), and unscreenable
entries get `(-inf, +inf)`.

Bounds are computed per FastScan block of 16 entries. When a leaf body is
decoded into the cache, each of its `B` bit-planes is transposed into contiguous
blocks (the last zero-padded) whose bytes hold row byte `p` of all 16 entries
contiguously, and the factors and per-entry weighted set-bit counts
`sum_p (2^p * ones_p)` become per-block columns; the persistent per-entry code
is unchanged. Kernels accumulate `sum(u_i * c_i) - 128 * weighted_ones` over
`u = a + 128` via Horner accumulation across bit-planes (`MSB` to `LSB`):
AVX-512BW, AVX2, and ARM64 NEON split `u = 16 h + l` and look up per-nibble 16-entry tables
of `sum(l)` and `sum(h)` with `vpshufb` / `vqtbl1q_u8`, widening to exact `u16` and `u32`
sums; the portable kernel uses byte-plane popcounts. Every kernel returns the
same integers, and the bound arithmetic is the same element-wise `f64` code
(no FMA, fixed reduction order) compiled with the selected kernel's target
features, so bounds are bit-identical across kernels and hosts.

## 4. Tree Key enumeration

[Filtering](filtering.md#4-conservative-tree-key-planning) derives exact Tree Key
sets (`TreeKeyPlan::ExactKeys`) or conservative disjoint directory ranges. For
zero-Tree-Key indexes (whose `TreeId` is always `TreeId(1)`) and single-key
`ExactKeys` plans, search checks the Runtime's advisory root hint
(`(LogicalIndexId, TreeKey) -> (TreeId, root)`, a
[`PartitionCache` tier](#8-partition-cache)):

- **Warm hit (or zero-Tree-Key default `(TreeId(1), PartitionKey(1))`)**: startup
  coalesces `Manifest` and the hinted root view (`Header` and `LeafCounter`,
  skipping `TreeManifest`) into one `batch_get`, validating `Manifest` via
  zero-allocation `expected_active_manifest_bytes` `memcmp` (falling back to
  full decode on mismatch). When the prefetched `Header` exists with
  `parent_hint == None`, traversal reuses it immediately with zero extra round
  trips; if absent or demoted (`parent_hint != None`, after a root split or on
  an empty zero-Tree-Key index), search reads `TreeManifest` to obtain the
  authoritative `(TreeId, root)` and refreshes the hint.
- **Cold miss (keyed tree without a root hint)**: startup coalesces
  `Manifest` and `TreeManifest` into one `batch_get`, learns `(TreeId, root)`,
  records the hint, and reads the root view in the next round trip.
  Because partition keys embed `TreeId`, a keyed tree absent from the cache
  costs one more round trip than a warm hit; the root hint tier budget bounds
  the warm working set.

Root hints record the latest observation unconditionally. Root Partition
Keys come from per-Runtime `KeyPool` chunks and are not ordered across
Runtimes, so no ordering rule can reject stale observations; a hint regressed
by an older snapshot costs one fallback before the next observation repairs it.

When planning yields multi-key `ExactKeys`, startup coalesces `Manifest`
validation with the first `TreeManifest` `batch_get` chunk (always validating
`Manifest` first before decoding any directory key); otherwise startup
coalesces `Manifest` validation with the first directory scan wave
([Filtering](filtering.md#4-conservative-tree-key-planning)) via
`batch_get_and_scan`, continuing remaining pages with `scan_raw_validated` or
`batch_scan_raw_validated` waves, capturing each tree's authoritative
`(TreeId, root)` and counting every decoded key against one global
`scanned_tree_keys` budget. Non-mixed filters share one `TreePredicates::Shared`
residual without per-tree AST cloning while mixed filters specialize per tree.
Enumeration finishes before partition traversal.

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
4. **Bounded Frontier Traversal**: Traverse eligible trees as one forest in
   deterministic order under the global `visited_partitions` budget
   (`DEFAULT_VISITED_PARTITIONS = 4_096`), scoring every visited internal
   partition directly via 64-child tiled `i8`/`u4` SIMD over its `InternalBody`.
   Every enumerated root is visited first (roots carry no routing distance and
   are mandatory); afterwards each level keeps **one pending bucket shared by
   all trees**, ordered by `(distance, Tree Key ordinal, Partition Key)`, and
   levels descend top-down so mixed-height forests compete per level. Beams
   and the effective-leaf target therefore bound leaf work for the whole
   search: selecting `T` Tree Keys costs `T` root visits plus one forest-wide
   beam, never `T` beams.
   - **Unfiltered (`TopB`)**: Including pure Tree Key filters folding to
     `MatchAll`, each level retains the forest-wide fanout-aware beam
     `B = beam_width(leaf_beam, level, max_internal)` and the highest pending
     level is promoted next. Level 1 uses `leaf_beam`; level 2 uses
     `min(max(1, leaf_beam / 2), max(isqrt(3 * leaf_beam / 2), ceil(leaf_beam / max(2, max_internal / 32))))`;
     levels `>= 3` halve from level 2 (`max(1, l2_beam >> (level - 2))`).
   - **Filtered (`EffectiveLeaves`)**: `leaf_beam` (default `196`) targets
     `leaf_beam * CREDIT_SCALE` (`CREDIT_SCALE = 1_024`) fixed-point
     effective-leaf credit **for the whole search** (before rough candidate
     pruning), earned only by beam-selected (non-root) leaves so tiny
     leaf-root trees never starve deeper trees.
     Each scanned leaf with `m >= 1` SQL `TRUE` entries out of `n` entries
     earns deterministic integer concave credit
     `floor(1_024 * (m / denom)^(5/16))` via `u128::isqrt` (clamped to
     `[1, 1_024]`), where `denom = max(n, min_leaf_partition_entries, 1)`;
     leaves with at least 95% match density (`m * 20 >= denom * 19`) earn full
     `1_024` credit so high-selectivity queries complete in Wave 1, while
     sparse underfull leaves remain damped by `min_leaf_partition_entries`.
     Zero-match leaves consume visits and earn zero
     credit. Each visited leaf adds `1_024 - credit` to
     `wasted_credit_since_expand`, triggering anti-starvation upper
     expansion at `leaf_beam * 1_024`. Retained upper branches group by level
     (bounded by `V` nearest candidates per level); each upper level first
     receives one initial fanout-aware beam, top-down, after which upper
     refills (`leaf_visits > 0`) promote
     `clamp(ceil(remaining_leaves / max(max_internal / 2, 1)), 2, upper_beam)`
     from the nearest pending upper level.
     Adaptive metadata refill waves size from observed credit-per-leaf with floor
     `MIN_EFFECTIVE_LEAF_WAVE = 16` (clamped by `leaf_beam` and remaining
     visits) and ceiling `PARTITION_METADATA_BATCH = 1_024` (or `leaf_beam`
     while unexpanded upper branches remain after partial matches so
     anti-starvation re-evaluates before draining one subtree), while `visit_beam`
     sub-batches charge unfiltered (`MatchAll`) trees full credit and filtered
     leaves the sub-batch-start observed credit-per-leaf (capped at
     `BODY_PREFETCH_BATCH = 512` leaves per wave, with `1_024` assumed on
     Wave 1) so cold body scans run in O(1) lockstep `batch_scan` waves
     independently of cache warmth.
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
configured retry policy; non-retryable backend errors (such as snapshot expiry,
see [Storage](storage.md#32-foundationdb)) propagate immediately.

Ties resolve by distance, Tree Key ordinal, and Partition Key. Following
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), incoming-edge
uniqueness and cycle detection run fail-closed on partitions actually selected
into the active frontier without scanning unselected siblings; whole-index DAG
audits belong to `Index::verify`.

### 6.2 Bounded IO and prefetching

Traversal batches snapshot metadata reads via
`ReadLogicalTxn::batch_get_and_scan_raw` (zero intermediate key/value
allocations) for up to `PARTITION_METADATA_BATCH = 1_024` partitions, coalescing
roots, leaves, non-root internals, and any speculative leaf body legs (below)
into a single round trip:

- A leaf proven by its referencing edge reads only its `LeafCounter`: its
  structure never affects a visit, and one point read per leaf in the dense
  counter family keeps metadata reads as cheap as a single-key header. Before
  issuing a leaf metadata wave, traversal peeks
  `PartitionCache::peek_leaf_batch` over the wave's leaf candidates (under
  `EffectiveLeaves`, only the first sub-batch, bounded by `BODY_PREFETCH_BATCH`
  and its credit ceiling): leaves with a cached body at any epoch read
  `LeafCounter` only, while up to `BODY_PREFETCH_BATCH` (and `max_round_legs`)
  leading cold leaves, whatever their size (their pages share the wave byte cap
  below), add first-page `LeafCenter..LeafEntries` scan legs to the same
  round trip as their `LeafCounter` reads. `LeafCounter` validation and
  `prepare_visit` still execute first in exact deterministic frontier order so
  fail-closed ordering and `SearchBudgetUsage` remain bit-identical to
  serialized loading; stale resident misses and multi-page leaves finish through
  the wave's lockstep rounds below. Roots, whose level is unknown before
  reading, read the `(Header, LeafCounter)` pair in the same batch (reusing the
  startup-prefetched root header on single-tree queries); entries proven
  internal read `Header` only.

Because every tree root named by `TreeManifest` is always `Ready` and every
non-root partition is reached via its parent `ChildEntry`, traversal is
completely state-blind and coalesces multi-tree roots into the ordinary
metadata/body batching path while preserving deterministic visit order.

Cache body misses load in waves of up to `BODY_PREFETCH_BATCH = 512` misses,
admitted by count alone. A wave reads its complete bodies in lockstep
`batch_scan_raw_validated` rounds across continuation pages under the wave byte
cap `C = min(BODY_PREFETCH_MAX_BYTES = 64 MiB, working_byte_limit)`, which
bounds bytes actually read and decoded rather than any estimate:

- **Raw bytes per round.** A round, and a batch of speculative first pages,
  starts at most `max_round_legs = max(1, 2C / MIN_LEG_PAGE_BYTES)` legs
  (`MIN_LEG_PAGE_BYTES = 64 KiB`; 2,048 under the default cap, above
  `BODY_PREFETCH_BATCH`); later legs stay unstarted. Each active leg pages an
  even share of `2C`, at least 64 KiB and at most `BODY_SCAN_LIMITS` (8,192
  items / 4 MiB), so a round reads at most `R = max(2C, 64 KiB)` plus one
  oversized first item per leg, and legs left unfinished get a larger share in
  the next round.
- **Decoded bytes per wave.** Leaf and internal body builders report the bytes
  they hold (by capacity) and fill (by length). They grow per page: a body read
  in one page is allocated exactly, multi-page growth is geometric (so each
  entry is copied O(1) times), and per-entry buffers never grow past the
  snapshot Header's entry count, which never sizes an allocation by itself. The
  wave loads its misses in request-order groups. A group is the longest
  request-order prefix of the queued misses, at most `max_round_legs`, whose
  projected decoded bytes fit `C`, always at least one. An internal body, cold
  or `ChildDelta` catch-up, is projected at its bound from its Header child
  count (exact but for worst-case dispersion storage). A leaf is projected at its filled bytes plus its remaining Header
  entry count times its filled bytes per decoded entry (or the figure carried
  from an earlier attempt, if larger), never below the bytes it holds; an
  unread leaf without a carried figure counts nothing until its first page is
  decoded. After the speculative pages are decoded and after every round, while
  any leg is unfinished, the group is re-checked against these projections.
  Legs past the longest fitting prefix are discarded, freeing their decoded
  state, and re-queued ahead of the rest, without their speculative page but
  with their figure, so their later group is sized without re-reading them. A
  wave thus holds at most `max(C, one partition)` decoded bytes entering any
  round and at most that plus one round's decoded growth `G` after it. `G` is
  the decoded form of the round's raw pages (about their size for vector-only
  entries; more for NULL numeric fields, whose one raw byte decodes to eight
  plus a null bit, and a leaf's partial final FastScan block) plus the
  geometric growth slack of the buffers it extends.

Only a group's first leg is never discarded and every group completes it, so a
discarded leg moves strictly forward in the queue and is read at most once
more than the legs ahead of it in its wave. With entry sizes uniform within
each leaf the carried figure is accurate and a leg is re-read at most once,
wasting only the pages it read before the check; entries that grow along
Record ID order can make a leaf's first pages underestimate it, and such a leg
can be discarded again.

Each group's completed bodies are validated against their snapshot Headers,
batch-installed into `PartitionCache`, and visited, interleaved with the wave's
cache hits, strictly in staged order before the next group is read. Grouping
changes only when bodies are read: visit order, budgets, results, and
truncation are identical to an uncapped load and to a warm cache.

The share's factor 2 lets a wave whose bodies total up to about `2C` complete in
one round without a re-check, at the price of one round's decoded growth above
`C`. Under the 64 MiB cap a full default-capacity (512-entry) leaf with Record
IDs up to 64 bytes and no fields (about 107, 157, or 257 KB raw at 768, 1,536,
or 3,072 dimensions) fits a leg's share at the default 196-leaf beam (about 669
KiB) and even in a 512-leg wave (256 KiB), so such waves load in one round. A
196-leg wave of them holds at most 48 MB decoded; a 512-leg 3,072-dimensional
wave holds about 126 MB. That last shape sits about 2% under a cliff: leaves a
few percent over the 512-leg share are all unfinished after round one with about
`2C` held, so the re-check keeps the prefix fitting `C` (about half the legs)
and discards the rest's first pages, and the wave takes four rounds and reads
about 1.5 times its bodies.

One search's transient body-loading bytes therefore peak at most at the sum of
the speculative first pages not yet consumed by their waves (`R`), one round's
raw pages (`R`), each plus one first item per leg, and the current wave's
decoded bodies (`max(C, one partition) + G`): `2R + max(C, one partition) + G`.
Under the defaults, for vector-only entries, that is about seven times the cap
(448 MiB), and typically far less. These transient bytes are not charged to
`routing_working_bytes`, which bounds retained traversal state (§8).

CPU work scheduling (`CoopBudget` yielding) is governed by
[Runtime ownership](runtime-operations.md#1-runtime-ownership).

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
  arena and storing a compact 16-byte entry indexing its leaf's provenance
  table (no per-entry allocation). `T` only decreases, so retained entries are
  re-filtered, and the arena and leaf table rewritten to the survivors,
  whenever the buffer reaches `1.25 * cap`; finalization re-filters and trims
  in place without rewriting the arena, hands survivors directly to exact
  reranking inside `SelectedCandidates`, copies only admitted record-cache
  keys out, and packs the `<= k` returned hit IDs into one contiguous `BytesMut`
  slab. Ties with `T` stay certified, so exact reranking breaks them by Record
  ID.
- **Cap and truncation**: at most `cap = min(M + 15 M scale, max(65_536, M))`
  candidates survive, where `scale = clamp(ceil(768 / D), 1, 8)` admits more
  candidates for low dimensions, whose statistical bounds scale as
  `1 / sqrt(D - 1)` and whose record vectors are cheaper. Trimming beyond the
  cap keeps the smallest `(optimistic bound, Record ID)` and sets
  `SearchBudgetExhaustion::exact_rerank_candidates` when a trimmed bound still
  reaches the final threshold. Working memory charges `1.25 * cap` pending
  entries with their leaf-table entries and twice their maximum-length Record
  IDs (the arena during a compaction rewrite) plus the larger of compaction's
  leaf-remap scratch and any heap uniqueness table.
- **Uniqueness**: duplicate Record IDs among the surviving candidates fail
  closed as `Corruption` via an O(N) open-addressed hash check; dropped IDs are
  not retained for whole-scan auditing
  ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Early-stopping exact reranking**: certified candidates are reranked in
  ascending `(optimistic bound, Record ID)` order and reranking stops at the
  first candidate whose optimistic bound exceeds the `k`-th exact ranking so
  far (a running max-heap of the `k` best), so the evaluated set depends only
  on bounds and exact rankings, never on cache state. Chunks of that order
  (the first `min(record_load_batch, max(5 * k, 32))`, later ones starting at
  `max(2 * k, 32)` and doubling up to `record_load_batch`) batch cache probes
  and backend reads: cached vectors are scored as the order reaches them
  (pairing consecutive cached hits in a two-way interleaved exact `f64` kernel
  whenever evaluating the first cannot lower the running `k`-th threshold past
  the second's optimistic bound, and prefetching only the leading 4 cache lines
  two candidates ahead), and a chunk's first cache miss reads, in one
  Record-ID-ordered batch, every remaining miss whose bound the current `k`-th
  ranking does not already exclude (that ranking only shrinks, so no other miss
  can be evaluated), so stopping never adds a round trip.
  `exact_rerank_candidates` counts the evaluated candidates.
- **Provenance & exact reranking (`exact_rerank_validated`)**: Certified
  candidates in `SelectedCandidates` retain only Record ID, optimistic bound,
  and an index into their leaf's `(tree_index, partition_key, cache_epoch)`
  provenance (`LeafRef`), never pinning leaf bodies or reading `RecordLocation`:
  1. Candidates batch-probe `PartitionCache::lookup_record_batch_into` by
     `(index_id, tree_id, partition_key, record_id)` validated against the
     leaf's `cache_epoch` (storing Record IDs `<= 16` bytes inline inside
     `RecordKey` with zero heap allocation or pointer chase); hits score via
     `ExactQuery::distance_cached` / `distance_pair_cached` over cached
     `CachedRecord` (`Arc<[f32]>` + precomputed exact eight-chain `f64` Cosine
     norm) with zero KV read. Every membership change, including a drain move or
     an in-place replacement, advances the leaf's epoch, so leaves in every
     state share the record cache.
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
     admitted validated `CachedRecord` entries (`dim` floats + exact Cosine `f64`
     norm computed in the same single pass; no payload or filter fields) via
     `install_admitted_record_batch`.

### 6.4 Intermediate topology

Traversal is completely state-blind: every tree's root named by `TreeManifest`
is `Ready`, and every non-root partition (including any `DrainingSplit` source
or `ReceivingSplit` target) is visited uniformly through
its single incoming `ChildEntry`. Physical bodies deduplicate by
`(TreeId, PartitionKey)` and charge once; two distinct incoming Child Entries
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

`Runtime` owns a byte-bounded `PartitionCache` split into independent typed
2-bit Clock tiers sharing one global `capacity_bytes` budget (`Internal + Leaf
+ Record + LeafCenter <= capacity_bytes`; zero disables all four tiers) —
1-shard `Internal`, 16-shard cache-line-aligned `Leaf`, 16-shard `Record` gated
by a lock-free two-generation Bloom doorkeeper, and 16-shard immutable
`LeafCenter` (per-tier ceiling `(capacity_bytes / 16).clamp(16 KiB, 16 MiB).min(capacity_bytes)`,
evicted on index drop) that also falls back to resident `LeafBody` centers so
foreground writes and split drains reuse immutable `LeafCenter`s without KV
reads while staying strictly within `partition_cache_bytes`. Two more 16-shard
Clock tiers hold tree directory metadata with their own budgets, which keep
their minimum even when `capacity_bytes == 0` because without them every keyed
operation pays an extra round trip; both are evicted on index drop:

- **Root hints**: advisory `(LogicalIndexId, TreeKey) -> (TreeId, root)`
  (`(capacity_bytes / 16).clamp(1 MiB, 64 MiB)`; about 80 bytes plus the Tree
  Key per entry, so the 64 MiB maximum keeps roughly 600K trees with 30-100
  byte keys warm). See [§4](#4-tree-key-enumeration) for how they are used.
- **Tree Key bindings**: exact `(LogicalIndexId, TreeId) -> TreeKey` copies of
  immutable `TreeReverse` values (`(capacity_bytes / 64).clamp(64 KiB, 4 MiB)`),
  used by maintenance to find a tree's root with one `TreeManifest` read. Each tier is backed by a dense `Vec` slot table with XXH3-64 intrusive buckets and
`swap_remove` eviction (zero sparse-arena fragmentation or ghost sets):

| `PartitionKind` | `level` label | Cached payload | Epoch validation / scope |
| --- | --- | --- | --- |
| `Leaf` | `"leaf"` | Columnar SoA `LeafBody` (packed IDs, decoded `LeafCenter`, sign codes and factor columns in 16-entry FastScan blocks, columnar `LeafColumns`), read in one range from the `LeafCenter` key through every Leaf Entry | Validated against the snapshot `LeafCounter` `cache_epoch`; body counts verified before install |
| `Internal` | `"internal"` | Shared `Arc<InternalBody>` (child keys, quantized `i8`/`u4` centroids, optional dispersions) | Validated against snapshot `(Header::cache_epoch, Header::child_digest)` and level-specific centroid format; supports O(delta) `ChildDelta` catch-up from the stale body a lookup returns and sharing with write routing and maintenance ([ADR 0023](../adr/0023-committed-internal-routing-cache.md)) |
| `Record` | `"record"` | Validated `CachedRecord` (`Arc<[f32]>` canonical vector of `dim` floats plus exact Cosine `f64` norm; no payload/fields) | Keyed by `(index_id, tree_id, pk, record_id)` (`<= 16 B` IDs stored inline without a heap allocation) + the leaf's `LeafCounter` `cache_epoch` |

Entries are immutable and never pinned. Eviction strictly prioritizes
`Record` -> `LeafCenter` -> `Leaf` -> `Internal` (`LeafCenter` stays within its
per-tier ceiling, reclaims `Record` and cold `LeafCenter`s before touching
`Leaf`, and never displaces `Internal`), reclaiming lower tiers
directly via per-tier atomic byte counters so full-`Internal` installs evict
inside the single `Internal` lock without scanning `Leaf`, `LeafCenter`, or
`Record` shards, and single large `Internal` bodies fit up to full
`capacity_bytes` without per-shard cap skew.
`Record` entries use only residual capacity remaining after `Internal`, `Leaf`,
and `LeafCenter`, bypass shard read locks when zero records are resident, and require a
second doorkeeper touch once capacity is full so 1-hit rerank churn never
displaces leaves or triggers 16-shard write-lock storms. `peek_leaf_batch`
peeks cached leaf bodies at any epoch without emitting lookup metrics (eagerly
bumping resident 2-bit Clock frequencies) so cold-leaf pipelining skips
speculative scans for resident leaves and `resolve_batch_with_peeked` reuses
epoch-matching peeked leaf bodies directly after metadata loading without a
second shard lookup (falling back to shard lookups on misses, epoch mismatches,
and `Internal` bodies while emitting exact `ktann.cache.lookup` metrics). Lookups take only shard read locks with saturating
2-bit atomic frequency counters (reporting older epochs lazily as `StaleMiss`
without a write lock, while newer epochs remain `Miss` for historical
snapshots). A `StaleMiss` on an internal body also returns that body for
`ChildDelta` catch-up; a stale leaf body is never returned. Each visit records
exactly one lookup. Batch APIs
lock each touched shard once per batch, drop evicted payloads outside locks,
and emit `ktann.cache.lookup` / `ktann.cache.install` outside locks. Concurrent
`Leaf` misses load independently; committed `InternalBody` misses (cold,
delta-expired, or `ChildDelta` catch-up) coalesce per
`(index, tree_id, partition, epoch)` via drop-safe singleflight when caching is
enabled (`capacity_bytes > 0` and `cache.is_some()`), completing all owned
leader flights before awaiting any follower (wait-for depth `<= 1`), transferring
leadership cleanly if a leader is cancelled or dropped, and never caching or
cross-propagating errors; items exceeding capacity are served without
installation; corruption is never cached.

### Internal bodies and `ChildDelta` catch-up

Internal body loading reuses the query's validated transaction and snapshot
Header. `Header::cache_epoch` and `Header::child_digest` govern cache reuse and
loading:

- **Exact cache hit (`cached.cache_epoch == snap.cache_epoch`)**:
  Skips `ChildDelta` and `ChildEntry` reads
  ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
- **Warm `ChildDelta` catch-up (`0 < snap_epoch - cached_epoch <= CHILD_DELTA_WINDOW` (see [Storage](storage.md#61-manifests-and-serving-values)) and `2 * (snap_epoch - cached_epoch) <= header.entry_count()`)**:
  The visit's single `PartitionCache` lookup (`resolve_batch_with_peeked` in
  search, `lookup_batch` in maintenance) returns the cached
  `Arc<InternalBody>` whenever its epoch is at or below the snapshot epoch. The
  reader scans `ChildDelta(P, cached_epoch + 1 ..= snap_epoch)` (bounded by the
  wave cap up to `4 MiB` per page), verifies exact contiguous epochs
  fail-closed, replays into net `(added, removed)` canceling add-then-delete
  pairs, consumes inline added `ChildEntry` projections directly in **1 RTT**
  (issuing `ChildEntry` `batch_get` only for net-added children carried by
  key-only fallback deltas), updates the homomorphic `child_digest`, and asserts
  `== header.child_digest` fail-closed (`Corruption` on mismatch), installing
  the updated `Arc<InternalBody>` at `snap_epoch`.
- **Cold load (or delta gap exceeding the catch-up window or half the live child count)**:
  Scans `ChildEntry`s in lockstep across the active wave, asserting exact count
  and `child_digest == header.child_digest` fail-closed.

`RuntimeConfig::routing_working_bytes` (default `512 MiB`) bounds one query's
retained traversal state independently of cache capacity, including frontier
queues and the candidate pool's worst case (rerank capacity × maximum Record ID
size, reserved once at the start of every traversal, filtered or not).
Exceeding it returns `LimitExceeded`.

## 9. Validation

- Property and golden tests cover `i8` leaf centers, `i8`/`u4` routing
  centroids and cross-level format enforcement, sign-code canonicality,
  unscreenable markers, FastScan bit-sum and block-bound kernel parity, bound coverage across metrics
  and extreme magnitudes, malformed inputs, ADR 0031
  routing bit-determinism, and exact `f64` rerank distances.
- Predicate tests verify NNF and columnar evaluation against a SQL
  three-valued oracle.
- Deterministic tests verify DNF planning, traversal ordering, filtered
  `EffectiveLeaves` wave floor/anti-starvation, all exhaustion flags, and
  intermediate topology traversal.
- Cache tests prove snapshot-epoch validation across `leaf`, `internal`, and
  leaf `record` levels, invalidation across upserts and
  deletes, cold-vs-warm parity, and fail-closed corruption handling.
- Benchmarks measure recall, latency, and budget usage on public and synthetic
  datasets without claiming an unsupported SLA.
