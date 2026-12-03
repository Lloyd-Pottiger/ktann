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
the persisted rotation. Internal centroids are full-f32 routing vectors. Query routing ranks a
partition's Child Entries by the f64 routing distance between the preprocessed
query and each persisted centroid: squared Euclidean distance for L2, negated
dot product for inner product, and negated dot product for cosine. For cosine
leaf selection, both Exact and HNSW query routing add `0.1 * sigma` to the
negated dot product. HNSW uses this score during navigation, not as a second
candidate rerank. `sigma = sqrt(clamp(1 - ||mean(unit members)||², 0, 1))` is
computed before normalizing a leaf centroid. Other metrics, internal partition
models, graph construction, and foreground write routing use the uncorrected
geometric distance. Exact record reranking is unchanged. Search beam width
remains caller-controlled; no workload-specific beam reduction is implicit.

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
zero and has geometric distance zero before the leaf correction. Distance ties resolve to the smaller
Partition Key. Scalar and batched routing share the deterministic f64 reduction in
[`VectorKernel`](../../src/search/numeric.rs). Exact reranking uses a separate
kernel over the unrotated original vector, accumulates in f64, and defines:

- L2 ranking: squared distance `sum((q_i - x_i)^2)`, with public SearchHit
  returning its Euclidean square root;
- inner product: `-sum(q_i * x_i)` so smaller remains better;
- cosine: `1 - dot(q, x)` after validating both norms are finite and nonzero.

Any non-finite result derived from caller input is `InvalidArgument`. Non-finite
or inconsistent decoded persistent numeric state is Corruption. Exact hits sort
by the ranking value above, then unsigned lexicographic Record ID bytes.

## 2. Absolute RaBitQ format

Each Leaf Entry stores an absolute, centroid-independent code. A fixed seeded
orthogonal Givens rotation is defined by the Persistent Format.
The storage design fixes its exact ChaCha8 permutation and three-round pair
protocol.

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
`x_hat_i = stored_scale * c_i`. Reconstruction error is then computed from a
deterministic 8-lane `f64` sum of squared residuals
`sse = sum((x_i - x_hat_i)^2)`, multiplied by the analytical safety factor
`(1 + 1e-9)` (covering deterministic 8-lane `f64` rounding error by more than
three orders of magnitude up to `MAX_DIMENSION = 16,384`), and stored via
`ceil_sqrt_f32(sse * (1 + 1e-9))` as the least finite `f32` whose square is not
below `sse * (1 + 1e-9)`. A zero vector has an all-zero header and zero code bytes.

The payload is a fixed `12 + dimension` bytes: a 12-byte little-endian header
(`scale: f32`, `code_norm_squared: u32`, `reconstruction_error_upper: f32`)
followed directly by `dimension` contiguous `i8` code bytes. Dimension comes
from the Manifest, so `LeafEntry` carries no redundant `u32` RaBitQ byte-length
prefix. Wrong length, any `-128` (`0x80`) code byte, inconsistent norm,
negative/non-finite metadata, or noncanonical zero is `Corruption`.

## 3. Conservative approximate intervals

Production scores each stored code with one exact integer dot. The rotated
query is quantized once per search: `L=min(32767, floor(i32::MAX/(127*n)))`,
`s=max(abs(q_i))/L` (or 1 for a zero query), and
`a_i=clamp(round(q_i/s),-L,L)`, stored as i16. These components and scale
are query scratch; the persistent vector codec and exact reranking are unchanged.
For signed `i8` stored components `c` in `[-127, 127]`, `S=sum(a_i*c_i)` is exact:
`n*L*127 <= i32::MAX`. The dimension-dependent limit uses the highest
i16 precision compatible with exact i32 accumulation, avoiding a wider dot
reduction. It uses one additional scratch byte per query dimension compared
with i8 screening. The dot estimate
is `D=(f64(S)*s)*code_scale`, with two f64 multiplications.

Query preparation computes an outward interval for every `q_i-s*a_i` using
directed multiplication and subtraction. Squaring the largest absolute endpoint,
summing upward and taking an upward square root gives `E_q >= ||q-s*a||`.
Let `Q >= ||q||` and `C >= code_scale*sqrt(sum(c_i*c_i))`. Cauchy–Schwarz
bounds query-quantization error by `E_q*C`. Also `||s*a|| <= Q+E_q`, so the
two final multiplications have rounding error at most
`2*f64::EPSILON*(Q+E_q)*C` (an upper bound on their gamma factor).
Thus the dot endpoints are `D ± (E_q + 2*f64::EPSILON*(Q+E_q))*C`,
computed outward. Finite f32 inputs and the public dimension limit keep the
nonzero scaled integer products within the normal f64 range.

For reconstruction `x_hat` and stored reconstruction-error bound `E_x`:

| Metric | rough distance | reconstruction-error radius |
| --- | --- | --- |
| Inner product | `-D` | `norm(q) E_x` |
| Cosine | `1-D` | `norm(q) E_x` |
| Squared L2 | `max(0, norm(q)^2 + norm(x_hat)^2 - 2D)` | `2 sqrt(d_upper) E_x + E_x^2` |

Directed norm and dot endpoints first bound distance to the reconstructed vector.
The reconstruction-error radius then expands those bounds to cover the original
vector; L2 lower endpoints clamp at zero. `d_upper` is the conservative upper
endpoint before adding reconstruction error. The rough score need not equal the
unquantized query/code dot; the interval accounts for both query and stored-vector
quantization. Final Search Hit distances still use original vectors.

### 3.1 Admission against the global rough-distance heap

Each eligible entry is scored once. A full heap rejects a rough score strictly
greater than its current worst rough score before constructing its interval.
Equality remains eligible for Record ID tie-breaking (and an identical Record
ID colliding with the full heap root fails closed as Corruption). Successful
admissions can only improve the cutoff; the next entry uses the updated value.
This admission rule is exactly the same rough-score top-budget policy as full
scoring and sorting, without a second dot, separate screening bound, or batch
scratch. Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
screened, rejected, and evicted entries are not retained for whole-scan
membership auditing.

## 4. Tree Key enumeration

[Filtering](filtering.md#4-conservative-tree-key-planning) derives exact Tree Key
sets or conservative directory ranges. For zero-Tree-Key indexes, search batches
`Manifest`, empty `TreeManifest`, and speculative root `Header` in one `batch_get`
while still validating the `Manifest` first. When planning yields exact complete
Tree Keys, enumeration fetches their `TreeManifest`s via point `get` or bounded
`batch_get`; otherwise it enumerates forward directory pages in canonical order,
counting every present decoded Tree Key against one global budget. At most the
budgeted eligible keys are materialized, per-tree predicate specialization folds
Tree Key fields away, and enumeration finishes before partition traversal. Empty
trees and their Tree Manifests remain until index drop.

## 5. Filter integration

[Filtering](filtering.md#5-partition-synopsis-classification) defines exact
eligibility and conservative synopsis classification. Search uses `NoMatch` to
prune leaves and admits only entries that make the complete predicate TRUE,
before RaBitQ candidate selection. All pruning and evaluation use the same
snapshot as traversal and reranking.

## 6. Search algorithm

### 6.1 Snapshot and traversal order

One consistent snapshot performs:

1. Active Manifest validation and request compilation;
2. bounded Tree Key enumeration;
3. deterministic level-scaled beam traversal of every eligible tree under one
   global partition budget;
4. synopsis pruning and exact leaf predicate evaluation;
5. bounded RaBitQ candidate selection;
6. original Vector Record batch loading and exact reranking;
7. deterministic top-k ordering and budget report construction.

A leaf whose Synopsis proves `NoMatch` consumes a partition visit but loads no
body and counts no Leaf Entries. Otherwise the complete loaded body is decoded
and validated, and every Leaf Entry is counted before exact predicate filtering
and RaBitQ scoring. Rejected entries consume no scoring work; predicate rejection
cannot hide malformed entries in a loaded body.

`SearchOptions::routing_mode` defaults to `None` (automatic policy): graphless
indexes resolve to `RoutingMode::Exact`; graph-enabled indexes resolve to
`RoutingMode::PartitionLocalHnsw { ef_search: 64 }` when traversal has no
residual leaf predicate (including pure Tree Key filters that specialize to
`MatchAll`), and to `RoutingMode::Exact` when a residual leaf predicate remains.
With a residual predicate and Exact routing (automatic or explicit), search uses
the leaf beam (default 384) as an effective-leaf target **per Tree Key**.
A leaf counts when at least one entry passes the exact predicate, before rough
candidate pruning. NoMatch and MayMatch with zero true entries consume visits
but no effective-leaf allowance. All trees share the existing partition budget.

Filtered Exact traversal retains unexpanded branches by level and Tree Key.
Each group keeps its nearest V candidates, where V is the total visit budget.
An omitted candidate has V nearer pending competitors in that same group, and
its parent already consumed a visit. Visiting it therefore cannot fit the query's
budget, even after later parents contribute or other trees consume visits. If
any tail is omitted, budget exhaustion is reached while funded competitors still
remain; omission cannot masquerade as natural exhaustion. This is a budget-derived
storage bound, not an independent recall/retention knob.
All parents in an admitted batch contribute before selection. It consumes the
deepest available candidates first, returning to pending upper branches when
more leaves are needed. Internal batch widths halve toward the root with minimum
one; leaf batches are limited to each tree's remaining effective allowance.
Completed trees cannot consume another tree's allowance. Ordinary root transition
beam bypass remains in force. Normal termination is only target completion,
retained-work exhaustion, or shared visit-budget exhaustion. Reaching a quality
target exactly on the visit cap is not budget truncation; pending mandatory split
targets still require funding. Bounded working-state admission can independently
return LimitExceeded. No fill-k, selectivity estimate, or convergence rule is used.

Without a predicate, traversal retains level-scaled top-B selection. Explicit
PartitionLocalHnsw also retains its existing policy: each parent contributes up
to the full next-level B, followed by per-tree/per-level top-B merging. HNSW's
bounded candidate set is not silently converted to Exact routing or claimed to
provide complete continuation. Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
`RoutingMode::Exact` on graph-enabled indexes (both explicit Exact and automatic
filtered Exact) routes directly over the partition's SoA Child Entries—reusing
warm cached `InternalGraph` projections without reading `GraphDescriptor` or
`GraphChunk` records or restoring flat-CSR HNSW topology; persisted graph
integrity is audited by `Index::verify` and `PartitionLocalHnsw` queries.
Indexes without graphs still reject `PartitionLocalHnsw` routing.

Ties remain distance, Tree Key ordinal, and Partition Key; candidates use Record
ID as their final tie-break. Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md),
incoming-edge uniqueness and cycle detection run fail-closed on partitions
actually selected and pushed into the active frontier (roots, injected
root-split targets, and promoted beam/continuation children) without scanning
unvisited siblings; whole-index DAG and parent-uniqueness auditing belongs to
`Index::verify`. All work shares one snapshot and candidate pool, with one final
exact rerank. This is bounded ANN search, not a promise of equal recall across
filters or of returning k hits.

### 6.2 Bounded IO and prefetching

Traversal batches snapshot Header reads for a funded prefix of up to 1024
non-root partitions, including leaves. Filtered leaf visits include their
Synopses in the same batch when a residual non-Tree-Key predicate remains (with
at most 2048 logical keys per request; pure-vector and Tree-Key-only schemas
persist no synopses and perform zero synopsis reads); adapters chunk requests
at their own point-read ceilings. Steady-state `Ready` leaves
require no further metadata reads; level-1 `ReceivingSplit` leaves in a batched
beam wave coalesce their `DrainHeader` (and `DrainSynopsis` when a residual
non-Tree-Key predicate is present) sidecar reads into a single follow-up `batch_get` per wave in the same
snapshot to derive exact combined entry counts (`header.entry_count +
drain.entry_count`), strictly monotonic cache-validation epochs
(`header.cache_epoch + drain.cache_epoch`), and conservative unioned Synopses.
Visits, body loads, candidate selection, and budget accounting retain their
original order. During multi-tree fan-out, traversal batches root `Header` (plus
speculative `Synopsis` when a tree's specialized filter is a residual
expression) for up to `min(remaining_roots, remaining_visits / 3)` roots per
request—guaranteed funded even if every earlier root is `DrainingSplit`—while
still visiting roots and any injected root-split targets in exact deterministic
order. Batching changes backend scheduling, not the selected partitions or
recall policy. Only `RoutingMode::PartitionLocalHnsw` restricts the prefetched
prefix to leaves and visits internal graph bodies serially (including when trees
of different heights share the frontier); `RoutingMode::Exact` batches non-root
internal headers and body scans identically on graph-enabled and graphless
indexes.

For `PartitionLocalHnsw` internal bodies, local candidate selection runs through
the runtime's admitted blocking pool (running small warm parents inline and
fusing cold restoration with HNSW search into one blocking task) without
transferring the query's observed-reference set across `spawn_blocking`. The
task checks operation control at bounded intervals; failure aborts the search,
and detached CPU work retains admission until it exits.

Within that funded prefix, traversal validates metadata and applies Synopsis
pruning before prefetching body pages. At most four first pages of cache misses
are read together, each under the existing 256-entry/1 MiB encoded scan limits
(including the backend's oversized-first-item rule). Cache hits do not scan.
Visits consume those pages in order and stream any continuation through one
body at a time; a complete body passes count validation before cache publication.
This bounds temporary prefetching independently of complete partition size.

Ordinary search cooperatively yields between scan pages and bounded CPU batches
(filtering, leaf scoring, exact internal routing, and reranking), including when
cache or Memory reads complete immediately. A small
first batch may finish inline; further visits and batches yield, so a wide beam
of small cached bodies also remains cooperative. Operation control is checked around yields; cancellation fails the whole query and cannot
publish an incomplete body. These scheduling boundaries do not truncate an
admitted leaf, change candidate order, or open another snapshot. They are internal
execution choices, not public budgets or a real-time cancellation guarantee.

### 6.3 Candidate selection

Every predicate-eligible entry of every visited leaf is scored. One global max
heap owns the exact-rerank capacity and retains at most that many entries, ordered by rough distance
and then unsigned Record ID bytes. There is no per-leaf quota. Before interval
exclusion and reranking, the pool checks that all `<= capacity` surviving
candidates have distinct Record IDs, failing closed with Corruption if a
duplicate naturally appears among survivors (or collides with the full heap
root). Intra-leaf uniqueness is already enforced by strictly monotonic scan
keys; per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), normal
search does not retain screened, rejected, or evicted Record IDs merely to
audit whole-index membership, which belongs to `Index::verify`. Next, the
retained pool's kth-smallest upper endpoint excludes candidates whose lower
endpoint is greater; with fewer than k candidates no interval exclusion is
applied. This bounded final pass avoids loading clearly noncompetitive vectors,
especially for small or selective queries. Rejected or evicted heap candidates
set exact-rerank budget exhaustion. This is an approximate ranking policy:
fixed-capacity retention does not guarantee exact top-k recall. The exact-rerank
stage loads every admitted candidate; it does not apply a second capacity limit.

Admitted candidates retain only their Record ID, rough score, and conservative
interval bounds; decoded leaf entry arrays, expanded RaBitQ codes, filter
projections, and `RecordLocation` values are never pinned across leaf visits.
Per [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), exact reranking
trusts atomically maintained projections and batch-reads only `LogicalKey::Record`
from the same snapshot (never adding `RecordLocation` reads or cross-projection
field comparisons). Each returned `VectorRecord` is stream-decoded into one
reusable vector buffer while validating its frame, embedded Record ID, canonical
vector components, and trailing filter fields fail-closed without materializing
filter values; missing records, embedded Record ID mismatches, and malformed
record bytes remain Corruption. Candidate heap storage, retained Record IDs, and
transient selection scratch are bounded by the exact-rerank capacity and charged
to routing working memory.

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

SearchOptions overrides nonzero bounds for Tree Keys and partitions within
hard caps, plus the leaf-level base beam width. Exact-rerank
sizing is owned by search: checked arithmetic computes
`max(64,k+ceil(k/4))` and bounds it by the
Runtime's exact-rerank ceiling. Defaults are process-local and benchmark-tunable.
One successful response reports usage and each dimension that prevented
pending work.

The API deliberately has no `complete` boolean: ANN search is approximate even
when no logical budget is exhausted. It also has no quality score or
continuation token. Callers needing more traversal work may resubmit with
higher Tree Key or partition budgets, or a wider beam. Exact-rerank
sizing changes only with `k` or the engine policy. RaBitQ estimate distances
likewise stay internal: there is deliberately no estimate-only response mode or
skip-rerank switch. Focused selection tests protect the candidate policy, while
search reports exact-rerank usage, exhaustion, and stage latency.

## 8. Partition cache

The Runtime shares byte-bounded caches of decoded internal and leaf search data.
Foreground preparation also reuses committed internal bodies before staging
internal changes, under the same snapshot/epoch rules
([ADR 0023](../adr/0023-committed-internal-routing-cache.md)). Graph-aware
maintenance may seed complete immutable internal graph bodies after known
successful commit. General write routing after staged changes and leaf mutation
do not fill this cache.
A key contains Logical Index ID, canonical Tree Key, Partition Key, and kind.
Every entry contains Header cache epoch. Search reads the Header from its own
snapshot and may reuse cached data only when epoch and kind match; otherwise it
loads and decodes the partition from that snapshot.

Leaf bodies retain validated contiguous `i8` RaBitQ codes directly (zero
bit-unpacking overhead) and numeric headers. Complete body counts are validated before cache publication.
Cached Record IDs own their bytes; cache accounting charges shared allocations
once at their body owner, in addition to entry-owned data and the body envelope.
Scoring uses the integer dot and conservative intervals above.

Entries are immutable and never pinned. Cache hits share a read lock and update
only a saturating atomic frequency counter; saturated hits do not write the
counter. Installation and eviction take the write lock. Stale cleanup rechecks
the epoch after acquiring that lock so it cannot evict a concurrent equal or
newer fill. Metrics and stale-body destruction run outside the lock.
Concurrent misses may duplicate work and race to publish an equal or newer epoch;
there is no waiter/cancellation state. Cache insertion may be skipped when an
item exceeds capacity. All body kinds share the Runtime's byte capacity;
the eviction policy is an internal
benchmark-driven detail, not a persistent or public compatibility contract.
Corruption is never cached.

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

On a miss, the reader scans complete Child Entries and contiguous graph chunks
from that same transaction, then restores the persisted flat-CSR graph. It never
builds a graph or changes its seed, construction parameters, adjacency or query
distances. A graph internal body owns its Child Entries, immutable flat-CSR
graph, source binding, and numeric kernel together. An internal cache entry may
contain ordinary SoA projections or the complete graph body. Both foreground
exact write routing and `RoutingMode::Exact` query routing reuse SoA
projections from either representation. When projections were populated first,
the graph reader upgrades that same-epoch body after loading and validating the
persisted graph. A late same-epoch projections-only fill cannot downgrade a
complete graph body; a newer epoch may replace it normally.
Cold reads retain unpublished entries and chunks until restoration succeeds,
then publish one complete shared body. Older snapshots cannot replace newer cached
epochs. Eviction does not invalidate handles still held by queries.

`RuntimeConfig::routing_working_bytes` (default 256 MiB) bounds one query's retained
routing state as well as graph work, independently of cache capacity.
Before adding a parent's children, admission includes selected-edge reference
hash growth, active and unified pending frontier capacities, tree counters,
query inputs and retained candidate state. Before candidate admission from a
filtered-Exact leaf, it conservatively bounds candidate-pool growth up to the
exact-rerank capacity and retained Record IDs, without pinning decoded leaf
bodies. This is not a process RSS limit or an ordinary body-read buffer limit;
body decoding/prefetch retain their existing codec and batch bounds. Exceeding
the byte ceiling fails explicitly with LimitExceeded.

For graph bodies, before loading entries or
chunks, the reader admits checked bounds for the complete body, kernel creation,
chunk and assembly buffers, CSR validation/restoration, private query scratch,
and candidate output. The caller reserves other retained query state, including
global candidate merging and frontier-admitted identities. Warm hits charge only
resident body, query workspace, and output overhead without cold decode scratch.
Zero/insufficient cache capacity disables retention, not graph use; work
exceeding the routing ceiling returns LimitExceeded.

Each parent handle is consumed before loading the next. Restore and query work
run on the blocking pool (with tiny warm parents executed inline and cold
restore + search fused into one blocking task), retain foreground admission
through actual task exit, and honor cancellation/deadlines. Scratch is private
to each query and reused across internal visits; flat-CSR graphs are immutable
and shared. Snapshot expiry propagates to complete-query retry; neither graph
reads nor CPU restoration open a new transaction. Traversal passes its
already-read snapshot Header into the reader, avoiding a duplicate Header read.
`PartitionLocalHnsw` internal bodies are consumed serially while leaf visits
retain bounded metadata/body prefetch; `RoutingMode::Exact` consumes internal
SoA projections directly (reusing warm `InternalGraph` bodies) without reading
graph records, while `PartitionLocalHnsw` corruption never triggers a routing
fallback. Incoming-edge uniqueness and cycle detection run fail-closed on
frontier-admitted children; unvisited multi-parent DAG edges and persisted graph
consistency are audited offline by `Index::verify`. Retained routing state,
query inputs, and any leaf candidates retained by shallower trees are charged
before admitting the next internal parent. Graph exploration consumes no logical
partition visits; each visited child body consumes its ordinary visit.

## 9. Validation

- Golden and property tests cover signed-code encoding, error rounding,
  conservative intervals, zero vectors, malformed payloads, and exact distance.
- Predicate properties compare compiled evaluation and synopsis truth sets with
  a simple SQL three-valued oracle over boundary values and NULLs.
- Deterministic tests cover Tree Key range widening, scan budgets, traversal
  ordering, every exhaustion dimension, and intermediate
  topology traversal.
- Cache histories prove snapshot epoch validation and safe concurrent fills
  without asserting a particular eviction algorithm.
- Recall and performance benchmarks compare brute force on fixed public and
  synthetic distributions and report all budget use; they establish baselines,
  not an unsupported SLA.
