# Partition-local HNSW

Partition-local HNSW reduces the centroid-selection work within wide internal
partitions while retaining KTANN's tree as the storage and ownership structure.
Each internal partition with at least `GRAPH_MIN_NODES` (64) Child Entries has
one snapshot-bound graph over its own Child Entries; smaller internal
partitions persist no graph and route via exact scan. The partition is the unit
of graph loading and maintenance; no global centroid graph must remain resident.

This document owns the graph algorithm, source binding, update policy and
combined resource bounds. Traversal and cache behavior belong to
[Search](search.md), atomic publication to [Storage](storage.md), topology
execution to [Maintenance](maintenance.md), and lifecycle operations to
[Bulk Build](bulk-build.md) and [Runtime and operations](runtime-operations.md).

## Model and configuration

The graph is a derived routing structure. Headers, Child Entries, Partition
Centroids and record membership remain authoritative. A valid graph contains
exactly one node per Child Entry in its owning partition. Edges never cross
partition boundaries. Leaf partitions and internal partitions with fewer than
`GRAPH_MIN_NODES` (64) Child Entries have no graph records; stray graph keys on
those partitions are `Corruption`. Internal partitions with at least 64 Child
Entries in every searchable topology state have exactly one snapshot-bound
graph.

A graph's validity depends on agreement with its Child Entries, including legal
non-Ready topology states. [API configuration](api.md#4-immutable-and-runtime-configuration)
owns immutable graph parameters and capacities; [search](search.md#6-search-algorithm)
owns per-query routing selection. Graph indexes support ordinary creation, Bulk
Build, and online writes. Bulk Build refinement runs before initial graph
construction.

### Query leaf scoring

Cosine leaf queries use `-dot(q, centroid) + 0.1 * dispersion` throughout HNSW
navigation and Exact selection. The immutable scalar travels with each Child
Entry and its partition-cache epoch. Geometric graph construction and its source
identity depend only on centroid coordinates; the snapshot binding includes the
parent epoch.
Foreground write routing never uses the query correction. See [Search](search.md)
for the training statistic and quality scope.

### Foreground write routing

Foreground writes use exact scoring for internal bodies with fewer than 1024
nodes and HNSW for bodies with at least 1024 nodes. Both exact and HNSW write
routing score each Child Entry with the clustering/placement metric
(`L2` squared Euclidean distance for `L2` and `InnerProduct`, negated dot
product for `Cosine`, with no leaf dispersion correction) so online writes land
in the same Euclidean norm-shell regions trained by Bulk Build and online
splits while preserving cross-parent score comparability. The snapshot Header
count selects the path independently for each body. Both selectors retain the
configured write beam and feed the same deterministic global candidate merge;
HNSW uses `max(64, beam)` search effort bounded by the body size. Indexes
without local graphs retain exact write routing. Public query routing and
budgets are independent.

Cohere lifecycle measurements found exact scoring cheaper for small bodies, while
mature topology benefited from graph traversal. The 1024-node threshold is a
conservative policy above the measured crossover, not a universal optimum or
persisted configuration. [PR #226](https://github.com/Lloyd-Pottiger/ktann/pull/226)
records the measurement scope and limits. Approximate routing can choose a
different leaf, so policy changes require fixed-budget quality and write-lifecycle
measurements covering maintenance, cache and storage costs.

## Local graph algorithm

The graph core is a pure-Rust flat-CSR HNSW engine inside
[`src/search/local_hnsw/graph.rs`](../../src/search/local_hnsw/graph.rs) with
zero `unsafe` code and zero C++ dependencies. Immutable topologies store node
levels and strictly ascending `u16` neighbor ordinals in contiguous flat boxed
slices with no per-node heap allocations and no runtime locks, borrowed directly
by incremental updates and shared via `Arc<Graph>` without cloning. `InternalGraphBody` wraps the
partition's columnar SoA projections in shared `Arc<InternalBody>` (shared
across `Internal -> InternalGraph` cache upgrades and maintenance transition
sources without deep-cloning centroids). Zero-branch specialized query and write scorers evaluate scalar
`DistanceEval::distance` backed by `MetricKernel::routing_distance_validated` /
`placement_distance_validated` (scalar `distance_validated` in `numeric.rs`,
using [ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md)'s
bit-deterministic fixed eight-chain non-FMA `f32` reduction with `f64` fallback
— no 4-way distance batching), writing mapped `(PartitionKey, f64)` candidates
directly with fused top-k peek admission. This preserves KTANN's numeric range,
metric semantics, cross-ISA bit-determinism, and cross-parent score
comparability without copying vectors or recomputing returned candidate
distances.

For `Metric::InnerProduct`, graph construction and incremental updates use
per-parent Local-$M_p$ norm-augmented Euclidean squared distance over the
parent's in-memory Child Entries:
`M_p = max_i ||c_i||_2` in `f64`,
`z_i = sqrt(max(0.0, (M_p - ||c_i||_2) * (M_p + ||c_i||_2)))`, and
`d_aug^2(a, b) = ||c_a - c_b||^2 + (z_a - z_b)^2`.
Lifting every child onto the radius-`M_p` upper hemisphere puts all centroids
on the convex hull, preventing `-dot` hub pruning and interior norm-shell
shadowing without persisting `M_p` or changing the on-disk format. Because
`||(q, 0) - (c_i, z_i)||^2 = ||q||^2 + M_p^2 - 2 * dot(q, c_i)` is strictly
rank-identical to `-dot(q, c_i)`, query-time HNSW navigation continues scoring
`-dot(q, c_i)` directly with zero extra stored bytes.

The algorithm has the following constraints:

- Child Entries are in strictly increasing Partition Key order. Dense `u16`
  ordinals follow that order; distance ties use Partition Key order.
- `2 <= M <= 16` and `ef_construction >= M`. Base-layer degree is at most `2*M`,
  upper-layer degree at most `M`, and neither exceeds `n - 1`. Every adjacency
  list is canonicalized in strictly ascending `u16` ordinal order.
- Serial construction and an XXH3-derived seed from the configured seed, Tree
  Key and owning Partition Key produce deterministic output. Level sampling uses
  a fixed SplitMix64 integer random stream and caps levels at
  `floor(log_M(16386))` (`<= 3` for `M = 16`). The cap also bounds serialization
  and restoration allocations.
- Relative Neighborhood Graph (RNG) heuristic neighbor selection, incremental
  insertion, physical node retention/refresh (using `O(n)` linear merges in
  `apply_graph_update`), and scalar layer-0 beam search (with `check()` strided
  every 64 nodes and entry fallback when upper-layer descent lands in a smaller
  component) all run in pure Rust with cooperative cancellation checkpoints.
  Construction and maintenance check directed base-layer reachability from the
  entry point; if needed, targeted `repair_reachability` links only unreachable
  components without rewriting already-reachable subgraphs or exceeding degree
  bounds. Repair happens during preparation, never during query loading.
- The flat-CSR graph retains topology only. Query `Workspace` scratch is
  separate, lock-free, reusable across parent visits (including across batch
  write queries), and sized directly for `(n, effective_ef)` without per-push
  byte-throttled micro-accounting; concurrent queries use separate workspaces.
- Visited membership uses a dense `u64` bitmap (`ceil(n / 64)` words) cleared
  between walks.

The [core implementation](../../src/search/local_hnsw.rs) owns input validation,
metric integration and seed derivation, while the
[compact stream codec](../../src/search/local_hnsw/codec.rs) defines the
canonical portable little-endian wire layout and zero-graph-allocation slice
validator.

## Persistence and snapshot binding

Graph Descriptor and Graph Chunk records live under the owning
`(Logical Index ID, Tree Key, Partition Key)` prefix. The descriptor records the
node count (`64..=16_386`), source
epoch, payload size, and 16-byte domain-separated XXH3-128 source binding and
payload checksum digests. Chunks contain canonical little-endian active-edges-only
topology with local `u16` ordinals and no reserved-slot padding; they contain no
independent centroid projections. The query's Child Entries supply the vectors.

The source binding covers the owning index/tree/partition, graph construction
parameters, metric and dimension, canonical child identities and centroid bytes,
and the Header's level, count and cache epoch. The Header epoch is the sole
body-version authority. A body change advances it and publishes the corresponding
graph in the same transaction. State-only transitions preserve the epoch and graph
bytes when the body is unchanged.

The [graph value codec](../../src/storage/values/graph.rs) defines KV envelopes
and canonical chunk sizes. The
[persistence integration](../../src/search/local_hnsw/persistence.rs) defines
domain-separated XXH3-128 source hashing, graph validation, and encoding. Each
complete graph value is at most 100,000 bytes (99,995 payload bytes per full
chunk). Chunk ordinals are contiguous; complete-range reads detect extra chunks
as well as missing ones. Only active edges are serialized, cutting persisted
graph payloads roughly in half compared to fixed-slot encodings.

Cold search loading pipelines `ChildEntry` and `GraphChunk` raw range scans
concurrently via `batch_scan_raw_validated` (2 RTTs instead of 3) before
restoring the persisted CSR topology (`restore_graph_from_bytes`). Under
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), cold search load
enforces descriptor envelope checks (epoch, node count, exact byte length,
configured `M`), payload XXH3-128 checksum, and all structural CSR invariants fail-closed (header sizes, reserved bytes,
exact edge counts, levels, entry point, degree limits, strictly ascending
in-bounds loop-free edge targets, upper-layer target level membership, and
`< beam` search validation for panic-free execution), while
deferring the 50 MiB centroid `identity()` hash and full layer-0 reachability
DFS to offline `Index::verify` and maintenance transitions (`validate_encoded`,
`restore_graph_admitted`, `admit_cached_validation`). Loading performs no construction,
repair, or distance computation.

Missing mandatory graph records (for internal partitions with `>= 64` entries)
or malformed/mismatched persisted data are `Corruption` for `PartitionLocalHnsw`
queries (both unfiltered and filtered, automatic or explicit) and
`Index::verify`; corruption never falls back to Exact routing. Per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), explicit
`RoutingMode::Exact` routes directly over SoA Child Entries—reusing cached
`InternalGraph` projections (`Arc<InternalBody>`) on warm hits without reading
`GraphDescriptor` or `GraphChunk` records or restoring CSR topology; filtered
`EffectiveLeaves` queries under `RoutingMode::PartitionLocalHnsw` (automatic or
explicit, with default or custom `ef_search`) route via HNSW first and fall back
lazily per parent to Exact over the already-held `Arc<InternalBody>` only when
valid HNSW leaves run dry before reaching `leaf_beam` (or when anti-starvation
triggers expansion). Internal partitions with fewer than `GRAPH_MIN_NODES` (64)
entries must have neither a descriptor nor chunks and route via exact scan;
stray graph keys on those partitions are `Corruption`.

## Initial construction

[Bulk Build](bulk-build.md) finalizes leaf membership and centroids across Coarse
Shards before constructing upper-tree internal partitions and their local HNSW
graphs directly from the final in-memory `InternalBody` projections. No membership or
centroid edits follow graph construction. Serving graph descriptors and chunks
are loaded under writer-lane fences and verified via internal conservation
digests (plus opt-in pre-activation frozen backend validation when enabled)
before atomic `Active` publication.

## Query execution and cache

For a parent with `n` children at level `L`, let
`B = beam_width(leaf_beam, L - 1)`. Local HNSW returns `min(n, B)` distinct children,
using `effective_ef = min(n, max(ef_search, B))`. It returns the kernel's scores
without recomputation. When `B >= n`, selection is exhaustive; the persisted graph
still must be valid. Graph exploration deduplicates ordinals without consuming
logical partition visits; selected child bodies consume visits when traversed.

Warm pure-Rust HNSW search and write routing evaluate `should_run_hnsw_inline`
using actual HNSW distance work (`min(n, max(ef_search, beam) * m) * dim * queries`)
against `INLINE_GRAPH_MAX_FLOATS` (`8 * 1024 * 1024` floats): typical 1M-scale
warm serving queries run inline on the Tokio worker without `spawn_blocking`
hops, while larger warm searches and fused cold restore + search offload to the
blocking pool. Foreground write routing uses `placement_distance_validated` and
reuses one `QueryWorkspace` across batch queries.

[Search traversal](search.md#61-snapshot-and-traversal-order) owns the shared
snapshot, global candidate merge, selected-edge uniqueness checks and budget
charging. [Graph index bodies](search.md#graph-index-bodies) owns graph loading,
snapshot-Header epoch validation on cache hits (reading `GraphDescriptor` only
on cache misses and projections-only upgrades per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)), epoch-based reuse
and working-set admission. Cache warmth does not guarantee detection of
out-of-band corruption without an epoch change.

## Local graph transitions

[`storage::graph_transitions`](../../src/storage/graph_transitions.rs) prepares
replacements from shared `Arc<InternalBody>` source projections and exact
proposed Headers and `InternalBody` edits. Absent, empty, and below-threshold
(`< GRAPH_MIN_NODES`) bodies are
valid creation sources; crossing `GRAPH_MIN_NODES` upward builds and publishes a
new graph, while dropping below `GRAPH_MIN_NODES` validates the existing graph
and deletes its descriptor and chunks atomically. When the planning snapshot's
Header epoch and `GraphDescriptor` binding match an already-validated cached
`InternalGraphBody`, private preparation borrows that validated flat-CSR
topology directly (reusing its `Arc<Graph>` on unchanged-topology epoch updates)
without cloning or rescanning persisted chunks. Uncached existing
graph bytes are validated even when the target removes the graph, so deletion
cannot hide corruption.

Topology maintenance changes child sets without changing surviving centroids:

- Insertion preserves every old child and centroid, inserts new nodes into the
  mutable flat graph, and freezes back to canonical child ordinals. For
  `Metric::InnerProduct`, if any newly inserted child has `||c||_2 > old M_p`,
  preparation falls back cleanly to a full single-parent `build_graph` at the
  new `M_p`; otherwise it runs incremental insertion under the existing `M_p`
  augmented L2 geometry.
- Pure deletion requires a strict subset with unchanged surviving centroids. It
  physically removes deleted nodes, compacts ordinals, refreshes surviving
  neighborhoods incident to removed nodes, and repairs directed reachability
  if needed. Surviving levels are retained and a highest-level entry is
  selected.
- An unchanged body preserves topology; a result below `GRAPH_MIN_NODES` (64)
  removes graph records.
- Creation, threshold upward crossing, and root level conversion build a
  complete graph for the resulting internal body when its count is at least
  `GRAPH_MIN_NODES`.

Mixed child replacement and surviving centroid changes are unsupported.
Ordinary leaf membership changes do not refresh parent centroids or rebuild
parent graphs. CSR nodes have no persistent tombstones or slot directory.

[Graph-aware maintenance](maintenance.md#7-graph-aware-topology) owns participant
discovery, split/merge ordering, body ownership and stale-plan rediscovery.
[Storage operations](storage.md#7-typed-atomic-operations) owns source fencing,
target-Header validation and atomic graph/topology publication.
[ADR 0029](../adr/0029-atomic-local-graph-updates.md) records why graph replacements
share that transaction.

## Resource admission and failures

The atomic design constrains graph size, not just individual KV values. Internal
capacity is at most 16,384, internal minimum occupancy at most 128, and a transition
can temporarily hold two entries above its split threshold. Split exposure waits
for ancestors to make room instead of exceeding this allowance. Together with
the degree and level caps, these bounds limit a source/receiver graph rewrite;
raising them requires revisiting the joint publication bound.

Graph-aware internal drains target one receiver per transaction. Storage batch
publication checks all participants against one 900,000-byte authority envelope
for topology and graph non-payload changes and protected reads, including obsolete
tail deletes, before applying graph payloads. Payloads remain subject to the
backend's complete transaction admission and native commit limits. FoundationDB
counts conflict ranges as well as mutation bytes; fitting each chunk under the
value limit is insufficient.

The [compact encoding bound](../../src/search/local_hnsw/codec.rs) is
`16 + n * (1 + (h + 1) + 2 * (2*M + h*M))` bytes, where
`h = floor(log_M(16386))`. Across the supported `2 <= M <= 16`, the maximum is
`16 + 165*n` at `M=16`, `h=3`. A split drain keeps the source/receiver combined
count at most 16,386. A merge drain can combine a source below minimum occupancy
(at most 127 nodes) and a receiver up to 16,386 nodes. The latter bounds both
replacement streams by `2*16 + (127 + 16386)*165 = 2,724,677` compact payload
bytes. At 99,995 payload bytes per complete 100,000-byte chunk value this uses
at most 29 chunks across both streams (at most 1 chunk for the source and 28 for
the receiver). Graph metadata and obsolete tail deletes remain inside the shared
authority envelope.

The [backend transaction contract](storage.md#2-transaction-sizing-and-retry) owns
affected-data accounting. These bounds admit supported transitions; they do not
make an arbitrary topology plan or wider keyspace fit.

Unified [`GraphMemoryModel`](../../src/search/local_hnsw.rs) is the single
source of truth for internal partition graph working-memory admission, checked
at coarse lifecycle boundaries (`warm_search`, `cold_preflight`, `restore_bytes`,
`cold_restore`, `build_or_update`, `encode_bytes`, `build_and_encode`, and
CSR-free `validate_only`) instead of
per-allocation micro-accounting or byte-throttled workspace growth. Persistent
`Graph::peak_bytes` is omitted, while `build_graph` continues reporting peak
construction memory to `ktann.routing.native_build_peak_bytes`. Construction,
restoration, and update preparation admit their full working set: source and
proposed `Arc<InternalBody>` projections, per-parent `InnerProduct`
norm-augmentation scratch (`8 * n` bytes), flat-CSR graph and scratch,
validation, encoding buffers, and retained results for other affected
partitions. Search charges `warm_search` or `cold_restore` alongside query-wide
frontier and candidate tracking. An evicted but still referenced body remains
part of the query's working set. Cache capacity alone therefore does not bound
routing memory, and these charged-byte bounds are not process RSS bounds.

[`GraphMaintenance`](../../src/runtime/graph_maintenance.rs) bounds graph
preparations and holds admission until blocking CPU work actually exits, even if
its async waiter is dropped. Runtime workers also bound waiting plans. Low-level
callers must reuse an admission owner and bound their concurrent drivers.
The [maintenance ownership protocol](maintenance.md#7-graph-aware-topology)
serializes only overlapping graph bodies; independent bodies remain concurrent.
Split draining also owns the sibling whose Header guides balancing. The lock
registry retains weak references, so it does not grow with historical partition
count. Cancellation retains body ownership until detached blocking work exits;
storage source fencing remains the write authority across runtimes.

Operation control is checked within validation, graph work and serialization;
limits never reduce `M`, construction ef or requested query width to obtain success.

[Operation control and errors](api.md#6-operation-control-and-errors) owns error
classification. Finite graph bounds constrain work but do not promise a latency
SLA for every accepted configuration.

## Verification and trade-offs

[Public verification](runtime-operations.md#6-verification) audits graph/source
agreement independently of the search cache and ordinary membership/topology
checks. [Bulk publication](bulk-build.md#4-homomorphic-multiset-verification-and-publication)
enforces internal conservation digests (and opt-in frozen byte verification)
rather than relying on offline verification alone.

Wider internal partitions can reduce upper-tree routing work but increase graph
loading, cache eviction and update units. A parent's centroid payload alone is
`4*n*dimension` bytes, before graph and query scratch. A global graph could avoid
parent-by-parent selection, but would create a
different residency and maintenance unit; it is outside this
design.

Choose operating points from end-to-end recall, latency and resource measurements,
not local graph speed alone. The [benchmark guide](../../benchmarks/README.md)
owns experiment commands, fixed-rerank comparison methods and measurement limits.
