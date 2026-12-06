# Partition-local HNSW

Partition-local HNSW reduces the centroid-selection work within wide internal
partitions while retaining KTANN's tree as the storage and ownership structure.
Each internal partition with at least `GRAPH_MIN_NODES` (64) Child Entries has
one snapshot-bound graph over its own Child Entries; smaller internal
partitions persist no graph and route via exact scan. The partition is the unit
of graph loading and maintenance; no global centroid graph must remain resident.

This document owns the graph algorithm, source binding, update policy, and
combined resource bounds. Query traversal and cache behavior belong to
[Search](search.md), atomic publication to [Storage](storage.md), topology
execution to [Maintenance](maintenance.md), and lifecycle operations to
[Bulk Build](bulk-build.md) and [Runtime and operations](runtime-operations.md).

## Model and configuration

The graph is a derived routing structure. Headers, Child Entries, Partition
Centroids, and record membership remain authoritative. A valid graph contains
exactly one node per Child Entry in its owning partition; edges never cross
partition boundaries. Leaf partitions and internal partitions with fewer than
`GRAPH_MIN_NODES` (64) Child Entries have no graph records (stray graph keys are
`Corruption`). Internal partitions with at least 64 Child Entries in every
searchable topology state have exactly one snapshot-bound graph.

[API configuration](api.md#4-immutable-and-runtime-configuration) owns immutable
graph parameters (`M`, `ef_construction`, seed) and partition capacities;
[Search](search.md#6-search-algorithm) owns query routing selection. Graph
indexes support Bulk Build (constructing graphs after Stage 3 leaf refinement)
and online updates.

### Query leaf scoring

Cosine leaf queries use `-dot(q, centroid) + 0.1 * dispersion` throughout HNSW
navigation and Exact selection; foreground write routing never uses this
correction ([Search](search.md#1-vector-and-distance-semantics)). Geometric graph
construction and source identity depend only on centroid coordinates and parent
epoch.

### Foreground write routing

Foreground writes use exact scoring for internal bodies with fewer than `1,024`
nodes and HNSW for bodies with at least `1,024` nodes, selected independently per
body from its snapshot Header count. Both paths score Child Entries with the
clustering/placement metric (`L2` squared Euclidean distance for `L2` and
`InnerProduct`, negated dot product for `Cosine`, without leaf dispersion),
retain the configured write beam (`HNSW` uses `max(64, beam)` clamped to body
size), and feed the same deterministic candidate merge. Indexes without local
graphs retain exact write routing.

Cohere lifecycle measurements established the `1,024`-node threshold as a
conservative policy above the measured exact-vs-HNSW crossover. Policy changes
require fixed-rerank quality and write-lifecycle measurements across
maintenance, cache, and storage costs.

## Local graph algorithm

The graph core is a pure-Rust flat-CSR HNSW engine in
[`src/search/local_hnsw/graph.rs`](../../src/search/local_hnsw/graph.rs) with
zero `unsafe` code and zero C++ dependencies. Immutable topologies store node
levels and strictly ascending `u16` neighbor ordinals in contiguous flat boxed
slices with no per-node heap allocations or runtime locks, shared via
`Arc<Graph>` and wrapped with shared `Arc<InternalBody>` SoA projections in
`InternalGraphBody`. Zero-branch specialized query and write scorers evaluate
scalar `DistanceEval::distance` backed by `MetricKernel::routing_distance_validated`
and `placement_distance_validated` ([ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md)
eight-chain non-FMA `f32` with `f64` fallback), writing mapped
`(PartitionKey, f64)` candidates directly with fused top-k peek admission.

For `Metric::InnerProduct`, graph construction and incremental updates use
per-parent Local-$M_p$ norm-augmented Euclidean squared distance over the
parent's in-memory Child Entries:
`M_p = max_i ||c_i||_2` in `f64`,
`z_i = sqrt(max(0.0, (M_p - ||c_i||_2) * (M_p + ||c_i||_2)))`, and
`d_aug^2(a, b) = ||c_a - c_b||^2 + (z_a - z_b)^2`.
Lifting every child onto the radius-`M_p` upper hemisphere puts all centroids on
the convex hull, preventing `-dot` hub pruning and interior norm-shell shadowing
without persisting `M_p`. Because `||(q, 0) - (c_i, z_i)||^2` is strictly
rank-identical to `-dot(q, c_i)`, query-time HNSW navigation scores `-dot(q, c_i)`
directly with zero extra stored bytes.

Algorithmic invariants:

- Child Entries are ordered by strictly increasing Partition Key; dense `u16`
  ordinals follow that order and distance ties resolve by Partition Key.
- `2 <= M <= 16` and `ef_construction >= M`; base-layer degree is at most `2*M`
  and upper-layer degree is at most `M` (neither exceeds `n - 1`), with
  canonical strictly ascending `u16` neighbor lists.
- Serial construction with an XXH3-derived seed (`seed`, `TreeKey`, owning
  `PartitionKey`) and a SplitMix64 stream produces deterministic output, capping
  levels at `floor(log_M(16386))` (`<= 3` for `M = 16`).
- RNG heuristic neighbor selection, incremental insertion, physical node
  retention/refresh (`O(n)` linear merges in `apply_graph_update`), and scalar
  layer-0 beam search (with `check()` cancellation strided every 64 nodes and
  entry fallback) run in pure Rust. Construction and maintenance check directed
  base-layer reachability from the entry point and run targeted
  `repair_reachability` when needed; repair never runs during query loading.
- `QueryWorkspace` scratch is query-private, lock-free, reusable across parent
  visits, and uses a dense `u64` visited bitmap (`ceil(n / 64)` words).

[`src/search/local_hnsw.rs`](../../src/search/local_hnsw.rs) owns input
validation, metric integration, and seed derivation, while
[`src/search/local_hnsw/codec.rs`](../../src/search/local_hnsw/codec.rs) defines
the canonical portable little-endian wire layout and zero-graph-allocation slice
validator.

## Persistence and snapshot binding

`GraphDescriptor` and `GraphChunk` records live under the owning
`(LogicalIndexId, TreeKey, PartitionKey)` prefix ([Storage](storage.md#5-logical-keyspace)).
The descriptor records node count (`64..=16_386`), source `Header::cache_epoch`,
payload length, and 16-byte domain-separated XXH3-128 source binding and payload
checksum digests; chunks encode active-edges-only topology with no centroid
copies (Child Entries supply vectors). Each complete KV value is at most
`100,000` bytes (`99,995` payload bytes per full chunk) with contiguous chunk
ordinals.

Source binding covers `(index, tree, partition)`, graph construction parameters,
metric and dimension, canonical child identities and centroid bytes, and Header
level, count, and `cache_epoch`. Header epoch is the sole body-version
authority; state-only transitions preserve epoch and graph bytes. Cold search
loading and hot-vs-offline graph validation boundaries are defined in
[Search](search.md#graph-index-bodies) and
[Runtime verification](runtime-operations.md#6-verification).

## Initial construction

[Bulk Build](bulk-build.md) finalizes leaf membership and centroids across Coarse
Shards before building upper-tree internal partitions and their local HNSW
graphs directly from final in-memory `InternalBody` slices under the
`graph_memory_bytes` budget, writing serving graph records across fenced
writer lanes before `Active` publication.

## Query execution and cache

For a parent with `n` children at level `L`, let `B = beam_width(leaf_beam, L - 1)`.
Local HNSW returns `min(n, B)` distinct children using
`effective_ef = min(n, max(ef_search, B))` and the kernel's scores without
recomputation (selection is exhaustive when `B >= n`, though the persisted graph
still must be valid). Graph exploration consumes no logical partition visits;
selected child bodies consume visits when traversed. Warm/cold inline vs
blocking-pool execution uses `should_run_hnsw_inline`
([Runtime ownership](runtime-operations.md#1-runtime-ownership)).

## Local graph transitions

[`storage::graph_transitions`](../../src/storage/graph_transitions.rs) prepares
replacements privately from shared `Arc<InternalBody>` projections and exact
proposed Headers and edits:

- **Creation / upward threshold crossing**: Absent, empty, and `< 64`-entry
  bodies build and publish a complete graph upon reaching `>= GRAPH_MIN_NODES`.
- **Downward threshold crossing (`< 64`)**: Validates existing uncached graph
  bytes fail-closed, then deletes descriptor and chunks atomically.
- **Insertion**: Preserves old nodes/levels, inserts new children incrementally,
  and compacts ordinals; for `Metric::InnerProduct`, if any newly inserted
  child exceeds `old M_p`, falls back cleanly to a full single-parent
  `build_graph` at the new `M_p`.
- **Pure deletion**: Strict subset with unchanged centroids physically removes
  deleted nodes, compacts ordinals, refreshes incident neighborhoods, and
  repairs directed reachability if needed (retaining surviving levels).
- **Unchanged body**: Preserves topology (`Arc<Graph>` reused on epoch updates).

When a planning snapshot's Header epoch and `GraphDescriptor` binding match an
already-validated cached `InternalGraphBody`, preparation borrows its flat-CSR
topology without rescanning chunks. Mixed child replacement and surviving
centroid changes are unsupported; ordinary leaf membership changes do not update
parent graphs.

[Maintenance](maintenance.md#7-graph-aware-topology) owns participant discovery
and locking; [Storage](storage.md#7-typed-atomic-operations) owns source fencing
and atomic publication ([ADR 0029](../adr/0029-atomic-local-graph-updates.md)).

## Resource admission and failures

Atomic graph publication constrains topology limits: internal capacity
`<= 16,384`, internal minimum `<= 128`, and at most two transient entries above
the split threshold (split exposure waits for parent headroom). Internal drains
move one receiver per transaction. Storage batch publication validates all
participants against one `900,000`-byte non-payload authority envelope before
applying graph payloads, and payloads still pass the backend's admission and
native commit limits.

The [compact encoding bound](../../src/search/local_hnsw/codec.rs) is
`16 + n * (1 + (h + 1) + 2 * (2*M + h*M))` bytes (`h = floor(log_M(16386))`),
peaking at `16 + 165*n` at `M = 16, h = 3`. A split drain bounds combined count
at `<= 16,386`, and a merge drain bounds source `<= 127` plus receiver
`<= 16,386` — capping combined compact replacement streams at
`2*16 + (127 + 16386)*165 = 2,724,677` bytes (`<= 29` chunks at `99,995`
payload bytes per chunk: at most 1 for source and 28 for receiver).

Unified [`GraphMemoryModel`](../../src/search/local_hnsw.rs) is the single
source of truth for internal graph working-memory admission across
`warm_search`, `cold_preflight`, `restore_bytes`, `cold_restore`,
`build_or_update`, `encode_bytes`, `build_and_encode`, and CSR-free
`validate_only`, checked against `routing_working_bytes` (or
`VerifyOptions` memory limit). [`GraphMaintenance`](../../src/runtime/graph_maintenance.rs)
bounds maintenance preparations by worker count, serializes only overlapping
`PartitionKey`-ordered body guards, and holds admission until blocking CPU work
exits. Operation control never weakens `M`, `ef_construction`, or query width to
avoid `LimitExceeded`.

## Verification and trade-offs

[`Index::verify`](runtime-operations.md#6-verification) audits graph/source
agreement independently of `PartitionCache`; [Bulk Build](bulk-build.md#4-homomorphic-multiset-verification-and-publication)
verifies conservation digests before activation. Wider internal partitions
reduce upper-tree levels at the cost of larger `4*n*dimension`-byte centroid
bodies and graph update units. Choose operating points from end-to-end
recall, latency, and resource measurements using the
[benchmark guide](../../benchmarks/README.md).
