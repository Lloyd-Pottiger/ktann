# Partition-local HNSW

Partition-local HNSW reduces the centroid-selection work within wide internal
partitions while retaining KTANN's tree as the storage and ownership structure.
Each internal partition with at least `GRAPH_MIN_NODES` (1,024) Child Entries
asynchronously builds and refreshes one snapshot-bound local HNSW graph over
its own Child Entries; smaller internal partitions persist no graph and route
via exact scan. The partition is the unit of graph loading and maintenance; no
global centroid graph must remain resident.

This document owns the graph algorithm, source binding, deterministic tombstone
bridging, decoupled asynchronous maintenance policy, and combined resource
bounds. Query traversal and cache behavior belong to [Search](search.md),
persistent codecs and `ChildDelta` epoch logs to [Storage](storage.md), unified
topology execution to [Maintenance](maintenance.md), and lifecycle operations
to [Bulk Build](bulk-build.md) and [Runtime and operations](runtime-operations.md).

## Model and configuration

The graph is a derived routing structure. Single-key Headers, Child Entries,
and record membership remain authoritative. A persisted graph is
bound to the exact sorted Child Entry snapshot (`base_keys`) captured at its
`Header::graph_epoch` (`0 < graph_epoch <= cache_epoch`); edges never cross
partition boundaries. Leaf partitions and non-graph indexes never persist graph
records (`graph_epoch == 0`, `graph_edits == 0`; stray graph keys are
`Corruption`).

In a Local Graph Index:

- **Bulk Build** persists an initial graph (`graph_epoch = 1`, `graph_edits = entry_count`)
  for every internal partition with `entry_count >= GRAPH_MIN_NODES` (1,024).
- **Online topology transitions** never synchronously rewrite persisted graphs.
  Internal partitions that cross `>= 1,024` online start at `graph_epoch = 0`
  (routing via exact scan until the async graph driver commits a graph);
  internal partitions with an existing graph (`graph_epoch > 0`) serve drifted
  snapshots deterministically via `ChildDelta` / `base_to_body` alignment until
  async rebuild or below-`1,024` async graph drop completes.
- **Pre-`Ready` target builds** construct graphs for eligible `ReceivingSplit`
  internal targets in independent single-partition transactions before
  `finalize_split` promotes them to `Ready`, avoiding post-promotion latency
  spikes.

[API configuration](api.md#4-immutable-and-runtime-configuration) owns immutable
graph parameters (`M`, `ef_construction`, seed) and partition capacities;
[Search](search.md#6-search-algorithm) owns query routing selection.

### Query leaf scoring

Cosine leaf queries use `-dot(q, centroid) + 0.1 * dispersion` throughout HNSW
navigation and Exact selection; foreground write routing never uses this
correction ([Search](search.md#1-vector-and-distance-semantics)). Geometric graph
construction depends only on centroid coordinates; `GraphDescriptor::binding`
binds `(index, tree, partition, M, ef_construction, seed, metric, dimension, graph_epoch, base_keys_digest)`
offline independently of centroid mutations or later base-key deletions.

### Foreground write routing

Foreground writes use HNSW for internal bodies with a persisted graph and at
least `GRAPH_MIN_NODES` nodes, and exact scoring otherwise (including stale
graphs awaiting an asynchronous drop), selected independently per body from its
snapshot Header. Both paths score Child Entries with the clustering/placement metric
(`L2` squared Euclidean distance for `L2` and `InnerProduct`, negated dot
product for `Cosine`, without leaf dispersion), retain the configured write
beam (`HNSW` uses `max(64, beam)` clamped to body size), and feed the same
deterministic candidate merge. Indexes without local graphs retain exact write
routing.

Cohere lifecycle measurements placed the write-routing crossover below `1,024`
nodes, so writes share the graph threshold. Policy changes require
fixed-rerank quality and write-lifecycle measurements across maintenance,
cache, and storage costs.

## Local graph algorithm

The graph core is a pure-Rust flat-CSR HNSW engine in
[`src/search/local_hnsw/graph.rs`](../../src/search/local_hnsw/graph.rs) with
zero `unsafe` code and zero C++ dependencies. Immutable topologies store
strictly ascending `base_keys: Box<[PartitionKey]>`, node levels, and strictly
ascending `u16` neighbor ordinals in contiguous flat boxed slices with no
per-node heap allocations or runtime locks, shared via `Arc<Graph>` and wrapped
with an immutable anchor `Arc<InternalBody>` plus lightweight catch-up overlay
in [`InternalGraphBody`](../../src/search/local_hnsw/body.rs). Zero-branch
specialized query and write scorers evaluate scalar `DistanceEval::distance`
backed by `MetricKernel::routing_distance_validated` and
`placement_distance_validated` ([ADR 0031](../adr/0031-intra-shard-bulk-refinement-and-fixed-f32-clustering.md)
eight-chain non-FMA `f32` with `f64` fallback), writing mapped
`(PartitionKey, f64)` candidates directly with fused top-k peek admission.

For `Metric::InnerProduct`, graph construction uses per-parent Local-$M_p$
norm-augmented Euclidean squared distance over the parent's in-memory Child
Entries:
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
  base ordinals follow `base_keys` in that order and distance ties resolve by
  Partition Key.
- `2 <= M <= 16` and `ef_construction >= M`; base-layer degree is at most `2*M`
  and upper-layer degree is at most `M` (neither exceeds `n - 1`), with
  canonical strictly ascending `u16` neighbor lists.
- Serial construction with an XXH3-derived seed (`seed`, `TreeKey`, owning
  `PartitionKey`) and a SplitMix64 stream produces deterministic output, capping
  levels at `floor(log_M(16386))` (`<= 3` for `M = 16`).
- Construction uses RNG heuristic neighbor selection, checks directed base-layer
  reachability from the entry point, and runs targeted `repair_reachability`
  when needed; repair never runs during query loading.
- `QueryWorkspace` scratch is query-private, lock-free, reusable across parent
  visits, and uses a dense `u64` visited bitmap (`ceil(n / 64)` words).

[`src/search/local_hnsw.rs`](../../src/search/local_hnsw.rs) owns input
validation, metric integration, and seed derivation, while
[`src/search/local_hnsw/codec.rs`](../../src/search/local_hnsw/codec.rs) defines
the canonical portable little-endian wire layout (header + embedded `base_keys`
+ levels + active adjacency lists) and zero-graph-allocation slice validator.

### Deterministic 1-hop tombstone bridging and hard-drift fallback

To guarantee cache-warmth determinism ([ADR 0010](../adr/0010-snapshot-validated-partition-cache.md),
[ADR 0011](../adr/0011-bounded-deterministic-approximate-search.md)), both warm
remote readers (`BaseInternalBody + Overlay` caught up via `ChildDelta`) and
cold readers (`base_to_body` alignment against a freshly scanned `InternalBody`)
execute the exact same snapshot-determined algorithm over live children:

1. **Snapshot-determined `Δ_hard` Exact fallback**: Let `n_base = graph.node_count()`,
   `deleted_base = n_base - live_base_count`, and `added_live = live_count - live_base_count`.
   If `beam >= live_count`, `live_base_count == 0`, or
   `added_live + deleted_base >= Δ_hard` where `Δ_hard = max(256, n_base / 8)`,
   both warm and cold readers deterministically score all live children in
   ascending `PartitionKey` order and return the exact top-`beam`.
2. **Tombstone-safe entry point resolution**: If `graph.entry_point` is
   tombstoned, a deterministic BFS along layer-0 adjacency lists in strictly
   ascending CSR order resolves the first live base ordinal `ep_live`, skipping
   upper-layer greedy descent when `ep_live != entry_point`.
3. **Never scoring tombstoned base nodes + 1-hop bridging**: During greedy
   upper-layer descent and layer-0 beam expansion, tombstoned base ordinals are
   **never** distance-evaluated. In layer-0 search, encountering a tombstoned
   neighbor `v` marks `v` visited once and bridges deterministically across
   `graph.neighbors_l0(v)` in strictly ascending CSR order, scoring live 1-hop
   neighbors directly (never cascading multi-hop through chains of tombstones).
4. **Deterministic `added` child scoring**: Every live child in the snapshot
   whose `PartitionKey` is not in `graph.base_keys` is scored in strictly
   ascending `PartitionKey` order and merged into the candidate heap under the
   same `(distance, PartitionKey)` tie-break.

## Persistence and snapshot binding

`GraphDescriptor` and `GraphChunk` records live under the owning
`(LogicalIndexId, TreeKey, PartitionKey)` prefix ([Storage](storage.md#5-logical-keyspace)).
The descriptor records node count (`1_024..=16_386`), payload length, and 16-byte
domain-separated XXH3-128 `binding` and `checksum` digests; it is written
atomically with the owning Header and does not repeat `Header::graph_epoch`,
which `binding` covers instead. Chunks encode the 16-byte compact header, `base_keys: [u64 LE; nodes]`
(stored inside the chunked payload rather than `GraphDescriptor` so `16,386 * 8 = 131 KB`
never exceeds the 100 KB single-value limit), levels, and active edges only
(Child Entries supply centroids). Each complete KV value is at most `100,000`
bytes (`99,995` payload bytes per full chunk) with contiguous chunk ordinals.

`GraphDescriptor::binding` covers `(index, tree, partition)`, graph construction
parameters (`M`, `ef_construction`, seed), metric and dimension, `graph_epoch`,
and `XXH3-128(base_keys)`. `Header::graph_epoch` is the sole persisted-graph
existence and version authority (`0` = no graph; monotonic `<= cache_epoch`);
publishing or dropping a graph updates `Header::graph_epoch` and
`Header::graph_edits` without bumping `Header::cache_epoch` or writing a
`ChildDelta`. Cold search loading, `ChildDelta` catch-up, and offline
verification boundaries are defined in [Search](search.md#graph-index-bodies-and-childdelta-catch-up)
and [Runtime verification](runtime-operations.md#6-verification).

## Initial construction

[Bulk Build](bulk-build.md) finalizes leaf membership and centroids across Coarse
Shards before building upper-tree internal partitions and their local HNSW
graphs directly from final in-memory `InternalBody` slices under the
`graph_memory_bytes` budget, setting `graph_epoch = 1` and `graph_edits = entry_count`
on eligible internal headers and writing serving graph records across fenced
writer lanes before `Active` publication.

## Query execution and cache

For a parent with `live_n` live children at level `L`, let
`B = beam_width(leaf_beam, L - 1)`. Search routes the parent through its local
graph only when `Header::graph_epoch > 0`, `live_n >= GRAPH_MIN_NODES`, and
`live_n >= 8 * max(B, ef_search)`; otherwise it runs exact scan over the
parent's children without reading `GraphDescriptor` or `GraphChunk` records
(a warm cached `InternalGraphBody` is scanned in place). The rule uses only
the request and the snapshot Header, so the choice is deterministic. A
graph-routed `InternalGraphBody` returns `min(live_n, B)` distinct live
children using `effective_ef = min(live_n, max(ef_search, B))` (or exact scan
under `Δ_hard`), without recomputing scores. Graph exploration consumes no logical
partition visits; selected child bodies consume visits when traversed.
Warm/cold inline vs blocking-pool execution uses `should_run_hnsw_inline`
([Runtime ownership](runtime-operations.md#1-runtime-ownership)).

`GRAPH_MIN_NODES = 1,024` follows end-to-end measurements on frozen Bulk Build
layouts (one root over `~120..13k` leaves, fixed rerank pool `125` at
`k = 100`, `ef_search = 64`). HNSW matched Exact recall at every size. On 768D
Cohere it cost more query CPU than Exact below `~600` children, saved at most
`~10%` from `~600..1,000` children and only at leaf beams `<= 64`, and saved
`5-30%` at low beams from `~1,300` children (`> 40%` from `~5k`); at beams
`>= 128` it saved nothing until `~2.5k` children. On 128D SIFT it saved nothing
below `~2.3k` children. Below the threshold a graph therefore adds build CPU,
KV writes, and cold-load reads without a query benefit at the default beam.

The query-side ratio `8` follows the same frozen-layout method with repeated
same-host runs: HNSW exploration of width `max(B, ef_search)` broke even with
Exact at about `8-10` children per unit of width on both 128D SIFT and 768D
Cohere, and cost `7-14%` more query CPU at `2.5-6` in three-level trees whose
level-2 parents hold `~1.3-1.5k` children at leaf beams `256-384`.

## Decoupled asynchronous graph maintenance

[`maintenance::graph`](../../src/maintenance/graph.rs) owns all online local
graph builds, drift rebuilds, and stale-graph drops ([ADR 0029](../adr/0029-asynchronous-local-graph-maintenance.md)):

- **Actionability & `MaintenanceHint`**: An internal `Ready` partition on a
  Local Graph Index is graph-actionable when:
  - `entry_count >= GRAPH_MIN_NODES` (1,024) and (`graph_epoch == 0` OR
    `child_edits.saturating_sub(graph_edits) >= graph_drift_soft(entry_count)`
    where `graph_drift_soft(n) = (n / 32).max(64)`), OR
  - `entry_count < GRAPH_MIN_NODES` and `graph_epoch > 0` (stale graph drop).
  Internal `DrainingSplit` sources retain their existing `graph_epoch` read-only
  during draining with zero graph rewrites.
- **Pre-`Ready` independent target builds**: When an internal `DrainingSplit`
  source reaches `entry_count == 0` on a Local Graph Index, before
  `finalize_split`, the split driver invokes `build_target_before_finalize` for
  each `ReceivingSplit` target (`left`, `right`) having
  `entry_count >= GRAPH_MIN_NODES && graph_epoch == 0`. Each target commits in
  its own independent single-partition write transaction (`<= 1.35 MB` typical,
  zero parent contention); crash recovery is exact because the source's
  `MaintenanceHint` stays present until `finalize_split` retires the source.
- **Livelock-free monotonic `graph_epoch` commit**:
  1. Load snapshot `(build_epoch = header.cache_epoch, build_edits = header.child_edits, InternalBody)`
     off-transaction (reusing `PartitionCache` and `ChildDelta` catch-up when
     warm) and build `GraphRecords` on the blocking pool.
  2. In a short single-partition write transaction locking `Manifest`, `Header`,
     and `GraphDescriptor`, require only monotonic
     `header.graph_epoch < build_epoch` (never `cache_epoch == build_epoch`!)
     and graph-eligible state/count, write `GraphDescriptor` and `GraphChunk`s,
     delete any trailing excess chunks (`new_chunks..old_chunks`), set
     `header.graph_epoch = build_epoch` and `header.graph_edits = build_edits`
     without bumping `cache_epoch` or writing a `ChildDelta`, and update
     `MaintenanceHint` via `stage_transition`.
  3. On `RetryableAbort`, the retry loop reuses the already-built `GraphRecords`
     in RAM with zero CPU redo.
  4. On known commit success, install the prepared `InternalGraphBody` into
     `PartitionCache` at the published `(build_epoch, build_edits)` snapshot.
- **Stale graph drop (`< 1,024` entries)**: Locks `Manifest`, `Header`, and
  `GraphDescriptor`, deletes `GraphDescriptor` and all `0..old_chunks`
  `GraphChunk`s, sets `graph_epoch = 0` and `graph_edits = 0` without bumping
  `cache_epoch` or writing a `ChildDelta`, and updates `MaintenanceHint`.

[Maintenance](maintenance.md#7-decoupled-asynchronous-local-graph-maintenance)
describes unified split/merge integration; [Storage](storage.md#61-manifests-and-serving-values)
owns internal Header and `ChildDelta` codecs.

## Resource admission and failures

Online topology transitions never synchronously publish graphs, so their
admission depends only on topology keys, never on graph bodies. Internal capacity stays bounded at
`<= 16,384` (`MAX_GRAPH_NODES = 16,386`) and internal minimum at `<= 128`.

The [compact encoding bound](../../src/search/local_hnsw/codec.rs) is
`16 + n * (8 + 1 + (h + 1) + 2 * (2*M + h*M))` bytes (`h = floor(log_M(16386))`),
peaking at `16 + 173*n` at `M = 16, h = 3`. Every async graph commit writes at
most one partition (`<= 2,834,794` bytes worst-case, `<= 29` chunks at `99,995`
payload bytes per chunk; typical `M = 16` graphs are `<= 1.35 MB`), fitting well
within backend transaction limits with zero multi-partition amplification.

Unified [`GraphMemoryModel`](../../src/search/local_hnsw.rs) is the single
source of truth for internal graph working-memory admission across
`warm_search`, `restore_bytes`, `cold_restore_for_live`, `build_or_update`,
`encode_bytes`, `build_and_encode`, and CSR-free `validate_only`, checked
against `routing_working_bytes` (or `VerifyOptions` memory limit).
[`GraphMaintenance`](../../src/runtime/graph_maintenance.rs) bounds concurrent
builds by maintenance-worker count, deduplicates per-partition local rebuilds
via a simple `HashSet` guard, and holds admission until blocking CPU work exits.
Operation control never weakens `M`, `ef_construction`, or query width to avoid
`LimitExceeded`.

## Verification and trade-offs

[`Index::verify`](runtime-operations.md#6-verification) audits internal
`child_digest`, `ChildDelta` window contiguity, offline `base_keys` graph
binding, and `base_keys + Σ added - Σ removed == live_keys` conservation
independently of `PartitionCache`; [Bulk Build](bulk-build.md#4-homomorphic-multiset-verification-and-publication)
verifies conservation digests before activation. Wider internal partitions
reduce upper-tree levels at the cost of larger `4*n*dimension`-byte centroid
bodies and async graph builds. Choose operating points from end-to-end recall,
latency, and resource measurements using the
[benchmark guide](../../benchmarks/README.md).
