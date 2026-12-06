# Expose bounded approximate search

Status: candidate retention and its outcome reporting below are superseded by
the global candidate pool described in [Search Design](../design/search.md#63-candidate-selection).
There is no per-leaf candidate quota or overlap-truncation flag in the current
API. Heap rejections and evictions report exact-rerank budget exhaustion. The
original decision below is retained as historical context; its other search
budget and snapshot contracts still apply.

Amendment (2026-11-06): the historical level-scaled top-B traversal statement is
superseded **for filtered Exact searches** by per-Tree-Key effective-leaf targets
and retained-branch continuation in Search Design section 6.1. Unfiltered and
explicit HNSW traversal keep top-B. Total visit budgets, deterministic ordering,
snapshot consistency and bounded approximate outcomes remain in force.

## Amendment (2026-12-05)

- **`exact_rerank_candidates` ceiling and exhaustion flag removed**:
  `SearchBudgets` and `SearchBudgetExhaustion` cover only the two
  caller-controlled dimensions (`scanned_tree_keys` and `visited_partitions`).
  Exact-rerank pool capacity is strictly engine-owned as
  `M = min(max(16, k + ceil(k / 4)), 65_536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`),
  and `SearchBudgetUsage::exact_rerank_candidates` reports actual reranked
  candidates observationally (identical cold vs warm).
- **Default visited-partition budget, `RoutingMode`, and `ef_search`**:
  `DEFAULT_VISITED_PARTITIONS` increases from `1,024` to `4,096` (hard cap
  `16,384`). `RoutingMode` has two unit variants (`Exact` and
  `PartitionLocalHnsw`) with no `Default` impl; leaving
  `SearchOptions::routing_mode` unset (`None`) selects automatic routing
  (`Exact` on graphless indexes, `PartitionLocalHnsw` on graph-enabled indexes).
  `SearchOptions::ef_search` is an independent optional positive HNSW expansion
  parameter defaulting to `64` when routing via `PartitionLocalHnsw` (rejected
  on graphless indexes and when paired with explicit `RoutingMode::Exact`).
- **Orthogonal filtered `EffectiveLeaves` and lazy HNSW fallback**: filtered vs
  unfiltered traversal policy is strictly orthogonal to `RoutingMode`. Every
  search with a residual leaf predicate uses `EffectiveLeaves` mode (under
  either `Exact` or `PartitionLocalHnsw`, whether selected automatically or
  explicitly, with default or custom `ef_search`), superseding the 2026-11-06
  exception for explicit HNSW traversal. Under `PartitionLocalHnsw` with
  `EffectiveLeaves`, internal partitions route via HNSW first
  (`effective_ef = min(n, max(ef_search, B))`), retaining each HNSW-routed
  parent (`HnswFallbackParent` with sorted `hnsw_emitted` child keys) and
  falling back lazily per parent to Exact SoA scan only when HNSW-selected
  leaves run dry before reaching `leaf_beam` effective leaves (or when
  anti-starvation triggers expansion), skipping same-parent emitted children
  while still failing closed on multi-parent DAG duplicates and corrupt
  persisted graphs.
- **`EffectiveLeaves` wave floor and anti-starvation**: filtered traversal
  (`Exact` and `PartitionLocalHnsw`) applies an adaptive refill wave floor
  `MIN_EFFECTIVE_LEAF_WAVE = 16` (clamped by `leaf_beam` and remaining visits)
  to prevent geometric wave collapse on moderate-selectivity filters, plus
  per-tree anti-starvation (`wasted_leaves_since_expand >= leaf_beam`) so deeper
  subtrees and root HNSW fallbacks do not starve behind distant leaves under
  one branch. See
  [Search Design §6.1](../design/search.md#61-snapshot-and-traversal-order),
  [§7](../design/search.md#7-search-budgets-and-response), and
  [Public API §5](../design/api.md#5-search-contract).

Search uses level-scaled beam traversal and one hard budget over scanned Tree Keys, visited partitions, and exact-rerank candidates; the requested k is only an upper bound. Traversal and tie-breaking are deterministic within one snapshot and codec. Production v1 uses the scalar f64 RaBitQ kernel so conservative interval bounds do not depend on an unaccounted CPU-selected f32/SIMD error. Budget exhaustion returns accumulated hits plus usage and exhaustion details, while deadline or cancellation is an error; hits contain only Record IDs and exact distances, deliberately avoiding fill guarantees, implicit payload reads, and cross-call snapshot sessions.

RaBitQ candidate retention is bounded in two stages. For a leaf with n eligible entries, `r=min(n,max(2*k,64))`; it retains the rough top r, adds interval-overlap entries whose lower bound does not exceed that leaf's r-th upper bound, and caps this intermediate set at `min(4*r, remaining request rerank budget)`, truncating by lower bound, estimated distance, then Record ID. The merged candidates use the global kth-smallest upper bound, or positive infinity when fewer than k candidates exist, are sorted by estimated distance and Record ID, truncated to remaining rerank budget, and only then batch-read for exact distance. Checked arithmetic rejects overflow. SearchOutcome reports `rabitq_overlap_truncated=true` if any leaf cap discarded a qualifying overlap; this makes the recall/resource trade-off visible while preventing wide error intervals from retaining every scanned entry in the candidate pool.

The owned SearchRequest contains query vector, `k` in `1..=65,536`, optional typed Predicate, and request SearchOptions. Optional nonzero Tree Key and partition budget overrides use Runtime defaults when absent and return InvalidArgument rather than clamp when above the fixed runtime hard caps. Exact-rerank sizing is engine-owned: checked arithmetic computes `max(64,k+ceil(k/4))`, bounded by the Runtime's exact-rerank ceiling and the fixed 65,536 hard cap. The 64-candidate floor matches the RaBitQ leaf rough-set floor and protects concentrated cosine and inner-product distributions. The effective ceiling must remain at least `k`. SearchOutcome is a non-exhaustive structure containing hits, typed usage counters, one exhaustion boolean per budget dimension, and the overlap-truncation flag.

Usage measures logical algorithm work, not backend RPC shape: Tree Keys actually decoded and checked from the directory; distinct `{Tree Key, Partition Key}` bodies logically visited, including cache hits; Leaf Entries read and considered under the exact predicate, including entries whose evaluation is skipped because the Synopsis proves AllMatch; and Vector Records actually read and exactly reranked. A budget dimension is exhausted only if eligible pending work is prevented by its depleted budget, not merely because natural completion lands exactly on the limit. Several dimensions may be exhausted together. Search stops starting work that consumes each exhausted dimension, finishes already-materialized permissible work, and returns deterministically ordered exact-distance/Record-ID hits.

Leaf Entry scans have no independent budget. Each admitted leaf is considered in full; beam and the partition budget control traversal breadth, while actual partition sizes determine scan work. The 64-bit Leaf Entry usage counter remains observational and has no exhaustion flag.
