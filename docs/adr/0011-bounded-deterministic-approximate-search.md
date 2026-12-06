# Expose bounded approximate search

Search runs deterministically over one consistent backend snapshot with
caller-bounded `scanned_tree_keys` and `visited_partitions` budgets, an
engine-sized exact-rerank candidate pool (`SearchBudgetUsage::exact_rerank_candidates`
is observational), and uncapped per-admitted-leaf entry counts. Traversal policy
is orthogonal to `RoutingMode` (`Exact` vs `PartitionLocalHnsw`): unfiltered
searches use level-scaled top-B beams, while searches with a residual leaf
predicate use per-Tree-Key `EffectiveLeaves` targeting (with lazy per-parent
HNSW-to-Exact fallback when HNSW leaves run dry).

Responses report exact `f64` distances for returned hits, usage counters, and
exhaustion flags without claiming global top-k completeness, quality scores, or
continuation tokens. See [Public API](../design/api.md#5-search-contract) and
[Search](../design/search.md#6-search-algorithm).
