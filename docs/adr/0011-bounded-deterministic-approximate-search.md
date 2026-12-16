# Expose bounded approximate search

Search runs deterministically over one consistent backend snapshot with
caller-bounded `scanned_tree_keys` and `visited_partitions` budgets, an
engine-sized exact-rerank candidate pool (`SearchBudgetUsage::exact_rerank_candidates`
is observational), and uncapped per-admitted-leaf entry counts. Unfiltered
searches use level-scaled top-B beams, while searches with a residual leaf
predicate use `EffectiveLeaves` targeting, scoring internal partitions directly
over quantized `i8`/`u4` child centroids. Both beams span every enumerated Tree Key
as one forest, so leaf work is independent of how many Tree Keys a filter
selects.

Responses report exact `f64` distances for returned hits, usage counters, and
exhaustion flags without claiming global top-k completeness, quality scores, or
continuation tokens. See [Public API](../design/api.md#5-search-contract) and
[Search](../design/search.md#6-search-algorithm).
