# Keep exact filter projections in Leaf Entries without leaf synopses

Each Leaf Entry projects the record's non-Tree-Key filter fields alongside its
Record ID and RaBitQ code so exact SQL three-valued filtering evaluates inside
leaf scans without loading Vector Records. Tree Key fields are omitted from Leaf
Entries because Tree Key values are owned by the enclosing tree's
`TreeManifest` and folded away per tree before leaf traversal.

Per-leaf synopses (`MinMax` and Bloom) are intentionally omitted:

- **Monotonic-field write conflicts**: Monotonic fields (`id`, timestamps,
  sequence numbers) expand a leaf's `MinMax` maximum on almost every insert;
  protecting the synopsis on expansion re-introduces hot-leaf write conflicts
  that [ADR 0032](0032-protect-structure-add-aggregates.md) eliminated. Distinct
  categorical inserts similarly expand Bloom bits on almost every write.
- **Weak pruning and cold-read overhead**: At leaf capacity `64/512`,
  uncorrelated non-Tree-Key range and equality filters rarely produce empty
  leaves, zero-match leaves still consume `visited_partitions` (so synopses never
  improve recall under tight visit budgets), and cold filtered scans pay extra
  synopsis point reads and follow-up RTTs without improving recall or latency.
- **Where coarse partitioning belongs**: Primary categorical and range
  partitioning belongs in Tree Keys, while selective non-Tree-Key filters rely
  on exact columnar `LeafColumns` evaluation and concave effective-leaf beam
  traversal.

See [Filtering](../design/filtering.md) for predicate compilation and Tree Key
planning, and [Search](../design/search.md#61-snapshot-and-traversal-order) for
filtered traversal.
