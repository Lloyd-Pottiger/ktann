# Atomic single-transaction merges with bounded same-level routing

Every leaf and internal merge executes atomically in a single write transaction
(`Ready -> retired`) rather than adding a multi-step intermediate merge state.
Index configuration validation caps `min_leaf_partition_entries` and
`min_internal_partition_entries` against the index's worst-case schema byte
footprint so every eligible undersized partition fits within one transaction's
limits on all supported backends.

Before writing, a non-empty undersized non-root `Ready` source reads its entries
from a read snapshot and dynamically selects current same-level `Ready` targets
via bounded `O(log N)` cached top-`K` descent (falling back to a bounded
stop-on-first-`Ready` peer scan only when top-`K` candidates are non-`Ready`).
The write transaction verifies the source's unchanged `cache_epoch`, protects
each chosen target's structural `Header`, relocates all entries, removes the
source's incoming `ChildEntry`, and retires the source prefix via transactional
`clear_range` without leaving tombstones. Empty sources protect one legal
same-level `Ready` witness peer so concurrent retirements never leave a level
without a `Ready` partition.

If no `Ready` target exists, the source remains `Ready` and writable and
reports `Stalled`. Under concurrent churn, merges defer via `Contended` into a
bounded per-partition exponential cooldown (bypassed if the partition grows
above its split threshold), and contended internal merges narrow retries onto a
single nearest `Ready` peer to reduce lock contention. Level-1 leaf roots never
merge; single-child internal roots collapse atomically onto their sole `Ready`
child so shrinking trees do not retain permanent single-child levels. Limits,
routing widths, and cooldown intervals are defined in
[Maintenance](../design/maintenance.md#5-merge) and
[Storage](../design/storage.md#8-partition-deletion).
