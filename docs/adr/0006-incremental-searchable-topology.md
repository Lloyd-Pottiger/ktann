# Maintain topology through searchable incremental states

KTANN grows from an empty searchable root and performs splits through three
durable states (`Ready`, `ReceivingSplit`, `DrainingSplit`) stored inline
inside single-key `PartitionHeader` whose every committed intermediate state
remains searchable without a durable work queue, global maintenance owner, or
lease; merges and single-child internal root collapses execute in one atomic
transaction (`Ready -> retired`; [ADR 0008](0008-reselect-merge-targets.md)).
Searchability follows exact incoming `ChildEntry` references unconditionally
from the tree's `Ready` root (named by `TreeManifest`) rather than recursive
split-family expansion or root-split special cases.

Search is strictly read-only and never writes storage or touches the
process-local Fixup queue. Instead, actionable boundary crossings and
intermediate transitions atomically maintain lightweight advisory hash-sharded
`MaintenanceHint` keys; a dedicated single-owner `HintScanner` task seeds
pending work into the bounded FIFO `FixupQueue` (consumed by stateless worker
tasks) from bounded wraparound ring hint scans on index open, queue saturation,
or periodic sweep, and deletes stale hints only after update-protecting
`Header` (and `LeafCounter` for `Ready` leaves).

Externally rediscovered intermediate states use a clock-free
`(state, entry_count)` progress probe inside `HintScanner` governed by
`recovery_probe_interval` before admission (deferring active remote progress
with zero write locks via `HintScanner`'s single sleep loop rather than polling
or relying on wall clocks), while locally offered work enters `FixupQueue`
directly. See [Maintenance](../design/maintenance.md) and
[Runtime and operations](../design/runtime-operations.md#3-maintenance-scheduling).
