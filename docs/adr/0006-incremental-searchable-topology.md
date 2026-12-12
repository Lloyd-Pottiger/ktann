# Maintain topology through searchable incremental states

KTANN grows from an empty searchable root and performs split and merge through
four durable states (`Ready`, `ReceivingSplit`, `DrainingSplit`, `Merging`)
stored inline inside single-key `PartitionHeader` whose every committed
intermediate state remains searchable without a durable work queue, global
maintenance owner, or lease. Searchability follows exact incoming `ChildEntry`
references unconditionally from the tree's `Ready` root (named by
`TreeManifest`) rather than recursive split-family expansion or root-split
special cases.

Search is strictly read-only and never writes storage or touches the
process-local Fixup queue. Instead, actionable boundary crossings and
intermediate transitions atomically maintain lightweight advisory hash-sharded
`MaintenanceHint` keys; workers seed pending work from bounded wraparound ring
hint scans on index open, queue saturation, or periodic sweep, and delete stale
hints only after update-protecting `Header`.

Externally rediscovered intermediate states use a clock-free
`(state, entry_count)` progress probe governed by
`recovery_probe_interval` before takeover (deferring active remote progress with
zero write locks via one single-owner wakeup timer rather than polling or
relying on wall clocks), while locally owned work continues immediately. See
[Maintenance](../design/maintenance.md) and
[Runtime and operations](../design/runtime-operations.md#3-maintenance-scheduling).
