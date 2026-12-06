# Maintain topology through searchable incremental states

KTANN grows from an empty searchable root and performs split and merge through
five durable states (`Ready`, `Splitting`, `ReceivingSplit`, `DrainingSplit`,
`Merging`) whose every committed intermediate state remains searchable without a
durable work queue, global maintenance owner, or lease. Searchability follows
exact incoming `ChildEntry` references (plus the root's persisted targets
during root `DrainingSplit`) rather than recursive split-family expansion.

Search is strictly read-only and never writes storage or touches the
process-local Fixup queue. Instead, actionable boundary crossings and
intermediate transitions atomically maintain lightweight advisory
`MaintenanceHint` keys; workers seed pending work from bounded hint scans on
index open, queue saturation, or merge unblocking, and delete stale hints only
after update-protecting partition authority keys.

Independently rediscovered intermediate states wait for `stalled_timeout`
before assistance (scheduling one delayed wake for deferred hints rather than
polling), while progressing workers continue immediately. See
[Maintenance](../design/maintenance.md) and
[Runtime and operations](../design/runtime-operations.md#3-maintenance-scheduling).
