# Maintain topology through searchable incremental states

Status: Amended (2026-12-05). Persistent advisory `MaintenanceHint` keys
replace search-side maintenance rediscovery so search is strictly read-only.

## Amendment (2026-12-05)

- **Persistent index-scoped `MaintenanceHint` prefix (`KIND_MAINTENANCE_HINT = 0x07`)**:
  every actionable partition (oversized `Ready`, undersized non-root `Ready`,
  `Splitting`, `DrainingSplit`, `Merging`; never `ReceivingSplit`, whose
  draining source owns the hint) carries a tagless 0-byte `MaintenanceHint`
  key (`[Tree Key][Partition Key BE] -> b""`) maintained atomically in the same
  Foreground Mutation or topology transition that crosses the actionable
  boundary and deleted on source retirement.
- **Strictly read-only search**: search performs zero storage writes and never
  offers work to or locks the process-local Fixup queue, eliminating read/write
  and queue-mutex coupling.
- **Advisory recovery without durable queue or lease**: hints are scheduling
  pointers, never topology authority, durable work queues, or leases. When
  `maintenance_workers > 0`, opening, creating, or publishing an Active index,
  recovering from queue saturation, or unblocking a stalled merge triggers a
  bounded cursor-resuming scan of the hint prefix (`HINT_SCAN_PAGE_ITEMS = 64`,
  `HINT_SCAN_PAGE_BYTES = 64 KiB`). Deferred states (`stalled_timeout`) schedule
  one delayed wake (`retry_at`) for the remaining deferral interval rather than
  relying on search rediscovery, and workers sleep with zero polling once all
  tracked hints settle. Workers delete stale hints only after update-protecting
  partition authority keys and confirming the partition is absent or
  non-actionable. See
  [Maintenance Design](../design/maintenance.md#6-contention-and-recovery) and
  [Runtime Design](../design/runtime-operations.md#3-maintenance-scheduling).

KTANN grows from an empty searchable root and performs split and merge as bounded, idempotent transactions whose every committed intermediate state remains searchable; it has no bulk-build generation, durable work queue, global maintenance owner, or lease. Each Runtime has one bounded in-memory queue serving its indexes, deduplicates split/merge by index, tree, and partition, and drops overflow without blocking foreground work; workers retire after bounded retry exhaustion because later access can rediscover durable work. Foreground batches coalesce discoveries by partition and offer only committed Headers that can advance: threshold-crossing Ready partitions and durable split/merge sources. Healthy Ready partitions and ReceivingSplit targets are not admitted because they have no independent state-machine step. Actionable discoveries may be admitted whenever the Runtime has queue capacity; a key already pending or running occupies one deduplicated slot. Later relevant access can rediscover retired or dropped work.

Runtime construction is synchronous but requires a current Tokio multi-thread runtime, validates all process configuration, and immediately starts maintenance workers; an absent or incompatible runtime is InvalidArgument rather than a deferred first-use failure. Runtime and Index clones share one RuntimeInner, while workers retain only Weak references so they cannot keep the process resource alive after its final user handle. Explicit async shutdown is idempotent: it stops new admission, cancels queued maintenance, waits for admitted foreground completion guards and already-running short maintenance transactions, then awaits the backend's native-resource shutdown hook before releasing it; it does not wait for topology convergence. An admitted operation retains its real result; RuntimeClosed applies only to later calls. Durable intermediate states remain searchable for a later Runtime.

Searchability of intermediate topology follows exact incoming references rather than recursive split-family expansion. A non-root Splitting or Draining source and each installed ReceivingSplit target participate independently through their current parent Child Entries, even if adjacent-level maintenance moved them to different parents. ReceivingSplit searches like any partition at its level but cannot start maintenance; Merging likewise searches normally and has no enumerable target family. Adding a source's targets again would duplicate traversal and distort budgets.

Root split is the sole exception because its targets temporarily have no parent. While root is Splitting, search reads only its source body because targets are empty and unexposed. While root is Draining, the same-level frontier explicitly includes Partition Key 1 and both persisted targets, with each distinct body consuming visited-partition budget. Exact atomic moves ensure a record belongs to only one of those bodies. Within a query, `{Tree Key, Partition Key}` suppresses duplicate physical body reads and budget charges, but discovering the same non-root child through two different parent Child Entries is Corruption rather than a silently deduplicated topology.

The durable state machine has five variants: Ready, `Splitting { left, right }`, `ReceivingSplit { source }`, `DrainingSplit { left, right }`, and Merging. Partition State stores its variant, associated Partition Keys, and `started_at_unix_millis`, an unsigned 64-bit count of milliseconds since the Unix epoch. State transitions record their start time; entry moves within the same state preserve it. Final detach, target promotion, and root level changes occur in atomic completion transactions.

The Runtime samples system wall time and supplies Unix-epoch milliseconds to maintenance advances. A wall-clock sample before the epoch or outside the `u64` millisecond range is represented by zero, which denotes an unavailable timestamp. Tests pass explicit timestamp values to maintenance advances. Tokio monotonic time controls deadlines and retry backoff.

`stalled_timeout` is the minimum age of a persisted `Splitting`,
`DrainingSplit`, or `Merging` state before an independently rediscovered Fixup
may assist it. Its default is
`max(1 ms, 1 s * max_partition_entries / 128)`; overrides must be positive.
The worker checks `now - started >= timeout` in its existing authority read,
after process-local queue deduplication. Ready threshold crossings start
immediately. A progressing worker, including one yielded to the queue tail,
continues without an age delay. An unavailable timestamp permits recovery;
a known future timestamp defers recovery until the age threshold is met.
The timestamp measures time in the state, rather than time since the last
progress: this is an assistance threshold, not task expiry or a lease.
Later relevant access rediscovers deferred work; no timer schedules it.

State timestamps also provide diagnostic ages for `ktann.fixup.state_age`. An age sample is recorded when both timestamps are nonzero and the state started at or before the current time. The nonnegative millisecond difference is reported in seconds. The recovery age check and durable topology determine whether a newly admitted worker may advance a state.

Header separately stores one-based u32 level, exact count, and cache epoch. Leaves are level one, every internal Child Entry descends exactly one checked level, only root promotion increases root level, and a non-root partition's level is immutable. Search batch-reads State, Header, and Synopsis in one snapshot when needed. Mutation and maintenance update-protect only the State/Header values that decide whether their writes are legal; ordinary reads do not lock metadata merely to restate invariants. Missing required values or an incompatible level, body kind, or state combination is Corruption.
