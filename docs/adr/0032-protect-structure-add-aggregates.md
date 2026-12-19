# Protect structure, update aggregates commutatively

Read-modify-writing a target leaf's single-key `Header` on every insert to
advance its exact count and cache epoch causes nearly every concurrent online
write to the same leaf to conflict on FoundationDB, collapsing throughput with
writer count even when writers touch disjoint records and delaying maintenance
splits on continuously written leaves.

The backend contract therefore separates conflicts from writes: a commit aborts
only when another transaction changed a key it explicitly protected. Blind puts
and deletes never conflict, and a little-endian `Add` commutes with other adds.
FoundationDB maps protection to read-conflict ranges and adds to native `ADD`;
RocksDB and Memory validate protected keys and ranges against a bounded
in-process conflict history.

Storage follows one rule: **structure is protected, aggregates are commutative**.

- A leaf's `Header` holds only structure (written only by Structure
  Maintenance), while its exact count and cache epoch live in a separate
  `LeafCounter` updated by one commutative `Add` per batch. Two writers to one
  leaf therefore conflict only on the same Record ID's `RecordLocation`, and
  split targets need no separate drain accounting.
- Internal partitions keep their counts in a protected `Header` because their
  `ChildDelta` log requires a serial epoch per membership commit and internal
  membership changes only through maintenance.
- Because writers do not protect leaf counts, concurrent writers can jointly
  push a leaf across a threshold without observing it. Every unprotected leaf
  count change (and every leaf structure rewrite with an unprotected counter)
  therefore marks the leaf's advisory `MaintenanceHint`, keeping the hint set a
  superset of actionable partitions at every commit; background scans confirm
  views in batches and clear stale hints only with views protected.

Alternatives rejected: routing before the write snapshot or larger batches
reduced aborts only partially; sharded counters multiply reads on every search;
separate drain sidecars maintain a second count authority; protecting counters
near a threshold or using process-local post-commit rechecks leaves gaps under
bursts, crashes, or queue overflow.

Consequences: writers and maintenance read a leaf view as two point reads
(`Header` and `LeafCounter`) in one batch while search reads only `LeafCounter`
for leaves proven by a parent `ChildEntry`; each foreground count change writes
one empty hint key per touched leaf; and RocksDB owns a bounded conflict
history. Full key encodings, lock sets, and hint-cleanup rules live in
[Storage](../design/storage.md#1-backend-contract),
[Maintenance](../design/maintenance.md#6-contention-and-recovery), and
[Runtime operations](../design/runtime-operations.md#31-queue-and-worker-lifecycle).
