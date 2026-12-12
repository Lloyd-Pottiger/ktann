# Protect structure, update aggregates commutatively

Every insert used to read-modify-write its target leaf's single-key `Header`
to advance the exact count and cache epoch. Under concurrent online import on
FoundationDB, nearly every foreground abort came from two writers touching the
same leaf `Header`, so throughput collapsed with writer count even though the
writers never touched the same records. Maintenance hit the same key, so a
continuously written leaf also delayed its own split.

The backend contract therefore separates conflicts from writes: a commit aborts
only when another transaction changed a key it explicitly protected. Blind
puts and deletes never conflict, and a little-endian `Add` commutes with other
adds. FoundationDB maps protection to read-conflict ranges and adds to its
native `ADD`. RocksDB's native optimistic validation also aborts blind
write-write overlap, so its adapter runs on plain `rocksdb::DB` with an
in-memory read-your-writes overlay and validates protected keys against its own
bounded commit history, as Memory does.

Storage follows one rule: structure is protected, aggregates are commutative.

- A leaf's `Header` holds only structure (level, advisory parent, inline
  transition), which only Structure Maintenance changes. Its exact count and
  cache epoch live in a separate `LeafCounter` updated by one 128-bit
  little-endian add per batch. Every membership change advances the epoch, so
  an unchanged epoch still proves unchanged membership.
- Foreground writes protect what their outcome depends on: record existence,
  the target leaf's structural `Header`, and a `Synopsis` only when they
  expand it. Every transition that stops a leaf accepting writes rewrites or
  clears that `Header`; an ancestor split or merge that moves the leaf's
  incoming edge leaves the leaf reachable and does not abort the write. Two
  writers to one leaf conflict only on the same Record ID or a shared synopsis
  expansion.
- Exposure, `begin_merge`, and drain batches protect only structure. Atomic
  split and merge, which move a snapshot's exact entries, and completion,
  which needs an exact zero, additionally protect the source's counter.
- Writers no longer see exact counts, so concurrent writers can jointly push
  a leaf across a threshold without any of them observing it. Every count
  change whose writer does not protect the counter therefore also marks the
  leaf's Maintenance Hint, keeping the hint set a superset of the actionable
  partitions at every commit without a read. Transitions that rewrite a leaf's
  structure with its counter unprotected mark it the same way, because a
  cleanup may delete the hint between their read and commit. Hint scans confirm marked leaves
  against exact views in batches and delete stale hints only with the views
  protected. Split drains skip the marks: completion protects the source
  count every drain batch changes, so promotion sees the drained counts.

Split targets need no separate drain accounting: draining and foreground writes
add to the same counter and expand the same synopsis, so the former
`DrainHeader`/`DrainSynopsis` sidecars are gone. Internal partitions keep their
counts in a protected `Header`: their `ChildDelta` log needs a serial epoch per
membership commit, and internal membership changes only through maintenance.

Alternatives rejected: routing before the write snapshot or larger batches
reduced aborts only partially in emulation; sharded counters multiply reads on
every search; keeping drain sidecars preserves a second count authority that
the shared counter makes unnecessary.

Consequences: writers and maintenance read a leaf view as two adjacent keys in
one batch, while search reads only the counter of a leaf its parent's Child
Entry proves (a leaf's structure never affects a visit), keeping one point read
per leaf; each foreground batch writes
one empty hint key per touched leaf, and background scans confirm and clear
them; and the RocksDB adapter owns a bounded conflict history. Rejected for the
hint gap: protecting counters near a threshold (a burst of stale writers can
still leap past it) and a process-local post-commit recheck (lost on crash or
queue overflow). See
[Storage](../design/storage.md#1-backend-contract) and
[Maintenance](../design/maintenance.md#6-contention-and-recovery).
