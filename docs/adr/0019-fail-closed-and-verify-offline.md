# Fail closed and verify invariants outside hot paths

Normal reads and writes trust atomically maintained projections instead of
adding cross-projection reads or whole-index scans to hot paths. Any malformed
encoding or invariant mismatch they naturally encounter fails closed as
`Corruption`, never skipped or repaired.

Foreground membership writes read only each record's `RecordLocation` and
overwrite or delete the other projections blind. Re-reading the multi-KiB
record and the source leaf view to re-check them would cost every upsert and
delete an extra FoundationDB round trip and cold-storage reads. The accepted
consequence is that pre-existing corruption, such as an orphan
`RecordLocation`, can drift a leaf count; the design bounds the damage rather
than paying for prevention: a retirement at zero count probes for a remaining
entry and fails closed instead of clearing live data, and a count driven below
zero makes every later read of that leaf fail closed until the index is
repaired. Search traversal and write routing likewise defer tree-wide audits
such as unique parent ownership.

Verification is therefore a separate, bounded, strictly read-only audit that
never repairs data. To remain viable from live clusters up to 1B–10B vectors on
FoundationDB, it pairs single-snapshot partition sampling for live monitoring
with range-sharded audits that many workers run in parallel, typically against
a paused cluster or a restored backup. Hot-path checks live in the owning
[Search](../design/search.md) and [Maintenance](../design/maintenance.md)
designs; the audit contracts live in
[Runtime verification](../design/runtime-operations.md#6-verification).
