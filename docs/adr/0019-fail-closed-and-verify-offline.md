# Fail closed and verify invariants outside hot paths

Normal reads and writes trust atomically maintained projections rather than
adding cross-projection reads or whole-index scans on hot paths, while any
naturally encountered malformed encoding or invariant mismatch fails closed as
`Corruption` without skipping or automatic repair:

- **Search traversal**: validates wire framing, `child_digest` checks, and
  frontier-selected edges fail-closed while deferring zero-Tree-Key
  `TreeManifest` audits and unselected-sibling edge audits to offline
  verification.
- **Foreground write routing**: reads the structural `LogicalKey::Header`
  (with inline transition state), leaving tree-wide unique parent ownership
  audits to offline verification.
- **Foreground membership writes**: read only each record's update-protected
  `RecordLocation` (and a target leaf's view). Inserts, upserts, and deletes
  overwrite or delete the `VectorRecord`, `OpaquePayload`, and source
  `LeafEntry` without reading them, and add to the source `LeafCounter`
  without reading it: a malformed `RecordLocation` fails closed, while a
  pre-existing orphan or malformed `VectorRecord` or a missing source
  `LeafEntry` is left for offline verification to detect. Reading the 3-6 KiB
  record and the source leaf view only to re-check these projections cost
  every upsert and delete an extra FoundationDB round trip and cold-storage
  reads. A blind removal through such an orphan `RecordLocation` drifts the
  source count one below its live entries:
  - Every retirement at an exact zero count (split and merge completion and
    the empty-source atomic merge) probes one source Leaf Entry in the same
    round trip and fails closed with `Corruption` rather than range-clearing
    a live entry.
  - A count driven below zero wraps in the commutative add (borrowing one from
    the cache epoch), so every later read of that leaf's view fails closed
    online with `Corruption`: writes routed to it, its maintenance, and every
    search that visits it — for a root leaf, every search and write of that
    Tree Key — until the index is repaired.

Verification is therefore a separate, bounded, strictly read-only audit rather
than a hot-path cost. It must fit FoundationDB's ~5-second MVCC window and
`O(1)` record-ledger RAM, so a streaming full-index audit is complemented by
scoped single-tree and single-partition audits for live operations; every
audit stops with `complete = false` at its issue, object, or memory bound and
never writes or repairs persistent data. The audit contracts live in
[Runtime verification](../design/runtime-operations.md#6-verification).
