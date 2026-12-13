# Fail closed and verify invariants outside hot paths

Normal reads and writes trust atomically maintained projections rather than
adding cross-projection reads or whole-index scans on hot paths, while any
naturally encountered malformed encoding or invariant mismatch fails closed as
`Corruption` without skipping or automatic repair:

- **Search traversal and cold graph loads**: validate wire framing, checksums,
  structural CSR bounds, and frontier-selected edges fail-closed while deferring
  centroid `identity()` hashing, full layer-0 reachability DFS, zero-Tree-Key
  `TreeManifest` audits, and unselected-sibling edge audits to offline
  verification.
- **Foreground write routing**: reads the structural `LogicalKey::Header`
  (with inline transition state) and checks unique parent ownership only for
  HNSW-selected children, leaving tree-wide unique ownership to offline
  verification.

Verification is layered to work within FoundationDB's ~5-second MVCC window and
`O(1)` record-ledger RAM:

- **`Index::verify`**: bounded, read-only full-index audit using `O(1)`-RAM
  streaming `u128` multiset conservation across `RecordGroup` (`0x01`) and
  `LeafEntry` (`0x04`) plus tree topology and local CSR graph checks. Defaults
  to `VerifyMode::SingleSnapshot` (fail-closed on snapshot expiry with no
  cross-snapshot conclusion) and supports `VerifyMode::Quiescent` (proactive
  page-boundary snapshot renewal with Active Manifest re-validation for paused
  or read-only large clusters).
- **`Index::verify_tree` and `Index::verify_partition`**: scoped read-only
  audits for live operations. `verify_tree` audits one Tree Key's topology,
  counts, and local graphs without scanning unrelated tenants or `RecordGroup`;
  `verify_partition` audits one partition in a single short snapshot, including
  batched `VectorRecord` + `RecordLocation` and 100% bit-exact RaBitQ
  re-encoding against `LeafCenter`.

All modes return `complete = false` if issue, object, or memory bounds are
reached and never write or repair persistent data. See
[Runtime verification](../design/runtime-operations.md#6-verification).
