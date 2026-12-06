# Fail closed and verify invariants outside hot paths

Normal reads and writes trust atomically maintained projections rather than
adding cross-projection reads or whole-index scans on hot paths, while any
naturally encountered malformed encoding or invariant mismatch fails closed as
`Corruption` without skipping or automatic repair:

- **Search traversal and cold graph loads**: validate wire framing, checksums,
  structural CSR bounds, and frontier-selected edges fail-closed while deferring
  centroid `identity()` hashing, full layer-0 reachability DFS, Bloom-vs-extrema
  consistency (`validate_bloom_consistency`), zero-Tree-Key `TreeManifest`
  audits, and unselected-sibling edge audits to offline verification.
- **Foreground write routing**: reads `LogicalKey::Header` first for
  steady-state `Ready` partitions (reading `State` only when non-`Ready`) and
  checks unique parent ownership only for HNSW-selected children, leaving
  `Ready` Header/State agreement and tree-wide unique ownership to offline
  verification.

`Index::verify` provides a single-snapshot, bounded, read-only audit of all
persistent invariants (never joining cross-snapshot pages and returning
`complete = false` if object, issue, or memory bounds are reached); large
FoundationDB audits run against an offline copy. See
[Runtime verification](../design/runtime-operations.md#6-verification).
