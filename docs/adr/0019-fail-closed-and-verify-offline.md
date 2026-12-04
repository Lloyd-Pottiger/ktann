# Fail closed and verify invariants outside hot paths

Status: Accepted; amended (2026-12-05) to record explicit hot-path vs offline
verification boundaries for cold local-graph loads, synopsis Bloom checks,
zero-Tree-Key startup, `MaintenanceHint` framing, and `LeafEntry` projection
auditing.

## Amendment (2026-12-05)

Applying the same hot-path fail-closed / offline-audit boundary across newer
subsystems:

- **Cold partition-local HNSW search loads (`restore_graph_from_bytes`)**: fail
  closed on descriptor envelope (epoch, node count, exact byte length, `M`),
  XXH3-128 payload checksum, and all structural CSR invariants (panic-free
  bounds, levels, degrees, strictly ascending loop-free ordinals, `< beam`
  search validation), while deferring the 50 MiB centroid `identity()` hash and
  full directed layer-0 reachability DFS to offline `Index::verify` and
  maintenance transitions (`validate_encoded`, `restore_graph`,
  `admit_cached_validation`).
- **Read-path `PartitionSynopsis` decode & streaming classification
  (`decode_raw`, `classify_raw`)**: fail closed on wire framing, nullability,
  canonical extrema ordering, and Bloom byte length / trailing zero padding,
  while deferring `XXH3-128` extrema-in-Bloom and emptiness-vs-popcount checks
  (`validate_bloom_consistency`) and full leaf-entry recomputation to
  `Index::verify`.
- **Zero-Tree-Key search startup (`open_zero_tree_key_search`)**: batches only
  `Manifest` (validated first via `expected_active_manifest_bytes` `memcmp`)
  and speculative root `Header`, omitting the discarded empty `TreeManifest`
  read on search startup; `TreeManifest` presence and allocator high-water mark
  are audited offline in `Index::verify`.
- **Persistent `MaintenanceHint` keys (`KIND_MAINTENANCE_HINT = 0x07`)**:
  canonical key framing and tagless 0-byte empty value `b""` are validated
  fail-closed on hint scans and in `Index::verify` (returning `Corruption` /
  `InvalidEncoding` on malformed keys or non-empty values, while tolerating
  advisory stale hints).
- **`LeafEntry` projection audit**: because `LeafEntry` omits Tree Key fields,
  `Index::verify` cross-checks both non-Tree-Key `LeafEntry` fields + RaBitQ
  code and `LogicalKey::LeafEntry` Tree Key against `VectorRecord`.

See [Runtime Design §6](../design/runtime-operations.md#6-verification),
[Partition-local HNSW](../design/partition-local-hnsw.md#persistence-and-snapshot-binding),
and [Filtering Design §5](../design/filtering.md#5-partition-synopsis-classification).

Normal reads and writes trust atomically maintained projections and do not add Record Location or cross-projection reads merely to prove consistency, but any corruption naturally encountered fails the operation with structured index/tree/partition/record context rather than being skipped or repaired. KTANN v1 provides a bounded read-only verifier over exactly one consistent backend snapshot to audit encoding, reachability, unique child and leaf membership, exact counts, Record–Location–Leaf relationships, and synopsis conservatism concurrently with foreground work. It never joins pages from different snapshots: transaction expiry, deadline, or cancellation returns an error rather than an advisory cross-snapshot report. Consequently a live FoundationDB database may not support complete verification of a large index; operators must use an offline copy or backend snapshot when the audit cannot finish inside its snapshot lifetime.

VerifyOptions contains deadline/cancellation plus independent issue, object, and memory limits: defaults are 100 issues, 1,000,000 decoded logical objects, and 64 MiB, with hard caps of 10,000, 100,000,000, and 1 GiB respectively. Reaching any limit stops the audit and returns `complete=false`; ordered merge scans minimize resident state and all buffers/sets/sort runs count toward memory. There is no continuation, persistent spill, sampling, or repair mode. Each structured issue identifies its kind plus Logical Index ID, Tree Key hash, Partition Key, and optional Record ID, but never includes raw Tree Keys, vectors, payloads, or filter values. The verifier deliberately provides no automatic or in-place repair because choosing authority under exact membership is unsafe.
