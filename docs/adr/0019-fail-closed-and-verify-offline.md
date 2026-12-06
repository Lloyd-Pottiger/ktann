# Fail closed and verify invariants outside hot paths

Status: Accepted; amended (2026-12-05, 2026-12-06) to record explicit hot-path
vs offline verification boundaries for cold local-graph loads, synopsis Bloom
checks, zero-Tree-Key startup, `MaintenanceHint` framing, `LeafEntry` projection
auditing, and foreground write routing.

## Amendment (2026-12-06)

Extending the hot-path fail-closed / offline-audit boundary to foreground write
routing (`src/maintenance/routing.rs`), aligning it with search traversal:

- **Steady-state `Ready` partition metadata (`read_routing_authority_batch`,
  `read_routing_authority`, `read_tree_manifest_plain`)**: write routing reads
  only `LogicalKey::Header` for each visited partition first (and prefetches
  only `TreeManifest` + root `Header`). When `header.state() ==
  PartitionState::Ready`, routing synthesizes `PartitionTransition::Ready`
  without reading `LogicalKey::State`, halving steady-state write-path metadata
  KV reads. Any partition whose `Header` reports a non-`Ready` state
  (`Splitting`, `DrainingSplit`, `ReceivingSplit`, `Merging`) still reads
  `LogicalKey::State` and validates `state.state() == header.state()`
  fail-closed as `Corruption` (and a `ReceivingSplit` target whose source
  reports a `Ready` Header fails closed immediately without reading source
  `State`). `Ready`-Header vs non-`Ready`-State disagreements are audited
  offline by `Index::verify`.
- **HNSW write-routed internal bodies (`descend_grouped_with_beam`)**: bodies
  routed via partition-local HNSW (`>= 1024` nodes) record and check
  `incoming_owners` only for children actually selected by HNSW into `nearest`,
  eliminating the per-body `O(N)` unselected-sibling scan. Exact-scanned bodies
  still check every scanned child, and tree-wide unique parent/child ownership
  is audited offline by `Index::verify`.

## Amendment (2026-12-05)

Applying the same hot-path fail-closed / offline-audit boundary across newer
subsystems:

- **Cold partition-local HNSW search loads (`restore_graph_from_bytes`)**: fail
  closed on descriptor envelope (epoch, node count, exact byte length, `M`),
  XXH3-128 payload checksum, and all structural CSR invariants (panic-free
  bounds, levels, degrees, strictly ascending loop-free ordinals, `< beam`
  search validation), while deferring the 50 MiB centroid `identity()` hash and
  full directed layer-0 reachability DFS to offline `Index::verify` and
  maintenance transitions (`validate_encoded`, `update_records`,
  `admit_cached_validation`).
- **Read-path `PartitionSynopsis` decode (`decode_raw`)**: fails closed on wire
  framing, nullability, canonical extrema ordering, and Bloom byte length /
  trailing zero padding, while deferring `XXH3-128` extrema-in-Bloom and
  emptiness-vs-popcount checks (`validate_bloom_consistency`) and full
  leaf-entry recomputation to `Index::verify`.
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
[Foreground Mutation and Structure Maintenance §1](../design/maintenance.md#1-foreground-mutation-protocol),
[Partition-local HNSW](../design/partition-local-hnsw.md#persistence-and-snapshot-binding),
and [Filtering Design §5](../design/filtering.md#5-partition-synopsis-classification).

Normal reads and writes trust atomically maintained projections and do not add Record Location or cross-projection reads merely to prove consistency, but any corruption naturally encountered fails the operation with structured index/tree/partition/record context rather than being skipped or repaired. KTANN v1 provides a bounded read-only verifier over exactly one consistent backend snapshot to audit encoding, reachability, unique child and leaf membership, exact counts, Record–Location–Leaf relationships, and synopsis conservatism concurrently with foreground work. It never joins pages from different snapshots: transaction expiry, deadline, or cancellation returns an error rather than an advisory cross-snapshot report. Consequently a live FoundationDB database may not support complete verification of a large index; operators must use an offline copy or backend snapshot when the audit cannot finish inside its snapshot lifetime.

VerifyOptions contains deadline/cancellation plus independent issue, object, and memory limits: defaults are 100 issues, 1,000,000 decoded logical objects, and 64 MiB, with hard caps of 10,000, 100,000,000, and 1 GiB respectively. Reaching any limit stops the audit and returns `complete=false`; ordered merge scans minimize resident state and all buffers/sets/sort runs count toward memory. There is no continuation, persistent spill, sampling, or repair mode. Each structured issue identifies its kind plus Logical Index ID, Tree Key hash, Partition Key, and optional Record ID, but never includes raw Tree Keys, vectors, payloads, or filter values. The verifier deliberately provides no automatic or in-place repair because choosing authority under exact membership is unsafe.
