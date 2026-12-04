# KTANN Vector Index Design Overview

This document is the system-level design for KTANN. It defines the product
boundary, authoritative invariants, module ownership, and end-to-end behavior.
Detailed contracts live in the module designs linked below. Domain terms are
defined in [`CONTEXT.md`](../../CONTEXT.md); rationale for hard-to-reverse choices
is recorded in [`docs/adr`](../adr/).

## 1. Purpose

KTANN is an asynchronous Rust library that stores source vectors and their
searchable approximate-nearest-neighbor index atomically in a transactional KV
backend. One Logical Index is a Tree-Key-sharded forest of incrementally
maintained centroid-routing trees. Bulk Build uses bounded multi-center grouping
at every level; online maintenance uses balanced binary splits. Search uses conservative predicate pruning,
RaBitQ approximate ranking, and exact reranking over the original vectors.

KTANN supports Memory, FoundationDB, and RocksDB through one logical
storage contract. The adapters share Rust interfaces and logical codecs, but
their physical keyspaces are neither portable nor mutually compatible.

## 2. Goals

- Atomically commit every foreground Vector Record change with its exact leaf
  membership and affected metadata.
- Support insert, replacement upsert, delete, and atomic mutation batches while
  the index remains searchable.
- Maintain split and merge topology asynchronously without a durable work queue,
  leader, lease, or unsearchable committed state.
- Support Tree Key routing and SQL `WHERE`-style typed predicates. Every returned
  hit satisfies the predicate; conservative synopses may only avoid work.
- Bound query work, transaction work, background concurrency, queues, retries,
  and memory.
- Return original-vector exact distances for the bounded candidate set and make
  every source of budget truncation visible.
- Treat naturally encountered invariant violations as corruption rather than
  hiding, skipping, or repairing them.

## 3. Non-goals

- Exact global top-k, a guarantee to return `k` hits, or a fixed recall/latency
  SLA without benchmark evidence.
- Replicated randomized recall trees. “Forest” means disjoint Tree Key shards;
  each record belongs to exactly one tree.
- Caller-owned source encodings, callbacks into host business rows, or a
  cross-backend persistent-data interchange format.
- Online migration of schema, metric, dimension, Tree Key, quantizer, or
  persistent format.
- Redis, durable maintenance jobs, repair on read, automatic repair, or
  bulk-build generations, or staging indexes.
- Compatibility with any implementation predating the first stable format.

## 4. Authoritative invariants

1. Every Vector Record in an Active Logical Index has exactly one Record
   Location and one corresponding Leaf Entry in each committed state. Building
   data remains inaccessible until sealed validation and publication.
2. A foreground mutation atomically changes the Vector Record, Record Location,
   Leaf Entry, exact Partition Header counts, affected Partition Synopses, and
   `MaintenanceHint` actionable-boundary transitions.
3. Every ordinary non-root partition has exactly one incoming Child Entry. The
   only exception is a root-split target exclusively referenced by the root
   transition state before exposure.
4. Moving an entry atomically inserts the target, removes the source, updates
   exact counts and cache epochs, and, for a leaf entry, changes Record Location.
5. Partition Header count is exact. A zero count is sufficient to complete
   structural removal; completion does not rescan to prove emptiness.
6. Every committed Active topology state is searchable. Pending Structure
   Maintenance is tracked atomically via advisory index-scoped `MaintenanceHint`
   keys (`0x07`) so search remains strictly 100% read-only (zero writes, zero
   fixup enqueue or mutex contention) while restarts and queue overflows recover
   via bounded hint-prefix scans; a cold intermediate state may remain until an
   index is opened with maintenance workers enabled.
7. A Partition Synopsis is conservative. `NoMatch` proves no entry can satisfy
   the predicate; `AllMatch` proves every entry does. Non-Tree-Key fields with
   `MinMax` or `MinMaxBloom` maintain the configured leaf synopsis (plus a
   `DrainSynopsis` sidecar while in `ReceivingSplit` for split-target isolation);
   fields configured with `SynopsisConfig::None` and Tree Key fields are omitted
   from synopses (Tree Key fields are folded away per tree and cannot use
   `MinMaxBloom`), and schemas with no synopsis-tracked fields persist no
   Partition Synopses. Each `LeafEntry` persists only non-Tree-Key fields
   (including `SynopsisConfig::None` fields; zero field bytes on pure-vector and
   Tree-Key-only indexes) alongside its Record ID and 8-byte-header contiguous
   `i8` RaBitQ code.
8. One search uses one backend snapshot for Manifest validation, Tree Key
   enumeration, traversal, filtering, Vector Record loading, and exact rerank.
9. Persistent Logical Index IDs and Partition Keys are never reused. Gaps are
   valid.
10. Invalid persistent encoding or an invariant mismatch is `Corruption`.
    Invalid caller input or non-finite caller-derived arithmetic is
    `InvalidArgument`.
11. Serving centroids are immutable.

## 5. Architecture and ownership

The serving implementation spans the core and three storage adapters:

```text
ktann/                  public API, algorithms (including pure-Rust local HNSW), logical storage and codecs
ktann-memory/          ephemeral in-process transactional adapter
ktann-foundationdb/     FoundationDB transaction and physical-key adapter
ktann-rocksdb/          RocksDB OptimisticTransactionDB adapter
```

Rust Edition 2024 and the latest stable toolchain are required. Development and
CI both follow stable. Production code uses no nightly features.

| Module design | Sole owner of |
| --- | --- |
| [Public API](api.md) | caller-visible types, validation, configuration, errors, lifecycle calls |
| [Bulk Build](bulk-build.md) | segmented input snapshots, coarse-shard planning, intra-shard balanced Lloyd refinement, direct KV loading, collaborative Build Units, exact publication, cleanup |
| [Storage](storage.md) | backend transaction contract, logical keys/codecs, typed atomic operations, manifests |
| [Filtering](filtering.md) | predicate semantics, Tree Key range planning, synopsis classification |
| [Partition-local HNSW](partition-local-hnsw.md) | local graph model, source binding, candidate contract and atomic graph maintenance |
| [Search](search.md) | numeric semantics, RaBitQ, traversal, rerank, budgets, cache correctness |
| [Maintenance](maintenance.md) | foreground routing and mutation protocol, tree shape, split/merge state machines |
| [Runtime and operations](runtime-operations.md) | admission, retry scheduling, shutdown, observability, verification and validation |

Backend crates own transaction mechanics, physical prefixes, backend limits,
error classification, and declared capabilities. They do not specialize index
algorithms. The core storage module owns all logical values and invariants.

## 6. End-to-end behavior

### 6.1 Create and open

Create validates the complete immutable configuration against logical and
backend limits, reserves a never-reused Logical Index ID, then atomically
installs the Index Name mapping and Active Index Manifest. Retrying the same
create after an unknown commit outcome returns the matching index; a different
configuration conflicts. Open validates the persistent format and immutable
configuration before returning an Index handle.

### 6.2 Mutation

The caller submits one mutation or an atomic batch. The engine validates the
whole request before storage work, routes each record through its Tree Key and
current searchable topology, locks the small set of authoritative state needed
for the transition, and commits record, location, leaf membership, counts,
synopses, and cache epochs together. Retryable conflicts restart the complete
attempt from a fresh transaction. `CommitOutcomeUnknown` is returned rather
than guessed unless the operation has a documented idempotent recovery check.

Committed mutations may enqueue bounded process-local maintenance and atomically
maintain persistent `MaintenanceHint` keys on actionable boundary crossings.
Queue loss or process restarts do not affect correctness because persistent
transition states stay searchable and idle workers recover pending hints via
bounded scans of the index-scoped hint prefix.

Online loaders submit ordinary atomic mutation batches with explicit bounded
concurrency and handle each result. Repository loaders submit sequentially.
There is no session-level admission or completion protocol and no whole-load
atomicity.

### 6.3 Search

Search validates the request and opens one consistent read snapshot. It is
strictly read-only — performing zero storage writes and zero fixup queue offers
or mutex operations. It plans Tree Key ranges, enumerates at most the Tree Key
budget, traverses candidate partitions with a global deterministic budget (using
lazy HNSW-first with per-parent Exact fallback for automatic filtered routing on
Local Graph Indexes), and uses persisted leaf synopses only for safe pruning.
Exact typed evaluation precedes candidate admission. Contiguous `i8` RaBitQ
codes (8-byte header, no conservative intervals) scored against signed `i8`
quantized queries (`[-127, 127]`) select an engine-sized candidate set
(`max(16, k + ceil(k / 4))`, clamped to `65_536`); original vectors (served from
`Ready`-leaf `cache_epoch`-validated cache hits or batched `LogicalKey::Record`
reads) are reranked with exact `f64` distance. Hits sort by exact ranking value
and then Record ID; see
[distance semantics](search.md#1-vector-and-distance-semantics).

Success may contain fewer than `k` hits. The response reports actual budget
usage (including observational `exact_rerank_candidates`) and every exhausted
caller budget dimension (`scanned_tree_keys`, `visited_partitions`). It does
not claim completeness, expose a quality score, or provide continuation state;
callers may retry the same request with larger caller-controlled traversal
budgets or a wider beam. Exact-rerank sizing remains engine-owned for `k`.

### 6.4 Structure maintenance

Split and merge are persistent, incremental state machines. Each short
transaction preserves all invariants, atomically updates the partition's
advisory `MaintenanceHint` key (`0x07`, 0-byte tagless value) when crossing an
actionable boundary, and leaves a traversal rule that covers both source and
target membership. No process owns a partition state: foreground writes offer
newly actionable partitions to the local Fixup queue, while idle workers recover
missed or cross-process work via bounded scans of the index-scoped
`MaintenanceHint` prefix (triggered on index open, queue saturation, or merge
unblocking) and delete stale hints only after update-protecting partition
authority keys. Search never discovers or enqueues maintenance. Completion
removes the drained source after its exact count reaches zero. The final
topology transaction clears the source prefix when supported, otherwise deletes
its fixed metadata keys; no entry rescan is needed.

### 6.5 Shutdown

[Runtime shutdown](runtime-operations.md#2-shutdown) stops new admission, waits
for admitted operations and native backend cleanup, and preserves each admitted
operation's real result, including `CommitOutcomeUnknown`. New calls fail with
`RuntimeClosed`; successful shutdown permits backend reopen or teardown.

### 6.6 Drop and verify

Drop first marks the Manifest `Dropping`, making open and data operations fail
closed. It then deletes only the Logical Index's owned range and finally removes
the Manifest and Index Name mapping. Retries recover from persistent lifecycle
state.

Verify is a bounded, read-only audit of one consistent snapshot. It never
repairs data. Large FoundationDB audits run against a caller-provided offline
copy or another backend instance that can keep the required snapshot; the
common Backend API does not invent a long-lived snapshot facility.

### 6.7 Bulk Build

[Bulk Build](bulk-build.md) constructs a new Logical Index from an immutable
segmented Input Snapshot. Reservation hides it in Building state with an
index-scoped Build State. Caller-driven single-worker or multi-worker
completion partitions work into deterministic Coarse Shards and Record-ID
buckets, runs bounded intra-shard balanced Lloyd refinement inside leaf
construction without whole-tree residency, emits canonical serving KV records
directly across fenced pipelined
writer lanes, verifies exact-membership and tree-closure homomorphic multiset
digests, and atomically publishes the original identity as Active (with opt-in
pre-activation frozen backend validation). Ample-memory single-worker builds
execute with zero workspace filesystem I/O; constrained-memory and multi-worker
builds coordinate through Build State, renewable Build Unit leases, and a
namespace-scoped Build Workspace ledger. Public options and methods live in
[Public API](api.md#72-bulk-build) and persistent layouts in
[Storage](storage.md#63-build-metadata-and-bulk-file-formats). Bulk Build does
not replace an existing Active index.

## 7. Performance and operational constraints

- Logical budgets are checked before work that would exceed them; backend
  adapters also enforce conservative key, value, transaction, and scan budgets.
- Tree Key enumeration materializes only keys counted within the same bounded
  Tree Key budget before traversal, so tree count cannot create unbounded query
  memory.
- Caches are process-local and byte bounded (`PartitionCache`: 16-way sharded
  S3-FIFO with XXH3-64 buckets and `u64` ghost digests). Persistent epochs make
  cached decoded partition bodies (columnar SoA `LeafBody`, shared
  `Arc<InternalBody>` / `InternalGraphBody`), persisted `PartitionSynopsis`
  values, and `Ready`-leaf `cache_epoch`-validated `VectorRecord` raw LE vector
  bytes snapshot-safe; a particular eviction policy is an internal,
  benchmark-driven choice rather than a stable contract.
- Format v1 highlights: 8-byte little-endian RaBitQ code header (`scale: f32`,
  `code_norm_squared: u32`) with contiguous `i8` codes in `[-127, 127]`;
  `LeafEntry` omits declared Tree Key fields (0 field bytes on pure-vector and
  Tree-Key-only indexes) while keeping non-Tree-Key fields (including
  `SynopsisConfig::None`); `DrainSynopsis` is retained for split-target
  isolation; `MaintenanceHint` uses index-scoped kind `0x07` with a tagless
  0-byte value.
- Logs and metrics never contain raw Index Names, Tree Keys, Record IDs, field
  values, vectors, or payloads. Traces may use the explicitly allowed stable
  identifiers and hashes defined by the operations design.

## 8. Validation

Tests protect current contracts: backend transaction semantics; codec golden
vectors; model-based mutation and crash histories; synopsis and numeric
properties; deterministic search budgets; lifecycle recovery; and focused
recall, latency, contention, memory, and write-amplification benchmarks. See the
[validation matrix](runtime-operations.md#8-whole-system-validation) for evidence.
