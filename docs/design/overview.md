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
at every level; online maintenance uses balanced binary splits. Search uses
conservative predicate pruning, RaBitQ approximate ranking, and exact reranking
over the original vectors.

KTANN primarily targets large-scale datasets on distributed transactional KV
storage under continuous online updates and concurrent readers and writers (see
[Project goals](../../README.md#project-goals)). FoundationDB serves distributed
deployments, RocksDB provides an embedded single-node option for smaller
datasets, and Memory supports ephemeral and local use. All adapters implement
one logical storage contract with shared Rust interfaces, logical codecs, and
core algorithms, though their physical keyspaces are neither portable nor
mutually compatible.

## 2. Goals

- Atomically commit every foreground Vector Record change with its exact leaf
  membership and affected metadata.
- Support insert, replacement upsert, delete, and atomic mutation batches while
  the index remains searchable.
- Maintain split and merge topology asynchronously without a durable work queue,
  leader, lease, or unsearchable committed state.
- Support Tree Key routing and SQL `WHERE`-style typed predicates. Every returned
  hit satisfies the predicate; conservative Tree Key range planning may only
  avoid work.
- Bound query work, transaction work, background concurrency, queues, retries,
  and memory.
- Return original-vector exact distances for the bounded candidate set and make
  every source of budget truncation visible.
- Treat naturally encountered invariant violations as corruption rather than
  hiding, skipping, or repairing them.

## 3. Non-goals

- Exact global top-k, a guarantee to return `k` hits, or a fixed recall/latency
  SLA without benchmark evidence.
- Replicated randomized recall trees. "Forest" means disjoint Tree Key shards;
  each record belongs to exactly one tree.
- Caller-owned source encodings, callbacks into host business rows, or a
  cross-backend persistent-data interchange format.
- Online migration of schema, metric, dimension, Tree Key, quantizer, or
  persistent format.
- Redis, durable maintenance jobs, repair on read, automatic repair, or
  staging/multi-generation serving indexes.
- Backward compatibility across pre-1.0 (`0.x`) APIs or persistent formats.

## 4. Authoritative invariants

1. Every Vector Record in an Active Logical Index has exactly one Record
   Location and one corresponding Leaf Entry in each committed state. Building
   data remains inaccessible until receipt-verified publication.
2. A foreground mutation atomically changes the Vector Record, Record Location,
   Leaf Entry, and exact Partition Header counts (commutative Leaf Counter
   additions with their `MaintenanceHint` marks). Partition structure is
   protected; aggregates change commutatively, so concurrent membership changes
   to one leaf never conflict.
3. Every non-root partition has exactly one incoming Child Entry in one parent
   partition, and every tree's root (named authoritatively by its
   `TreeManifest`) is always `Ready` with `parent_hint == None`. A partition's
   level is immutable from creation to retirement.
4. Moving an entry atomically inserts the target, removes the source, updates
   exact counts and cache epochs, and, for a leaf entry, changes Record Location.
5. Partition Header count is exact. A zero count is sufficient to complete
   structural removal; completion does not rescan to prove emptiness.
6. Every committed Active topology state is searchable. Advisory index-scoped
   `MaintenanceHint` keys cover every actionable partition at every commit:
   topology transitions maintain them, every unprotected Leaf Counter change
   marks its leaf, and maintenance clears a hint only after exact
   revalidation. Search remains strictly read-only while restarts and queue
   overflows recover via bounded hint scans.
7. `LeafEntry` is keyed by Record ID and persists exact non-Tree-Key filter
   fields alongside a center-relative dimension-adaptive 1/2-bit RaBitQ code
   relative to its leaf's immutable encoding center; Tree Key fields are omitted
   because each tree's `TreeManifest`/`TreeReverse` binds its `TreeId` to the
   Tree Key and predicates fold Tree Key fields away per tree before leaf
   traversal.
8. One search uses one backend snapshot for Manifest validation, Tree Key
   enumeration, traversal, filtering, Vector Record loading, and exact rerank.
9. Persistent Logical Index IDs, Tree IDs, and Partition Keys are never reused.
   Gaps are valid.
10. Invalid persistent encoding or an invariant mismatch is `Corruption`.
    Invalid caller input or non-finite caller-derived arithmetic is
    `InvalidArgument`.
11. Serving centroids are immutable.

## 5. Architecture and ownership

The serving implementation spans the core and three storage adapters:

```text
ktann/                  public API, algorithms, logical storage and codecs
ktann-foundationdb/     FoundationDB distributed transactional adapter (primary target)
ktann-rocksdb/          RocksDB embedded single-node adapter (plain rocksdb::DB)
ktann-memory/           ephemeral in-process transactional adapter
```

Rust Edition 2024 and the latest stable toolchain are required. Development and
CI both follow stable. Production code uses no nightly features.

| Module design | Sole owner of |
| --- | --- |
| [Public API](api.md) | caller-visible types, validation, configuration, errors, lifecycle calls |
| [Bulk Build](bulk-build.md) | source-agnostic record streams, coarse-shard planning, intra-shard balanced Lloyd refinement, memory-bounded upper trees, direct KV loading, local spill scratch, exact publication |
| [Storage](storage.md) | backend transaction contract, logical keys/codecs, typed atomic operations, manifests |
| [Filtering](filtering.md) | predicate semantics, exact columnar evaluation, Tree Key range planning |
| [Search](search.md) | numeric semantics, RaBitQ, traversal, rerank, budgets, cache correctness |
| [Maintenance](maintenance.md) | foreground routing and mutation protocol, tree shape, split/merge state machines |
| [Runtime and operations](runtime-operations.md) | admission, workers, progress-probe recovery, shutdown, observability, verification and validation |

Backend crates own transaction mechanics, physical prefixes, backend limits,
and error classification. They do not specialize index algorithms. The core
storage module owns all logical values and invariants.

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
and cache epochs together. Retryable conflicts restart the complete
attempt from a fresh transaction. `CommitOutcomeUnknown` is returned rather
than guessed unless the operation has a documented idempotent recovery check.

Committed mutations may enqueue bounded process-local maintenance and atomically
maintain persistent `MaintenanceHint` keys on actionable boundary crossings.
Queue loss or process restarts do not affect correctness because persistent
transition states stay searchable and idle workers recover pending hints via
bounded scans of the index-scoped hint prefix.

Online loaders submit ordinary atomic mutation batches with explicit bounded
concurrency and handle each result. There is no session-level admission or
completion protocol and no whole-load atomicity.

### 6.3 Search

Search validates the request and opens one consistent read snapshot. It is
strictly read-only — performing zero storage writes and zero fixup queue offers
or mutex operations. It plans Tree Key ranges, enumerates at most the Tree Key
budget, and traverses candidate partitions with a global deterministic budget.
Exact typed evaluation precedes RaBitQ rough candidate selection, followed by exact `f64` reranking over
an engine-sized candidate set from original vectors (via leaf
epoch-validated cache hits or batched record reads). See
[Search](search.md#6-search-algorithm) for traversal, routing, and rerank
details.

Success may contain fewer than `k` hits. The response reports actual budget
usage (including observational `exact_rerank_candidates`) and exhausted caller
budget dimensions (`scanned_tree_keys`, `visited_partitions`). Callers may retry
with larger traversal budgets or a wider beam; exact-rerank sizing remains
engine-owned for `k`.

### 6.4 Structure maintenance

Split and merge are persistent, incremental state machines. Each short
transaction preserves all invariants, atomically maintains advisory
`MaintenanceHint` keys on actionable boundary crossings, and leaves a traversal
rule covering both source and target membership. No process owns a partition
state: foreground writes offer newly actionable partitions to the local Fixup
queue, while workers recover missed or cross-process work via bounded scans of
the index-scoped hint prefix. Search never discovers or enqueues maintenance.
Completion removes the drained source after its exact count reaches zero; see
[Storage](storage.md#8-partition-deletion) and
[Maintenance](maintenance.md#43-complete).

### 6.5 Shutdown

[Runtime shutdown](runtime-operations.md#2-shutdown) stops new admission, waits
for admitted operations and native backend cleanup, and preserves each admitted
operation's real result, including `CommitOutcomeUnknown`. New calls fail with
`RuntimeClosed`; successful shutdown permits backend reopen or teardown.

### 6.6 Drop and verify

Drop atomically range-clears the Logical Index's entire owned keyspace
(including its Manifest) and deletes the Index Name mapping in one transaction.
Retries recover from persistent lifecycle state without affecting a same-name
replacement.

Verify provides bounded, read-only audits (`verify`, `verify_tree`,
`verify_partition`, and distributed `plan_verify_shards` / `verify_shard` /
`merge_verify_shards`) and never repairs data. Full-index and single-tree
audits stream directory, topology, transition, and record conservation in
`O(1)` resident RAM and support both single-snapshot live audits and
`Quiescent` page-boundary snapshot renewal for paused or read-only large
clusters; `verify_partition` verifies 100% bit-exact RaBitQ codes per leaf
within one short snapshot for live sampling.

### 6.7 Bulk Build

[Bulk Build](bulk-build.md) constructs a new Logical Index from finite,
source-agnostic record streams. Reservation hides it in Building state with an
index-scoped Build State. Deterministic stage primitives partition work into
Coarse Shards, Record-ID buckets, and the two-wave Build Units of one Shard Map;
they run bounded intra-shard balanced Lloyd refinement and shard-local level-2
planning inside single-pass shard emission without whole-tree residency, and emit
canonical serving KV records directly across fenced pipelined writer lanes.
Publication verifies the Shard Map generation's complete set of O(1) Unit
Receipts against stored unit attempt counters and the
[publication equations](bulk-build.md#35-unit-receipts-and-publication) in
O(units) memory — complementing unit-local emitter checks — and atomically
publishes the original identity as Active. The
local driver runs every primitive in one process: builds that fit in memory
perform zero filesystem I/O; larger builds spill to a process-private local
directory removed when the attempt ends. External engines schedule the same
primitives across machines; KTANN embeds no scheduler.
Public options and methods live in [Public API](api.md#72-bulk-build) and
persistent layouts in [Storage](storage.md#63-build-metadata-and-bulk-artifact-formats).
Bulk Build does not replace an existing Active index.

## 7. Performance and operational constraints

- Logical budgets are checked before work that would exceed them; backend
  adapters also enforce conservative key, value, transaction, and scan budgets.
- Tree Key enumeration materializes only keys counted within the same bounded
  Tree Key budget before traversal, so tree count cannot create unbounded query
  memory.
- Caches are process-local and byte-bounded. Persistent `cache_epoch` counters
  make cached decoded partition bodies and leaf record vectors snapshot-safe;
  eviction policy is an internal, benchmark-driven choice rather than a stable
  contract.
- Logs and metrics never contain raw Index Names, Tree Keys, Record IDs, field
  values, vectors, or payloads. Traces may use the explicitly allowed stable
  identifiers and hashes defined by
  [Runtime and operations](runtime-operations.md#5-metrics-tracing-and-privacy).

## 8. Validation

Tests protect current contracts: backend transaction semantics; codec golden
vectors; model-based mutation and crash histories; predicate and numeric
properties; deterministic search budgets; lifecycle recovery; and focused
recall, latency, contention, memory, and write-amplification benchmarks. See the
[validation matrix](runtime-operations.md#8-whole-system-validation) for evidence.
