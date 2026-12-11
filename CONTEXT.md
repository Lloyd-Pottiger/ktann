# KTANN

KTANN is a KV-backed approximate nearest-neighbor index whose foreground data changes are atomic while its partition topology is maintained asynchronously.

## Language

**Logical Index**:
An independently configured vector search space whose records are divided among a sharded forest by declared Tree Key fields.
_Avoid_: Table, tree

**Index Name**:
A caller-chosen stable UTF-8 name used to create, find, and idempotently recover one current Logical Index within a Backend Namespace.
_Avoid_: Logical Index ID, Tree Key

**Backend Namespace**:
The caller-selected storage scope within which Index Names are unique and Logical Index IDs are allocated.
_Avoid_: Logical Index, Tree Key

**Index Manifest**:
The authoritative format, configuration, and lifecycle state of one existing Logical Index.
_Avoid_: Tree root, process configuration

**Persistent Format**:
The versioned canonical encoding contract for Logical Keys, stored values, adapter physical keys, and byte-determining algorithms.
_Avoid_: Interchange format, process wire protocol

**Sharded Forest**:
A set of disjoint K-means trees in one Logical Index where each Vector Record belongs to exactly one tree.
_Avoid_: Randomized-tree ensemble, replicated forest

**Tree Key**:
The encoded values of declared Vector Record fields that select one tree in a Sharded Forest.
_Avoid_: Partition key, record ID

**Tree Manifest**:
The directory entry and Partition Key allocation state for one Tree Key.
_Avoid_: Index Manifest, root partition

**Tree Fan-out**:
A search over predicate-selected or budget-bounded enumerated Tree Keys governed by one global Search Budget.
_Avoid_: Replicated-tree search, unbounded parallelism

**Partition Key**:
The stable identity of one partition within a Tree Key.
_Avoid_: Tree Key, record ID

**KV Backend**:
A storage implementation that satisfies KTANN's common transactional and ordered-key contract.
_Avoid_: Database driver, storage engine

**Backend Hard Limit**:
A stable physical or transactional limit imposed by the underlying storage engine.
_Avoid_: Admission budget, logical limit

**Backend Admission Budget**:
A conservative adapter policy used to bound KTANN transaction work early before hitting engine limits.
_Avoid_: Hard limit, retry policy

**Foreground Mutation**:
A user-visible data change whose source data and required leaf-index changes commit atomically.
_Avoid_: Incremental fixup, background update

**Vector Record**:
The KTANN-defined canonical source entity containing a record ID, original vector, declared nullable filter values, and optional opaque payload.
_Avoid_: Business row, index entry

**Record Location**:
The authoritative mapping from a Vector Record to its one current Tree Key and Leaf Partition.
_Avoid_: Approximate route, membership set

**Opaque Payload**:
Optional non-indexed business bytes associated with one Vector Record.
_Avoid_: Filter field, stored vector

**Structure Maintenance**:
An asynchronous topology change such as splitting or merging partitions that preserves searchability throughout every durable intermediate state.
_Avoid_: Foreground mutation, rebuild

**Split Threshold**:
The configured entry count for a partition's level (leaf or internal) that makes a Ready partition actionable for split without synchronously limiting its size.
_Avoid_: Hard partition limit, target partition size

**Balanced Binary K-means Split**:
A deterministic two-way partition split that repeatedly assigns half of the entries to each cluster by their relative distance to the two centroids.
_Avoid_: Nearest-centroid split, random K-means initialization

**Split Target**:
A partition in `ReceivingSplit` state that is searchable and may receive redirected or migrated entries from its declared source, but cannot itself split or merge until that source is drained.
_Avoid_: Ready partition, staging-only partition

**Leaf Partition**:
A lowest-level partition containing derived index entries for a bounded region of vector space.
_Avoid_: Shard, bucket

**Leaf Entry**:
A searchable derived projection of one Vector Record within a Leaf Partition, keyed by Record ID and storing non-Tree-Key filter fields and a RaBitQ code relative to its Leaf Partition's encoding center.
_Avoid_: Vector Record, search result

**Local Graph Index**:
A Logical Index with per-partition local HNSW routing graphs maintained asynchronously from committed internal Child Entry membership.
_Avoid_: Global HNSW graph, staging graph

**Child Entry**:
An internal-partition entry containing one child Partition Key and its immutable centroid projection.
_Avoid_: Parent pointer, Leaf Entry

**Filter Predicate**:
An arbitrarily nested boolean expression over typed fields that every returned Vector Record must satisfy under SQL `WHERE`-style three-valued logic.
_Avoid_: Partition pruning hint, post-filter

**Search Budget**:
A hard per-query bound on Tree Key enumeration and visited partitions under which the requested result count is an upper limit rather than a fill guarantee.
_Avoid_: Exact top-k guarantee, timeout

**Search Hit**:
A nearest-neighbor result containing only a Record ID and its exact distance.
_Avoid_: Vector Record, payload projection

**Search Outcome**:
A successful search response containing Search Hits, observational work usage, and which caller budget dimensions prevented pending work.
_Avoid_: Exact top-k result, timeout error

**Partition Synopsis**:
A conservative leaf-level summary over synopsis-tracked non-Tree-Key fields that propagates possible SQL truth values to prove `NoMatch` or `AllMatch`.
_Avoid_: Exact filter, statistics hint

**Partition Header**:
Small mutable operational metadata recording a partition's structure (level, advisory parent hint, inline transition state), exact entry count, and monotonic cache epoch, plus internal child-membership and graph-freshness metadata. Only Structure Maintenance changes a partition's structure; a Leaf Partition's count and epoch live in its Leaf Counter.
_Avoid_: Weak count hint, separate state key

**Leaf Counter**:
The part of a Leaf Partition's Partition Header holding its exact entry count and cache epoch, changed only by commutative additions so concurrent membership changes to one leaf never conflict.
_Avoid_: Approximate count, sharded counter

**Partition Cache**:
A runtime-owned, byte-bounded cache of snapshot-epoch-validated decoded partition bodies, persisted synopses, and validated `Ready`-leaf record vectors.
_Avoid_: Persistent cache, pinned-root map

**Fixup Worker**:
A background worker that advances Structure Maintenance.
_Avoid_: Maintenance owner, leader

**Maintenance Hint**:
An advisory index-scoped key present on every actionable partition: topology transitions maintain it, every leaf count change that does not fence the exact count marks it, and Structure Maintenance clears it only after revalidating exact state, so Fixup Workers recover pending maintenance without search-time writes.
_Avoid_: Durable job queue, lease

**Demand-Driven Maintenance**:
Asynchronous Structure Maintenance driven from committed actionable state and advisory Maintenance Hints without any durable worker, leader, or lease.
_Avoid_: Global maintenance owner, lease

**Index Verification**:
A bounded read-only audit of one Logical Index's persistent invariants that completes within one backend snapshot or returns no cross-snapshot conclusion.
_Avoid_: Search-time validation, automatic repair

**Input Snapshot**:
A finite, immutable, caller-owned directory of segmented canonical source records and an Input Manifest bound to an Index Configuration for Bulk Build.
_Avoid_: Backend snapshot, serving index

**Coarse Shard**:
A deterministic build-time partition of routing work produced from a bounded sample, existing only during Bulk Build and not as a serving partition.
_Avoid_: Leaf Partition, Tree Key

**Fixup Backlog**:
The process-local count of pending plus running actionable Fixups used to observe bounded Structure Maintenance work.
_Avoid_: Partition count, convergence state

**Build State**:
The index-scoped authoritative record for one `Building` Logical Index combining its immutable request identity with the claimed epoch, writer fence, bound Unit Plan, and terminal failure.
_Avoid_: Active manifest, durable work queue

**Stage Artifact**:
Opaque, versioned, checksummed bytes exchanged between Bulk Build stage primitives, bound to one Build Plan and addressed by a public routing key.
_Avoid_: Shard file, persistent format

**Unit Plan**:
The deterministic partition of one Bulk Build's serving emission into Build Units, each owning a fixed set of serving keys; claiming an epoch binds it.
_Avoid_: Schedule, work queue

**Build Unit**:
One deterministic emission task of a Unit Plan whose every attempt writes the same serving keys with the same bytes.
_Avoid_: Lease, task attempt

**Unit Receipt**:
The plain record of what one Build Unit wrote under an epoch — Record-ID interval, Partition Key spans, Tree Manifest high-water marks, counts, and conservation digests — checked as a complete set before publication.
_Avoid_: Signed token, checkpoint

## Relationships

- A **Logical Index** contains exactly one **Sharded Forest**, uses one **KV Backend**, and owns **Vector Records** of one fixed dimension.
- A **Backend Namespace** contains zero or more named **Logical Indexes**; an **Index Name** identifies at most one current **Logical Index** and may name a new one after drop completes.
- A **Logical Index** has one **Index Manifest** until drop completes; **Persistent Format** version is bound in the manifest and never migrated in place.
- A **Sharded Forest** contains zero or more disjoint trees identified by distinct **Tree Keys**; each existing **Tree Key** has one **Tree Manifest**.
- A **Vector Record** belongs to one tree selected by its **Tree Key**, has zero or one **Opaque Payload**, and in every committed Active state has one **Record Location** and one corresponding **Leaf Entry** (**Foreground Mutations** update all of them atomically).
- Every **Leaf Partition** is at level 1 and holds **Leaf Entries**; partitions above level 1 hold **Child Entries**. Every non-root partition has one incoming **Child Entry** in one parent partition (except a root **Split Target** held exclusively by the root's `DrainingSplit` state until completion).
- A **Partition Header** tracks an exact entry count; reaching zero is sufficient for structural removal without rescanning entries.
- **Structure Maintenance** keeps every committed Active topology state searchable without a durable work queue, global owner, or lease; search is strictly read-only, and missed work recovers via **Maintenance Hints**.
- A **Filter Predicate** enforces exact SQL three-valued eligibility on every returned hit; **Partition Synopses** only prune work conservatively and never replace exact filtering.
- A **Local Graph Index** binds an asynchronously maintained, snapshot-validated local HNSW graph to each sufficiently large internal partition while preserving the tree as the authoritative storage and maintenance structure.
- A **Search Outcome** is governed by one **Search Budget** across **Tree Fan-out**, traversal, and exact reranking over one consistent backend snapshot; results depend only on the snapshot and budgets, not on **Partition Cache** warmth.
- **Bulk Build** reserves a hidden `Building` **Logical Index** with a **Build State**, exchanges **Stage Artifacts** across **Coarse Shards**, writes serving data through the **Build Units** of one claimed **Unit Plan**, and atomically transitions the index to Active once one **Unit Receipt** per unit verifies exact membership and tree closure.
- **Index Verification** runs read-only within one snapshot alongside foreground work and never mutates or repairs persistent state.
