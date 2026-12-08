# Foreground Mutation and Structure Maintenance

This module owns record routing, exact foreground membership changes, binary
K-means tree shape, and persistent split/merge state machines.

## 1. Foreground mutation protocol

Foreground writes execute along a single atomic pipeline across
[`runtime::writes`](../../src/runtime/writes.rs) ->
[`maintenance::mutation`](../../src/maintenance/mutation.rs) ->
[`maintenance::routing`](../../src/maintenance/routing.rs) ->
[`storage::membership`](../../src/storage/membership.rs):

1. **Validate, preprocess, & pre-encode (`prepare_all`)**: Before opening any
   transaction, validate record IDs, vector finiteness/dimension, field schemas,
   optional payload sizes, and batch ID uniqueness; preprocess/rotate vectors,
   precompute absolute `i8` RaBitQ codes, and pre-encode canonical
   `VectorRecord`, `OpaquePayload`, and `LeafEntry` bytes once so retries
   perform zero cloning or re-encoding.
2. **Transaction & Manifest check**: Open a fresh `WriteTxn` and update-protect
   + validate the `Active` `IndexManifest`.
3. **Hoisted Record/Location reads**: For batches containing upserts or deletes,
   batch-read `[VectorRecord, RecordLocation]` with update protection in the
   earliest round trip (piggybacking insert `VectorRecord` existence checks in
   mixed batches; pure insert batches fold `VectorRecord` into the post-descent
   validation/prefetch batch). Deletes follow exact stored `RecordLocation`
   without routing; upserts route via the new Tree Key (and treat a Tree Key or
   leaf change as an atomic move).
4. **Grouped tree descent (`descend_grouped_with_beam`)**: For inserts and
   upserts, group vectors by distinct Tree Key so each steady-state tree reads
   only `Header(PartitionKey::ROOT)` (skipping `TreeManifest`) and each visited
   internal partition once per attempt:
   - Missing Tree Keys lazily create the `TreeManifest` and initial empty level-1
     root (`tree_manifest::create_tree`); concurrent racers retry on unique
     insertion conflict.
   - Internal bodies load via `visit_internal_bodies` and unified
     `scan_bodies_lockstep` ([ADR 0023](../adr/0023-committed-internal-routing-cache.md)),
     reusing epoch-validated `Arc<InternalBody>` / `InternalGraphBody` cache
     entries during pre-mutation preparation (falling back to bounded lockstep
     scans when cache is disabled or oversized).
   - Following [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), steady-state
     `Ready` partitions read `LogicalKey::Header` without `LogicalKey::State`
     (validating `State` fail-closed only when non-`Ready`); graph-enabled
     indexes score internal bodies with `< 1,024` children exactly and `>= 1,024`
     via local HNSW using `placement_distance_validated`
     ([Partition-local HNSW](partition-local-hnsw.md#foreground-write-routing)),
     validating unique parent ownership only for HNSW-selected children.
   - All descent authority reads stay plain (`Snapshot`) regardless of
     `write_beam_size` or wave size so unchosen sibling leaves and
     `DrainingSplit` / `Merging` sources are never locked before redirect
     (preserving [ADR 0014](../adr/0014-expose-then-drain-splits.md)
     `DrainHeader` conflict isolation); only the final chosen target `Header`s
     are update-protected in the combined `warm_for_update` batch below.
   - Encountering `DrainingSplit` redirects to the nearer persisted target
     centroid (update-protecting the source's `DrainingSplit` `State` key rather
     than parent edges). Encountering `Merging` selects a current same-level
     `Ready` target via bounded O(log N) top-`K` (`K = 16`) descent with a
     stop-on-first-`Ready` fallback (retrying under the shared `RetryPolicy` and
     returning `ContentionExhausted` if none exists).
5. **Combined conflict protection & `LeafAccumulator` commit**: Merge route
   validation keys (`Header(target)`, incoming `ChildEntry` or `DrainingSplit`
   `State`) and remaining membership reads (`VectorRecord`, `LeafEntry`, source
   `Header`, target `Synopsis`) into one `warm_for_update` round trip.
   `LeafAccumulator` coalesces all batch changes per touched leaf (staging
   pre-encoded `VectorRecord`, `OpaquePayload`, and `LeafEntry` bytes alongside
   `RecordLocation`, primary `Header` counts/epochs, primary `Synopsis`
   expansions, and atomic `MaintenanceHint` boundary transitions) and flushes
   in canonical key order via `flush_actionable` + `apply_final`. On a level-1
   `ReceivingSplit` leaf, inserts/same-leaf upserts touch only primary `Header`
   and `Synopsis`; deletes/cross-leaf move-outs decrement primary `Header` while
   positive and fall through to `DrainHeader` only when primary count is already
   zero.
6. **Retry vs unknown outcome & post-commit offers**: Definite
   `RetryableAbort` or `NoReadyMergeTarget` discards all routes and replays the
   complete attempt from a fresh snapshot under one shared `RetryPolicy`
   (`ContentionExhausted` on exhaustion); `CommitOutcomeUnknown` returns
   immediately without retry. After commit, `LeafAccumulator::flush_actionable`
   emits only leaves that crossed the actionable boundary (`false -> true`) or
   periodic oversize multiples (`entry_count / max > initial / max`) for
   best-effort offering to the Runtime's `FixupQueue`.

## 2. Tree shape

Foreground insertion lazily installs one initial leaf root (`PartitionKey(1)`)
with its `TreeManifest` for each new Tree Key. Level `1` is a Leaf Partition;
levels `> 1` contain Child Entries. Partition Keys are never reused. An
ordinary non-root split creates two targets and removes the drained source;
root `PartitionKey(1)` converts in place to an internal root only after
draining, keeping every committed state searchable from one entry point.

Split and merge thresholds select leaf bounds at level 1 and internal bounds
above level 1; roots use their current level's split threshold and never merge
or collapse. Merge is eligible only for a `Ready` non-root partition below its
level's minimum; targets are reselected dynamically per drain batch rather than
persisted.

## 3. State-machine rules

Every durable transition writes `PartitionState` with `started_at_unix_millis`
(`0` denotes unavailable wall time). All five states remain searchable:

| `PartitionState` | Entry trigger | Search traversal | Foreground Insert / Upsert / Delete | Level-1 sidecars | `MaintenanceHint` |
| --- | --- | --- | --- | --- | --- |
| `Ready` | Initial root, split target promotion, merge N/A | Visited via root or incoming `ChildEntry` | Accepts all; updates primary `Header` + `Synopsis` | None | Present iff oversized or undersized non-root |
| `Splitting { left, right }` | `Ready` crosses level max | Visited normally (targets not yet exposed) | Accepts all; updates primary `Header` + `Synopsis` | None | Present on source |
| `ReceivingSplit { source }` | Atomic split exposure | Visited via own incoming `ChildEntry` (root-split targets injected by root) | Accepts inserts/relocations on primary `Header`/`Synopsis`; deletes/move-outs decrement primary `Header`, then `DrainHeader` if primary is 0 | Level-1 only: `DrainHeader` (+ `DrainSynopsis` if synopsis-tracked) | Absent (owned by draining source) |
| `DrainingSplit { left, right }` | Atomic split exposure | Non-root via `ChildEntry`; root injects `left`/`right` | Redirects inserts/upserts to nearer target; deletes follow `RecordLocation` | None | Present on source |
| `Merging` | Undersized non-root `Ready` with `>= 1` `Ready` peer | Visited normally | Rejects inserts; relocates upserts to `Ready` peer; deletes follow `RecordLocation` | None | Present on source |

## 4. Split

### 4.1 Start, train, and expose

A short start transaction update-protects an oversized `Ready` partition,
revalidates its threshold, reserves two never-reused target Partition Keys, and
writes `Splitting { left, right }`.

Split training (`maintenance::training`) reads the complete source through one
consistent snapshot and runs at most ten deterministic balanced Lloyd rounds
outside any write lock (farthest-pair seeding, ordering by distance difference
under `clustering_metric`, assigning `floor(n/2)` to the left cluster with ID
tie-breaking, normalizing Cosine centroids). Because `Splitting` continues
accepting foreground writes, a source shrinking below two entries emits
degenerate centroids (the single entry replicated, or zero vectors if empty) so
any committed split can advance.

One atomic exposure transaction unique-creates both targets as
`ReceivingSplit { source }` with their persisted centroids (and level-1
`DrainHeader` / optional `DrainSynopsis` sidecars), installs both `ChildEntry`
edges into the source's current parent (for non-root splits), and transitions
the source to `DrainingSplit { left, right }`. Exposure update-protects the
source authority pair and current incoming topology; a `Splitting` source with
already-installed targets fails closed as `Corruption`.

### 4.2 Drain

Each drain iteration reads a bounded lowest-key source-entry page from the
validated snapshot (extracting leaf Record IDs directly from raw keys without
decoding `LeafEntry` payloads), loads `VectorRecord`s and computes routing
vectors/distances in that read snapshot, closes that snapshot, opens a short
write transaction, and revalidates raw `LeafEntry` + `RecordLocation` keys
without reading `VectorRecord`s or running FWHT inside the write transaction.
Each still-present entry copies its validated raw `LeafEntry` bytes verbatim to
its chosen target (skipping concurrently deleted entries; any remaining
inconsistency is `Corruption`):

- Leaf relocation derives the largest batch fitting the `AdmissionBudget`
  (accounting for worst-case two-target split or distinct-target merge charges),
  capped at `2 * max_leaf_partition_entries` so newly-split leaves (`max + 1`)
  drain in a single transaction instead of leaving a one-entry tail.
- Level-1 split draining writes target `DrainHeader` (and `DrainSynopsis` when
  present) while validating target state via `State` alone — keeping primary
  `Header` and `Synopsis` uncontended with concurrent foreground writes.
- Drain placement normally chooses the nearer target centroid under
  `clustering_metric`, reserving remaining entries when needed so each target can
  reach the level minimum (reading level-1 target primary `Header`s without
  update protection plus protected `DrainHeader` counts).

### 4.3 Complete

Exact source `Header` count `0` is the sole proof that draining is complete; no
entry rescan runs. For a level-1 split, completion atomically folds each
target's `DrainHeader` into primary `Header` (`entry_count = header + drain`,
`cache_epoch = header + drain + 1`), unions `DrainSynopsis` into `Synopsis` when
present, and deletes the sidecar keys as both targets become `Ready`. On
non-root completion, the transaction validates the unique incoming `ChildEntry`
and removes the source via transactional range clear or bounded point deletes of
its fixed metadata keys ([Storage](storage.md#8-partition-deletion)). Root
completion converts `PartitionKey(1)` in place into a `Ready` internal root
holding the two target `ChildEntry` edges.

## 5. Merge

A worker encountering an eligible undersized non-root `Ready` partition locks its
incoming edge and verifies at least one legal same-level `Ready` target exists
before setting `Merging` (scanning raw `ChildEntry` keys in bounded chunks and
short-circuiting on the first `Ready` peer). `Merging` stores no fixed target
and no drain cursor: each batch selects current `Ready` targets via bounded
O(log N) cached/HNSW top-`K` (`K = 16`) descent under `clustering_metric`
(reading `Header`s only for top-`K` peers, falling back to a stop-on-first-`Ready`
peer scan only when all top-`K` candidates are non-`Ready`) and moves entries
atomically using the raw zero-`VectorRecord` relocation path.
If no `Ready` target exists, the searchable `Merging` source remains and reports
`FixupExecution::Stalled`; it never creates a target or reverts to `Ready`. Once
exact count hits `0`, completion validates the incoming edge and removes the
source prefix or fixed metadata keys atomically without changing target state.

## 6. Contention and recovery

Foreground mutations never wait for a whole split/merge; conflicts replay the
whole mutation from a fresh snapshot. Independently rediscovered `Splitting`,
`DrainingSplit`, or `Merging` states require the runtime's
[recovery age check](runtime-operations.md#32-recovery-age-and-timestamps) before
assistance; progressing workers continue without delay.

All transitions update `MaintenanceHint` keys atomically in the same
transaction (`begin_split`, `expose_split_targets`, `begin_merge`, merge
relocations, and completion/retirement across both clear-range and point-delete
branches). Natural invariant violations fail closed as `Corruption` without
automatic repair.

## 7. Graph-aware topology

[`maintenance::graph_topology`](../../src/maintenance/graph_topology.rs) wraps
topology transitions with atomic local graph publication
([ADR 0029](../adr/0029-atomic-local-graph-updates.md)) along one ordered
critical path:

1. **Snapshot plan & early training**: Inspect source/receiver state in a read
   snapshot; if the source is `Splitting`, train target centroids before
   acquiring graph body locks.
2. **`PartitionKey`-ordered body guards**: Acquire process-local
   `GraphMaintenance` locks over participating internal bodies in ascending
   `PartitionKey` order (including the split-drain balancing sibling; incoming
   edges resolve via exact `(parent, child)` point reads so independent parents
   never co-lock). If waiting occurs, refresh the snapshot and re-resolve
   ownership after lock acquisition.
3. **Private CSR preparation (`storage::graph_transitions`)**: Under
   `GraphMemoryModel` admission, reuse matching epoch-validated cached
   `Arc<InternalBody>` + `Graph` topologies (running full centroid `identity()`
   and layer-0 reachability checks first if the cached body came from a cold
   search load) or scan misses, then prepare updated flat-CSR payloads outside
   any write transaction.
4. **Fenced atomic commit**: Protect source versions (`protect_sources`), apply
   child/header/state edits, and publish replacement `GraphDescriptor` +
   `GraphChunk` records + obsolete tail deletes (`publish_batch`) in one
   transaction under the `900,000`-byte authority envelope
   ([Partition-local HNSW](partition-local-hnsw.md#resource-admission-and-failures)).
5. **Post-commit cache seed**: Seed prepared immutable `InternalGraphBody`
   entries into `PartitionCache` only after known successful commit.

Internal drains move one receiver per transaction, child split exposure waits
for `ReceivingSplit` parent headroom, state-only transitions preserve body
epochs and graphs, and leaf membership edits never rebuild parent graphs.

## 8. Validation

- State-machine tables test every state, transition, traversal rule, retry
  point, and adapter capability branch.
- Model histories interleave mutation, split, merge, root transitions, process
  and queue loss, conflicts, and unknown outcomes while asserting exact
  membership and searchability after every commit.
- Focused tests cover Tree Key moves, monotonic synopsis expansion, allocator
  gaps, deterministic training ties, target reselection, terminal deletions, and
  cold intermediate states.
- Contention benchmarks measure retries and write amplification without
  weakening invariants.
