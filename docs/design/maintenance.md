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
| `Ready` | Initial root, split target promotion, merge N/A | Visited via root or incoming `ChildEntry` | Accepts all; updates primary `Header` + `Synopsis` | None | Present iff oversized, undersized non-root, or graph-actionable internal |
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
present, and deletes the sidecar keys as both targets become `Ready`. Every internal membership commit (`expose_split_targets`, `relocate_child_entries`,
`finalize_split`, `finalize_merge`, and root split promotion) increments the
touched internal partition's `Header::cache_epoch` by `+1`, increments
`child_edits` by `added.len() + removed.len()`, updates `child_digest`, stages
one `ChildDelta` at `new_cache_epoch`, and deletes any expired `ChildDelta` at
`new_cache_epoch - CHILD_DELTA_WINDOW`. On non-root completion, the transaction
validates the unique incoming `ChildEntry` and removes the source via
transactional range clear or bounded point deletes of its fixed metadata keys
(plus any retained internal `ChildDelta`/`GraphDescriptor`/`GraphChunk` keys;
see [Storage](storage.md#8-partition-deletion)). Root completion converts
`PartitionKey(1)` in place into a `Ready` internal root holding the two target
`ChildEntry` edges.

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

## 7. Decoupled asynchronous local graph maintenance

All indexes — both Local Graph Indexes and non-graph indexes — run the exact
same unified `split` and `merge` topology engine
([ADR 0029](../adr/0029-atomic-local-graph-updates.md)). Topology transactions
never synchronously build, patch, or rewrite persisted HNSW graphs, never enforce
a graph headroom ceiling or single-receiver drain cap, and never block child
splits into a `ReceivingSplit` internal parent.

Instead, [`maintenance::graph`](../../src/maintenance/graph.rs) executes local
graph builds, soft-drift rebuilds, and below-`64` drops asynchronously as
single-partition write transactions:

1. **Pre-`Ready` independent target builds**: When an internal `DrainingSplit`
   source reaches `entry_count == 0` on a Local Graph Index, `split::advance_observed`
   runs `graph::build_target_before_finalize` for each `ReceivingSplit` target
   (`left`, `right`) with `entry_count >= GRAPH_MIN_NODES && graph_epoch == 0`
   before calling `finalize_split`. Each target commits in its own independent
   single-partition transaction with zero parent lock contention; crash recovery
   resumes cleanly because `MaintenanceHint` stays on the draining source until
   finalization.
2. **Steady-state `Ready` graph fixups**: `fixup::action` dispatches `Ready`
   internal partitions with `needs_graph_maintenance` (missing graph at
   `>= 64` entries, edit drift `child_edits - graph_edits >= graph_drift_soft`,
   or stale graph at `< 64` entries) to `graph::advance_observed` whenever the
   partition is not already eligible for split or merge.
3. **Livelock-free single-partition publication**: `GraphMaintenance` deduplicates
   local rebuilds per partition and bounds concurrent blocking builds by
   worker count. Builds load the snapshot internal body (reusing warm
   `PartitionCache` and `ChildDelta` catch-up), construct `GraphRecords`
   off-transaction, and commit under monotonic `header.graph_epoch < build_epoch`
   fencing without bumping `cache_epoch` or writing a `ChildDelta` — reusing the
   prebuilt `GraphRecords` in RAM across `RetryableAbort` retries with zero CPU
   redo, and seeding `PartitionCache` only after known commit success
   ([Partition-local HNSW](partition-local-hnsw.md#decoupled-asynchronous-graph-maintenance)).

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
