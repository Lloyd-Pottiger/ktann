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
   internal partition once per attempt; batches spanning multiple Tree Keys
   coalesce all initial `Header(PartitionKey::ROOT)` reads into one plain
   `batch_get` (and coalesce missing `TreeManifest` locks into one
   `warm_for_update` when creating multiple new trees):
   - Missing Tree Keys lazily create the `TreeManifest` and initial empty level-1
     root (`tree_manifest::create_tree`); concurrent racers retry on unique
     insertion conflict.
   - Internal bodies load via `visit_internal_bodies` and unified
     `scan_bodies_lockstep` ([ADR 0023](../adr/0023-committed-internal-routing-cache.md)),
     reusing epoch-validated `Arc<InternalBody>` / `InternalGraphBody` cache
     entries during pre-mutation preparation (falling back to bounded lockstep
     scans when cache is disabled or oversized).
   - Partition state is inline inside single-key `LogicalKey::Header`;
     graph-enabled indexes score internal bodies with `< 1,024` children exactly
     and `>= 1,024` via local HNSW using `placement_distance_validated`
     ([Partition-local HNSW](partition-local-hnsw.md#foreground-write-routing)),
     validating unique parent ownership only for HNSW-selected children
     ([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)).
   - All descent authority reads stay plain (`Snapshot`) regardless of
     `write_beam_size` or wave size so unchosen sibling leaves and
     `DrainingSplit` / `Merging` sources are never locked before redirect
     (preserving [ADR 0014](../adr/0014-expose-then-drain-splits.md)
     `DrainHeader` conflict isolation); only the final chosen target `Header`s
     are update-protected in the combined `warm_for_update` batch below.
   - Encountering `DrainingSplit` redirects to the nearer transient target
     `Centroid`, and write validation locks ONLY `Header(target)` (verifying
     its inline `ReceivingSplit { source }` — never locking `Header(source)` so
     redirected foreground inserts never conflict with background split drain
     batches updating `Header(source)`). Encountering `Merging` selects a
     current same-level `Ready` target via bounded O(log N) top-`K` (`K = 16`)
     descent with a stop-on-first-`Ready` fallback (retrying under the shared
     `RetryPolicy` and returning `ContentionExhausted` if none exists).
5. **Combined conflict protection & `LeafAccumulator` commit**: Merge route
   validation keys (`Header(target)` and, for ordinary non-redirected non-root
   leaves, incoming `ChildEntry`) and remaining membership reads (`VectorRecord`,
   `LeafEntry`, source `Header`, target `Synopsis`) into one `warm_for_update`
   round trip.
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
ordinary non-root split creates two targets and removes the retired source;
root `PartitionKey(1)` converts in place to an internal root either atomically
during a single-transaction leaf split or after draining, keeping every
committed state searchable from one entry point.

Split and merge thresholds select leaf bounds at level 1 and internal bounds
above level 1; roots use their current level's split threshold and never merge
or collapse. Merge is eligible only for a `Ready` non-root partition below its
level's minimum; targets are reselected dynamically per drain batch rather than
persisted.

## 3. State-machine rules

Every durable transition is stored inline inside single-key `PartitionHeader`
(no separate `State` key and no wall-clock timestamps). All four states remain
searchable:

| `PartitionTransition` | Entry trigger | Search traversal | Foreground Insert / Upsert / Delete | Level-1 sidecars | `MaintenanceHint` |
| --- | --- | --- | --- | --- | --- |
| `Ready` | Initial root, 1-txn atomic leaf split targets, split target promotion | Visited via root or incoming `ChildEntry` | Accepts all; updates primary `Header` + `Synopsis` | None | Present iff oversized, undersized non-root, or graph-actionable internal |
| `ReceivingSplit { source }` | Atomic split exposure | Visited via own incoming `ChildEntry` (root-split targets injected by root's inline `Header`) | Accepts inserts/relocations on primary `Header`/`Synopsis`; deletes/move-outs decrement primary `Header`, then `DrainHeader` if primary is 0 | Transient `Centroid`; level-1 also `DrainHeader { source }` (+ `DrainSynopsis` if synopsis-tracked) | Absent (owned by draining source) |
| `DrainingSplit { left, right }` | Atomic split exposure from over-max `Ready` | Non-root via `ChildEntry`; root injects `left`/`right` directly from root `Header` | Redirects inserts/upserts to nearer target; deletes follow `RecordLocation` | None | Present on source |
| `Merging` | Undersized non-root `Ready` with `>= 1` `Ready` peer | Visited normally | Rejects inserts; relocates upserts to `Ready` peer; deletes follow `RecordLocation` | None | Present on source |

## 4. Split

A split uses a 1-transaction atomic fast path (`split_leaf_atomic`) for cold
and warm level-1 leaves, falling back within the same transaction to the
multi-step expose-then-drain protocol (`Ready -> DrainingSplit -> completed`)
for concurrently mutated hot leaves, over-budget leaves, and all internal
partitions (`level > 1`) ([ADR 0014](../adr/0014-expose-then-drain-splits.md)).

### 4.1 Train and atomically split or expose

#### 1-transaction atomic leaf split (`split_leaf_atomic`)

When `split::advance_observed` observes an over-maximum `Ready` leaf
(`level == 1`, `entry_count > max_leaf_partition_entries`):

1. **Snapshot plan outside write locks (`train_leaf_split_snapshot`)**: Reusing
   the caller's validated read snapshot at
   `snapshot_epoch = Header(L).cache_epoch()`, load all validated raw
   `LeafEntry` bytes and preprocessed `VectorRecord` routing vectors, close the
   read snapshot, and run deterministic balanced Lloyd training
   ([ADR 0015](../adr/0015-incremental-binary-kmeans-tree.md)) to
   produce bit-identical `(left_centroid, right_centroid)`. Partition all
   entries using the exact `SplitBalance` tie-breaking rule (`left < right`)
   and compute exact `left`/`right` `PartitionSynopsis` values in memory when
   `manifest.has_synopsis()`. No admission estimate is made here: the write
   transaction's `MutationBuilder` admission is the single budget authority.
2. **Reserve target keys & minimal lock set**: Reserve `(left, right)` from the
   Runtime's ADR 0013 `PartitionKeyPool` before opening the write transaction
   (or inline from `TreeManifest` for standalone callers). The write transaction
   update-protects only 4 conflict keys for non-root splits (`Manifest` via
   `open_validated_write`, `Header(L)`, and O(1) `resolve_and_lock_parent` ->
   `[Header(P), ChildEntry(P, L)]`) and only 2 conflict keys for root splits
   (`Manifest`, `Header(ROOT)`), revalidating `Ready && level == 1 && entry_count > max_leaf`.
3. **Atomic commit (`cache_epoch == snapshot_epoch`)**: Because every mutation
   to a `Ready` leaf unconditionally increments `Header(L).cache_epoch()`, an
   unchanged epoch proves all snapshot `LeafEntry`s and `RecordLocation`s remain
   untouched. One `MutationBuilder` atomically creates `Ready` `left` and
   `right` (`level=1`, exact counts, `cache_epoch=1`, exact `parent_hint`, exact
   `Synopsis`es if enabled, zero `DrainHeader`/`DrainSynopsis`/`Centroid`
   sidecars, and `MaintenanceHint` only if still actionable), copies raw
   `LeafEntry` bytes verbatim, repoints `RecordLocation`s (write-conflicting any
   racing remote delete/upsert for strict serializability), deletes
   `MaintenanceHint(L)`, and switches topology:
   - **Non-root (`L != PartitionKey(1)`)**: deletes `ChildEntry(P, L)`, installs
     `ChildEntry(P, left)` and `ChildEntry(P, right)`, updates `Header(P)`
     (`entry_count + 1`, `cache_epoch + 1`, `child_edits + 3`, homomorphic
     `child_digest - H(L) + H(left) + H(right)`), stages ONE
     `ChildDelta(P, new_epoch) = { added: [left, right], removed: [L] }` (plus
     rolling-window expiry delete), updates `MaintenanceHint(P)` on actionable
     or graph-drift boundary crossings, and retires `L` via `TransactionalClear`
     (`txn.apply` + `txn.clear_range(partition_prefix(L))`) or `PointDeletes`
     (`Header(L)`, optional `Synopsis(L)`, and all `LeafEntry(L, id)`).
   - **Root (`L == PartitionKey(1)`)**: promotes `ROOT` in place from level 1 to
     level 2 using point deletes only (never `clear_range(ROOT)`) for all
     `LeafEntry(ROOT, id)` and optional `Synopsis(ROOT)`, installs
     `ChildEntry(ROOT, left/right)`, updates `Header(ROOT)` (`level=2`,
     `entry_count=2`, `cache_epoch + 1`, `parent_hint=None`, `Ready`,
     `child_edits=2`, `graph_epoch=0`, `graph_edits=0`,
     `child_digest = H(left) + H(right)`), stages
     `ChildDelta(ROOT, new_epoch) = { added: [left, right], removed: [] }`, and
     clears `MaintenanceHint(ROOT)`.
4. **Same-transaction `expose_split` fallback**: If
   `Header(L).cache_epoch() != snapshot_epoch` (concurrent mutation) or if
   staging the mutation set exceeds `AdmissionBudget` or
   `MAX_TXN_AFFECTED_BYTES` (`LimitExceeded` from `MutationBuilder` or a failed
   `can_apply_with_clear` check), the exact same write transaction reuses the already-trained `(left_centroid, right_centroid)`
   and reserved `(left, right)` keys to commit `expose_split`
   (`Ready -> DrainingSplit` + `ReceivingSplit` targets) without returning
   `LimitExceeded` or repeating training.

#### Expose-then-drain fallback and internal splits (`expose_split`)

Internal splits (`level > 1`) and fallback leaf splits use a direct 2-state
protocol (`Ready -> DrainingSplit -> completed`):

1. **Train outside write locks (`maintenance::training`)**: From the validated
   read snapshot that observed an over-maximum `Ready` partition (`entry_count > max >= 2`),
   read the complete source and run at most ten deterministic balanced Lloyd
   rounds outside any write lock (farthest-pair seeding, ordering by distance
   difference under `clustering_metric`, assigning `floor(n/2)` to the left
   cluster with ID tie-breaking, normalizing Cosine centroids). Sources with
   fewer than two entries fail closed as `Corruption`.
2. **Reserve target keys & atomically expose (`expose_split`)**: Before opening
   the write transaction, reserve two never-reused target Partition Keys from
   the Runtime's ADR 0013 `PartitionKeyPool` (or inline from `TreeManifest` for
   standalone callers). One atomic write transaction update-protects
   `Header(source)` (revalidating `Ready && entry_count > max`), resolves and
   update-protects the non-root parent via O(1) advisory `parent_hint`
   (`resolve_and_lock_parent`, falling back to bounded root-down edge discovery
   only on hint miss), creates both `ReceivingSplit { source }` targets
   (without reading their never-reused keys) with exact `parent_hint`, transient `LogicalKey::Centroid`, and level-1
   `DrainHeader { source }` / optional `DrainSynopsis`, installs both
   `ChildEntry` edges into the parent (for non-root splits), transitions
   `source` directly to `DrainingSplit { left, right }`, and stages
   `MaintenanceHint` updates. On non-root exposure, the parent is offered as a
   follow-up only when it crosses an actionable boundary (`before <= max && after > max`),
   avoiding multi-writer stampedes on an already-oversized parent.

### 4.2 Drain

Split and merge share one two-phase bounded drain engine
([`maintenance::drain`](../../src/maintenance/drain.rs)). Each drain iteration
scans the source's lowest-key entries across bounded `1 MiB` pages inside one
validated read snapshot (extracting leaf Record IDs directly from raw keys
without decoding `LeafEntry` payloads), cuts the batch dynamically against
actual scanned key/value byte lengths, distinct target counts, `AdmissionBudget`,
and `MAX_TXN_AFFECTED_BYTES` (failing closed with `LimitExceeded` if even one
entry cannot fit), loads `VectorRecord`s and computes routing vectors/distances
in that read snapshot, closes the snapshot, opens a short write transaction, and
revalidates raw `LeafEntry` + `RecordLocation` (or `ChildEntry`) keys without
reading `VectorRecord`s or running FWHT inside the write transaction. The driver
passes its already-locked source and target headers/sidecars directly into
`storage::topology::relocation`, avoiding redundant header reads and decodes.
Each still-present entry copies its validated raw `LeafEntry` bytes verbatim to
its chosen target (skipping concurrently deleted entries; any remaining
inconsistency is `Corruption`):

- Leaf drain batches cut dynamically from actual scanned entry byte lengths and
  distinct targets (for merge, cutting the scanned prefix via
  `cut_merge_prefix` against actual distinct selected targets so Bloom/String
  schemas with few targets do not collapse), capped at
  `2 * max_leaf_partition_entries` so newly-split leaves (`max + 1`) drain in a
  single transaction instead of leaving a one-entry tail.
- Internal drain batches cut dynamically from actual scanned `ChildEntry` byte
  lengths up to a `4 MiB` physical mutation byte target (capped by
  `AdmissionBudget`, `MAX_TXN_AFFECTED_BYTES`, and `1,024` Child Entries per
  transaction), reducing internal drain transactions and `ChildDelta` epoch
  bumps on high-dimensional indexes.
- Level-1 split draining writes target `DrainHeader` (and `DrainSynopsis` when
  present) and validates `drain.source() == source` directly from `DrainHeader`
  without ever reading or locking `Header(target)` — keeping primary `Header`
  and `Synopsis` completely uncontended with concurrent foreground writes.
- Drain placement normally chooses the nearer transient target centroid under
  `clustering_metric`, reserving remaining entries when needed so each target can
  reach the level minimum (reading level-1 target primary `Header`s once in the
  read snapshot without update protection plus protected `DrainHeader` counts).

### 4.3 Complete

Exact source `Header` count `0` is the sole proof that draining is complete; no
entry rescan runs. Completion deletes both targets' transient
`LogicalKey::Centroid` keys as both targets promote to `Ready`. For a level-1
split, completion also atomically folds each target's `DrainHeader` into primary
`Header` (`entry_count = header + drain`, `cache_epoch = header + drain + 1`),
unions `DrainSynopsis` into `Synopsis` when present, and deletes both sidecar
keys. Every internal membership commit (`split_leaf_atomic`, `expose_split`,
`relocate_child_entries`, `finalize_split`, `merge_leaf_atomic`,
`finalize_merge`, and root split promotion) increments the touched internal
partition's `Header::cache_epoch` by `+1`, increments `child_edits` by
`added.len() + removed.len()`, updates `child_digest`, stages one `ChildDelta`
at `new_cache_epoch`, and deletes any expired `ChildDelta` at
`new_cache_epoch - CHILD_DELTA_WINDOW`. On non-root completion, the transaction
resolves and update-protects the unique incoming `ChildEntry` via
`resolve_and_lock_parent` and removes the source via transactional range clear
or bounded point deletes of its fixed metadata keys (plus any retained internal
`ChildDelta`/`GraphDescriptor`/`GraphChunk` keys; see
[Storage](storage.md#8-partition-deletion)). Root completion converts
`PartitionKey(1)` in place into a `Ready` internal root holding the two target
`ChildEntry` edges. Ancestor splits and merges never rewrite children's advisory
`parent_hint` fields ([ADR 0007](../adr/0007-exact-internal-membership-without-parent-pointers.md)).

## 5. Merge

A merge uses a 1-transaction atomic fast path (`merge_leaf_atomic`) for quiet
undersized non-root level-1 leaves, falling back within the same transaction to
the multi-step reselect-then-drain protocol (`Ready -> Merging -> completed`)
for concurrently mutated leaves, leaves whose planned targets/witness leave
`Ready`, over-budget leaves, and all internal partitions (`level > 1`)
([ADR 0008](../adr/0008-reselect-merge-targets.md)).

### 5.1 1-transaction atomic leaf merge (`merge_leaf_atomic`)

When `merge::advance_observed` observes an undersized non-root `Ready` leaf
(`level == 1`, `partition != PartitionKey(1)`,
`entry_count < min_leaf_partition_entries`):

1. **Snapshot plan outside write locks (`merge_leaf_start`)**: Reusing the
   caller's validated read snapshot at `snapshot_epoch = Header(L).cache_epoch()`:
   - **Empty leaf (`entry_count == 0`)**: locate one legal same-level `Ready`
     witness peer (`!= L`) via O(1) advisory `parent_hint` lookup with
     root-down fallback; if none exists, return `NoReadyTarget` without opening
     a write transaction.
   - **Non-empty leaf (`0 < entry_count < min_leaf`)**: if the minimum mutation
     count alone exceeds `AdmissionBudget::max_mutations`, skip planning and go
     straight to `begin_merge`. Otherwise scan all validated raw `LeafEntry`
     pairs (`training::load_leaf_source`, failing closed if the count disagrees
     with `Header(L).entry_count()`), load preprocessed routing vectors, select
     per-entry `Ready` targets via bounded O(log N) top-`K` (`K = 16`) descent,
     and close the read snapshot (returning `NoReadyTarget` if none exists).
2. **Atomic commit (`cache_epoch == snapshot_epoch`)**: Inside `merge_or_begin`,
   update-protect `Header(L)` (revalidating `Ready && level == 1 && entry_count
   < min_leaf`). When `cache_epoch == snapshot_epoch`, coalesce
   `[Header(parent_hint)?, ChildEntry(parent_hint, L)?, Header(witness | T_i)...,
   Synopsis(T_i)...]` into one `warm_for_update` round trip, revalidate that the
   witness or every distinct target `T_i` remains `Ready` at level 1, and
   resolve/lock the parent via `resolve_and_lock_parent`. For non-empty leaves,
   copy raw `LeafEntry` bytes verbatim, repoint `RecordLocation`s (write-conflicting
   any racing remote mutation), increment target `Header`s/`Synopsis`es and
   update target `MaintenanceHint`s. For both empty and non-empty leaves, delete
   `ChildEntry(P, L)`, update `Header(P)` (`entry_count - 1`, `cache_epoch + 1`,
   `child_edits + 1`, homomorphic `child_digest - H(L)`), stage ONE
   `ChildDelta(P, new_epoch) = { added: [], removed: [L] }` (plus window expiry
   delete), update `MaintenanceHint(P)`, delete `MaintenanceHint(L)`, and retire
   `L` via `TransactionalClear` or `PointDeletes` whenever the staged mutations
   fit `AdmissionBudget` and `MAX_TXN_AFFECTED_BYTES`.
3. **Same-transaction `begin_merge` fallback**: If `cache_epoch` changed, any
   target or witness left `Ready`, or staging exceeds `AdmissionBudget` /
   `MAX_TXN_AFFECTED_BYTES`, the exact same transaction falls back to
   `begin_merge` (`Ready -> Merging`, or `NoReadyTarget` if no legal `Ready`
   peer remains).

### 5.2 Multi-transaction reselect-then-drain (`Merging`)

Fallback leaf merges and all internal merges (`level > 1`) lock `source`'s
incoming edge and verify at least one legal same-level `Ready` target exists
before setting `Merging` (scanning raw `ChildEntry` keys in bounded chunks and
short-circuiting on the first `Ready` peer). `Merging` stores no fixed target
and no drain cursor: each batch selects current `Ready` targets via bounded
O(log N) cached/HNSW top-`K` (`K = 16`) descent under `clustering_metric`
(reading `Header`s only for top-`K` peers, falling back to a
stop-on-first-`Ready` peer scan only when all top-`K` candidates are
non-`Ready`) and moves entries atomically using the raw zero-`VectorRecord`
relocation path. If no `Ready` target exists, the searchable `Merging` source
remains and reports `FixupExecution::Stalled`; it never creates a target or
reverts to `Ready`. Once exact count hits `0`, completion resolves and validates
the incoming edge via `resolve_and_lock_parent` and removes the source prefix or
fixed metadata keys atomically without changing target state.

## 6. Contention and recovery

Foreground mutations never wait for a whole split/merge; conflicts replay the
whole mutation from a fresh snapshot. Externally rediscovered `DrainingSplit` or
`Merging` states pass through the runtime's clock-free
[progress-probe check](runtime-operations.md#32-clock-free-progress-probe-recovery)
before takeover; same-process work and retries continue without delay.

All transitions update hash-sharded `MaintenanceHint` keys atomically in the
same transaction (`split_leaf_atomic`, `expose_split`, `merge_leaf_atomic`,
`begin_merge`, merge relocations, and completion/retirement across both
clear-range and point-delete branches).
Natural invariant violations fail closed as `Corruption` without automatic
repair.

## 7. Decoupled asynchronous local graph maintenance

All indexes — both Local Graph Indexes and non-graph indexes — run the exact
same unified `split` and `merge` topology engine
([ADR 0029](../adr/0029-asynchronous-local-graph-maintenance.md)). Topology transactions
never synchronously build, patch, or rewrite persisted HNSW graphs, and a
`ReceivingSplit` internal parent accepts child splits.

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
2. **Steady-state `Ready` graph fixups**: `storage::maintenance_hints::classify`
   dispatches `Ready` internal partitions with `needs_graph_maintenance`
   (missing graph at `>= 64` entries, edit drift
   `child_edits - graph_edits >= graph_drift_soft`, or stale graph at `< 64`
   entries) to `graph::advance_observed` whenever the partition is not already
   eligible for split or merge.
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
