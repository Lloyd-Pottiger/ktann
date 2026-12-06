# Foreground Mutation and Structure Maintenance

This module owns record routing, exact foreground membership changes, binary
K-means tree shape, and persistent split/merge state machines.

## 1. Foreground mutation protocol

Each attempt starts from a fresh write transaction and Active Manifest check.
For every Record ID, storage reads the existing Record and Record Location with
update protection. Upsert validates and computes the new Tree Key, routes through
the current searchable topology, and locks affected Headers/States. Delete uses
the exact stored location rather than approximate routing.

The atomic commit changes:

- Vector Record and Record Location;
- old/new Leaf Entries;
- exact source/target Header counts and cache epochs;
- affected synopsis-tracked non-Tree-Key Partition Synopses (when the schema declares at least one non-Tree-Key field with `MinMax` or `MinMaxBloom`, excluding `SynopsisConfig::None`);
- persistent `MaintenanceHint` keys when a touched leaf crosses into or out of an actionable threshold state.

Tree Key changes are an atomic move between trees. A vector-changing upsert
re-encodes RaBitQ; structural movement copies the absolute code unchanged.
Whole-attempt retries re-read topology and membership. There is no record
revision, stale membership cleanup, or repair branch.

After commit, one mutation batch coalesces its changed partitions and offers
only actionable final Headers: oversized Ready partitions, undersized
non-root Ready partitions, and durable split/merge source states. Healthy
Ready partitions and ReceivingSplit targets are not offered because their
current state cannot advance independently. Failure to enqueue never changes
the mutation result or correctness; any dropped offer is recovered from the
index's persisted `MaintenanceHint` prefix.

Graph-enabled indexes use the [foreground write routing policy](partition-local-hnsw.md#foreground-write-routing).
Approximate selection preserves exact membership, selected-child ownership
validation (with tree-wide unique parent/child ownership audited offline by
`Index::verify` under [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)),
and final mutation fences. Indexes without local graphs route
exactly. Foreground write routing, split training, drain placement, and merge
target selection all use [`MetricKernel::clustering_metric`](../../src/search/numeric.rs)
via `placement_distance_validated` (ADR 0031 bit-deterministic fixed
eight-chain non-FMA `f32` with `f64` fallback: squared Euclidean `L2` over
unnormalized routing vectors for both `L2` and `InnerProduct`, negated dot
product for `Cosine`), while preserving unnormalized arithmetic mean centroids
for `InnerProduct` MIPS queries.

Grouped foreground routing may reuse committed internal bodies from the shared
Partition Cache ([ADR 0023](../adr/0023-committed-internal-routing-cache.md)).
Under [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md), it reads each
visited partition's Header in the current transaction—reading and cross-checking
State fail-closed only when the Header is non-`Ready`, while `Index::verify`
audits `Ready` Header/State consistency offline—checks the body epoch, and still
update-protects the selected leaf and incoming edge. Cache fills happen
only in preparation before internal changes are staged; lazy creation writes
only a leaf root. Aborting the mutation cannot publish uncommitted body data.
Misses load via unified `scan_bodies_lockstep` (`CHILD_SCAN_PAGE = 256` per
internal descent page; `BODY_PREFETCH_BATCH = 256`,
`BODY_PREFETCH_MAX_BYTES = 16 MiB`); when the cache is disabled or a body
exceeds capacity, the same bounded lockstep scan serves it without cache
installation.

## 2. Tree shape

Foreground insertion lazily installs one initial leaf root with its Tree Manifest
for a new Tree Key.
Leaf partitions are level 1; partitions above level 1 contain Child Entries.
The level therefore determines the partition kind without a second persistent
discriminator. Each online split creates two targets; an internal partition may
contain more than two Child Entries as its children split. Partition identities
are never reused. An ordinary non-root split allocates and exposes two new
targets, then removes the source at completion. Root Partition Key 1 remains
stable and is converted in place to an internal root only after its entries
drain, so every committed state has one searchable entry point.

Split and merge thresholds select leaf bounds at level 1 and internal bounds
at higher levels. Root splits use the root's current level. Merge is eligible
for a Ready non-root partition below that level's configured minimum.
The worker reselects a legal target for each bounded batch under current
topology rather than persisting or relying on a stale target. Roots never
collapse.

## 3. State-machine rules

Durable states are only `Ready`, `Splitting { left, right }`,
`ReceivingSplit { source }`, `DrainingSplit { left, right }`, and `Merging`.
State stores associated Partition Keys and `started_at_unix_millis`, an
unsigned 64-bit count of milliseconds since the Unix epoch; zero denotes an
unavailable timestamp. A fixup transaction
update-protects the relevant State, Headers, incoming references, and entry keys
it changes. Each step is bounded by adapter budgets. Structural drain starts
every batch from the current smallest source entry, and successful movement
deletes that prefix. Repeating a completed or conflicting step is harmless: it
either sees the next state or aborts and replans.

Traversal behavior is defined for every state. A source entry remains covered
until the same transaction installs its target copy and updates all exact
metadata. Entries never have zero or two authoritative leaf memberships in a
committed state.

## 4. Split

### 4.1 Start, train, and expose

A short start transaction update-protects a Ready partition above maximum,
revalidates its threshold, reserves never-reused target Partition Keys, and writes
`Splitting { left, right }` on the source.

Split training reads the complete source through one consistent snapshot and
runs at most ten deterministic Lloyd rounds outside the write transaction.
Initial centroids use deterministic farthest-pair seeding with canonical
tie-breakers. Each round orders entries by distance difference and assigns
exactly `floor(n/2)` to the left cluster, with identity tie-breaking. Assignment
stability stops early. Training output is not persistent authority; published
target centroids are routing models and concurrent source writes need not
restart training. Because Splitting accepts foreground writes, the source can
legally shrink below two entries before exposure; training then emits
degenerate centroids — the single entry replicated, or zero vectors when the
source is empty — so every committed split state can always advance.

One exposure transaction then
unique-creates both targets as `ReceivingSplit { source }` with their persisted
centroids (and, for level-1 leaves, an empty `DrainHeader` alongside the primary
`Header`, plus primary `Synopsis` and empty `DrainSynopsis` when the schema
declares synopsis-tracked non-Tree-Key fields), installs both Child
Entries into the source's current parent (for a non-root split), and advances
the source to `DrainingSplit { left, right }` atomically, so no committed state
holds a partially exposed split. Exposure
update-protects the source authority pair and the current incoming topology so
a stale worker cannot recreate a target after completion, and a Splitting
source with an already-installed target fails closed as a torn committed state.
Splitting continues to accept foreground writes; ReceivingSplit accepts writes
and movement but cannot start its own split or merge.

### 4.2 Drain

Each maintenance iteration reads a bounded source-entry page in the validated
snapshot that classified the source, closes that snapshot, then opens a short
write transaction and re-reads each entry and its authoritative routing data.
For every remaining entry it deterministically chooses a target, uniquely
inserts the target entry, deletes the source entry, and updates both exact
counts and cache epochs. Leaf movement also updates Record Location and (when
the schema has synopsis-tracked non-Tree-Key fields) target Synopsis. For level-1 split draining,
target updates write to each `ReceivingSplit` target's `DrainHeader` (and
`DrainSynopsis` when present) sidecars while validating target state through
`State` alone — leaving the target's primary `Header` and `Synopsis` uncontended
for concurrent foreground writes. All
absence checks and mutations within a relocation batch share single batched
backend calls. A concurrently removed entry is skipped; any remaining membership
mismatch is Corruption.

The leaf page first derives the largest batch whose exact worst-case relocation
charge fits the current Backend Admission Budget. The charge uses the
Manifest's dimension, fields and Bloom parameters, the current Tree Key, codec
key/value sizes, adapter key-prefix overhead, and the operation's worst target
distribution: two targets for split, or one distinct Ready target per entry for
merge. It then caps that safe bound at the leaf split threshold, limiting
conflict rollback and failure blast radius to one ordinary partition's worth of
entries. Internal movement retains its fixed entry bound because it does not
write Record Locations or Synopses.

Drain placement normally chooses the nearer persisted target centroid. Exact
remaining and target counts reserve the last entries needed for each target to
reach the source level's configured minimum when the source has enough entries, crediting
entries already redirected into the targets (reading level-1 target primary
Headers without update protection and summing them with update-protected
`DrainHeader` counts so balance hints do not contend with foreground writes). Thus duplicate-heavy routing
cannot immediately merge a small target back into its oversized source, while
ordinary inputs retain the distance-based placement learned by balanced
training. If concurrent deletes make both minima unattainable, nearest routing
continues and the normal merge protocol converges the undersized result.

New inserts route to the nearer target and update only its primary `Header` and
`Synopsis`. Upsert relocates a source membership; delete and cross-leaf
move-out follow exact Record Location, decrementing the leaf's primary `Header`
while its count is positive and falling through to `DrainHeader` only when a
`ReceivingSplit` leaf's primary count is already zero. Traversal visits the
source plus both targets while draining, so the state remains searchable if no
worker runs again.

### 4.3 Complete

Exact source Header count zero is the sole proof that structural draining is
complete; no entry rescan is performed. For a non-root source, completion finds
and validates its unique incoming Child Entry. For a level-1 split, completion
atomically folds each target's `DrainHeader` into its primary `Header`
(`entry_count = header.entry_count + drain.entry_count`,
`cache_epoch = header.cache_epoch + drain.cache_epoch + 1`), merges
`DrainSynopsis` into `Synopsis` (exact semilattice union) when the schema has
synopsis-tracked non-Tree-Key fields, and deletes the sidecar keys as both targets become `Ready`. With transactional range clear,
one final transaction switches topology, promotes both targets to Ready, and
removes the source prefix. Without that capability, the exact zero count proves
the entry ranges empty without a rescan — the source prefix holds only its
fixed metadata keys — so the same final transaction revalidates zero count,
removes the incoming source edge and those fixed metadata keys with bounded
point deletes, and promotes the already exposed targets. Root completion
converts Partition Key 1 in place to a Ready internal root containing the two
target Child Entries.

## 5. Merge

A worker encountering an eligible Ready partition locks its incoming reference
and validates that at least one legal same-level Ready target exists before
changing the source to Merging.

Same-level discovery and incoming-edge lookup batch independent partition scans
in waves of at most eight pages, with a separate continuation per body. The walk
still visits every required edge and validates every intermediate Header level.

Merging stores no fixed target and no drain cursor. Each bounded batch performs
ordinary same-level routing, skips the source and non-Ready candidates, and
selects the nearest current Ready target with canonical tie-breakers. Different
entries may move to different targets, and a target may cross the split
threshold. Transactions use the same atomic insert/delete, count, epoch,
synopsis, and Record Location rules as split. The source remains searchable
throughout and supports exact delete, but accepts no new insert. An upsert whose
Location still names the source atomically relocates to a current Ready target;
if none exists after bounded retry it returns ContentionExhausted.

After exact source count reaches zero, cleanup follows the same capability
branch as non-root split: transactional full-prefix clear when available;
otherwise the exact zero count proves the entry ranges empty, so the final
transaction removes the incoming reference and the source's fixed metadata
keys with bounded point deletes. No target state changes and no tombstone
remains.

If no legal target exists before merge begins, no state starts. If targets later
disappear, the searchable Merging source remains and later access retries; it
never creates a target or reverts to Ready.

## 6. Contention and recovery

Foreground mutations never wait for a whole split/merge. They may conflict with
one bounded fixup and retry from a fresh snapshot. Ordinary fixups rely on
transaction conflict protection; graph maintenance additionally guards overlapping
bodies as described below. Neither reserves a durable owner.

Independently rediscovered source states are eligible for assistance only after
the runtime's [recovery age check](runtime-operations.md#32-recovery-age-and-timestamps).
A progressing worker continues without that delay. `FixupExecution::Stalled`
reports a merge execution with no available target; it does not imply a lease or
an exclusive owner.

Split and merge transitions maintain `MaintenanceHint` keys atomically in the
same transaction: `begin_split`, `expose_split_targets`, and `begin_merge`
ensure the source's hint is persisted; `expose_split_targets`, merge target
relocation, and split/merge completion update parent and target hints on
actionable boundary crossings; and completion removes the retired source's hint
across both transactional range-clear and point-delete capability branches.

Conditional convergence requires repeated admission, eventual backend success,
and a legal merge target; correctness does not require convergence. Runtime
owns the timestamp rules, diagnostic age metrics, bounded hint-prefix recovery
scans, and process-local scheduling policy.

Natural mismatches—wrong location, missing authoritative entry, duplicate
incoming reference, impossible count, or malformed state—return Corruption and
do not trigger automatic repair.

## 7. Graph-aware topology

Graph and ordinary maintenance share the storage operations that expose targets,
move entries and complete splits or merges. Their execution lifecycles differ:
ordinary maintenance retains bounded paged discovery, while graph maintenance
needs complete source/receiver snapshots and private graph preparation before
opening its publication transaction. Graph body locks, single-receiver batches
and stale-plan refresh belong to that preparation lifecycle.

The graph-aware driver plans changed internal bodies from one snapshot, closes
it, prepares private flat-CSR graphs under Runtime admission, then protects
source versions and commits typed topology changes together with graph
publication.
It uses the same searchable states and exact membership operations described
above. Internal drains select one receiver per transaction; exposure and drains
respect graph transient capacity. Child split exposure into a ReceivingSplit
parent waits for that parent's source to finish, preserving the combined
source/receiver graph bound. State-only transitions keep the body epoch and
graph unchanged. Leaf membership changes do not rebuild parent graphs.

For a partition already Splitting when a step begins, the driver checks
cancellation and trains from the source snapshot before waiting for graph body
locks. Exposure uses those centroids only for the same two target Partition Keys.

Participating graph bodies are guarded in Partition Key order before reading
payloads. Incoming-edge discovery resolves the owning parent by exact
`(parent, child)` point reads over the parent level's bodies so independent
parents are neither co-locked nor update-protected together. A waiting plan
refreshes its snapshot after guard acquisition and re-resolves ownership in
that snapshot. When a guarded internal body's snapshot Header epoch and
`GraphDescriptor` binding match an already-validated cached body, planning
reuses its shared `Arc<InternalBody>` projections and clones the validated
flat-CSR topology under `GraphMemoryModel` working-memory admission instead of
rescanning persisted entries and chunks (running full centroid `identity()` and
layer-0 reachability checks first when the cached entry came from a cold search
load under [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)); misses
fall back to full snapshot scans. Exact publication fences remain the write
authority across runtimes. Prepared immutable bodies enter the bounded cache
only after known successful commit, with the committed Header epoch. Failed,
cancelled or unknown-outcome publications cannot seed the cache.

The [partition-local graph contract](partition-local-hnsw.md) owns the combined
transaction/memory envelope, below-threshold representation (`GRAPH_MIN_NODES`)
and graph update policy.
Explicit low-level callers reuse `GraphMaintenance` admission and call
`graph_topology::advance`, rather than graph-unaware split/merge entrypoints.

## 8. Validation

- State-machine tables test every state, allowed transition, traversal rule,
  retry point, and adapter capability branch.
- Model histories interleave mutation, split, merge, root transitions, process
  loss, queue loss, conflicts, and unknown outcomes while asserting exact
  membership and searchability after every commit.
- Focused tests cover Tree Key moves, monotonic synopsis expansion, allocator gaps,
  deterministic training ties, target reselection, terminal paged deletion, and
  cold intermediate states.
- Contention benchmarks measure transaction retries and write amplification;
  they do not weaken invariants to improve throughput.
