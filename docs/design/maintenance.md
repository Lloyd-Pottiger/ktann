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
   optional payload sizes, and batch ID uniqueness; preprocess/rotate vectors
   and pre-encode canonical `VectorRecord` and `OpaquePayload` bytes and leaf
   fields once so retries perform zero cloning or re-encoding. Leaf Entry
   codes are encoded per attempt after routing, against the target leaf's
   `LeafCenter`; a write that creates a
   tree centers its root leaf on the first routed vector.
2. **Coalesced RTT-1 Manifest check & initial prefetch**: Open a fresh
   `WriteTxn` and coalesce `IndexManifest` with the earliest snapshot reads into
   RTT 1 (`open_validated_write_with_prefetch`): for every distinct routed Tree
   Key with a warm root hint (or zero-Tree-Key default
   `(TreeId(1), PartitionKey(1))`), its hinted root `[Header, LeafCounter]`
   view; for cold keyed Tree Keys, and for every Tree Key of a multi-tree
   batch, their `TreeManifest` keys; plus every item's `RecordLocation` key
   up to one read chunk. The persisted
   `Active` `IndexManifest` is always validated via `memcmp` and
   update-protected first before seeding the remaining prefetched keys into
   `WriteLogicalTxn`'s read cache (unprotected until the checked paths below
   protect what their outcome depends on).
3. **Record Location as the per-record authority**: `RecordLocation(id)` is
   the only per-record key a mutation reads, served from the RTT-1 cache and
   update-protected when the item applies. An insert fails with
   `RecordAlreadyExists` when it is present; an upsert of an absent ID
   inserts; a delete of an absent ID writes nothing. Deletes follow the exact
   stored `(TreeId, leaf)` without routing; upserts route via the new Tree Key
   (and treat a Tree ID or leaf change as an atomic move). The Vector Record,
   Opaque Payload, and source Leaf Entry are overwritten or deleted without
   being read, and a source leaf's `Header` and `LeafCounter` are never read
   (see step 5 for why this is serializable).
4. **Grouped tree descent (`descend_grouped_with_beam`)**: For inserts and
   upserts, group vectors by distinct Tree Key so each steady-state tree with a
   warm root hint `(TreeId, root_hint)` (or zero-Tree-Key default
   `(TreeId(1), PartitionKey(1))`) reads only `Header(tree_id, root_hint)`
   (skipping `TreeManifest` whenever the read `Header` has
   `parent_hint == None`) and each visited internal partition once per attempt;
   on a cold miss (keyed tree not yet cached) or hint miss (missing header or
   demoted former root with `parent_hint != None`), descent reads `TreeManifest`
   to discover the authoritative `(TreeId, root)` and updates the hint cache
   immediately (for existing trees) or strictly after commit (for lazily created
   trees). Batches spanning multiple Tree Keys warm every group in at most two
   bounded chunked plain `batch_get`s: every `TreeManifest` plus each hinted
   root view, then the actual root view of every group whose `TreeManifest`
   disagrees with its hint:
   - Missing Tree Keys lazily create the `TreeManifest`, immutable
     `TreeReverse`, and initial empty level-1 root
     (`tree_manifest::create_tree_with_id`), allocating a never-reused
     `TreeId` from the Runtime's pooled `KeyPool` on keyed indexes (or fixed
     `TreeId(1)` on zero-Tree-Key indexes). On a cold or exhausted `KeyPool`,
     the foreground attempt rolls back cleanly without writing `KeyAllocator`,
     refills `KeyPool` once under the per-index async refill mutex (so
     concurrent writers share one `65,536`-ID chunk advance), and retries;
     concurrent racers on the same new `TreeKey` retry on unique insertion
     conflict. Every `KeyAllocator` reservation, including one for a split,
     runs at `TxnPriority::Normal`, because foreground writes can wait for it.
     It retries aborts and unknown outcomes under one bounded `RetryPolicy`
     ([ADR 0013](../adr/0013-stable-partition-identity.md)); exhaustion is
     `ContentionExhausted`, never `CommitOutcomeUnknown`, because the mutation
     itself has not started to commit.
   - Each descent wave loads its internal bodies through
     `load_internal_bodies`, the cache-backed lockstep body loader shared with
     search ([ADR 0010](../adr/0010-snapshot-validated-partition-cache.md)),
     reusing epoch-validated `Arc<InternalBody>` cache entries during
     pre-mutation preparation (falling back to bounded lockstep scans when
     cache is disabled or oversized).
   - Partition state is inline inside single-key `LogicalKey::Header`;
     internal bodies score child centroid codes directly under the clustering
     metric ([Search](search.md#1-vector-and-distance-semantics)).
   - All descent authority reads stay plain (`Snapshot`) regardless of
     `write_beam_size` or wave size so unchosen sibling leaves and
     `DrainingSplit` sources are never protected; only the final
     chosen targets' structural `Header`s are protected below. Upper-level
     descent caps per-level beam width at `clamp(write_beam_size >> (level - 1), 1, 2)`
     for `level >= 2` so raising `write_beam_size` does not amplify upper-level
     cold body reads linearly.
   - Encountering `DrainingSplit` on a leaf redirects to the nearer target
     `LeafCenter` after checking the target's inline `ReceivingSplit { source }`,
     and the write protects only the structural `Header(target)`. Drain
     batches change only the targets' `LeafCounter`s and the moved entries, so
     redirected foreground inserts and concurrent drains never conflict
     ([ADR 0014](../adr/0014-expose-then-drain-splits.md)). Encountering
     a non-root internal hop whose bodies hold no Child Entry (a
     `Ready` partition whose last child merged away, until an atomic merge fills
     it or retires it) selects a current same-level `Ready`
     target via bounded O(log N) top-`K` (`K = 16`) descent with a
     stop-on-first-match fallback (retrying under the shared `RetryPolicy` and
     returning `ContentionExhausted` if none exists). A write reroute admits
     only a `Ready` internal partition holding a Child
     Entry, so it always has a child to descend into and two childless peers
     never reroute to each other; merge witnesses and moves admit any `Ready`
     peer, because filling a childless peer is how its level recovers.
5. **Read-set protection & `LeafAccumulator` commit**: One plain snapshot
   round trip warms any remaining uncached membership reads (target `Header`,
   `LeafCounter` and uncached `LeafCenter`, and any `RecordLocation` beyond the
   RTT-1 chunk). `LeafAccumulator` protects each target `Header` on first use
   after checking that it is a write-accepting leaf.
   Target `LeafCenter`s are looked up first in `PartitionCache`'s bounded
   immutable center cache (which also checks resident `LeafBody`s), skipping
   `LogicalKey::LeafCenter` on hits; warm inserts and upserts with cached
   `LeafCenter`s therefore issue zero backend reads in this phase (2 RTTs
   total on 1-level trees, 3 RTTs on 2-level trees), and a delete batch takes
   RTT 1 plus its commit.
   Newly decoded `LeafCenter`s are installed into `PartitionCache` only after
   the write transaction definitely commits, so uncommitted lazy tree creations
   never leak into the cache. The attempt then protects exactly the keys its
   outcome depends on: each item's `RecordLocation`, and each
   target's structural `Header`
   (every transition that stops a leaf accepting writes or retires it rewrites
   or clears that `Header`, so a concurrent split, merge, or retirement aborts
   it). The target's
   incoming `ChildEntry` and its `LeafCenter` are not protected: an ancestor
   split or merge moves the edge without touching the leaf, which stays
   reachable, and the center is immutable until retirement. Every mutation
   writes or deletes `RecordLocation(id)`, even when it is unchanged, and
   every maintenance transaction that moves a record either protects and
   rewrites it (split and merge drain batches) or protects the source
   `LeafCounter` that every membership change adds to (atomic split and
   merge, and completion's zero-count proof). Any two transactions that
   change one record therefore conflict, so the protected location still
   names the record's Leaf Entry at commit and the source needs no read. A
   cross-projection mismatch the write does not read — such as a missing
   source `LeafEntry` — is left to `Index::verify` (ADR 0019).
   `LeafAccumulator` coalesces all batch changes per touched leaf (staging
   pre-encoded `VectorRecord`, `OpaquePayload`, and `LeafEntry` bytes alongside
   `RecordLocation` and one commutative `LeafCounter` add with its
   `MaintenanceHint` mark when the count changes) and flushes in
   canonical
   key order via `flush_actionable` + `apply_final`. Concurrent foreground
   writes to one leaf therefore never conflict on its count or epoch, and a
   `ReceivingSplit` target needs no separate drain accounting.
6. **Retry vs unknown outcome & post-commit offers**: Definite
   `RetryableAbort` or `NoPopulatedPeer` discards all routes and replays the
   complete attempt from a fresh snapshot under one shared `RetryPolicy`
   (`ContentionExhausted` on exhaustion); `CommitOutcomeUnknown` returns
   immediately without retry. After commit, target leaves whose snapshot view
   plus the batch's own delta crossed the actionable boundary
   (`false -> true`) or a periodic oversize multiple
   (`entry_count / max > initial / max`) are offered best-effort to the
   Runtime's `FixupQueue`; the hint marks cover crossings that concurrent
   writers made without observing them and every source leaf, which the
   write never read. Marked leaves that were not offered directly enter the
   Runtime's bounded local confirmation set (`1 s` coalesced point-read
   confirmation, avoiding full hint-ring scans on ordinary writes; in-place
   replacements and absent deletes write no hint and schedule no confirmation),
   while a foreground mutation returning `CommitOutcomeUnknown` (it may have
   landed on unknown leaves) arms a `1 s` full-ring confirmation scan, so an
   undersized source starts its merge about one second later.

## 2. Tree shape

Foreground insertion lazily installs one initial leaf root (`PartitionKey(1)`)
with its `TreeManifest` (recording `(tree_id, root = PartitionKey(1))`) and
immutable `TreeReverse` (`tree_id -> tree_key`) for each new Tree Key. Level
`1` is a Leaf Partition; levels `> 1` contain Child Entries. Tree IDs and
Partition Keys are never reused and every partition's level is immutable. An
ordinary non-root split creates two targets under the existing parent and
retires the source; a root split allocates a fresh level `L + 1` `Ready` root,
updates `TreeManifest.root` atomically, and either retires the former root
immediately (1-txn atomic leaf split) or demotes it into a non-root
`DrainingSplit` child of the new root so draining and completion follow the
exact non-root path. Every committed state stays searchable from
`TreeManifest.root` with zero root-split traversal special cases.

Split and merge thresholds select leaf bounds at level 1 and internal bounds
above level 1; roots use their current level's split threshold, level-1 leaf
roots never merge, and internal (`level > 1`) roots reduced to a single child
collapse atomically onto that sole child. Merge is eligible only for a `Ready`
non-root partition below its level's minimum; targets are selected dynamically
per atomic merge rather than persisted.

## 3. State-machine rules

Every durable transition is stored inline in the structural `Header` (no
separate `State` key and no wall-clock timestamps). All three states remain
searchable; merges and root collapses commit atomically in one transaction
(`Ready -> retired`):

| `PartitionTransition` | Entry trigger | Search traversal | Foreground Insert / Upsert / Delete | `MaintenanceHint` |
| --- | --- | --- | --- | --- |
| `Ready` | Initial root, new root on root split, 1-txn atomic leaf split targets, split target promotion, root collapse | Visited via `TreeManifest.root` or incoming `ChildEntry` | Accepts all; adds to `LeafCounter` | Present when oversized, undersized non-root, or single-child internal root; also marks unconfirmed leaf count changes |
| `ReceivingSplit { source }` | Atomic split exposure | Visited via own incoming `ChildEntry` | Accepts all, exactly as `Ready` | Only unconfirmed foreground marks (the draining source owns maintenance) |
| `DrainingSplit { left, right }` | Atomic split exposure from over-max `Ready` (never on root) | Visited via own incoming `ChildEntry` | Redirects leaf inserts/upserts to nearer target `LeafCenter`; deletes follow `RecordLocation` | Present on source |

## 4. Split

A split uses a 1-transaction atomic fast path (`split_or_expose`) for cold
and warm level-1 leaves, falling back within the same transaction to the
multi-step expose-then-drain protocol (`Ready -> DrainingSplit -> completed`)
for concurrently mutated hot leaves, over-budget leaves, and all internal
partitions (`level > 1`) ([ADR 0014](../adr/0014-expose-then-drain-splits.md)).

### 4.1 Train and atomically split or expose

#### 1-transaction atomic leaf split (`split_or_expose`)

When `split::advance_observed` observes an over-maximum `Ready` leaf
(`level == 1`, `entry_count > max_leaf_partition_entries`):

1. **Snapshot plan outside write locks (`train_leaf_split_snapshot`)**: Reusing
   the caller's validated read snapshot at
   `snapshot_epoch = LeafCounter(L).cache_epoch`, load all validated raw
   `LeafEntry` bytes and preprocessed `VectorRecord` routing vectors, close the
   read snapshot, and run deterministic balanced Lloyd training
   ([ADR 0015](../adr/0015-incremental-binary-kmeans-tree.md)) to
   produce bit-identical `(left_centroid, right_centroid)` and partition all
   entries using the exact `SplitBalance` tie-breaking rule (`left < right`). No
   admission estimate is made here: the write
   transaction's `MutationBuilder` admission is the single budget authority.
   A leaf above `LEAF_TRAINING_SAMPLE = 2,048` entries (maintenance lag or a
   larger configured maximum) instead scans every `LeafEntry` key, loads only
   the deterministic stride sample `i * n / 2048` (`i < 2,048`, Record ID order)
   of `VectorRecord`s, trains from it, and skips the atomic plan, so it always
   exposes and drains; a scanned count other than `LeafCounter(L).entry_count`
   is `Corruption`.
2. **Reserve keys & minimal lock set**: Reserve `(left, right)` for non-root or
   `(new_root, left, right)` for root from the Runtime's ADR 0013 index-wide
   `KeyPool` before opening the write transaction (standalone drivers
   without a Runtime reserve them in a preceding short `KeyAllocator`
   write; unused keys are valid gaps). The write transaction protects only 5
   keys for non-root splits (`Manifest` via `open_validated_write`,
   `Header(L)`, `LeafCounter(L)`, and `resolve_and_lock_parent` ->
   `[Header(P), ChildEntry(P, L)]`, see [parent discovery](#44-parent-discovery)) and 4 keys for root splits (`Manifest`,
   `TreeManifest`, `Header(L)`, `LeafCounter(L)`), revalidating
   `Ready && level == 1 && entry_count > max_leaf`.
3. **Atomic commit (`cache_epoch == snapshot_epoch`)**: Because every
   membership change to a leaf advances `LeafCounter(L).cache_epoch`, an
   unchanged epoch proves all snapshot `LeafEntry`s and `RecordLocation`s remain
   untouched; protecting `LeafCounter(L)` keeps that proof valid at commit. One `MutationBuilder` atomically creates `Ready` `left` and
   `right` (`level=1`, exact counts, `cache_epoch=1`, exact `parent_hint`,
   `LeafCenter`s quantized from the trained centroids, and `MaintenanceHint`
   only if still actionable),
   moves each `LeafEntry` with its field bytes intact and its code re-encoded
   against the target's center from the snapshot routing vector (current
   because `cache_epoch` is unchanged), repoints `RecordLocation`s
   (write-conflicting any
   racing remote delete/upsert for strict serializability), deletes
   `MaintenanceHint(L)`, switches topology, and retires `L` via transactional
   `clear_range(partition_prefix(L))` plus a point delete of `LeafCounter(L)`
   (which lives outside the prefix):
   - **Non-root (`L.parent_hint.is_some()`)**: deletes `ChildEntry(P, L)`,
     installs `ChildEntry(P, left)` and `ChildEntry(P, right)`, updates
     `Header(P)` (`entry_count + 1`, `cache_epoch + 1`,
     homomorphic `child_digest - H(L) + H(left) + H(right)`), stages ONE
     `ChildDelta(P, new_epoch) = { added: [left, right], removed: [L] }` (plus
     rolling-window expiry delete), and updates `MaintenanceHint(P)` on
     actionable boundary crossings.
   - **Root (`L.parent_hint.is_none()`)**: installs fresh level-2 `Ready`
     `new_root` (`entry_count=2`, `cache_epoch=1`, `parent_hint=None`,
     `child_digest = H(left) + H(right)`) holding `ChildEntry(new_root, left)`
     and `ChildEntry(new_root, right)`, updates `TreeManifest.root = new_root`,
     and retires `L` cleanly via the same transactional `clear_range` path.
4. **Same-transaction exposure fallback**: If
   `LeafCounter(L).cache_epoch != snapshot_epoch` (concurrent mutation) or if
   staging the mutation set exceeds `AdmissionBudget` or
   `MAX_TXN_AFFECTED_BYTES` (`LimitExceeded` from `MutationBuilder` or a failed
   `can_apply_with_clear` check), the exact same write transaction reuses the already-trained centroids
   and reserved keys to commit the exposure
   (`Ready -> DrainingSplit` + `ReceivingSplit` targets) without returning
   `LimitExceeded` or repeating training.

#### Expose-then-drain fallback and internal splits (`split_or_expose`)

Internal splits (`level > 1`) and fallback leaf splits use a direct 2-state
protocol (`Ready -> DrainingSplit -> completed`):

1. **Train outside write locks (`maintenance::training`)**: From the validated
   read snapshot that observed an over-maximum `Ready` partition (`entry_count > max >= 2`),
   read the source (a leaf above 2,048 entries loads only its stride sample of
   `VectorRecord`s, as above) and run at most ten deterministic balanced Lloyd
   rounds outside any write lock (farthest-pair seeding, ordering by distance
   difference under `clustering_metric`, assigning `floor(n/2)` to the left
   cluster with ID tie-breaking, normalizing Cosine centroids, and computing the
   source centroid for root splits). Sources with fewer than two entries fail
   closed as `Corruption`.
2. **Reserve keys & atomically expose (`split_or_expose`)**: Before opening
   the write transaction, reserve never-reused Partition Keys from the Runtime's
   ADR 0013 index-wide `KeyPool` (two keys for non-root, three for
   root; standalone drivers reserve in a preceding short `KeyAllocator`
   write). One atomic write transaction protects the structural
   `Header(source)` (revalidating `Ready && entry_count > max` from the
   snapshot count; concurrent membership changes do not abort exposure,
   because exposure redirects later writes and the drain moves whatever the
   counter accounts for). For a non-root source, it resolves and
   update-protects the parent ([parent discovery](#44-parent-discovery)),
   installs `ChildEntry(P, left)` and `ChildEntry(P, right)`,
   creates both `ReceivingSplit { source }` targets with `parent_hint = Some(P)`
   (and for leaves a zero `LeafCounter` and quantized `LeafCenter`), and
   transitions `source` to `DrainingSplit { left, right }` with its own
   `parent_hint` refreshed to `P`, so drains and completion resolve `P` in
   O(1). For a root source at
   level `L`, it update-protects `TreeManifest`, installs a fresh level `L + 1`
   `Ready` `new_root` holding `ChildEntry`s for `[source, left, right]`, updates
   `TreeManifest.root = new_root`, creates both `ReceivingSplit { source }`
   targets with `parent_hint = Some(new_root)`, and demotes `source` to
   `parent_hint = Some(new_root)` + `DrainingSplit { left, right }`. On
   non-root exposure, the parent is offered as a follow-up only when it crosses
   an actionable boundary (`before <= max && after > max`), avoiding
   multi-writer stampedes on an already-oversized parent.

### 4.2 Drain

Split draining uses a two-phase bounded drain engine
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
protects only the source's and targets' structural `Header`s and passes their
views directly into `storage::topology::relocation`, avoiding redundant header
reads and decodes. Leaf counts move through commutative `LeafCounter` adds
(negative on the source), so a drain batch conflicts with a concurrent
foreground write only when both touch the same moved entry or a topology
transition.
Each still-present entry keeps its field bytes and re-encodes its code from the
planning snapshot's routing vector against its target's `LeafCenter` (split
targets are exposed with `LeafCenter`s quantized from their trained centroids),
so no `VectorRecord` is read in the write transaction; a draining source only
loses entries, so a still-present entry's snapshot vector is current (skipping
concurrently deleted entries; any remaining inconsistency is `Corruption`):

- Leaf drain batches cut dynamically from actual scanned entry byte lengths and
  distinct targets (at most two split targets), capped at
  `2 * max_leaf_partition_entries` so newly-split leaves (`max + 1`) drain in a
  single transaction instead of leaving a one-entry tail.
- Internal drain batches cut dynamically from actual scanned `ChildEntry` byte
  lengths up to a `4 MiB` physical mutation byte target (capped by
  `AdmissionBudget`, `MAX_TXN_AFFECTED_BYTES`, and `1,024` Child Entries per
  transaction), reducing internal drain transactions and `ChildDelta` epoch
  bumps on high-dimensional indexes.
- Split targets accept foreground writes exactly like `Ready` leaves while
  draining.
- Drain placement normally chooses the nearer target centroid under
  `clustering_metric` (reading immutable target `LeafCenter`s from
  `PartitionCache` first with KV fallback for leaf splits, or target
  `ChildEntry` centroids via O(1) `parent_hint` with root-down fallback for
  internal splits), reserving remaining entries when needed so each target can
  reach the level minimum (using the target counts in the write snapshot).
- When a leaf split falls back from the atomic fast path to `DrainingSplit`
  inside one Fixup worker turn, the worker carries an ephemeral
  `SplitDrainCache` of the training snapshot's sorted `(RecordId, routing)`
  vectors plus `(train_epoch, train_count)` into the turn's drain steps. On the
  first `DrainingSplit` snapshot, checking
  `drain_epoch - train_epoch == drain_count - train_count` proves
  `removed == 0 && touched == 0` (since `Δcount = added - removed` and
  `Δepoch = added + removed + touched`), guaranteeing that no delete or in-place
  upsert altered any training-snapshot record; once verified in `DrainingSplit`,
  foreground writes cannot insert or upsert in place into the draining source,
  so matching IDs reuse their preprocessed routing vectors across all drain
  batches of the turn and only newly inserted IDs read `VectorRecord`s from KV.
  If the guard fails (concurrent delete, in-place upsert, or external drain),
  the cache is discarded and drain falls back to reading all `VectorRecord`s
  from KV.

### 4.3 Complete

Exact source count `0`, read with the source's `LeafCounter` protected for a
leaf, is the proof that draining is complete; no entry rescan runs. The target
warm round trip probes one item of the source's entry range (`LeafEntry` for a
leaf, `ChildEntry` for an internal), and a zero count with an entry still
present fails closed as `Corruption` instead of range-clearing it (a count
drifted by pre-existing corruption, ADR 0019); the probe needs no protection
because a draining source gains no entries.
Because exposed root splits already installed the new level `L + 1` root and
demoted the former root into a non-root child, every split completion runs the
exact same non-root path: it promotes both targets to `Ready` (protecting and
rewriting only their structural `Header`s so their counters keep accepting
concurrent writes), resolves and update-protects the source's unique incoming
`ChildEntry` via `resolve_and_lock_parent`, updates the parent's `Header`
(`cache_epoch + 1`, `child_digest`, `ChildDelta` rolling
window), and removes the source atomically via transactional `clear_range` (plus
a point delete of `MaintenanceHint` and, for a leaf, `LeafCounter`, which live
outside the partition prefix; see [Storage](storage.md#8-partition-deletion)). Every internal membership commit
(`split_or_expose`, `relocate_child_entries`, `finalize_split`, and
`atomic_merge`) maintains the parent's `cache_epoch`,
`child_digest`, and `ChildDelta` rolling window. Ancestor splits
and merges never rewrite children's advisory `parent_hint` fields
([ADR 0007](../adr/0007-exact-internal-membership-without-parent-pointers.md)).

### 4.4 Parent discovery

Every transition that edits a non-root partition's incoming edge resolves it in
`storage::topology::discovery`: one batched read of
`[Header(p), ChildEntry(p, child)]` for the advisory `parent_hint` and any
caller-supplied candidate parents, taking the first live edge. After an ancestor split or merge, every moved child's hint names a retired or
wrong parent, so in trees of three or more levels stale leaf hints are routine
rather than exceptional. Leaf splits, split completions, and merges
(`split_or_expose`, `finalize_split`, `atomic_merge`) therefore first call
`routing::stale_leaf_parent_candidates` inside the same write transaction:
it reads `Header(L)`, `LeafCounter(L)`, and the hint edge plainly into the
transaction's read cache (so a live hint costs no extra round trip), and on a
stale hint descends from the root over `PartitionCache` internal bodies with
`LeafCenter(L)` (beam 4 per intermediate level) and passes the 16 nearest
level-2 partitions as candidates (the root itself when it is at level 2).
`storage` stays free of `PartitionCache`; it only receives Partition Keys.

Only when the hint and every candidate miss (internal sources, which have few
possible parents, or a leaf whose parent is outside its top 16) does discovery
walk the parent level from the root, scanning raw `ChildEntry` pages of up to
1,024 items and probing parents 512 per batch (one 1,024-read wave) until the
first live edge. Duplicate incoming edges are not detected on this path; they
are audited by `Index::verify`
([ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)). Discovery reads are
plain, so only the resolved `[Header(P), ChildEntry(P, child)]` joins the
conflict set. Split exposure refreshes the source's own `parent_hint` to the
resolved parent while rewriting its `Header`; children are never rewritten.

## 5. Merge

Every leaf and internal merge executes in a single atomic transaction
(`atomic_merge`, `Ready -> retired`)
([ADR 0008](../adr/0008-reselect-merge-targets.md)). Index configuration
validation caps `min_leaf_partition_entries` and
`min_internal_partition_entries` against the index's worst-case schema byte
footprint (`<= 4 MiB` physical bytes, `<= 8 MiB` affected bytes, `<= 10,000`
mutations for `min - 1` entries) so every eligible undersized source fits one
transaction on all production backends.

### 5.1 1-transaction atomic merge (`atomic_merge`)

For an undersized non-root `Ready` partition (`entry_count < min_*_partition_entries`):

1. **Snapshot plan outside write locks**: In the dispatch read snapshot at
   `snapshot_epoch` (`LeafCounter(L).cache_epoch` for a leaf;
   `Header(I).cache_epoch` for an internal), a non-empty source scans all
   validated raw entries (failing closed if the scanned count disagrees with
   exact `entry_count`), loads routing vectors (for leaves) or dequantized
   child centroids (for internals), and selects a current same-level `Ready`
   target `T_i` per entry via bounded O(log N) cached top-`K` (`K = 16`)
   descent under `clustering_metric` from `TreeManifest.root` (keyed indexes
   resolve the Tree Key from `PartitionCache`'s immutable `TreeId -> TreeKey`
   bindings, reading `TreeReverse` only on a miss), reading `Header`s only for
   top-`K` peers and falling back to a stop-on-first-`Ready` peer scan when all
   top-`K` candidates are non-`Ready`. When no `Ready` peer exists, planning
   reports `StepStatus::Stalled` without modifying the source (which stays
   `Ready` and writable). An empty source plans zero moves.
2. **Atomic commit**: The write transaction protects the source's exact
   authority (`Header` + `LeafCounter` for leaves; `Header` for internals) and
   revalidates eligibility and `cache_epoch == snapshot_epoch`.
   - For a non-empty source, it warms the advisory parent edge and every chosen
     target view in one snapshot round trip, protects every structural
     `Header(T_i)` requiring each to remain `Ready` at the source's level,
     moves every entry atomically (re-encoding each leaf entry's RaBitQ code
     against `T_i`'s `LeafCenter`, rewriting `RecordLocation`s, and adding to
     target `LeafCounter`s; or relocating `ChildEntry`s into target internal
     `Header`s with `ChildDelta`s), updates `MaintenanceHint`s, removes
     `ChildEntry(P, source)` with one parent `ChildDelta`, and retires `source`
     via transactional `clear_range(partition_prefix(source))` (plus point
     deletes of `MaintenanceHint` and, for a leaf, `LeafCounter`).
   - For an empty source (`entry_count == 0`), it probes the source's entry
     range fail-closed (rejecting a stray live entry as `Corruption`), locks
     its incoming edge, and update-protects one legal same-level `Ready`
     witness peer so concurrent empty-source retirements never leave a level
     without a `Ready` partition; with no witness it reports `Stalled`.
3. **Contention handling (`Contended`)**:
   - On a leaf `EpochChanged`, the driver re-plans once from a fresh snapshot
     and on a second `EpochChanged` (or exhausted conflict retries) returns
     `StepStatus::Contended` so the Runtime applies a bounded per-partition
     exponential cooldown (`500 ms -> 30 s`) instead of spinning workers or
     poisoning index-wide error backoff.
   - On a contended internal merge retry (`RetryableAbort`, `EpochChanged`, or
     `TargetChanged`), child routing collapses onto a single nearest `Ready`
     peer of the source's mean centroid to narrow target `Header` locks to one
     partition, returning `StepStatus::Contended` if retry attempts exhaust.

### 5.2 Single-child internal root collapse (`collapse_root`)

Level-1 leaf roots never merge. When a `Ready` internal root (`level > 1`)
drops to `entry_count == 1`, `MaintenanceHint` marks it actionable and
`collapse_root` atomically promotes its sole `Ready` child `C` to
`TreeManifest.root` in one transaction: it protects `Header(root)`,
`TreeManifest`, and `Header(C)` (`Fence::Exact`), sets `C.parent_hint = None`
(preserving `C`'s immutable level and entries), updates `MaintenanceHint(C)`
against `C`'s exact root eligibility (chaining cascading multi-level collapses
when `C` is itself a single-child internal), retires `root` via transactional
`clear_range`, and refreshes `PartitionCache`'s root hint tier.

## 6. Contention and recovery

Foreground mutations never wait for a whole split/merge; conflicts replay the
whole mutation from a fresh snapshot. Externally rediscovered `DrainingSplit`
states pass through the runtime's clock-free
[progress-probe check](runtime-operations.md#32-clock-free-progress-probe-recovery)
before takeover; same-process work and retries continue without delay.

Conflicts come only from protected keys ([Storage](storage.md#1-backend-contract)).
Structure is protected; aggregates change commutatively. Two foreground writes
therefore conflict only on the same Record ID's `RecordLocation`, and
a foreground write conflicts with maintenance only on the `RecordLocation` of
a record a split drain moves, a topology transition of a leaf it targets, or
the `LeafCounter` that an atomic split, atomic merge, root collapse, or split
completion's zero-count proof protects. Split exposure protects only structure,
and a split drain batch protects only structure plus the `RecordLocation` of
each record it moves, so a continuously written leaf still starts and finishes
its split; a continuously written underfull leaf stays `Ready` and writable
while its merge backs off on its per-partition cooldown.

All transitions update hash-sharded `MaintenanceHint` keys atomically in the
same transaction (`split_or_expose`, `finalize_split`, `atomic_merge`, and
`collapse_root`). Because writers do not protect leaf
counts, concurrent writers can jointly push a leaf across a threshold without
any of them observing it. Every `LeafCounter` count change whose writer does
not protect the counter therefore also marks the leaf's hint, so the hint set
is a superset of the actionable partitions at every commit, crash-safe and
without any foreground read; an in-place replacement or balanced batch cannot
cross a threshold and skips the mark. For the same reason a transition that rewrites a leaf's
structure without protecting its counter (split exposure and split
target promotion) marks the leaf's hint unconditionally and never deletes it:
its count may be stale, and a stale-hint cleanup may delete the hint between
the transition's read and its commit. Only split drains skip the marks: the source is hinted for
its whole transition, and `finalize_split` protects the source count that every
drain batch changes, so promotion always sees the targets' drained counts;
foreground writes to a `ReceivingSplit` target still mark it. Hint scans,
local confirmation batches, and fenced stale-hint cleanup are owned by
[Runtime operations](runtime-operations.md#31-queue-and-worker-lifecycle).
Natural invariant violations fail closed as `Corruption` without automatic
repair.

## 7. Validation

- State-machine tables test every state, transition, traversal rule, retry
  point, and adapter capability branch.
- Model histories interleave mutation, split, merge, root transitions, process
  and queue loss, conflicts, and unknown outcomes while asserting exact
  membership and searchability after every commit.
- Focused tests cover Tree Key moves, conflict-free concurrent monotonic-field
  inserts, allocator gaps, deterministic training ties, target reselection,
  terminal deletions, and cold intermediate states.
- Contention benchmarks measure retries and write amplification without
  weakening invariants.
