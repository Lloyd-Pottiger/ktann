# Runtime, Observability, and Verification

This module owns process-local admission and lifecycle, maintenance scheduling,
online loading, observability/privacy, offline verification behavior, and the
whole-system validation matrix.

## 1. Runtime ownership

`RuntimeInner` owns backend access, configuration, `PartitionCache`, optional
bounded `FixupMaintenance` (omitted when `maintenance_workers == 0`, including
`RuntimeConfig::read_only()`), the bounded ADR 0013 process-local
`KeyPool`, maintenance
workers, shutdown state, and foreground in-flight tracking. `Runtime`, `Index`,
and `BulkBuildJob`
handles share an `Arc<RuntimeHandle>` retaining `RuntimeInner`; dropping the
final public handle triggers shutdown so background workers exit rather than
keeping resources alive. Explicit `shutdown` closes admission across all handles.

Foreground admission and CPU/IO scheduling follow one bounded pipeline:

- **Lock-free admission (`AtomicUsize`)**: Hot foreground admission packs the
  lifecycle phase and active-operation count into one `AtomicUsize` (avoiding a
  global lifecycle mutex), permitting up to the configured running limit and
  equal waiter limit before rejecting excess callers with `LimitExceeded`.
- **Inline foreground execution & lazy CPU-offload promotion**: Every
  foreground operation executes inline on the caller's task with a
  stack-resident `InlineAdmission` guard (no per-write `tokio::spawn`):
  - non-blocking point reads (`get`, `batch_get`, `open_index`,
    `open_bulk_build`, and `BulkBuildJob::status`) borrow `&B` via
    lock-free-path `try_read()` without cloning `Arc<B>` or `Arc<RuntimeInner>`;
  - context-bearing reads (`search`, `verify`) and foreground mutations borrow
    `OperationContext<B>` inline and promote `InlineAdmission` lazily through a
    stack-resident `OnceLock` into `Arc<OwnedAdmission>` only when blocking CPU
    offload actually occurs;
  - foreground mutations enforce `OperationOptions` cancellation tokens and
    deadlines inline via `tokio::select!` behind a `CommitCancellation` boundary
    (allocated only when a token or deadline is configured) so pre-commit
    cancellation abandons uncommitted work while an already-started commit
    returns its true outcome. Dropping a caller's future drops the operation
    inline and releases its admission guard (retaining admission only until any
    promoted blocking CPU task exits).
- **Cooperative executor yielding (`CoopBudget`)**: Ordinary searches poll
  `Instant::now()` every `65,536` work units and yield at `350 µs` or
  `1,000,000` work units (plus explicit yields across synchronous multi-page
  ready-only scans) so reads never starve Tokio workers while retaining one
  consistent snapshot.
- **Working memory (`routing_working_bytes`)**: Search traversal enforces
  `RuntimeConfig::routing_working_bytes` across retained frontier state and the
  candidate pool ([Search](search.md#internal-bodies-and-childdelta-catch-up)).

### Dropped indexes

A Runtime holds Partition Cache entries, pooled keys, a maintenance
registration, and pending Fixups for each Logical Index it uses. It releases all
of them, except cached Records ([Search](search.md#8-partition-cache)), once it
has proof that the index is gone:

- `drop_index` completed. The index that the Index Name resolved to before is
  gone too, even if another Runtime dropped it;
- an operation on an open `Index` handle, or maintenance, found the Index
  Manifest absent (`IndexNotFound`). Only the first such operation per opened
  handle and its clones releases, because releasing scans the cache;
- a handle was created for a newer Logical Index under the same Index Name, or
  `open_index` found the name unmapped. The Runtime remembers what the `1,024`
  most recently opened names resolved to. IDs only grow, so concurrent opens
  that finish out of order cannot release the newer index.

Any other failure, including `IndexBuilding`, releases nothing. This evidence
comes from reads the caller already makes: there is no polling, and successful
searches do no extra work. Without maintenance workers, or without a background
hint sweep, a Runtime therefore does not notice the remote drop of an index that
it neither uses nor names again, such as one replaced under a different name.
The dead bodies of such indexes can together fill the cache budget.

## 2. Shutdown

Shutdown is idempotent:

1. atomically stop new foreground and maintenance admission;
2. cancel queued work that has not begun;
3. wait for admitted foreground operations (and any promoted offloaded blocking
   CPU tasks) to complete or drop;
4. stop maintenance workers;
5. await the backend native-resource shutdown hook, then release resources.

Admitted operations return their actual result. `RuntimeClosed` applies only to
new admission and never masks success, failure, or `CommitOutcomeUnknown` from an
already-admitted operation. Dropping the final public handle initiates the same
cleanup asynchronously; callers requiring a barrier call `shutdown` explicitly.

## 3. Maintenance scheduling

### 3.1 Queue and worker lifecycle

Maintenance scheduling is decomposed into three single-responsibility
components (allocated only when `maintenance_workers > 0`): a bounded,
deduplicating FIFO `FixupQueue` (one slot per `(LogicalIndexId, TreeId,
PartitionKey)` across pending and running work), `W` stateless `FixupWorker`
tasks, and one dedicated single-owner `HintScanner` task coordinating with
foreground writes and workers through a small bounded `ScannerControl` state
(whose mutex is never held simultaneously with `FixupQueue`). Foreground
mutation and topology completion paths offer actionable Fixup keys directly to
`FixupQueue`; search is strictly read-only and never touches maintenance state
or storage. Eligibility follows the committed Header: threshold-crossing
`Ready` partitions and durable split/merge source states are actionable;
healthy `Ready` and `ReceivingSplit` targets are not. A duplicate offer of a
pending key coalesces; a duplicate offer of a running key, whether direct or
admitted from a `HintScanner` page, also coalesces but requeues the key when
its turn ends settled, stalled, or yielded, because that turn may have read its
snapshot before the offering commit and settled or stalled on stale state. A
turn stalls when an undersized `Ready` merge candidate has
no legal same-level `Ready` target. Without such an offer a stalled key stays
parked in `ScannerControl`'s bounded per-index `stalled_merges` set (falling
back to a ring-scan flag on overflow), out of the queue with its hint still
marked, until re-admitted: a same-tree topology completion in this Runtime
moves matching stalled keys into the local confirmation batch (re-checking them
about `1 s` later without scanning the full ring, and catching turns whose
snapshot predated a concurrent completion via monotonic start timestamps); a
completion in another Runtime releases it through the periodic sweep. A stalled
turn commits nothing and arms no scan, so stalled keys go quiet. A turn whose
atomic merge hits concurrent epoch or target contention returns
`FixupExecution::Contended`: it is not immediately requeued and does not advance
index-wide error backoff, but instead arms a bounded per-partition half-jittered
exponential cooldown (`500 ms -> 30 s`) in `ScannerControl` that suppresses
re-admission of that merge until it expires (clearing and bypassing immediately
if the partition grows above its split threshold or settles) and schedules a
local confirmation wakeup for that partition so convergence holds even with
`background_hint_sweep = None`. A failed turn is not requeued but retried under
jittered error backoff. Queue full or worker loss is observable without
affecting correctness.

Every actionable partition carries an advisory zero-value `MaintenanceHint` key
(`0x08`, hash-sharded by a `u16` `xxh3_64(tree_id_be || pk_be)` bucket prefix):
topology transitions maintain hints atomically, and every leaf count change
whose writer does not protect the counter also marks the leaf's hint
([Maintenance](maintenance.md#6-contention-and-recovery)). The hint set is
therefore a superset of the actionable partitions at every commit. When
`maintenance_workers > 0`, `HintScanner` exclusively owns the tracked-index
registry, 2-phase wraparound ring-scan cursors, timers, and remote-progress
observations in one `tokio::select!` loop (no multi-worker timer-claim
handoff). Opening or idempotently reopening an
`Active` index triggers a bounded, cursor-resuming 2-phase wraparound ring scan
starting from a random `start_bucket: u16` (`[start_bucket..]` then
`[0x0000..start_bucket)`) to spread multi-writer hint discovery across the full
`65,536`-bucket ring without hot-spotting the lowest Tree ID. Freshly created
empty indexes and freshly published Bulk Build indexes register with
`scan_now = false` to skip the guaranteed-empty startup scan. Tracked indexes
scan round-robin, scanned hint pages are bounded by `FixupQueue` free capacity
(pausing when the queue is full until a worker frees a slot), and actionable
hints shuffle before admission. Queue saturation marks the index for immediate
rescan once capacity frees up. Transient recovery errors advance
full-jittered backoff once per failure wave up to the larger of
`RuntimeConfig::retry_max_backoff` and `30 s`, emitting a structured warning and
`ktann.fixup.recovery.saturated` metric on saturation while continuing
low-frequency capped retries as long as hints persist. An optional shared low-frequency jittered background hint sweep
(`RuntimeConfig::with_background_hint_sweep`; default in
[Public API](api.md#42-runtime-configuration), `[interval / 2, interval]`
jitter; `None` disables periodic sweeps so settled workers and `HintScanner`
sleep indefinitely with zero polling) recovers orphaned hints left by crashed
peer writers without reopening indexes. Committed
foreground mutations and maintenance turns that mark leaf hints without an
immediate offer (healthy targets, unread delete/move-out sources,
non-actionable promoted `finalize_split` leaves, and non-actionable
`atomic_merge` leaf targets) queue
only their marked `(TreeId, PartitionKey)` pairs into `ScannerControl`'s
bounded deduplicating local confirmation set (`4,096` keys globally across
tracked indexes, coalesced behind a `1 s` delay and falling back to a full-ring
scan only on overflow), avoiding N-way `0x08` ring-scan stampedes across
symmetric writer processes; `CommitOutcomeUnknown` (where exact marked leaves
are unknown) and stalled-merge overflow still arm a `1 s` full-ring scan. Each
ring-scan page coalesces Manifest validation with the `0x08` range scan via
`batch_get_and_scan`, then reads the views of its hinted partitions; each local
confirmation batch reads `Manifest` plus `[Header, LeafCounter,
MaintenanceHint]` for its queued partitions in one coalesced `batch_get` (with
zero range scans, skipping cleanup when the hint is already absent). Both paths
evaluate remote-progress probes and merge cooldowns directly against the
observed views, admit ready or taken-over partitions to `FixupQueue` (re-queuing
deferred partitions locally for their wakeup deadline), and delete stale hints
through `clear_stale_hints`: structure-only stale hints (absent, internal, and
`ReceivingSplit`, which protect `Header` alone) run together in one batch, while
`Ready`-leaf stale hints (which protect `[Header, LeafCounter]`) chunk to at
most `16` keys per coalesced write transaction (`Manifest` + candidate views in
RTT 1) and, on `RetryableAbort`, drop candidates whose snapshot view changed
(actively contended hot leaves) or bisect unchanged batches under a bounded
attempt cap so one hot leaf cannot starve cold neighbors.

Corruption fails closed per partition. A hinted partition whose `Header`,
`LeafCounter`, or `MaintenanceHint` value does not decode is reported and
then left alone: it is neither admitted nor cleaned, its hint stays marked, and
the rest of its page, ring scan, or confirmation batch proceeds. A failure that
no single partition owns (a backend error, a corrupt Manifest, or a malformed
hint key) fails the whole read. Corruption is not transient, so it is never
retried under error backoff, and each scan, confirmation, or Fixup turn that
meets it emits one ERROR event ([Metrics](#5-metrics-tracing-and-privacy)).
Each Runtime therefore reports a corrupt partition about once per ring scan
(one per background hint sweep when idle), plus about once per `1 s`
confirmation delay while foreground writes keep marking its hint.

Stateless `FixupWorker` tasks pop from `FixupQueue`, read one single-key
`PartitionHeader`, classify it via `maintenance_hints::classify`, dispatch to
the split or merge driver, observe every flat
`StepOutcome` uniformly at one hook, and run at most `8` steps per worker turn
(`MAX_STEPS_PER_TURN = 8`, independent of `RuntimeConfig::fixup_attempts`,
which strictly bounds per-transaction conflict retries) before yielding
unfinished progress to the queue tail. Completing a split or merge replaces the
source's queue slot with best-effort offers for actionable newly `Ready`
targets and the updated parent (only on an actionable boundary crossing) in one
transition before publishing `FixupBacklog` via lock-free gauge deltas. Zero
`maintenance_workers` (including `RuntimeConfig::read_only()` and
`with_maintenance(0, 0)`) disables scheduling, `HintScanner`, and
maintenance-state allocation; topology still remains searchable.

### 3.2 Clock-free progress-probe recovery

Persistent headers carry no wall-clock timestamps and recovery never depends on
synchronized clocks across hosts. Instead, `HintScanner` privately maintains a
bounded `last_seen` map (capped at `fixup_queue_capacity`) storing observed
`(state, entry_count)` snapshots for externally rediscovered `DrainingSplit`
partitions that are not already admitted in `FixupQueue`, plus a
bounded `retry_owned` set for keys whose local worker hit a transient error.
When `last_seen` is full, a new observation evicts only the least recently
touched stale entry (`now >= ready_at + interval`, or already taken over) and
is otherwise dropped so fresh observations deterministically reach takeover:

- **First external sight**: record `(state, entry_count)` from the scan-page
  view and defer without admitting to `FixupQueue` or taking write locks for a
  jittered `[interval, 1.25 * interval]` probe wait (default and internal
  scaling in [Public API](api.md#42-runtime-configuration); test-only override
  via `feature = "test-support"` `RuntimeConfig::with_recovery_probe_interval`).
- **Re-probe after interval (read-only snapshot)**: if the partition settled or
  disappeared, its stale hint is cleaned with zero conflicts; if `entry_count`
  decreased or `state` changed, an active remote writer is making progress —
  update the snapshot and re-defer; if unchanged after the full interval, the
  remote writer stalled or crashed — admit to `FixupQueue` immediately, keeping
  the observation (evictable at once) so later sightings with the same `state`
  and `entry_count` admit without another deferral.
- **No self-deferral & zero-interval override**: foreground offers, follow-ups,
  and yielded continuations enter `FixupQueue` directly without passing through
  `HintScanner`, already-admitted partitions are skipped by the probe, and
  transient-error retries bypass deferral via `retry_owned`. Under
  `feature = "test-support"`, `with_recovery_probe_interval(Duration::ZERO)`
  disables deferral so rediscovered partitions admit immediately. With
  `with_background_hint_sweep(None)`, deferred waits arm `HintScanner`'s single
  sleep deadline; once every rediscovered partition is admitted or taken over,
  settled and stalled workers and `HintScanner` sleep indefinitely with zero
  polling.

## 4. Online loading and Bulk Build

Callers load online records with ordinary `Index::batch_mutate` calls and bound
concurrency explicitly; there is no session scheduler or Fixup Backlog gate.

Bulk Build creates a hidden `Building` index, verifies its Unit Receipts'
conservation digests, and activates atomically, sharing the runtime's
blocking-CPU admission boundary and bounded range-clear helpers. See
[Bulk Build](bulk-build.md) for stage primitives, fencing, and recovery.

## 5. Metrics, tracing, and privacy

KTANN emits through the `metrics` and `tracing` facades (`src/observe.rs`).
Metric labels come strictly from bounded closed enums (`backend`, `operation`,
`outcome`, fixup `kind`/`result`, cache `level`/`result`, `dimension`,
search/mutation `stage`, verification `kind`). Raw Index Name, IDs,
Tree Key, Record ID, field values, vector, and payload are forbidden labels.
Tracing may include `LogicalIndexId`, `TreeId`, and `PartitionKey`, never raw
caller data (including raw `TreeKey` bytes) or unredacted adapter error sources.
Corruption is logged at ERROR wherever it surfaces: by the failed foreground
operation, or by maintenance as `ktann.fixup failed` with the Logical Index ID
and, when one partition is affected, its Tree ID and Partition Key.

Prebuilt `ktann.*` metric families cover:

- **Operations & admission**: `ktann.operation.{total, duration}`,
  `ktann.foreground.admission`;
- **Writes & mutations**: `ktann.write.{retries, attempts, mutations, mutation_bytes, commit.duration}`
  (covering foreground mutations, lifecycle writes, and `BulkBuildJob::abort`),
  `ktann.mutation.stage.duration`;
- **Search & routing**: `ktann.search.{leaf_entries, budget.usage, budget.exhausted, stage.duration}`,
  plus benchmark-gated (`feature = "benchmark"`) `ktann.routing.distances`;
- **Cache, maintenance & verify**: `ktann.cache.{lookup, install, bytes}`,
  `ktann.fixup.{admission, backlog, execution, steps, drain.entries, recovery.saturated}`,
  `ktann.verify.{reports, issues}`;
- **Adapters**: `ktann.backend.commit` and RocksDB `ktann.backend.blocking.{wait, held}`.

Metric names and span nesting are internal observability details, not public API.

## 6. Verification

`Index::verify`, `Index::verify_tree`, `Index::verify_partition`,
`Index::plan_verify_shards`, `Index::verify_shard`, and `merge_verify_shards`
provide bounded, strictly read-only persistent audits (`src/runtime/verify/`).
Every visited object, reported issue, and resident buffer byte charges
`VerifyOptions` limits ([Public API](api.md#73-verification)):

- **`Index::verify` (strictly `O(1)`-RAM streaming full audit)**: scans the
  ordered index keyspace (`RecordGroup` `0x01` -> `TreeManifest` `0x03` ->
  `Partition` `0x05` subkeys `Header`, `LeafCenter`, `LeafEntry`, `ChildEntry`,
  `ChildDelta`, with `LeafCounter` `0x02` and `TreeReverse` `0x04` merged ahead
  of each partition and tree via lazy cursors, plus `BuildState` `0x06`,
  `KeyAllocator` `0x07`, `MaintenanceHint` `0x08`, `UnitAttempt` `0x09`, and
  unassigned families):
  - canonical decodability of all keys and values (including `MaintenanceHint`
    bucket hash consistency, `parent_hint == 0` iff root, structural RaBitQ
    validation, and absent leftover `BuildState` / `UnitAttempt` keys on
    `Active` indexes);
  - `O(1)`-RAM adjacent `RecordGroup` (`0x01`) validation of exact
    `VectorRecord` + `RecordLocation` pairing and no orphan `OpaquePayload`;
  - `O(1)`-RAM cross-range conservation via commutative 128-bit
    [`MultisetDigest`](storage.md#homomorphic-multiset-digest) sums plus exact
    counts, with zero per-record, per-tree, or per-partition in-memory maps:
    - **Record–Location–Leaf membership & projection** (`VerifyMembership`,
      `VerifyProjection`): proves 1-to-1 `(Record, Location, LeafEntry)`
      membership, exact non-Tree-Key field projection equality, and cross-tree
      `VectorRecord`/`RecordLocation` agreement;
    - **Directory bijection** (`VerifyTreeBinding`): hashes `(tree_id,
      tree_key_hash)` across `TreeManifest` (`0x03`, unique by `TreeKey`) and
      `TreeReverse` (`0x04`, unique by `TreeId`), detecting duplicate `TreeId`s,
      mismatched values, missing reverses, and orphan reverses without
      buffering `TreeManifest` entries;
    - **Root & tree-edge conservation** (`VerifyTreeRoot`, `VerifyEdge`):
      matches `TreeManifest.root` against `is_root() == true` Headers on
      `(tree_id, root)`, and matches every non-root Header `(tree_id, pk,
      level)` against every `ChildEntry(parent, child)` as `(tree_id, child,
      parent.level - 1)`. Because every edge strictly decreases a positive
      integer `level`, equal counts and digests prove an acyclic rooted tree
      with unique incoming edges, exact level spacing, and full root-down
      reachability (including zero-Tree-Key `TreeManifest` presence, skipped on
      search startup per
      [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md));
    - **Split-transition pairing** (`VerifySplitPair`): every `DrainingSplit
      { left, right }` contributes two directed pairs `(tree_id, source,
      target, level)` and every `ReceivingSplit { source }` contributes one
      directed pair `(tree_id, source, self, level)`, proving exact same-level
      1-to-2 pairing and excluding root targets;
  - partition-local exact counts (`LeafCounter` presence **iff** level 1),
    `LeafCenter` presence **iff** level 1, internal `Header::child_digest`
    agreement with folded `ChildEntry` digests, contiguous bounded `ChildDelta`
    epoch windows (`<= CHILD_DELTA_WINDOW`), absence of `ChildDelta` keys on
    leaves, and `KeyAllocator` high-water marks covering every `TreeId`,
    `PartitionKey`, and transition target.
- **`Index::verify_tree`**: audits one Tree Key's `TreeManifest`,
  `TreeReverse`, `LeafCounter`s, partition bodies, topology, counts, digests,
  and deltas in `O(1)` RAM without scanning unrelated trees or `RecordGroup`
  (and on a zero-Tree-Key index still audits `TreeId(1)` even if `TreeManifest`
  is missing or corrupt).
- **`Index::verify_partition`**: audits one partition in a single short
  snapshot (`TreeManifest`, `TreeReverse`, Header, root-flag agreement with
  `TreeManifest.root`, `LeafCounter`, `LeafCenter`, counts, digests, and
  deltas; on a zero-Tree-Key index still audits `TreeId(1)` even if
  `TreeManifest` is missing or corrupt) and, for a Leaf Partition, performs
  batched `batch_get` reads of every entry's `VectorRecord` and
  `RecordLocation` to prove bidirectional `RecordLocation == (tree_id,
  partition)` agreement, exact Tree Key and non-Tree-Key field projection
  equality, and **100% bit-exact RaBitQ code bytes** re-encoded against
  `LeafCenter`. This is the documented live-sampling mechanism for continuous
  production monitoring.
- **Distributed range-sharded verification (`plan_verify_shards`,
  `verify_shard`, `merge_verify_shards`)**: decomposes the exact `O(1)`-RAM
  full audit across parallel workers for 1B–10B clusters (35–100 TB):
  - `VerifyShardRange` partitions the entire index keyspace without gaps or
    overlaps into three slice kinds: one `Metadata` shard (`IndexIdAllocator`,
    `0x00` Manifest range, `0x03` `TreeManifest`, `0x04` `TreeReverse`, `0x06`
    `BuildState`, `0x07` `KeyAllocator`, `0x08` `MaintenanceHint`, `0x09`
    `UnitAttempt`, and unassigned families `0x0A..`), `Records { start, end }` slices over
    `RecordGroup` (`0x01`, aligned on escaped Record ID bounds so a Record
    Group never splits across shards), and `Partitions { start, end }` slices
    over `Partition` (`0x05`) merged with aligned `LeafCounter` (`0x02`) and a
    read-only `TreeReverse` (`0x04`) lookup cursor for `tree_key_hash`.
  - `Index::plan_verify_shards(record_splits, partition_shards)` emits a
    complete, disjoint, gapless `Vec<VerifyShardRange>` whose `Partitions`
    ranges carry similar work. It streams the `LeafCounter` family once: dense,
    ordered exactly like `Partitions` ranges, and holding every leaf's entry
    count, so balance does not depend on how Bulk Build or online allocation
    spreads `TreeId`s and `PartitionKey`s. A leaf weighs its entries plus a
    fixed `4` for its other objects. The planner keeps at most `32` candidate
    boundaries per shard, so it uses `O(partition_shards)` memory, and no shard
    exceeds the mean weight by more than an eighth plus one leaf. Leaves are
    never split, so there may be fewer ranges than requested.
  - Planning reads about `43` bytes per leaf in pages of up to `1 MiB`, a small
    fraction of the leaf bodies it schedules; one partition shard needs no scan.
    Any ascending boundaries are correct, so damaged counters only cost balance:
    a malformed counter weighs as an empty leaf, and an empty family yields one
    `Partitions` range.
  - Each worker calls `Index::verify_shard(range, options)` and ships its
    compact, checksummed `VerifyShardSummary` (`to_bytes`/`from_bytes`) to a
    stateless driver running `merge_verify_shards(shards) -> Result<VerifyReport>`,
    which rejects cross-index, cross-manifest, missing-family, gapped, or
    overlapping shard sets (`InvalidArgument`), suppresses finalization if any
    shard truncated (`complete: false`), and evaluates all six global
    conservation equations plus global `max_observed_id <= KeyAllocator` in
    `O(shards)` RAM.

Under the default `VerifyMode::SingleSnapshot`, `verify`, `verify_tree`, and
`verify_shard` pin one consistent backend snapshot and fail closed on snapshot
expiry, deadline, or cancellation without returning a cross-snapshot
conclusion. Under `VerifyMode::Quiescent`, scans proactively renew their
`ReadTxn` snapshot at scan-page boundaries (re-validating the Active
`IndexManifest` on each renewal) so large single-worker and multi-worker audits
complete on short-snapshot backends like FoundationDB when writes are paused or
against a read-only/restored backup cluster; concurrent writes or maintenance
may produce transient false positives in `Quiescent` mode. `verify_partition`
always runs in one single snapshot.

A transient `RetryableAbort` follows the bounded
[retry rule](storage.md#2-transaction-sizing-and-retry), where the logical
attempt is whatever the snapshot contract lets stand alone:

- **One snapshot** (`SingleSnapshot` audits and `verify_partition`): the attempt
  is the whole call. A retry restarts it on a fresh snapshot with empty ledgers,
  counts, and limits, because no partial result may join two snapshots. The cost
  is bounded by the snapshot's own lifetime where reads can abort (about 5 s on
  FoundationDB).
- **`Quiescent`** audits and `plan_verify_shards`, whose boundaries need no
  common snapshot: the attempt is one read step (a scan page or point-read
  batch, including any snapshot open and Manifest validation it needs). A retry
  repeats that step on a renewed snapshot; results are absorbed only from
  successful steps, so completed pages are neither re-read nor counted twice.
  Each step starts a new budget: the bound is on consecutive failures without
  progress, since one budget shared by an hours-long audit would eventually fail
  a healthy one.

Exhausting a budget returns `ContentionExhausted`. Snapshot expiry, `Corruption`,
and a dropped or changed Manifest are never retried, and cancellation and
deadline interrupt the backoff.

`VerifyReport` includes `complete`, coarse issue kinds (`InvalidEncoding`,
`Reachability`, `Membership`, `CountMismatch`, `RecordProjectionMismatch`) with
safe identifiers, and topology/actionable counts. Because `verify` and
`merge_verify_shards` do not retain per-record, per-tree, or per-partition maps
in memory, cross-partition and cross-range conservation mismatches report
`partition_key: None` / `record_id: None`; use scoped `verify_tree` and
`verify_partition` to pinpoint individual trees, partitions, or records.
Exhausting object/issue/memory caps stops the audit with `complete: false`.

## 7. Operational limitations

- Demand-driven maintenance offers no cluster-wide time-bound convergence SLA.
- `Runtime::shutdown` awaits backend native cleanup (`RocksDbBackend`
  `BlockingPool::wait_for_idle`); dropping a final handle without `shutdown`
  detaches native cleanup.
- Verification has no repair mode; full-index `VerifyMode::Quiescent` audits
  (single-worker or range-sharded across parallel workers at 1B–10B scale)
  assume writes are paused or target a read-only/restored backup cluster, while
  live FoundationDB monitoring uses scoped `verify_partition` sampling (and
  `verify_tree` for small trees).
- Search quality depends on budgets and distribution; KTANN publishes measured
  baselines rather than an unsupported SLA.
- Rollback means switching externally to a separate Logical Index; persistent
  data is never downgraded in place.

## 8. Whole-system validation

| Contract | Evidence |
| --- | --- |
| Backend semantics | shared adapter contract suite plus backend durability/fault tests |
| Persistent bytes | golden vectors, malformed corpus, ordering and cross-process deterministic tests |
| Exact membership | model-based transactional histories and crash injection |
| Searchability | traversal tests at every split/merge state and queue-loss histories |
| Predicate safety | SQL truth oracle and Tree Key range planning property tests |
| Numeric safety | 20-byte header 1/2-bit RaBitQ signed-code & `i8` query quantization properties, ADR 0031 routing bit-determinism, exact `f64` rerank oracle |
| Bounded resources | boundary tests for every logical/backend budget and queue/permit cap |
| Lifecycle | create/drop unknown-outcome histories, shutdown/future-drop races, redaction audits |
| ANN behavior | reproducible recall/latency/contention/memory/write-amplification benchmarks |

CI uses small deterministic seed sets and focused services; nightly expands
seeds, crash histories, and benchmarks. Tests do not freeze internal cache
eviction or benchmark-tunable layout details.
