# Runtime, Observability, and Verification

This module owns process-local admission and lifecycle, maintenance scheduling,
online loading, observability/privacy, offline verification behavior, and the
whole-system validation matrix.

## 1. Runtime ownership

`RuntimeInner` owns backend access, configuration, `PartitionCache`, optional
bounded `FixupQueue` and `GraphMaintenance` (omitted when
`maintenance_workers == 0`, including `RuntimeConfig::read_only()`), the
bounded ADR 0013 process-local `PartitionKeyPool`, maintenance workers,
`RetryPolicy`, shutdown state, and foreground in-flight tracking. `Runtime`,
`Index`, and `BulkBuildJob` handles share an `Arc<RuntimeHandle>` retaining
`RuntimeInner`; internal workers hold only `Weak` references so they cannot
keep resources alive after the final public handle drops. Explicit `shutdown`
closes admission across all handles.

Foreground admission and CPU/IO scheduling follow one bounded pipeline:

- **Lock-free admission (`AtomicUsize`)**: Hot foreground admission packs the
  lifecycle phase and active-operation count into one `AtomicUsize` (avoiding a
  global lifecycle mutex), permitting up to the configured running limit and
  equal waiter limit before rejecting excess callers with `LimitExceeded`.
- **In-flight commit guards & zero-clone inline reads**: Non-blocking reads
  borrow `InlineAdmission` and `IndexManifest` directly on the caller's task
  (`get`, `batch_get`, `open_index`, `open_bulk_build`, and
  `BulkBuildJob::status` borrow `&B` via lock-free-path `try_read()` without
  cloning `Arc<B>` or `Arc<RuntimeInner>`; `search` and `verify` borrow
  `&OperationContext<B>` and promote `InlineAdmission` lazily through a
  stack-resident `OnceLock` only when blocking offload actually occurs).
  Mutations and offloaded blocking operations hold `Arc<OwnedAdmission>`, which
  registers before commit starts and stays alive through backend commit
  completion even if the caller drops its future.
- **Cooperative executor yielding (`CoopBudget`)**: Ordinary searches poll
  `Instant::now()` every `65,536` work units and yield at `350 µs` or
  `1,000,000` work units (plus explicit yields across synchronous multi-page
  ready-only scans) so reads never starve Tokio workers while retaining one
  consistent snapshot.
- **Inline vs offloaded HNSW & blocking CPU (`compute.rs`, `routing_graph.rs`)**:
  Warm pure-Rust HNSW routing with estimated work `<= INLINE_GRAPH_MAX_FLOATS`
  (`8 * 1024 * 1024` floats via `should_run_hnsw_inline`) runs inline on the
  Tokio worker without thread hops; larger warm searches, cold graph
  restorations, and offline graph verification offload through the cooperative
  blocking-CPU boundary, retaining `OwnedAdmission` until actual task exit.
- **Working memory & maintenance admission**: Filtered `EffectiveLeaves`
  traversal and graph routing enforce `RuntimeConfig::routing_working_bytes` via
  `GraphMemoryModel` ([Search](search.md#graph-index-bodies-and-childdelta-catch-up)).
  `GraphMaintenance` bounds concurrent private graph builds by maintenance-worker
  count, deduplicates local per-partition rebuilds, and holds admission through
  detached CPU exit.

## 2. Shutdown

Shutdown is idempotent:

1. atomically stop new foreground and maintenance admission;
2. cancel queued work that has not begun;
3. wait for admitted foreground operations and detached commit completions;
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
deduplicating FIFO `FixupQueue` (one slot per `(LogicalIndexId, TreeKey,
PartitionKey)` across pending and running work), `W` stateless `FixupWorker`
tasks, and one dedicated single-owner `HintScanner` task coordinating with
foreground writes and workers through a small bounded `ScannerControl` state
(whose mutex is never held simultaneously with `FixupQueue`). Foreground
mutation and topology completion paths offer actionable Fixup keys directly to
`FixupQueue`; search is strictly read-only and never touches maintenance state
or storage. Eligibility follows the committed Header: threshold-crossing
`Ready` partitions and durable split/merge source states are actionable;
healthy `Ready` and `ReceivingSplit` targets are not. Queue full, duplicate
admission, or worker loss is observable without affecting correctness.

Every actionable partition carries an advisory zero-value `MaintenanceHint` key
(`0x07`, hash-sharded by a `u16` `xxh3_64(tree_key || pk_be)` bucket prefix):
topology transitions maintain hints atomically, and every leaf count change
whose writer does not protect the counter also marks the leaf's hint
([Maintenance](maintenance.md#6-contention-and-recovery)). The hint set is
therefore a superset of the actionable partitions at every commit. When
`maintenance_workers > 0`, `HintScanner` exclusively owns the tracked-index
registry, 2-phase wraparound ring-scan cursors, timers, per-tree stall
tracking, and remote-progress observations in one `tokio::select!` loop (no
multi-worker timer-claim handoff). Opening or idempotently reopening an
`Active` index triggers a bounded, cursor-resuming 2-phase wraparound ring scan
starting from a random `start_bucket: u16` (`[start_bucket..]` then
`[0x0000..start_bucket)`) to spread multi-writer hint discovery across the full
`65,536`-bucket ring without hot-spotting the lowest Tree Key. Freshly created
empty indexes and freshly published Bulk Build indexes register with
`scan_now = false` to skip the guaranteed-empty startup scan. Tracked indexes
scan round-robin, scanned hint pages are bounded by `FixupQueue` free capacity
(pausing when the queue is full until a worker frees a slot), and actionable
hints shuffle before admission. Queue saturation marks the index for immediate
rescan once capacity frees up. Per-`TreeKey` stall tracking paired with a
monotonic `topology_epoch` triggers a hint scan on same-tree topology
completion (or immediate re-offer when a completion raced the worker's
snapshot) so completions in healthy trees never trigger hint scans. Transient
recovery errors advance full-jittered backoff once per failure wave up to a
separate `30 s` cap, emitting a structured warning and
`ktann.fixup.recovery.saturated` metric on saturation while continuing
low-frequency capped retries as long as hints persist. An optional shared
low-frequency jittered background hint sweep
(`RuntimeConfig::with_background_hint_sweep`, default `Some(30 s)` with
`[interval / 2, interval]` jitter; `None` disables periodic sweeps so settled
workers and `HintScanner` sleep indefinitely with zero polling) recovers
orphaned hints left by crashed peer writers without reopening indexes. Each
committed foreground write and each maintenance step that wrote arms a
coalesced `1 s` confirmation scan of its index (waking `HintScanner` only when
the new deadline precedes both the index's schedule and the scanner's armed
sleep deadline). A scan page reads the views of its hinted partitions in its own
snapshot, evaluates remote-progress probes directly against those views, admits
ready or taken-over partitions to `FixupQueue`, and deletes stale hints in one
cancellation-aware write attempt that protects every candidate's `Header` and
`LeafCounter`, revalidates them, and drops on conflict, leaving hints for
deferred or stalled intermediate states.

Stateless `FixupWorker` tasks pop from `FixupQueue`, read one single-key
`PartitionHeader`, classify it via `maintenance_hints::classify`, dispatch to
the split, merge, or decoupled async graph driver, observe every flat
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
`(state, entry_count)` snapshots for externally rediscovered `DrainingSplit` or
`Merging` partitions that are not already admitted in `FixupQueue`, plus a
bounded `retry_owned` set for keys whose local worker hit a transient error.
When `last_seen` is full, a new observation evicts only the least recently
touched stale entry (`now >= ready_at + interval`) and is otherwise dropped so
fresh observations deterministically reach takeover:

- **First external sight**: record `(state, entry_count)` from the scan-page
  view and defer without admitting to `FixupQueue` or taking write locks for a
  jittered `[interval, 1.25 * interval]` probe wait
  (`RuntimeConfig::with_recovery_probe_interval`, default `500 ms` for level 1,
  scaled `4x` = `2 s` for internal levels `> 1`, capped at `30 s`).
- **Re-probe after interval (read-only snapshot)**: if the partition settled or
  disappeared, its stale hint is cleaned with zero conflicts; if `entry_count`
  decreased or `state` changed, an active remote writer is making progress —
  update the snapshot and re-defer; if unchanged after the full interval, the
  remote writer stalled or crashed — clear the observation and admit to
  `FixupQueue` immediately.
- **No self-deferral & zero-interval override**: foreground offers, follow-ups,
  and yielded continuations enter `FixupQueue` directly without passing through
  `HintScanner`, already-admitted partitions are skipped by the probe, and
  transient-error retries bypass deferral via `retry_owned`. Setting
  `with_recovery_probe_interval(Duration::ZERO)` disables deferral so
  rediscovered partitions admit immediately. With
  `with_background_hint_sweep(None)`, deferred waits arm `HintScanner`'s single
  sleep deadline and settled workers and `HintScanner` sleep indefinitely with
  zero polling.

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
`outcome`, partition `level`/`state`, fixup `kind`, cache `level`/`result`,
`dimension`, search/mutation `stage`, verification `kind`). Raw Index Name, IDs,
Tree Key, Record ID, field values, vector, and payload are forbidden labels.
Tracing may include `LogicalIndexId`, `PartitionKey`, and a stable `TreeKey`
hash, never raw caller data or unredacted adapter error sources.

Prebuilt `ktann.*` metric families cover:

- **Operations & admission**: `ktann.operation.{total, duration}`,
  `ktann.foreground.admission`;
- **Writes & mutations**: `ktann.write.{retries, attempts, mutations, mutation_bytes, commit.duration}`,
  `ktann.mutation.stage.duration`;
- **Search & routing**: `ktann.search.{leaf_entries, budget.usage, budget.exhausted, stage.duration}`,
  `ktann.routing.{graph_loads, restore_seconds}`;
- **Cache, maintenance & verify**: `ktann.cache.{lookup, install, bytes}`,
  `ktann.fixup.{admission, backlog, execution, steps, drain.entries, recovery.saturated}`,
  `ktann.verify.{reports, issues}`;
- **Adapters**: `ktann.backend.commit` and RocksDB `ktann.backend.blocking.{wait, held}`.

Metric names and span nesting are internal observability details, not public API.

## 6. Verification

`Index::verify`, `Index::verify_tree`, and `Index::verify_partition` provide
bounded, strictly read-only persistent audits (`src/runtime/verify/`). Every
visited object, reported issue, and resident buffer byte charges
`VerifyOptions` limits ([Public API](api.md#73-verification)):

- **`Index::verify` (`O(1)`-RAM streaming full audit)**: scans the ordered
  index keyspace (`RecordGroup` -> `TreeManifest` -> `Partition` subkeys
  `Header`, `LeafCenter`, `LeafEntry`, `ChildEntry`, `GraphDescriptor`,
  `GraphChunk`, `ChildDelta`, merged with the separate `LeafCounter` family):
  - canonical decodability of all keys and values (including `MaintenanceHint`
    bucket hash consistency, `parent_hint == 0` iff root, structural RaBitQ
    validation, and absent leftover `BuildState` keys on `Active` indexes);
  - `O(1)`-RAM adjacent `RecordGroup` (`0x01`) validation of exact
    `VectorRecord` + `RecordLocation` pairing, no orphan `OpaquePayload`, and
    canonical `TreeKey` agreement between `VectorRecord` and `RecordLocation`;
  - `O(1)`-RAM cross-range conservation between `RecordGroup` (`0x01`) and
    `LeafEntry` (`0x04`) via dual commutative 128-bit wrapping sums
    (`membership_sum` over `(tree_key, leaf, record_id)` and `projection_sum`
    over `(tree_key, leaf, record_id, leaf_fields_fingerprint)`) plus exact
    counts, proving 1-to-1 `(Record, Location, LeafEntry)` membership and exact
    non-Tree-Key field projection equality without buffering per-record state;
  - `TreeManifest`/root reachability (including zero-Tree-Key `TreeManifest`
    presence and allocator high-water mark skipped on search startup per
    [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)), unique incoming
    child edges, exact counts (`LeafCounter` presence **iff** level 1),
    `LeafCenter` presence **iff** level 1, and legal inline transition state
    references;
  - internal `Header::child_digest` exact agreement with folded `ChildEntry`
    digests, contiguous bounded `ChildDelta` epoch windows
    (`<= CHILD_DELTA_WINDOW`), and absence of `ChildDelta` keys on leaves;
  - for graph-enabled indexes, valid complete CSR graphs on every internal
    partition with `Header::graph_epoch > 0` via streaming `ChunkAssembler` +
    `validate_encoded_payload` (offline `base_keys` binding, XXH3-128 checksum,
    and full layer-0 reachability DFS), exact conservation
    `base_keys + Σ added - Σ removed == live_keys` whenever
    `graph_epoch == cache_epoch` or the `ChildDelta` window covers
    `(graph_epoch + 1)..=cache_epoch`, and zero graph keys when
    `graph_epoch == 0` or on non-graph/leaf partitions.
- **`Index::verify_tree`**: audits one Tree Key's `TreeManifest`,
  `LeafCounter`s, partition bodies, topology, counts, digests, deltas, and
  complete local CSR graphs without scanning unrelated trees or `RecordGroup`.
- **`Index::verify_partition`**: audits one partition in a single short
  snapshot (Header, `LeafCounter`, `LeafCenter`, counts, digests, deltas, and
  local CSR graph) and, for a Leaf Partition, performs batched `batch_get`
  reads of every entry's `VectorRecord` and `RecordLocation` to prove
  bidirectional `RecordLocation == (tree_key, partition)` agreement, exact Tree
  Key and non-Tree-Key field projection equality, and **100% bit-exact RaBitQ
  code bytes** re-encoded against `LeafCenter`.

Under the default `VerifyMode::SingleSnapshot`, `verify` and `verify_tree` pin
one consistent backend snapshot and fail closed on snapshot expiry, deadline,
or cancellation without returning a cross-snapshot conclusion. Under
`VerifyMode::Quiescent`, the scan proactively renews its `ReadTxn` snapshot at
scan-page boundaries (re-validating the Active `IndexManifest` on each renewal)
so large audits complete on short-snapshot backends like FoundationDB when
writes are paused or against a read-only/restored cluster; concurrent writes or
maintenance may produce transient false positives in `Quiescent` mode.
`verify_partition` always runs in one single snapshot.

`VerifyReport` includes `complete`, coarse issue kinds (`InvalidEncoding`,
`Reachability`, `Membership`, `CountMismatch`, `RecordProjectionMismatch`) with
safe identifiers, and topology/actionable counts. Exhausting object/issue/memory
caps stops the audit with `complete: false`.

## 7. Operational limitations

- Demand-driven maintenance offers no cluster-wide time-bound convergence SLA.
- `Runtime::shutdown` awaits backend native cleanup (`RocksDbBackend` actor
  drain); dropping a final handle without `shutdown` detaches native cleanup.
- Verification has no repair mode; full-index `VerifyMode::Quiescent` audits
  assume writes are paused (or target a read-only/restored cluster), while live
  FoundationDB audits use scoped `verify_partition` and `verify_tree`.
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
| Numeric safety | 8-byte RaBitQ signed-code & `i8` query quantization properties, ADR 0031 routing bit-determinism, exact `f64` rerank oracle |
| Bounded resources | boundary tests for every logical/backend budget and queue/permit cap |
| Lifecycle | create/drop unknown-outcome histories, shutdown/future-drop races, redaction audits |
| ANN behavior | reproducible recall/latency/contention/memory/write-amplification benchmarks |

CI uses small deterministic seed sets and focused services; nightly expands
seeds, crash histories, and benchmarks. Tests do not freeze internal cache
eviction or benchmark-tunable layout details.
