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

Foreground mutation and topology completion paths may offer an actionable Fixup
key to a bounded, deduplicating process-local `FixupQueue` (one slot per
`(LogicalIndexId, TreeKey, PartitionKey)` across pending and running work);
search is strictly read-only and never touches the queue or storage. Eligibility
follows the committed Header: threshold-crossing `Ready` partitions and durable
split/merge source states are actionable; healthy `Ready` and `ReceivingSplit`
targets are not. Queue full, duplicate admission, or worker loss is observable
without affecting correctness.

Every actionable partition carries an advisory zero-value `MaintenanceHint` key
(`0x07`) maintained atomically with Header/State transitions. When
`maintenance_workers > 0`, opening or idempotently reopening an `Active` index
triggers a bounded, cursor-resuming scan of its hint prefix to seed pending
work without search or write traffic; freshly created empty indexes and freshly
published Bulk Build indexes register with `scan_now = false` to skip the
guaranteed-empty startup scan. Tracked indexes scan round-robin, scanned hint
pages shuffle before admission to spread multi-writer load, and at most one
idle worker owns the wakeup timer at a time (eliminating W-worker thundering
herds). Queue saturation touches or re-inserts the index for immediate rescan
once capacity frees up. Per-`TreeKey` blocked-partition tracking re-offers
waiting partitions directly on same-tree topology completion (falling back to
index-wide rescan only on bounded overflow) so completions in healthy trees do
not trigger hint scans. Transient recovery errors advance full-jittered backoff
once per failure wave up to a separate `30 s` cap, emitting a structured
warning and `ktann.fixup.recovery.saturated` metric on saturation while
continuing low-frequency capped retries as long as hints persist. An optional
shared low-frequency jittered background hint sweep
(`RuntimeConfig::with_background_hint_sweep`, default `Some(30 s)` with
`[interval / 2, interval]` jitter; `None` disables periodic sweeps so settled
workers sleep indefinitely) recovers orphaned hints left by crashed peer
writers without reopening indexes. Workers delete stale hints with one
cancellation-aware, update-protected write attempt (dropping on conflict) after
confirming absence or non-actionability, retaining hints for deferred or
stalled intermediate states.

A fixup reads one Header/State pair, dispatches to the split, merge, or
decoupled async graph driver, and runs a bounded number of steps with jittered
backoff, returning unfinished progress to the queue tail. Completing a split or
merge replaces the source's queue slot with best-effort offers for actionable
newly `Ready` targets and the updated parent in one transition before publishing
`FixupBacklog` via lock-free gauge deltas. Zero `maintenance_workers` (including
`RuntimeConfig::read_only()` and `with_maintenance(0, 0)`) disables scheduling,
hint scanning, and maintenance-state allocation; topology still remains
searchable.

### 3.2 Recovery age and timestamps

Runtime supplies unsigned 64-bit Unix-epoch millisecond timestamps (`0` denotes
unavailable wall time). `ktann.fixup.state_age` records `(now - started)` in
seconds when both timestamps are nonzero and `now >= started`.

`stalled_timeout` is the minimum age of a persisted `Splitting`,
`DrainingSplit`, or `Merging` state before an independently rediscovered Fixup
may assist it (`max(1 ms, 1 s * level_maximum / 128)` by default, selecting leaf
or internal maximum by level). Progressing workers continue without delay,
unavailable timestamps permit recovery, and known future/young timestamps defer
recovery by scheduling one delayed hint-recovery wake (`retry_at`) owned by a
single idle worker for the remaining deferral interval (with
`with_background_hint_sweep(None)`, settled workers sleep indefinitely with
zero polling).

## 4. Online loading and Bulk Build

Callers load online records with ordinary `Index::batch_mutate` calls and bound
concurrency explicitly; there is no session scheduler or Fixup Backlog gate.

Bulk Build creates a hidden `Building` index, verifies conservation digests (and
optional pre-activation frozen backend bytes), and activates atomically, sharing
the runtime's blocking-CPU admission boundary and bounded range-clear helpers. See
[Bulk Build](bulk-build.md) for coordination, fencing, recovery, and cleanup.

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
- **Cache, maintenance, Bloom & verify**: `ktann.cache.{lookup, install, bytes}`,
  `ktann.fixup.{admission, backlog, execution, steps, drain.entries, state_age, recovery.saturated}`,
  `ktann.bloom.fill_ratio`, `ktann.verify.{reports, issues}`;
- **Adapters**: `ktann.backend.commit` and RocksDB `ktann.backend.blocking.{wait, held}`.

Metric names and span nesting are internal observability details, not public API.

## 6. Verification

`Index::verify` runs one bounded, strictly read-only audit over one `ReadTxn`
snapshot (`src/runtime/verify/`). Following the ordered index keyspace, one
streaming merge pass processes `RecordGroup` -> `TreeManifest` -> `Partition`
subkeys (`Header`, `Synopsis`, `State`, `Centroid`, `LeafEntry`, `ChildEntry`,
`GraphDescriptor`, `GraphChunk`, `DrainHeader`, `DrainSynopsis`, `ChildDelta`)
while charging every visited object, issue, and resident buffer/map byte against
`VerifyOptions` limits ([Public API](api.md#73-verification)):

- canonical decodability of all keys and values;
- `TreeManifest`/root reachability (including zero-Tree-Key `TreeManifest`
  presence and allocator high-water mark skipped on search startup per
  [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)) and unique
  incoming child edges;
- exact `Header` counts, `Ready` Header/State consistency, and legal state
  references (including level-1 `ReceivingSplit` `DrainHeader`/`DrainSynopsis`);
- exact 1-to-1 `VectorRecord`–`RecordLocation`–`LeafEntry` membership, `LeafEntry`
  non-Tree-Key fields + RaBitQ agreement, and `LogicalKey::LeafEntry` Tree Key
  agreement against `VectorRecord`;
- conservative recomputed non-Tree-Key leaf synopses, offline
  `validate_bloom_consistency` (deferred from read-path `decode_raw`), and
  absence of stray `Synopsis`/`DrainSynopsis` keys on zero-synopsis schemas;
- absent leftover `BuildState` keys on `Active` indexes (tolerating deferred
  `BuildUnit` keys until cleanup), valid canonical `MaintenanceHint` framing and
  `b""` values (tolerating stale advisory hints);
- internal `Header::child_digest` exact agreement with folded `ChildEntry`
  digests, contiguous bounded `ChildDelta` epoch windows (`<= CHILD_DELTA_WINDOW`),
  and absence of `ChildDelta` keys on leaf partitions;
- for graph-enabled indexes, valid complete CSR graphs on every internal
  partition with `Header::graph_epoch > 0` via streaming `ChunkAssembler` +
  `validate_encoded_payload` (checking offline `base_keys` binding, XXH3-128
  checksum, and full layer-0 reachability DFS deferred from cold search load),
  exact conservation `base_keys + Σ added - Σ removed == live_keys` whenever
  `graph_epoch == cache_epoch` or the `ChildDelta` window covers
  `(graph_epoch + 1)..=cache_epoch`, zero graph keys when `graph_epoch == 0`
  or on non-graph/leaf partitions, and non-root `Centroid` == `ChildEntry`
  agreement.

`VerifyReport` includes `complete`, coarse issue kinds (`InvalidEncoding`,
`Reachability`, `Membership`, `CountMismatch`, `RecordProjectionMismatch`,
`SynopsisNotConservative`) with safe identifiers, and snapshot-consistent
topology/actionable counts. Exhausting object/issue/memory caps stops the audit
with `complete: false`; snapshot expiry, deadline, or cancellation returns an
error with no cross-snapshot conclusion. Large FoundationDB audits run against
an offline copy or instance able to retain the snapshot.

## 7. Operational limitations

- Demand-driven maintenance offers no cluster-wide time-bound convergence SLA.
- `Runtime::shutdown` awaits backend native cleanup (`RocksDbBackend` actor
  drain); dropping a final handle without `shutdown` detaches native cleanup.
- `Index::verify` has no repair mode and may require an offline copy for large
  FoundationDB indexes.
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
| Predicate safety | SQL truth oracle and synopsis property tests |
| Numeric safety | 8-byte RaBitQ signed-code & `i8` query quantization properties, ADR 0031 routing bit-determinism, exact `f64` rerank oracle |
| Bounded resources | boundary tests for every logical/backend budget and queue/permit cap |
| Lifecycle | create/drop unknown-outcome histories, shutdown/future-drop races, redaction audits |
| ANN behavior | reproducible recall/latency/contention/memory/write-amplification benchmarks |

CI uses small deterministic seed sets and focused services; nightly expands
seeds, crash histories, and benchmarks. Tests do not freeze internal cache
eviction or benchmark-tunable layout details.
