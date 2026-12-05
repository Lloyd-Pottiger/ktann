# Runtime, Observability, and Verification

This module owns process-local admission and lifecycle, maintenance scheduling,
online loading, observability/privacy, offline verification behavior, and the
whole-system validation matrix.

## 1. Runtime ownership

`RuntimeInner` owns backend access, configuration, cache, bounded maintenance
queue, workers, retry/backoff policy, shutdown state, and foreground in-flight
tracking. Runtime, Index, and BulkBuildJob handles share an `Arc<RuntimeHandle>`
that retains `RuntimeInner`; Index and BulkBuildJob also retain immutable Logical
Index identity. Only public handles retain `RuntimeHandle`. Internal operations
and workers do not retain public ownership, so they cannot prevent final-handle
shutdown. Explicit shutdown closes admission for all associated public handles.

Admission acquires the relevant bounded permit before starting work. Hot
foreground admission avoids a global lifecycle mutex by packing lifecycle phase
and active-operation count into one lock-free `AtomicUsize`, using borrowed
`InlineAdmission` guards for non-blocking reads and `Arc<OwnedAdmission>` for
spawned mutations and blocking-capable operations. A foreground in-flight guard is registered before an
operation can begin commit and is held by the owned completion path until the
backend commit finishes, even if the caller drops its future. This is required
because RocksDB commits cannot be interrupted and any backend may produce an
unknown outcome. At most the configured foreground operation limit may run and
the same number may wait for admission; further calls fail with `LimitExceeded`
rather than creating an unbounded process-local queue.

Ordinary search uses `CoopBudget` (polling `Instant::now()` every
`COOP_TIME_CHECK_THRESHOLD = 65_536` work units and yielding at
`COOP_YIELD_INTERVAL = 350 µs` or `COOP_WORK_BUDGET = 1_000_000`) and explicit
yields on synchronous multi-page ready-only scans so ready-only backend reads
cannot monopolize the executor. Cancellation/deadline checks surround those
boundaries; the same admitted task retains its snapshot throughout. Warm
pure-Rust HNSW routing within `INLINE_GRAPH_MAX_FLOATS` (`8 * 1024 * 1024`
floats) executes inline on the Tokio worker without `spawn_blocking` hops, while
larger warm searches, cold graph restorations, and offline graph verification
use the separate owned blocking-CPU boundary described below.

Retained filtered `EffectiveLeaves` traversal (`Exact` and `PartitionLocalHnsw`)
and graph routing have a per-query working-byte ceiling configured by
`RuntimeConfig::with_routing_working_bytes` (admitted via unified
`GraphMemoryModel` coarse phase bounds); its accounting contract belongs to
[Search](search.md#graph-index-bodies). Offloaded restore and query tasks,
including offline graph verification, use the cooperative blocking-CPU admission
boundary. Foreground admission remains owned until those tasks actually exit,
including when an awaiting future is dropped. Cache retention capacity does not
bound such in-flight ownership.

Local graph maintenance uses that working-byte ceiling for each complete
multi-partition preparation. A Runtime-owned `GraphMaintenance` bounds native
preparations by maintenance-worker count and retains its permit through CPU exit
after cancellation. Workers also bound the snapshot plans waiting for native
admission. Explicit low-level callers reuse one admission owner and bound their
own concurrent drivers; an executor alone does not bound callers' waiting plans.

## 2. Shutdown

Shutdown is idempotent:

1. atomically stop new foreground and maintenance admission;
2. cancel queued work that has not begun;
3. wait for admitted foreground operations and detached commit completions;
4. stop maintenance workers;
5. await the backend native-resource shutdown hook, then release resources.

Admitted operations return their actual result. `RuntimeClosed` applies only to
new admission and never masks success, failure, or CommitOutcomeUnknown from an
operation already admitted. Dropping the final public handle initiates the same
resource cleanup but cannot synchronously return failures; callers that need a
known outcome call shutdown explicitly.

## 3. Maintenance scheduling

### 3.1 Queue and worker lifecycle

Foreground mutation and topology completion paths may offer an actionable Fixup
key to a bounded, deduplicating process-local queue; search is strictly
read-only and never mutates the queue or storage. Eligibility is derived from
the committed Header: threshold-crossing Ready partitions and durable
split/merge source states are actionable, while healthy Ready partitions and
ReceivingSplit targets are not. One committed mutation batch coalesces each
partition before offering it. Admission bounds per-index and global
concurrency. Queue full, duplicate admission, or worker loss is observable but
does not affect correctness.

Every actionable partition carries an advisory zero-value `MaintenanceHint` key
under its Logical Index's dedicated prefix (`0x07`), written and deleted
atomically with the Header or State transition. When `maintenance_workers > 0`,
opening, creating, or publishing an Active index triggers a bounded,
cursor-resuming scan of its `MaintenanceHint` prefix to seed pending work into
the process-local queue without needing any search or write. Queue saturation
sets a per-index rescan flag so idle workers sweep missed hints once queue
slots free up, then sleep with zero polling when idle. Workers clean up stale
hints only after update-protecting the partition's authority keys and
confirming it is absent or non-actionable, while retaining hints for deferred
or stalled intermediate states. There is no durable worker, leader, lease, or
claim that one Runtime knows cluster-wide backlog.

A fixup reads one Header/State pair and dispatches directly to the owning split
or merge state machine, then runs a bounded number of whole state-machine steps
with capped jittered backoff. An execution that consumes its step budget through
successful progress returns the same admission to the queue tail; this keeps
each execution bounded and fair without requiring another foreground access.
Errors and cancellation retire the admission (scheduling a bounded backoff
rescan for transient retryable/unknown outcomes). Completing a split or merge
replaces the source's queue slot with best-effort offers for any actionable
newly Ready targets and updated parent in one process-local queue transition,
then publishes the final backlog; this catches immediately actionable follow-on
work without exposing a false quiescent interval or making one transaction or
worker execution unbounded. Normal queue capacity, deduplication, and loss
rules still apply.

Runtime construction starts the configured maintenance workers immediately.
Zero workers disables background scheduling and hint scanning: that Runtime's
offers are dropped, and topology changes advance only when driven outside it,
which stays correct because every committed intermediate state remains
searchable.

### 3.2 Recovery age and timestamps

The Runtime supplies unsigned 64-bit Unix-epoch millisecond timestamps for
partition state transitions. A wall-clock sample before the epoch or outside
the `u64` millisecond range is represented by zero, denoting an unavailable
timestamp. `ktann.fixup.state_age` records a sample when both timestamps are
nonzero and the state started at or before the current time. The nonnegative
millisecond difference is reported in seconds. Tokio monotonic time controls deadlines and retry backoff.

`stalled_timeout` is the minimum age of a persisted `Splitting`,
`DrainingSplit`, or `Merging` state before an independently rediscovered Fixup
may assist it. Its default is
`max(1 ms, 1 s * level_maximum / 128)`, selecting the leaf maximum at level 1
and the internal maximum above it; explicit overrides apply to both and must
be positive.
The worker checks `now - started >= timeout` in its existing authority read,
after process-local queue deduplication. Ready threshold crossings start
immediately. A progressing worker, including one yielded to the queue tail,
continues without an age delay. An unavailable timestamp permits recovery;
a known future timestamp defers recovery until the age threshold is met.
The timestamp measures time in the state, rather than time since the last
progress: this is an assistance threshold, not task expiry or a lease. When a
tracked index's hint recovery observes a deferred intermediate state, the
runtime schedules one delayed hint-recovery wake (`retry_at`) for the remaining
deferral interval (never periodic polling; once all tracked hints settle,
workers sleep indefinitely until new work or index open).

## 4. Online loading and Bulk Build

Callers load records with ordinary `Index::batch_mutate` operations and bound
concurrency explicitly. Repository consumers use sequential submission. Every
batch retains ordinary admission, atomicity, bounded retry, cancellation, and
unknown-commit behavior. There is no session-level scheduling, token, completion
barrier, or Fixup Backlog gate.

Bulk Build creates a new hidden index, verifies exact-membership and
tree-closure conservation digests (with opt-in pre-activation frozen backend
validation), and publishes it atomically. It shares the runtime's cooperative
blocking-CPU admission boundary (retaining foreground admission until blocking
tasks exit even if the awaiting future drops) and bounded range-clear helpers.
Its [dedicated design](bulk-build.md) owns single-worker and collaborative
execution, fencing, cancellation, recovery, and cleanup.

## 5. Metrics, tracing, and privacy

KTANN emits through the `metrics` and `tracing` facades. Metric labels use
only fixed categories: backend, operation, outcome, partition level/state, fixup
kind, cache level (`leaf`, `internal`, `synopsis`, `record`) and result (`hit`,
`stale_miss`, `miss`; `installed`, `skipped_oversized`, `skipped_stale`), budget
dimension (`scanned_tree_keys`, `visited_partitions`, plus observational
`exact_rerank_candidates` on usage only — exhaustion covers only
`scanned_tree_keys` and `visited_partitions`), search/mutation stage, and
verification issue kind. Raw Index Name, IDs, Tree Key, Record ID, field
values, vector, and payload are forbidden labels.

Tracing may include Logical Index ID, Partition Key, and a stable Tree Key hash.
It never includes raw Index Name, Tree Key, Record ID, fields, vector, or
payload. Errors use the same redaction policy.

Required observations cover operation latency/outcome and foreground admission
rejection; whole write attempts, exact logical mutation work, commit wait,
conflicts/retries, and commit unknown; logical budget use; cache bytes/results;
maintenance admission, backlog, state-machine steps, drain batch sizes, retries,
state age, and completion; Bloom saturation; RocksDB semaphore wait/blocking
duration. Names use one `ktann.*`
namespace but individual metric names and span nesting are not public API.

## 6. Verification

`Index::verify` performs one read-only audit using one Backend ReadTxn. It first
validates Active Manifest and then checks, within explicit object, issue, memory,
deadline, and cancellation bounds:

- decodability and canonical encodings;
- Tree Manifest/root reachability (including zero-Tree-Key `TreeManifest`
  presence and allocator high-water mark, which zero-Tree-Key search startup
  skips under [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)) and
  exactly one incoming child reference;
- exact Header counts and legal state references;
- one Record Location and Leaf Entry per Vector Record and no dangling entries;
- Leaf Entry non-Tree-Key field and RaBitQ code agreement plus
  `LogicalKey::LeafEntry` Tree Key agreement with the Vector Record;
- conservative synopsis-tracked non-Tree-Key synopsis contents recomputed from
  leaf entries, offline Bloom extrema/emptiness consistency
  (`validate_bloom_consistency` deferred from read-path framing decode per
  [ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)), and absence of
  stray `Synopsis`/`DrainSynopsis` keys when the schema declares zero
  synopsis-tracked fields;
- allocator high-water marks and ownership ranges;
- absence of leftover Build State keys on an Active index (while tolerating
  deferred transient Build Unit keys until cleanup completes);
- valid canonical key framing and empty `b""` values on any persistent
  `MaintenanceHint` keys (failing closed on corrupt bytes while tolerating
  advisory stale hints);
- for graph-enabled indexes, every internal partition with at least
  `GRAPH_MIN_NODES` (64) Child Entries has a valid complete graph, every
  internal partition below 64 entries has no stray graph records, and every
  non-root centroid agrees with its incoming Child Entry.

Graph-body verification consumes the same ordered scan, independently of search
routing and cache contents. It validates one graph at a time through the
zero-allocation pure-Rust CSR slice validator (`validate_encoded`): full
centroid `identity()` hashing and Header/source binding, child ordinals, chunk
coverage and XXH3-128 checksum, canonical topology, and full directed layer-0
reachability DFS (the two expensive checks deferred from cold search load per
[ADR 0019](../adr/0019-fail-closed-and-verify-offline.md)) are checked together. Leaf, below-threshold internal (`< 64`
entries), or ownerless graphs, and graphs in indexes without graph
configuration, are invalid. Legal non-Ready states remain verifiable.
The root needs no stored centroid because it has no incoming projection.

All retained children, chunks, projection joins, kernel construction, and native
restore scratch share VerifyOptions' memory ceiling. Exhaustion returns an
incomplete report, while cancellation and deadline errors propagate from native
validation. The audit neither uses the routing cache nor populates it. Missing
mandatory graphs or centroids report Reachability; malformed graph bodies or
source bindings report InvalidEncoding; wrong graph ownership and divergent
centroid projections report Membership. Generic codec failures retain their
existing InvalidEncoding classification.

`VerifyReport` also exposes snapshot-consistent tree, per-level partition/entry,
topology-state, and actionable-maintenance counts for independently auditing
topology quiescence. A temporarily unchanged partition count is not convergence;
reports do not expose raw Tree Keys or Partition Keys.

The report is conclusive only when `complete` is true. A reached limit returns a
successful incomplete report with collected issues; cancellation, deadline, or
snapshot failure returns an error and no cross-snapshot conclusion. Issues use
coarse stable kinds and safe identifiers. Verification never writes, repairs,
spills state into the index, continues from a token, or samples.

FoundationDB's ordinary snapshot lifetime may be too short for a large audit.
Such an audit runs against a caller-provided offline copy or separately opened
backend instance suitable for the workload. The common API does not expose a
fictional renewable/native long-lived snapshot.

## 7. Operational limitations

- Demand-driven maintenance offers no time-bound cluster-wide convergence.
- RocksDB handle Drop starts nonblocking actor cleanup. Runtime shutdown invokes
  the backend cleanup hook after foreground drain and waits before releasing the
  adapter, so successful shutdown permits native database reopen or teardown.
  Direct adapter users call its consuming asynchronous shutdown. Dedicated
  native actors may outlive an ungraceful Tokio runtime drop.
- Verify has no repair mode and may require an offline copy for large
  FoundationDB indexes.
- Search quality depends on explicit budgets and data distribution; KTANN publishes
  measured baselines rather than an unsupported SLA.
- Rollback means continuing to use an older separate Logical Index until a new
  one is validated and traffic is switched externally. Persistent data is never
  downgraded in place.

## 8. Whole-system validation

| Contract | Evidence |
| --- | --- |
| Backend semantics | shared adapter contract suite plus backend durability/fault tests |
| Persistent bytes | golden vectors, malformed corpus, ordering and deterministic cross-process tests |
| Exact membership | model-based transactional histories and crash injection |
| Searchability | traversal tests at every split/merge state and queue-loss histories |
| Predicate safety | SQL truth oracle and synopsis property tests |
| Numeric safety | 8-byte RaBitQ signed-code & `i8` query quantization properties, ADR 0031 routing bit-determinism, exact `f64` rerank oracle |
| Bounded resources | boundary tests for every logical/backend budget and queue/permit cap |
| Lifecycle | create/drop unknown-outcome histories, shutdown/future-drop races, redaction audits |
| ANN behavior | reproducible recall/latency/contention/memory/write-amplification benchmarks |

CI uses small deterministic seed sets and focused integration services. Nightly
runs expand seeds, crash histories, and benchmarks. Failures print replayable
seeds. Tests do not freeze internal cache eviction, task layout, or other
benchmark-tunable implementation details.
