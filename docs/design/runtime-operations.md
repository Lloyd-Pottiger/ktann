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

Admission acquires the relevant bounded permit before starting work. A
foreground in-flight guard is registered before an operation can begin commit
and is held by the owned completion path until the backend commit finishes,
even if the caller drops its future. This is required because RocksDB commits
cannot be interrupted and any backend may produce an unknown outcome.
At most the configured foreground operation limit may run and the same number
may wait for admission; further calls fail with `LimitExceeded` rather than
creating an unbounded process-local queue.

Ordinary search uses cooperative CPU batches and explicit yields so ready-only
backend reads cannot monopolize the executor. Cancellation/deadline checks surround
those boundaries; the same admitted task retains its snapshot throughout. Native
graph work retains the separate owned CPU-task boundary described below.

Retained filtered-Exact traversal and graph routing have a per-query working-byte ceiling configured by
`RuntimeConfig::with_routing_working_bytes`; its accounting contract belongs to
[Search](search.md#graph-index-bodies). Native restore and query tasks, including offline graph verification, use
the same cooperative CPU-task boundary as refinement. Foreground admission remains
owned until those tasks actually exit, including when an awaiting future is
dropped. Cache retention capacity does not bound such in-flight ownership.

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

Relevant mutation and search paths may offer an actionable Fixup key to a
bounded, deduplicating process-local queue. Eligibility is derived from the
committed Header: threshold-crossing Ready partitions and durable split/merge
source states are actionable, while healthy Ready partitions and
ReceivingSplit targets are not. One committed mutation batch coalesces each
partition before offering it. Admission bounds per-index and global
concurrency. Queue full, duplicate admission, or worker loss is observable but
does not affect correctness.

A fixup reads one Header/State pair and dispatches directly to the owning split
or merge state machine, then runs a bounded number of whole state-machine steps
with capped jittered backoff. An execution that consumes its step budget through
successful progress returns the same admission to the queue tail; this keeps
each execution bounded and fair without requiring another foreground access.
Errors and cancellation retire the admission. Completing a split replaces the
source's queue slot with best-effort offers for any actionable newly Ready
targets and updated parent in one process-local queue transition, then publishes
the final backlog; this catches immediately actionable follow-on work without
exposing a false quiescent interval or making the split transaction or one
worker execution unbounded. Normal queue capacity, deduplication, and loss rules still
apply. Later relevant access may enqueue dropped or retired work again.
There is no durable scan, queue, leader, lease, or claim that one Runtime knows
cluster-wide backlog.

Runtime construction starts the configured maintenance workers immediately.
Zero workers disables background scheduling: that Runtime's offers are
dropped, and topology changes advance only when driven outside it, which
stays correct because every committed intermediate state remains searchable.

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
progress: this is an assistance threshold, not task expiry or a lease.
Later relevant access rediscovers deferred work; no timer schedules it.

## 4. Online loading and refinement

Callers load records with ordinary `Index::batch_mutate` operations and bound
concurrency explicitly. Repository consumers use sequential submission. Every
batch retains ordinary admission, atomicity, bounded retry, cancellation, and
unknown-commit behavior. There is no session-level scheduling, token, completion
barrier, or Fixup Backlog gate.

Offline `Index::refine` requires caller-exclusive access and settled Ready topology
as specified in [the API contract](api.md#73-offline-refinement). Admission rejects local queued or
running fixups. Numerical planning runs off the async executor, remains
cooperatively cancellable, and retains foreground admission until CPU work ends.
Apply uses ordinary bounded write attempts; cancellation or an unknown commit
outcome can leave a valid, partially refined index.

Bulk Build creates a new hidden index, verifies exact-membership and
tree-closure conservation digests, and publishes it atomically (with opt-in
pre-activation frozen backend validation via `validate_before_activate`). It
shares the runtime's unified `controlled_compute` /
`drop_guarded_options` blocking-CPU boundary (retaining typed `CpuAdmission<B>`
until blocking tasks exit even if the awaiting future drops), the shared
`prepare_range_clear_step` helper used by index drop (with `LimitExceeded`
page splitting), and a single authoritative `(IndexManifest, BuildState)`
fencing layer (`check_in_flight_fence` / `check_txn_fence` / `open_fenced_read`).
Its [dedicated contract](bulk-build.md) owns single-worker and collaborative
completion, worker admission, cancellation, recovery, and cleanup.

## 5. Metrics, tracing, and privacy

KTANN emits through the `metrics` and `tracing` facades. Metric labels use
only fixed categories: backend, operation, outcome, partition level/state, fixup
kind, cache level/result, budget dimension, search/mutation stage, and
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
- Tree Manifest/root reachability and exactly one incoming child reference;
- exact Header counts and legal state references;
- one Record Location and Leaf Entry per Vector Record and no dangling entries;
- Leaf Entry field/code agreement with the Vector Record;
- conservative synopsis contents recomputed from leaf entries;
- allocator high-water marks and ownership ranges;
- absence of leftover `BuildState` (`0x05`) keys on an Active index (while
  tolerating deferred transient `BuildUnit` `0x06` keys until `cleanup()`
  completes);
- for graph-enabled indexes, every nonempty internal partition's complete graph and
  every non-root centroid's agreement with its incoming Child Entry.

Graph-body verification consumes the same ordered scan, independently of search
routing and cache contents. It restores one graph at a time through the existing
graph-body decoder: Header/source binding, child ordinals, chunk coverage and
checksum, native topology, and local reachability are checked together. Leaf or
ownerless graphs, and graphs in indexes without graph configuration, are invalid.
Empty internal bodies have no graph; legal non-Ready states remain verifiable.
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
| Numeric safety | RaBitQ signed-code properties, conservative interval proof cases, exact rerank oracle |
| Bounded resources | boundary tests for every logical/backend budget and queue/permit cap |
| Lifecycle | create/drop unknown-outcome histories, shutdown/future-drop races, redaction audits |
| ANN behavior | reproducible recall/latency/contention/memory/write-amplification benchmarks |

CI uses small deterministic seed sets and focused integration services. Nightly
runs expand seeds, crash histories, and benchmarks. Failures print replayable
seeds. Tests do not freeze internal cache eviction, task layout, or other
benchmark-tunable implementation details.
