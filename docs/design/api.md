# Public API, Configuration, and Errors

This module owns KTANN's caller-visible Rust contract. Storage representation,
search internals, and maintenance states are defined by their own modules.

Public crate modules are narrowed to `api`, `bulk`, `runtime`, and `storage`
(where `storage` publicly exposes only the adapter seam `storage::backend`,
`storage::TransactionSize`, and `storage::keys::KeyRange`), plus opt-in
`benchmark` (`feature = "benchmark"`) and hidden `test_support`
(`feature = "test-support"`). Internal storage codecs/operations, `maintenance`,
and `search` remain crate-private in production builds.

## 1. Handles and lifecycle

`Runtime<B>` owns one backend, process-local configuration, admission state,
caches, and maintenance workers. `Index<B>` is a cheap cloneable handle to one
Active Logical Index. Static backend polymorphism keeps native transaction
lifetimes explicit. Index and BulkBuildJob handles retain Runtime ownership,
including through clones, until the final public handle is dropped. Explicit
shutdown closes admission for every associated handle.

`Runtime::new` requires an active Tokio multi-thread runtime, even when
maintenance workers are disabled; otherwise it returns `InvalidArgument`.

The primary operations are:

```rust
impl<B: Backend> Runtime<B> {
    pub fn new(backend: B, config: RuntimeConfig) -> Result<Self>;
    pub async fn create_index(&self, name: &str, config: IndexConfig) -> Result<Index<B>>;
    pub async fn open_index(&self, name: &str) -> Result<Index<B>>;
    pub async fn drop_index(&self, name: &str) -> Result<()>;
    pub async fn shutdown(&self) -> Result<()>;
}

impl<B: Backend> Index<B> {
    pub async fn insert(&self, record: Record) -> Result<()>;
    pub async fn upsert(&self, record: Record) -> Result<UpsertResult>;
    pub async fn delete(&self, id: Bytes) -> Result<bool>;
    pub async fn batch_mutate(&self, mutations: Vec<Mutation>)
        -> Result<Vec<MutationOutcome>>;
    pub async fn get(&self, id: Bytes, options: GetOptions) -> Result<Option<StoredRecord>>;
    pub async fn batch_get(&self, ids: Vec<Bytes>, options: GetOptions)
        -> Result<Vec<Option<StoredRecord>>>;
    pub async fn search(&self, request: SearchRequest) -> Result<SearchOutcome>;
    pub async fn verify(&self, options: VerifyOptions) -> Result<VerifyReport>;
}
```

Create, open, drop, record reads/mutations, and search have companion
`_with_control` forms accepting `OperationOptions`; their simple forms use
default operation control. `shutdown` has no control variant. For `verify`,
deadline and cancellation control are part of `VerifyOptions`.

Runtime construction requires an active Tokio multi-thread runtime, validates
all process configuration, and starts maintenance workers immediately when
`maintenance_workers > 0`. Successful Runtime shutdown drains
admitted work, awaits the backend's native-resource shutdown hook, and only then
releases the backend.

Index Names are `1..=255` UTF-8 bytes and are compared by their original bytes;
they are not normalized. The fixed bound permits create admission to prove
physical-key limits on all supported backends.

Create is idempotent for the same name and configuration after an unknown commit
outcome. Open rejects a Building or Dropping index, unsupported format, backend mismatch, or
configuration mismatch. Drop is idempotent and follows the storage lifecycle.
Each drop remains bound to the Logical Index ID initially resolved from its
Index Name, including retries and unknown-commit recovery. If another drop
removes that identity, this operation succeeds without affecting a same-name
replacement.

## 2. Records and mutations

### 2.1 Records and atomic mutations

```rust
pub struct Record { /* private fields */ }

impl Record {
    pub fn new(
        id: Bytes,
        vector: impl Into<Arc<[f32]>>,
        fields: impl Into<Box<[Value]>>,
    ) -> Result<Self>;
    pub fn with_payload(self, payload: Bytes) -> Result<Self>;
}

pub enum Mutation {
    Insert(Record),
    Upsert(Record),
    Delete(Bytes),
}

pub enum MutationOutcome {
    Inserted,
    Upserted { replaced: bool },
    Deleted { existed: bool },
}

pub enum UpsertResult { Created, Replaced }
```

Record IDs are opaque `1..=256` bytes. Payloads are opaque `0..=64 KiB` bytes.
All vector components are finite; dimension must equal the Manifest dimension.
Fields are positional and must exactly match the schema. Insert is
insert-if-absent and returns `RecordAlreadyExists` when the ID exists. Upsert is
last-write-wins full replacement. `payload: None` deletes an old payload;
`Some(empty)` stores an existing empty payload. Delete is idempotent and returns
whether a record existed. Duplicate Record IDs in one mutation batch are
invalid.

An empty batch succeeds with an empty result. A nonempty mutation vector is one
atomic transaction and is never split. Outcomes correspond to inputs in order;
an item failure returns one operation error with the input position and no
partial outcomes. Validation is completed before the write transaction begins.

### 2.2 Point and batch reads

`StoredRecord` returns the ID, vector, typed fields, and a closed payload
projection: `NotLoaded`, `Absent`, or `Present(Bytes)`. Batch get is same-order
and same-length; duplicate IDs return repeated values while storage may load
once. Record Location is never public.

Point reads open one consistent read snapshot and validate the persisted
Manifest first: an Active Manifest with the handle's exact immutable identity
proceeds, a Building Manifest returns `IndexBuilding`, a Dropping Manifest returns `IndexDropping`, a missing Manifest
returns `IndexNotFound`, and any other mismatch is `Corruption`. Each read then
loads the requested Record Group — the Vector Record and Record Location pair,
plus the Opaque Payload when requested — from the same snapshot. An absent
Record ID means neither the Record nor the Location exists; a pair with only
one side, or a payload without its record, is `Corruption`. Record IDs are
validated before admission, an empty batch succeeds with an empty result, and
backend key and batch limits surface `LimitExceeded`. Cancellation and deadline
apply to the whole read through the shared operation-control contract.

## 3. Schema and predicates

The [filtering design](filtering.md) defines schema binding, three-valued
evaluation, conservative planning, and synopsis invariants.

```rust
pub struct FieldId(pub u16);
pub enum Metric { L2, Cosine, InnerProduct }
pub enum DataType { Bool, I64, F64, String }

#[non_exhaustive]
pub enum SynopsisConfig {
    None,
    MinMax,
    MinMaxBloom { expected_distinct: NonZeroU32, false_positive_rate: f64 },
}

#[non_exhaustive]
pub enum Value { Null, Bool(bool), I64(i64), F64(f64), String(String) }
pub enum CompareOp { Eq, NotEq, Lt, LessOrEqual, Gt, GreaterOrEqual }

pub enum Predicate {
    And(Vec<Predicate>),
    Or(Vec<Predicate>),
    Not(Box<Predicate>),
    Compare { field: FieldId, op: CompareOp, value: Value },
    In { field: FieldId, values: Vec<Value> },
    IsNull(FieldId),
    IsNotNull(FieldId),
}
```

`FieldSchema` has private fields and constructor/builders:
`new(name, data_type)`, `nullable()`, and `with_synopsis(config)`. Its default is
non-null `MinMax`. Non-Tree-Key fields configured with `MinMax` or `MinMaxBloom`
maintain their configured leaf synopsis; `SynopsisConfig::None` opts a field out
of synopsis persistence and pruning while keeping its value in `LeafEntry` for
exact evaluation. `IndexConfig::validate` rejects `MinMaxBloom` on Tree Key
fields, and schemas with zero synopsis-tracked non-Tree-Key fields omit
persisted leaf synopses (`Synopsis` and `DrainSynopsis`) altogether.
`IndexConfig` validation and `IndexManifest` construction enforce the same
64 KiB worst-case encoded `PartitionSynopsis` byte limit. Configuration, option, status, and report structs
across the public API — including Bulk Build types (`BulkBuildOptions`,
`BulkWorkerOptions`, `BulkBuildStatus`, `BulkCleanupPage`, `BulkBuildReport`) —
use private fields, `#[non_exhaustive]`, `Default` where meaningful, validated
consuming `with_*` builders, and read-only getters. Public configuration types
do not expose serde.

Field names are nonempty, at most 255 UTF-8 bytes, unique by case-sensitive
bytes, and unnormalized. Strings are at most 1 KiB and compare by raw UTF-8
bytes. F64 values are finite and canonicalize negative zero to positive zero.
`Value::Null` is the sole NULL representation.

Predicate evaluation uses SQL three-valued logic and returns a record only when
the expression is TRUE. Compare-to-NULL and NULL in `IN` are invalid.
`And([])` is TRUE; `Or([])` and `In([])` are FALSE. Limits are 1,024 AST nodes,
depth 64, and 1,024 values per `IN`. `Predicate::validate(&self, fields)`
validates structure, bounds, field bindings, and non-NULL typed literals by
shared reference without mutating the predicate (sharing one validation path
with predicate compilation, where finite `-0.0` literals canonicalize to
`+0.0`; `Value::f64` canonicalizes on construction).

## 4. Immutable and runtime configuration

### 4.1 Index configuration

`IndexConfig` persists dimension, metric, ordered fields, ordered unique
non-null Tree Key FieldIds, and independent leaf/internal minimum and maximum
partition entries. `with_leaf_partition_entries` and
`with_internal_partition_entries` set each pair; all four values participate in
immutable identity comparisons. Limits are:

| Item | Contract |
| --- | --- |
| Dimension | `1..=16,384` |
| Fields | at most 16 |
| Bloom-enabled fields | at most 4 |
| Encoded Tree Key | schema worst case at most 8 KiB |
| Leaf partition capacity pair | `1 <= min`, `2 * min <= max <= 65,536`; defaults 16/128 |
| Internal partition capacity pair | `1 <= min <= 128`, `2 * min <= max <= 16,384`; defaults 64/16384 |

Level 1 selects leaf bounds; higher levels select internal bounds, including
roots. Roots are exempt from minimum occupancy. Maxima are asynchronous split
thresholds during online mutation and hard occupancy bounds for settled offline
construction/refinement. Leaves default to 16/128 to bound member scans; internal
partitions default to 64/16384 to support wide routing nodes. Enabling local
graphs does not change these capacity pairs.

RaBitQ, online split arity, Lloyd rounds, rotation algorithm, logical codecs, and
hard safety caps are defined by the Persistent Format.

`IndexConfig::new` enables partition-local graphs with M=16, construction
effort 200 and seed 7. `with_local_graph(LocalGraphConfig)` overrides those
parameters; `without_local_graph()` explicitly disables graphs and requires Exact
query routing. `local_graph()` returns the optional persisted construction parameters. Graph-enabled indexes support writes
and maintenance after publication. Query routing is selected independently;
foreground writes use exact scoring below 1024 children and local HNSW at or
above 1024, selected from each snapshot Header count. Both retain the configured
write beam and exact membership/fencing guarantees; see
[foreground routing](maintenance.md#1-foreground-mutation-protocol).

### 4.2 Runtime configuration

`RuntimeConfig` owns the foreground operation limit, cache bytes, worker count,
queue capacity, the `stalled_timeout` recovery age threshold, retry/backoff,
routing working bytes, default leaf beam size, write beam size, and default
search budgets. All setters enforce bounds on construction, so every
`RuntimeConfig` value is valid by construction (with infallible
`with_default_search_budgets`). Its per-level write beam for inserts and upserts
defaults to four; each record still commits to exactly one leaf. Adapters own
backend resources, such as RocksDB blocking concurrency, and transaction
admission budgets. Search options override process defaults within hard caps;
changing them cannot alter index correctness.

`RuntimeConfig::default()` stores `partition_cache_bytes` unset (`None`) and
resolves the physical-memory default lazily on first call to
`RuntimeConfig::partition_cache_bytes()` (or `Runtime::new`, cached process-wide
via `OnceLock`), computed from machine total physical memory rather than
currently available memory so constructing default configs incurs no system
probe. Each Runtime owns its budget; it is shared by that Runtime's Logical
Indexes (covering partition bodies, persisted synopses, and `Ready`-leaf
validated record vectors), not reserved up front or divided across Runtime
instances. If the system cannot report total memory, the default is zero (cache
disabled). An explicit `with_partition_cache_bytes` value takes precedence,
including zero. Applications with container or shared-process limits can supply
their own byte budget.

The runtime defaults and caps are:

| Setting | Default | Hard cap / validation |
| --- | ---: | ---: |
| Running / waiting foreground operations | 1,024 each | 1..=65,536 each |
| Maintenance workers | `min(available_parallelism, 8)`, min 1 | zero disables background maintenance |
| Pending/running fixups | 1,024 | positive, at least worker count |
| Fixup / foreground attempts | 8 each | at least 1 |
| Partition cache | Lazy 25% of machine total physical memory, capped at `usize::MAX` | zero disables; must fit `usize` |
| Routing working bytes | 256 MiB | positive (`>= 1`) |
| Scanned Tree Keys | 4,096 | 65,536 |
| Visited partitions | 4,096 (`DEFAULT_VISITED_PARTITIONS`) | 16,384 |
| Exact rerank pool capacity (engine-sized) | `min(max(16, k + ceil(k / 4)), 65,536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`) | engine-owned for `k`; observational only |
| Leaf beam size | 384 | 16,384 |
| Write beam size | 4 | 16,384 |

Retry backoff starts at 1 ms, doubles to 100 ms, and applies full jitter in the
current interval. Tree Key range planning uses an internal fixed bound of 1,024
ranges before conservative widening; it is not a public Runtime knob.

## 5. Search contract

`SearchRequest` owns its finite query vector as `Vec<f32>`
(`SearchRequest::new(vector: impl Into<Vec<f32>>, k: usize)`), `k`, an optional
Predicate, and `SearchOptions`. `k` is `1..=65,536`.
`SearchRequest::validate(&self, config, defaults)` validates dimension,
`RoutingMode`/`ef_search` compatibility against `config.local_graph()`, the
optional `Predicate`, and resolves effective `SearchBudgets` by shared
reference without mutating the request. `SearchBudgets` and
`SearchBudgetExhaustion` cover only the two caller-controlled dimensions
(`scanned_tree_keys` and `visited_partitions`); `exact_rerank_candidates` is
neither a `SearchBudgets` ceiling nor a `SearchBudgetExhaustion` flag. Instead,
exact-rerank candidate capacity is strictly engine-sized as
`min(max(16, k + ceil(k / 4)), 65,536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`), and
`SearchBudgetUsage::exact_rerank_candidates` reports actual reranked candidate
count observationally. `SearchOptions` may override `scanned_tree_keys`,
`visited_partitions`, `leaf_beam_size`, `routing_mode`, and `ef_search` per
request; `leaf_beam_size` defaults to `RuntimeConfig::default_leaf_beam_size`
(384) and is a traversal-quality knob rather than an accounted budget dimension,
while the visited-partition budget still bounds the work it schedules.

`RoutingMode` has two unit variants — `Exact` and `PartitionLocalHnsw` — and
intentionally does not implement `Default`. Instead,
`SearchOptions::routing_mode` is `Option<RoutingMode>` and defaults to `None`
(automatic policy): graphless indexes resolve to `RoutingMode::Exact`, and
graph-enabled indexes resolve to `RoutingMode::PartitionLocalHnsw`.
`SearchOptions::with_routing_mode` is infallible and overrides this policy with
an explicit `RoutingMode::Exact` or `RoutingMode::PartitionLocalHnsw`.
`SearchOptions::with_ef_search` sets an independent optional positive HNSW
expansion knob (`ef_search: Option<usize>`, defaulting to `64` when routing via
`PartitionLocalHnsw`). Explicit `RoutingMode::PartitionLocalHnsw` or an explicit
`ef_search` requires a graph-enabled index, and explicit `RoutingMode::Exact`
rejects an explicit `ef_search`; invalid selections return `InvalidArgument`
before foreground admission, including for empty indexes. Leaf-only graph
indexes accept either mode and perform no graph work. The local graph uses
`min(n, max(ef_search, B))`, where `n` is the parent size and `B` is the
next-level beam.

Filtered vs unfiltered traversal policy is strictly orthogonal to `RoutingMode`:
unfiltered searches (including pure Tree Key filters that specialize to
`MatchAll`) use level-scaled top-B selection, while searches with a residual
leaf predicate use `EffectiveLeaves` mode. Under `PartitionLocalHnsw`, filtered
traversal routes each internal partition via HNSW first and lazily falls back
per parent to Exact scan only if its HNSW-selected leaves run dry before
reaching `leaf_beam` effective leaves (or when anti-starvation triggers
expansion); corrupt persisted graphs always fail closed as `Corruption`. No
routing mode changes the engine-sized exact-rerank pool.

Leaf Entry scans have no separate budget; all entries in an admitted leaf are
considered. Their usage is reported with a 64-bit counter and no exhaustion flag.

`SearchOutcome` contains ordered Search Hits, logical search work
(`SearchBudgetUsage`: `scanned_tree_keys`, `visited_partitions`,
`visited_leaf_entries`, and observational `exact_rerank_candidates`), and the
exhausted caller-budget dimensions (`SearchBudgetExhaustion`:
`scanned_tree_keys` and `visited_partitions`). `SearchHit` is returned by
search with read-only `id()` and `distance()` getters (no public constructor),
containing only Record ID and exact `f64` distance. Payload and stored fields
are loaded through `get`/`batch_get` rather than search.

Search success means all returned hits are valid and exactly reranked; it does
not mean the global top-k was explored. There is no general completeness flag,
quality score, or continuation. Repeating an identical request with larger
budgets is the supported way to request more work, without a monotonic-result
guarantee across budgets. With bit-deterministic fixed eight-chain routing and
exact `f64` reranking kernels, identical snapshot, codec, request, and budgets
produce deterministic selection.

## 6. Operation control and errors

`OperationOptions` is a public value containing an optional monotonic
`std::time::Instant` deadline and optional cloneable `CancellationToken`.
Cancellation/deadline is checked before
admission, between bounded work units, and before starting commit. Once commit
starts it is not cancelled; the real result wins.

Errors are non-exhaustive and preserve a diagnostic source. Stable kinds are:

- `InvalidArgument`, `IndexAlreadyExists`, `IndexNotFound`, `IndexBuilding`, `IndexDropping`,
  `RecordAlreadyExists`, and `UnsupportedFormat`;
- `BulkBuildBusy` and `BulkBuildSuperseded`;
- `TransactionTooLarge`, `LimitExceeded`, `ContentionExhausted`, `RetryableAbort`,
  `CommitOutcomeUnknown`, and `IdExhausted`;
- `DeadlineExceeded`, `Cancelled`, and `RuntimeClosed`;
- `Unsupported`, `Backend`, `Other`, and `Corruption`.

Malformed input, schema mismatch, and non-finite caller-derived arithmetic are
InvalidArgument. Adapter-declared transaction admission failure is
TransactionTooLarge. A full bounded process-local admission queue is
LimitExceeded. Bounded whole-operation retry exhaustion is ContentionExhausted.
Invalid persistent encoding or an invariant mismatch is Corruption.

Display and Debug redact Index Name, raw Tree Key, Record ID, field values,
vectors, and payload. Cancellation never rewrites a successful commit or a
commit of unknown outcome.

## 7. Loading and verification

### 7.1 Online loading

Online loading uses ordinary `Index::batch_mutate` calls with caller-owned bounded
concurrency and result handling. Repository loaders submit batches sequentially;
there is no session completion or whole-load atomicity contract.

### 7.2 Bulk Build

Bulk Build reserves and constructs a new hidden `Building` Logical Index from a
caller-owned immutable `InputSnapshot` and atomically publishes it as an
ordinary Active `Index`:

```rust
impl<B: Backend> Runtime<B> {
    pub async fn start_bulk_build(
        &self,
        name: &str,
        input: &InputSnapshot,
        options: BulkBuildOptions,
    ) -> Result<BulkBuildJob<B>>;
    pub async fn open_bulk_build(&self, name: &str) -> Result<BulkBuildJob<B>>;
    pub async fn cleanup_bulk_builds(
        &self,
        maximum: usize,
        after: Option<LogicalIndexId>,
    ) -> Result<BulkCleanupPage>;
}

impl<B: Backend> BulkBuildJob<B> {
    pub fn name(&self) -> &IndexName;
    pub fn logical_index_id(&self) -> LogicalIndexId;
    pub async fn status(&self) -> Result<BulkBuildStatus>;
    pub async fn complete(&self, options: BulkWorkerOptions) -> Result<Index<B>>;
    pub async fn complete_with_report(
        &self,
        options: BulkWorkerOptions,
        control: OperationOptions,
    ) -> Result<(Index<B>, BulkBuildReport)>;
    pub async fn cleanup(&self) -> Result<()>;
    pub async fn abort(&self) -> Result<()>;
}
```

`start_bulk_build`, `open_bulk_build`, `status`, `complete`, `cleanup`, and
`abort` also expose `_with_control` variants accepting `OperationOptions`.
Repeating an identical `start_bulk_build` recovers the reservation;
`open_bulk_build` recovers an in-flight `Building` job without source I/O and
rejects already-`Active` indexes with `InvalidArgument`. Incomplete builds are
rejected by ordinary serving calls with `IndexBuilding`.

- **`BulkBuildOptions`** (`new()` / `Default`): immutable preparation options
  persisted with the reservation — `with_sample_items` (default `1,024`,
  `>= 2`) and `with_refinement_rounds` (`u8`, default `4`, range `0..=5`, where
  `0` disables Stage 3 intra-shard balanced Lloyd refinement).
- **`BulkWorkerOptions`** (`new()` / `Default`): per-worker execution bounds
  with validated consuming builders and read-only getters:

| Setting | Default | Validation / contract |
| --- | --- | --- |
| `workspace` (`with_workspace`) | `None` | `None` enforces zero-disk resident execution (`LimitExceeded` if spill is needed, `InvalidArgument` if `distributed_workers > 1`). `Some(dir)` supplies an existing absolute directory (`<= 3,900` UTF-8 bytes) for disk spill and multi-worker collaboration |
| `parallelism` (`with_parallelism`) | `available_parallelism.clamp(1, 32)` | `1..=256`; per-worker CPU and backend-write concurrency |
| `distributed_workers` (`with_distributed_workers`) | `1` | `1..=256`; `> 1` requires `with_workspace` and shares one job across processes via `open_bulk_build` + `complete` |
| `unit_lease` (`with_unit_lease`) | `30 s` | `10 ms ..= 365 days`; renewable lease duration per collaborative `BuildUnit` |
| `memory_bytes` (`with_memory_bytes`) | `512 MiB` | `> 0`; per-worker construction and refinement memory budget |
| `graph_memory_bytes` (`with_graph_memory_bytes`) | `256 MiB` | `> 0`; worker-wide concurrent local HNSW construction ceiling |
| `scratch_bytes` (`with_scratch_bytes`) | `64 GiB` | `> 0`; workspace disk-scratch ceiling |
| `max_txn_mutations` / `max_txn_bytes` (`with_txn_limits`) | `5,000` / `4 MiB` | `max_mutations >= 2`, `max_bytes > 0`; capped by adapter admission budgets |
| `validate_before_activate` (`with_validate_before_activate`) | `false` | Enables opt-in pre-activation frozen backend validation before `Loaded -> Active`; requesting `true` on a build loaded without `expected_kv_lthash` or joining a non-validating collaborative epoch fails closed with `InvalidArgument` |

- **`BulkBuildStatus`**: `Preparing`, `Loading` (unit variant),
  `Loaded { entries }`, `Validating { verified_entries, total_entries }`,
  `Failed { kind }`, `Published`, `Dropping`, and `Aborted`.
- **`BulkBuildReport`** exposes per-phase durations (`plan`, `ingest`,
  `construct`, `emit`, `publish`), emitted counts (`records`,
  `trees`, `partitions`, `entries`), scratch bytes (`scratch_written_bytes`,
  `peak_scratch_bytes`), `in_memory_mode`, and `rotation_seed`.
- **`BulkCleanupPage`** exposes `reclaimed`, `pending`, and continuation cursor
  `next`.

The [Bulk Build design](bulk-build.md) defines segmented snapshot capture,
pipeline stages, collaborative coordination, failure recovery, and cleanup.

### 7.3 Verification

Verify returns a bounded report with `complete`, coarse issue kinds, safe
identifiers, and logical-object counts. Options bound issues, objects, memory,
deadline, and cancellation. Defaults/hard caps are 100/10,000 issues,
1,000,000/100,000,000 logical objects, and 64 MiB/1 GiB resident memory. There
is no continuation or repair API.

## 8. Contract validation

- Compile tests protect constructors, builder ownership, non-exhaustive enums,
  Send/Sync requirements, and redacted formatting.
- Focused tests cover record/schema/predicate boundaries, batch ordering,
  cancellation-before-commit, commit-result priority, search metadata, and lifecycle idempotency.
- Public tests assert behavior, not private cache, task, or codec structure.
