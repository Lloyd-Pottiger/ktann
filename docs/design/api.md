# Public API, Configuration, and Errors

This module owns KTANN's caller-visible Rust contract. Storage representation,
search internals, and maintenance states are defined by their own modules.

Public crate modules are narrowed to `api`, `bulk`, `runtime`, and `storage`
(where `storage` publicly exposes only the adapter seam `storage::backend`,
`storage::TransactionSize`, and `storage::keys::KeyRange`), plus opt-in
`benchmark` (`feature = "benchmark"`) and internal test helpers exposed only
under `feature = "test-support"`. Internal storage codecs/operations, `maintenance`,
and `search` remain crate-private in production builds.

## 1. Handles and lifecycle

`Runtime<B>` owns one backend, process-local configuration, admission state,
caches, and maintenance workers. `Index<B>` is a cheap cloneable handle to one
Active Logical Index. Static backend polymorphism keeps native transaction
lifetimes explicit. `Index` and `BulkBuildJob` handles retain `Runtime`
ownership, including through clones, until the final public handle is dropped.
Explicit shutdown closes admission for every associated handle.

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

Runtime construction validates all process configuration and starts maintenance
workers immediately when `maintenance_workers > 0`. Successful Runtime shutdown
drains admitted work, awaits the backend's native-resource shutdown hook, and
only then releases the backend.

Index Names are `1..=255` UTF-8 bytes and are compared by their original bytes;
they are not normalized. The fixed bound permits create admission to prove
physical-key limits on all supported backends.

Create is idempotent for the same name and configuration after an unknown commit
outcome. Open rejects a Building or Dropping index, unsupported format, backend
mismatch, or configuration mismatch. Drop is idempotent and follows the storage
lifecycle. Each drop remains bound to the Logical Index ID initially resolved
from its Index Name, including retries and unknown-commit recovery. If another
drop removes that identity, this operation succeeds without affecting a
same-name replacement.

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
proceeds, a Building Manifest returns `IndexBuilding`, a Dropping Manifest
returns `IndexDropping`, a missing Manifest returns `IndexNotFound`, and any
other mismatch is `Corruption`. Each read then loads the requested Record Group
— the Vector Record and Record Location pair, plus the Opaque Payload when
requested — from the same snapshot. An absent Record ID means neither the Record
nor the Location exists; a pair with only one side, or a payload without its
record, is `Corruption`. Record IDs are validated before admission, an empty
batch succeeds with an empty result, and backend key and batch limits surface
`LimitExceeded`. Cancellation and deadline apply to the whole read through the
shared operation-control contract.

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
of synopsis persistence and pruning while keeping its value for exact evaluation.
`IndexConfig::validate` rejects `MinMaxBloom` on Tree Key fields, and schemas
with zero synopsis-tracked non-Tree-Key fields omit persisted leaf synopses
altogether. `IndexConfig` validation and `IndexManifest` construction enforce the
same `64 KiB` worst-case encoded `PartitionSynopsis` byte limit.

Configuration, option, status, and report structs across the public API —
including Bulk Build types (`BulkBuildOptions`, `BulkWorkerOptions`,
`BulkBuildStatus`, `BulkBuildReport`) — use private fields,
`#[non_exhaustive]`, `Default` where meaningful, validated consuming `with_*`
builders, and read-only getters. Public configuration types do not expose serde.

Field names are nonempty, at most 255 UTF-8 bytes, unique by case-sensitive
bytes, and unnormalized. Strings are at most 1 KiB and compare by raw UTF-8
bytes. F64 values are finite and canonicalize negative zero to positive zero on
`Value::f64` construction and predicate compilation. `Value::Null` is the sole
NULL representation.

Predicate evaluation uses SQL three-valued logic and returns a record only when
the expression is TRUE. Compare-to-NULL and NULL in `IN` are invalid.
`And([])` is TRUE; `Or([])` and `In([])` are FALSE. Limits are 1,024 AST nodes,
depth 64, and 1,024 values per `IN`. `Predicate::validate(&self, fields)`
validates structure, bounds, field bindings, and non-NULL typed literals by
shared reference without mutating the predicate.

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
| Leaf partition capacity pair | `1 <= min`, `2 * min <= max <= 65,536`; defaults `64 / 512` |
| Internal partition capacity pair | `1 <= min <= 128`, `2 * min <= max <= 16,384`; defaults `64 / 16,384` |

Level 1 selects leaf bounds; higher levels select internal bounds, including
roots. Roots are exempt from minimum occupancy. Maxima are asynchronous split
thresholds during online mutation and hard occupancy bounds for settled offline
construction/refinement. Enabling local graphs does not change these capacity
pairs.

RaBitQ, online split arity, Lloyd rounds, rotation algorithm, logical codecs, and
hard safety caps are defined by the Persistent Format in [Storage](storage.md).

`IndexConfig::new` enables partition-local graphs with `M = 16`, construction
effort `200`, and seed `7`. `with_local_graph(LocalGraphConfig)` overrides those
parameters (`2 <= M <= 16`, `ef_construction >= M`); `without_local_graph()`
explicitly disables graphs and requires `Exact` query routing. `local_graph()`
returns the optional persisted construction parameters. See
[Partition-local HNSW](partition-local-hnsw.md#foreground-write-routing) for
foreground write routing over graph-enabled indexes.

### 4.2 Runtime configuration

`RuntimeConfig` owns process-local foreground admission, cache capacity, worker
and queue bounds, `recovery_probe_interval`, optional background hint sweep
interval, retry/backoff, routing working bytes, default leaf/write beam sizes,
and default search budgets. All setters enforce bounds on construction, so every
`RuntimeConfig` value is valid by construction (with infallible
`with_default_search_budgets` and `with_recovery_probe_interval`).
`RuntimeConfig::read_only()` builds a read-only / multi-reader configuration with
`0` maintenance workers, `0` Fixup queue capacity, and no background hint sweep.

`RuntimeConfig::default()` stores `partition_cache_bytes` unset (`None`) and
resolves the physical-memory default lazily on first call to
`RuntimeConfig::partition_cache_bytes()` (or `Runtime::new`, cached process-wide
via `OnceLock`), computed as 25% of machine total physical memory so
constructing default configs incurs no system probe. Each Runtime owns its
budget and shares it across its Logical Indexes (covering partition bodies,
persisted synopses, and leaf-validated `Arc<[f32]>` vectors); an
explicit `with_partition_cache_bytes` value takes precedence, including zero
(cache disabled).

The runtime defaults and caps are:

| Setting | Default | Hard cap / validation |
| --- | ---: | ---: |
| Running / waiting foreground operations | `1,024` each | `1..=65,536` each |
| Maintenance workers | `min(available_parallelism, 8)`, min `1` | `0` disables background maintenance (`RuntimeConfig::read_only()`) |
| Pending/running fixups | `1,024` | at least worker count (`0` permitted when workers is `0`) |
| Background hint sweep | `Some(30 s)` (`None` in `read_only()`) | `None` disables periodic sweep; `Some(d)` requires `d > 0` |
| Recovery probe interval | `500 ms` leaf (`4x` = `2 s` internal, capped at `30 s`) | `Duration::ZERO` disables external-rediscovery deferral |
| Fixup / foreground attempts | `8` each | `1..=256` each (per-transaction conflict retries; independent of the fixed 8-step Fixup worker turn quantum) |
| Partition cache | Lazy 25% of machine total physical memory | `0` disables; must fit `usize` |
| Routing working bytes | `256 MiB` | positive (`>= 1`) |
| Scanned Tree Keys | `4,096` | `65,536` |
| Visited partitions | `4,096` (`DEFAULT_VISITED_PARTITIONS`) | `16,384` |
| Exact rerank pool capacity (engine-sized) | `min(max(16, k + ceil(k / 4)), 65,536)` (`DEFAULT_EXACT_RERANK_FLOOR = 16`) | engine-owned for `k`; observational only |
| Leaf beam size | `192` (`DEFAULT_LEAF_BEAM_SIZE`) | `16,384` |
| Write beam size | `4` | `16,384` |

Retry backoff starts at 1 ms, doubles to 100 ms, and applies full jitter in the
current interval. Tree Key range planning uses an internal fixed bound of 1,024
ranges before conservative widening; it is not a public Runtime knob.

## 5. Search contract

`SearchRequest` owns its finite query vector as `Vec<f32>`
(`SearchRequest::new(vector: impl Into<Vec<f32>>, k: usize)`), `k` in
`1..=65,536`, an optional `Predicate`, and `SearchOptions`.
`SearchRequest::validate(&self, config, defaults)` validates dimension,
`RoutingMode`/`ef_search` compatibility against `config.local_graph()`, the
optional `Predicate`, and resolves effective `SearchBudgets` by shared
reference without mutating the request.

`SearchBudgets` cover only the two caller-controlled dimensions
(`scanned_tree_keys` and `visited_partitions`). Exact reranking is engine-owned:
search reranks every certified candidate (see
[Search](search.md#63-candidate-selection)) up to a cap derived from
`M = min(max(16, k + ceil(k / 4)), 65,536)` and the vector dimension, reports
the count in `SearchBudgetUsage::exact_rerank_candidates`, and sets
`SearchBudgetExhaustion::exact_rerank_candidates` when the cap trimmed
candidates.
`SearchOptions` may override `scanned_tree_keys`, `visited_partitions`,
`leaf_beam_size`, `routing_mode`, and `ef_search` per request (`leaf_beam_size`
controls traversal width while `visited_partitions` still bounds total work).

`RoutingMode` has two unit variants — `Exact` and `PartitionLocalHnsw` — and
does not implement `Default`. `SearchOptions::routing_mode` defaults to `None`
(automatic policy: `Exact` on graphless indexes, `PartitionLocalHnsw` on
graph-enabled indexes). `SearchOptions::with_ef_search` sets an optional
positive HNSW expansion knob (defaulting to `64` when routing via
`PartitionLocalHnsw`). Explicit `PartitionLocalHnsw` or explicit `ef_search`
requires a graph-enabled index, and explicit `Exact` rejects an explicit
`ef_search`; invalid combinations return `InvalidArgument` before foreground
admission, including on empty indexes. See [Search](search.md#6-search-algorithm)
for filtered vs unfiltered traversal and local HNSW routing details.

Leaf Entry scans have no separate budget; all entries in an admitted leaf are
considered and counted in a 64-bit counter with no exhaustion flag.

`SearchOutcome` contains ordered `SearchHit`s (`id()` and exact `f64`
`distance()`, with no public constructor), `SearchBudgetUsage`
(`scanned_tree_keys`, `visited_partitions`, `visited_leaf_entries`, and
observational `exact_rerank_candidates`), and `SearchBudgetExhaustion`
(`scanned_tree_keys`, `visited_partitions`, and `exact_rerank_candidates`). Payload and stored fields are
loaded through `get`/`batch_get` rather than search.

Search success means all returned hits are valid and exactly reranked; it does
not mean the global top-k was explored. There is no completeness flag, quality
score, or continuation token. Repeating an identical request with larger budgets
is the supported way to request more work, without a monotonic-result guarantee
across budgets. Within identical snapshot, codec, request, and budgets, results
are deterministic.

## 6. Operation control and errors

`OperationOptions` is a public value containing an optional monotonic
`std::time::Instant` deadline and optional cloneable `CancellationToken`.
Cancellation/deadline is checked before admission, between bounded work units,
and before starting commit. Once commit starts it is not cancelled; the real
result wins.

Errors are non-exhaustive and preserve a diagnostic source. Stable kinds are:

- `InvalidArgument`, `IndexAlreadyExists`, `IndexNotFound`, `IndexBuilding`,
  `IndexDropping`, `RecordAlreadyExists`, and `UnsupportedFormat`;
- `BulkBuildBusy` and `BulkBuildSuperseded`;
- `TransactionTooLarge`, `LimitExceeded`, `ContentionExhausted`,
  `RetryableAbort`, `CommitOutcomeUnknown`, and `IdExhausted`;
- `DeadlineExceeded`, `Cancelled`, and `RuntimeClosed`;
- `Unsupported`, `Backend`, `Other`, and `Corruption`.

Malformed input, schema mismatch, and non-finite caller-derived arithmetic are
`InvalidArgument`. Adapter-declared transaction admission failure is
`TransactionTooLarge`. A full bounded process-local admission queue is
`LimitExceeded`. Bounded whole-operation retry exhaustion is
`ContentionExhausted`. Invalid persistent encoding or an invariant mismatch is
`Corruption`.

`Display` and `Debug` redact Index Name, raw Tree Key, Record ID, field values,
vectors, and payload. Cancellation never rewrites a successful commit or a
commit of unknown outcome.

## 7. Loading and verification

### 7.1 Online loading

Online loading uses ordinary `Index::batch_mutate` calls with caller-owned
bounded concurrency and result handling. There is no session completion or
whole-load atomicity contract.

### 7.2 Bulk Build

Bulk Build reserves and constructs a new hidden `Building` Logical Index from a
caller-owned immutable `InputSnapshot` and atomically publishes it as an
ordinary Active `Index`. `complete` is the local driver; the stage primitives
let an external engine run the same build across machines
([Bulk Build](bulk-build.md#4-stage-primitives)):

```rust
impl<B: Backend> Runtime<B> {
    pub async fn start_bulk_build(
        &self,
        name: &str,
        input: &InputSnapshot,
        options: BulkBuildOptions,
    ) -> Result<BulkBuildJob<B>>;
    pub async fn open_bulk_build(&self, name: &str) -> Result<BulkBuildJob<B>>;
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
    pub async fn abort(&self) -> Result<()>;

    // Pure stage primitives: no backend writes, byte-deterministic.
    pub async fn plan(
        &self,
        input: &InputSnapshot,
        options: &BulkWorkerOptions,
    ) -> Result<BuildPlan>;
    pub async fn scatter(
        &self,
        plan: &BuildPlan,
        input: &InputSnapshot,
        scatter_unit: u32,
    ) -> Result<Vec<StageArtifact>>;
    pub async fn merge_summaries(
        &self,
        plan: &BuildPlan,
        summaries: Vec<StageArtifact>,
    ) -> Result<StageArtifact>;
    pub async fn shard_map(
        &self,
        plan: &BuildPlan,
        scatter_summaries: Vec<StageArtifact>,
    ) -> Result<ShardMap>;
    pub async fn leaves(
        &self,
        plan: &BuildPlan,
        shard_map: &ShardMap,
        shard: u32,
        rows: Vec<StageArtifact>,
        options: &BulkWorkerOptions,
    ) -> Result<Vec<StageArtifact>>;
    pub async fn unit_plan(
        &self,
        plan: &BuildPlan,
        shard_map: &ShardMap,
        shard_summaries: Vec<StageArtifact>,
        options: &BulkWorkerOptions,
    ) -> Result<UnitPlan>;

    // Epoch, emission, and publication.
    pub async fn claim(&self, units: &UnitPlan) -> Result<WriterGrant>;
    pub async fn run_unit(
        &self,
        grant: &WriterGrant,
        units: &UnitPlan,
        unit: u32,
        inputs: Vec<StageArtifact>,
        input: &InputSnapshot,
        options: &BulkWorkerOptions,
    ) -> Result<UnitOutput>;
    pub async fn publish(&self, receipts: Vec<UnitReceipt>) -> Result<Index<B>>;
}

/// Opaque, versioned, checksummed bytes plus their public routing key.
pub struct StageArtifact { /* private */ }
impl StageArtifact {
    pub fn key(&self) -> ArtifactKey;
    pub fn as_bytes(&self) -> &Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>; // header and checksum only
}

#[non_exhaustive]
pub enum ArtifactKey {
    BuildPlan,
    ScatterRows { scatter: u32, shard: u32 },
    ScatterIds { scatter: u32, bucket: u32 },
    ScatterSummary,
    ShardMap,
    ShardState { shard: u32 },
    ShardCenters { shard: u32 },
    ShardLocations { shard: u32, bucket: u32 },
    ShardSummary,
    UnitPlan,
    LeafParents { shard: u32 },
    Level2 { tree: u32, group: u32 },
    Level2Parents { tree: u32 },
}

/// `BuildPlan`, `ShardMap`, and `UnitPlan` each wrap one barrier artifact and are cheap
/// to clone.
impl BuildPlan {
    pub fn digest(&self) -> [u8; 32];
    pub fn scatter_units(&self) -> u32;
    pub fn to_artifact(&self) -> StageArtifact;
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self>;
}
impl ShardMap {
    /// Destination shard whose `leaves` call consumes a `ScatterRows` key.
    pub fn route(&self, key: &ArtifactKey) -> Option<u32>;
    pub fn leaf_shards(&self) -> impl Iterator<Item = u32> + '_;
    pub fn to_artifact(&self) -> StageArtifact;
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self>;
}
impl UnitPlan {
    pub fn digest(&self) -> [u8; 32];
    pub fn units(&self) -> &[UnitSpec];
    /// Units that consume an artifact (scatter, leaves, or unit output).
    pub fn consumers(&self, key: &ArtifactKey) -> Vec<u32>;
    pub fn to_artifact(&self) -> StageArtifact;
    pub fn from_artifact(artifact: StageArtifact) -> Result<Self>;
}

pub struct UnitSpec { pub id: u32, pub wave: u8, pub kind: UnitKind }

#[non_exhaustive]
pub enum UnitKind {
    Records { bucket: u32 },
    HeavyTree { tree: u32 },
    Level2Plan { tree: u32, group: u32 },
    LightTrees { shard: u32 },
    TreeTop { tree: u32 },
    Leaves { shard: u32 },
    Level2Emit { tree: u32, group: u32 },
}

/// Fence for one claimed epoch; `Debug` redacts the token.
pub struct WriterGrant { /* epoch, writer_token, unit_plan digest */ }
impl WriterGrant {
    pub fn epoch(&self) -> u64;
    pub fn unit_plan(&self) -> [u8; 32];
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>;
}

#[non_exhaustive]
pub struct UnitOutput {
    pub receipt: UnitReceipt,
    pub artifacts: Vec<StageArtifact>,
}

/// Plain record of what one unit wrote; `to_bytes`/`from_bytes` are canonical.
pub struct UnitReceipt {
    pub epoch: u64,
    pub unit_plan: [u8; 32],
    pub unit: u32,
    pub record_ids: Option<(Bytes, Bytes)>,
    pub records: u64,
    pub leaf_entries: u64,
    pub kvs: u64,
    pub partitions: Vec<PartitionSpan>,          // sorted by (tree_key, first)
    pub tree_manifests: Vec<(Bytes, PartitionKey)>, // sorted by encoded Tree Key
    pub location_digest: LtHash,
    pub entry_digest: LtHash,
    pub partition_digest: LtHash,
    pub child_digest: LtHash,
}

pub struct PartitionSpan {
    pub tree_key: Bytes, // encoded Tree Key
    pub first: PartitionKey,
    pub last: PartitionKey,
}

/// 512-bit multiset digest (eight wrapping `u64` lanes): `lanes()`, `from_lanes()`.
pub struct LtHash { /* private */ }
```

`start_bulk_build`, `open_bulk_build`, `status`, `complete`, and `abort` also
expose `_with_control` variants accepting `OperationOptions`; the primitives
cancel when their future is dropped. Repeating an identical
`start_bulk_build` recovers the reservation; `open_bulk_build` recovers an
in-flight `Building` job without source I/O and rejects already-`Active`
indexes with `InvalidArgument`. Incomplete builds are rejected by ordinary
serving calls with `IndexBuilding`. Primitive argument errors (another job's
or plan's artifacts or Unit Plan, a grant of another plan, frames of another
KTANN build, an unknown unit or shard, missing or misrouted inputs) return
`InvalidArgument` and are never persisted.

- **`BulkBuildOptions`** (`new()` / `Default`): immutable preparation options
  persisted with the reservation — `with_sample_items` (default `1,024`,
  `>= 2`) and `with_refinement_rounds` (`u8`, default `4`, range `0..=5`, where
  `0` disables intra-shard balanced Lloyd refinement).
- **`BulkWorkerOptions`** (`new()` / `Default`): execution bounds for one
  driver or primitive call, with validated consuming builders and read-only
  getters. `plan` pins `memory_bytes` into the Build Plan; later calls use the
  pinned value, and `run_unit` also uses `memory_bytes` to size Records
  sub-batches:

| Setting | Default | Validation / contract |
| --- | --- | --- |
| `workspace` (`with_workspace`) | `None` | Local driver only. `None` enforces zero-disk resident execution (`LimitExceeded` if spill is needed). `Some(dir)` supplies an existing absolute local directory (`<= 3,900` UTF-8 bytes) under which each spilling attempt creates and removes a private `ktann-bulk-*` scratch directory |
| `parallelism` (`with_parallelism`) | `available_parallelism.clamp(1, 32)` | `1..=256`; per-call CPU and backend-write concurrency; never changes output bytes |
| `memory_bytes` (`with_memory_bytes`) | `512 MiB` | `> 0`; read by `plan` and `complete`; sizes shards, scatter units, and upper-tree groups |
| `graph_memory_bytes` (`with_graph_memory_bytes`) | `256 MiB` | `> 0`; per-call concurrent local HNSW construction ceiling |
| `scratch_bytes` (`with_scratch_bytes`) | `64 GiB` | Local driver only. `> 0`; workspace disk-scratch ceiling |
| `max_txn_mutations` / `max_txn_bytes` (`with_txn_limits`) | `5,000` / `4 MiB` | `max_mutations >= 2`, `max_bytes > 0`; capped by adapter admission budgets |

- **`BulkBuildStatus`**: `Preparing`, `Loading` (unit variant),
  `Failed { kind }`, `Published`, `Dropping`, and `Aborted`.
- **`BulkBuildReport`** exposes per-phase durations (`plan`, `ingest`,
  `construct`, `emit`, `publish`), emitted counts (`records`, `trees`,
  `partitions`, `entries`), scratch bytes (`scratch_written_bytes`,
  `peak_scratch_bytes`), `in_memory_mode`, and `rotation_seed`.

The [Bulk Build design](bulk-build.md) defines segmented snapshot capture,
stages, artifacts, the Unit Plan, receipts, failure recovery, and publication.

### 7.3 Verification

Verify returns a bounded report with `complete`, coarse issue kinds, safe
identifiers, and logical-object counts. Options bound issues, objects, memory,
deadline, and cancellation. Defaults/hard caps are 100/10,000 issues,
1,000,000/100,000,000 logical objects, and 64 MiB/1 GiB resident memory. There
is no continuation or repair API.

## 8. Contract validation

- Compile tests protect constructors, builder ownership, non-exhaustive enums,
  `Send`/`Sync` requirements, and redacted formatting.
- Focused tests cover record/schema/predicate boundaries, batch ordering,
  cancellation-before-commit, commit-result priority, search metadata, and
  lifecycle idempotency.
- Public tests assert behavior, not private cache, task, or codec structure.
