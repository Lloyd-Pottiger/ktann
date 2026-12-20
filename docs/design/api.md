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
    pub async fn verify_tree(&self, tree_key: &[Value], options: VerifyOptions)
        -> Result<VerifyReport>;
    pub async fn verify_partition(
        &self,
        tree_key: &[Value],
        partition: PartitionKey,
        options: VerifyOptions,
    ) -> Result<VerifyReport>;
    pub async fn verify_shard(
        &self,
        range: VerifyShardRange,
        options: VerifyOptions,
    ) -> Result<VerifyShardSummary>;
    pub async fn plan_verify_shards(
        &self,
        record_splits: &[Bytes],
        partition_shards: usize,
    ) -> Result<Vec<VerifyShardRange>>;
}

pub fn merge_verify_shards(
    shards: impl IntoIterator<Item = VerifyShardSummary>,
) -> Result<VerifyReport>;
```

Deadline and cancellation are handle-scoped: `Runtime`, `Index`, and
`BulkBuildJob` each provide `with_operation(&self, OperationOptions) -> Self`,
returning a cheap handle whose every operation (and every clone's) runs under
that control while the original handle keeps its own. Handles returned by
operations, such as an `Index` from `open_index`, start with default control.
`shutdown` ignores operation control.

Runtime construction validates all process configuration and starts maintenance
workers immediately when `maintenance_workers > 0`. Successful Runtime shutdown
drains admitted work, awaits the backend's native-resource shutdown hook, and
only then releases the backend.

Index Names are `1..=255` UTF-8 bytes and are compared by their original bytes;
they are not normalized. The fixed bound permits create admission to prove
physical-key limits on all supported backends.

Create is idempotent for the same name and configuration after an unknown commit
outcome. Open rejects a Building index, unsupported format, backend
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

#[non_exhaustive]
pub enum Mutation {
    Insert(Record),
    Upsert(Record),
    Delete(Bytes),
}

#[non_exhaustive]
pub enum MutationOutcome {
    Inserted,
    Upserted { replaced: bool },
    Deleted { existed: bool },
}

#[non_exhaustive]
pub enum UpsertResult { Created, Replaced }
```

Record IDs are opaque `1..=256` bytes. Payloads are opaque `0..=64 KiB` bytes.
All vector components are finite; dimension must equal the Manifest dimension.
For `VectorPrecision::F16`, vectors are quantized to canonical IEEE 754 binary16
before Cosine normalization and routing, so components with `|x| >= 65,520` and
Cosine vectors that underflow to zero after binary16 rounding fail closed as
`InvalidArgument`.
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

`StoredRecord` returns the ID, stored vector (widened losslessly to `f32` for
`VectorPrecision::F16`), typed fields, and a closed payload
projection: `NotLoaded`, `Absent`, or `Present(Bytes)`. Batch get is same-order
and same-length; duplicate IDs return repeated values while storage may load
once. Record Location is never public.

Point reads open one consistent read snapshot and validate the persisted
Manifest first: an Active Manifest with the handle's exact immutable identity
proceeds, a Building Manifest returns `IndexBuilding`, a missing Manifest
returns `IndexNotFound`, and any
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
evaluation, and conservative Tree Key planning invariants.

```rust
pub struct FieldId(pub u16);

#[non_exhaustive]
pub enum Metric { L2, Cosine, InnerProduct }

#[non_exhaustive]
pub enum DataType { Bool, I64, F64, String }

#[non_exhaustive]
pub enum Value { Null, Bool(bool), I64(i64), F64(f64), String(String) }

#[non_exhaustive]
pub enum CompareOp { Eq, NotEq, Lt, LessOrEqual, Gt, GreaterOrEqual }

#[non_exhaustive]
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
`new(name, data_type)` and `nullable()`. Its default is non-null. Non-Tree-Key
field values are persisted in each `LeafEntry` for exact evaluation during leaf
scans.

Configuration, option, and getter-backed structs (`IndexConfig`,
`RuntimeConfig`, `FieldSchema`, `OperationOptions`, `GetOptions`,
`SearchOptions`, `VerifyOptions`, `BulkBuildOptions`, `BulkWorkerOptions`,
`SearchHit`) use private fields, `#[non_exhaustive]`,
`Default` where meaningful, validated consuming `with_*` builders, and
read-only getters. Data-bearing outcome and report structs (`SearchOutcome`,
`SearchBudgetUsage`, `SearchBudgetExhaustion`, `VerifyReport`, `VerifyIssue`,
`VerifyObjectCounts`, `VerifyPartitionStateCounts`, `VerifyTopologySummary`,
`BulkBuildReport`, `ShardOutput`) expose `pub` fields with `#[non_exhaustive]`, and opaque
wire-codec summary/status types (`BulkBuildStatus`, `VerifyMode`,
`VerifyIssueKind`, `VerifyShardRange`, `VerifyShardSummary`) are likewise
`#[non_exhaustive]`. Public configuration types do not expose serde.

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
shared reference without mutating the predicate. Builders (`Predicate::eq`,
`ne`, `lt`, `le`, `gt`, `ge`, `is_in`, `is_null`, `is_not_null`, the
flattening `and`/`or` combinators, and `!` for `Not`) produce the same AST, and
`IndexConfig::field_id(name)` resolves a schema field's `FieldId` by name.

## 4. Immutable and runtime configuration

### 4.1 Index configuration

`IndexConfig` persists dimension, metric, `VectorPrecision` (`F32` default or
opt-in `F16` via `with_vector_precision`), ordered fields, ordered unique
non-null Tree Key FieldIds, and independent leaf/internal minimum and maximum
partition entries. `with_leaf_partition_entries` and
`with_internal_partition_entries` set each pair; all values participate in
immutable identity comparisons. Limits are:

| Item | Contract |
| --- | --- |
| Dimension | `1..=16,384` |
| Vector precision | `VectorPrecision::F32` (default, 4 B/dim) or `VectorPrecision::F16` (2 B/dim; IEEE 754 binary16 RNE, subnormals preserved, `-0.0` folded to `+0.0`, `|x| >= 65,520` rejected as `InvalidArgument`) |
| Fields | at most 16 |
| Encoded Tree Key | schema worst case at most 8 KiB |
| Leaf partition capacity pair | `1 <= min`, `2 * min <= max <= 65,536`, plus schema-aware 1-txn atomic merge cap ([Maintenance](maintenance.md#5-merge)); defaults `64 / 512` |
| Internal partition capacity pair | `1 <= min <= 128`, `2 * min <= max <= 16,384`, plus schema-aware 1-txn atomic merge cap ([Maintenance](maintenance.md#5-merge)); defaults `64 / 4,096` |

Level 1 selects leaf bounds; higher levels select internal bounds, including
roots. Level-1 roots are exempt from minimum occupancy; internal (`level > 1`)
roots reduced to a single child collapse atomically onto their sole child. Maxima are asynchronous split
thresholds during online mutation and hard occupancy bounds for settled offline
construction/refinement.

RaBitQ, online split arity, Lloyd rounds, rotation algorithm, logical codecs, and
hard safety caps are defined by the Persistent Format in [Storage](storage.md).

### 4.2 Runtime configuration

`RuntimeConfig` owns process-local foreground admission, cache capacity, worker
and queue bounds, optional background hint sweep interval, retry/backoff,
routing working bytes, default leaf/write beam sizes, and default search
budgets. All setters enforce bounds on construction, so every `RuntimeConfig`
value is valid by construction (with infallible `with_default_search_budgets`;
`with_recovery_probe_interval` is gated behind `feature = "test-support"`).
`RuntimeConfig::read_only()` builds a read-only / multi-reader configuration with
`0` maintenance workers, `0` Fixup queue capacity, and no background hint sweep.

`RuntimeConfig::default()` stores `partition_cache_bytes` unset (`None`) and
resolves the physical-memory default lazily on first call to
`RuntimeConfig::partition_cache_bytes()` (or `Runtime::new`, cached process-wide
via `OnceLock`), computed as 25% of machine total physical memory so
constructing default configs incurs no system probe. Each Runtime owns its
budget and shares it across its Logical Indexes (covering partition bodies,
leaf-validated canonical vector bytes, and immutable `LeafCenter`s); an explicit
`with_partition_cache_bytes` value takes precedence, including zero
(cache disabled except the small root hint and Tree Key binding tiers; see
[Search](search.md#8-partition-cache)).

The runtime defaults and caps are:

| Setting | Default | Hard cap / validation |
| --- | ---: | ---: |
| Running / waiting foreground operations | `1,024` each | `1..=65,536` each |
| Maintenance workers | `min(available_parallelism, 8)`, min `1` | `0` disables background maintenance (`RuntimeConfig::read_only()`) |
| Pending/running fixups | `1,024` | at least worker count (`0` permitted when workers is `0`) |
| Background hint sweep | `Some(30 s)` (`None` in `read_only()`) | `None` disables periodic sweep; `Some(d)` requires `d > 0` |
| Recovery probe interval | `500 ms` leaf (`4x` = `2 s` internal, capped at `30 s`) | Fixed in production; `with_recovery_probe_interval` override (`Duration::ZERO` disables deferral) is `feature = "test-support"` only |
| Fixup / foreground attempts | `8` each | `1..=256` each (per-transaction conflict retries; independent of the fixed 8-step Fixup worker turn quantum) |
| Partition cache | Lazy 25% of machine total physical memory | `0` disables; must fit `usize` |
| Routing working bytes | `512 MiB` | positive (`>= 1`) |
| Scanned Tree Keys | `4,096` | `65,536` |
| Visited partitions | `4,096` (`DEFAULT_VISITED_PARTITIONS`) | `16,384` |
| Exact rerank pool capacity (engine-sized) | Engine-sized from `k` ([Search](search.md#63-candidate-selection)) | engine-owned for `k`; observational only |
| Leaf beam size | `196` (`DEFAULT_LEAF_BEAM_SIZE`) | `16,384` |
| Write beam size | `4` | `16,384` |

Retry backoff starts at 1 ms, doubles to 100 ms, and applies full jitter in the
current interval. Tree Key range planning uses an internal fixed bound of 1,024
ranges before conservative widening; it is not a public Runtime knob.

## 5. Search contract

`SearchRequest` owns its finite query vector as `Vec<f32>`
(`SearchRequest::new(vector: impl Into<Vec<f32>>, k: usize)`), `k` in
`1..=65,536`, an optional `Predicate`, and `SearchOptions`.
`SearchRequest::validate(&self, config, defaults)` validates dimension, the
optional `Predicate`, and resolves effective `SearchBudgets` by shared
reference without mutating the request.

`SearchBudgets` cover only the two caller-controlled dimensions
(`scanned_tree_keys` and `visited_partitions`). Exact reranking is engine-owned:
search reranks certified candidates up to its `k`- and dimension-derived cap
([Search](search.md#63-candidate-selection)), reports the count in
`SearchBudgetUsage::exact_rerank_candidates`, and sets
`SearchBudgetExhaustion::exact_rerank_candidates` when the cap trimmed
candidates.
`SearchOptions` may override `scanned_tree_keys`, `visited_partitions`, and
`leaf_beam_size` per request (`leaf_beam_size` controls traversal width while
`visited_partitions` still bounds total work), and `with_records(GetOptions)`
requests each hit's stored record. See
[Search](search.md#6-search-algorithm) for filtered vs unfiltered traversal.

Leaf Entry scans have no separate budget; all entries in an admitted leaf are
considered and counted in a 64-bit counter with no exhaustion flag.

`SearchOutcome` contains ordered `SearchHit`s (`id()`, exact `f64`
`distance()`, and `record()`, with no public constructor), `SearchBudgetUsage`
(`scanned_tree_keys`, `visited_partitions`, `visited_leaf_entries`, and
observational `exact_rerank_candidates`), and `SearchBudgetExhaustion`
(`scanned_tree_keys`, `visited_partitions`, and `exact_rerank_candidates`).
`record()` is `None` unless `SearchOptions::with_records` was set; then it is
the hit's `StoredRecord` (vector, fields, and the `GetOptions` payload
projection) read from the search's own snapshot after reranking, so it always
matches the returned hit. The projection costs one bounded point-read batch
per chunk of hits (64 hits with payloads); a hit whose Record Group is absent in
that snapshot is `Corruption`. Searches without it read nothing extra.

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
  `BulkBuildSuperseded`, `RecordAlreadyExists`, and `UnsupportedFormat`;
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

Bulk Build reserves and constructs a new hidden `Building` Logical Index from
source-agnostic record streams and atomically publishes it as an ordinary Active
`Index`. `complete` is the local driver over a re-iterable record source; the
stage primitives let an external engine run the same build across machines over
native splits (for example Parquet, Iceberg, S3, or GCS) without any POSIX mount
([Bulk Build](bulk-build.md#3-stage-primitives)):

```rust
impl<B: Backend> Runtime<B> {
    pub async fn start_bulk_build(
        &self,
        name: &str,
        config: IndexConfig,
    ) -> Result<BulkBuildJob<B>>;
    pub async fn open_bulk_build(&self, name: &str) -> Result<BulkBuildJob<B>>;
}

/// Backend-free descriptor for running pure Bulk Build stages on stateless workers.
pub struct BuildSpec { /* manifest + HardLimits */ }
impl BuildSpec {
    pub fn logical_index_id(&self) -> LogicalIndexId;
    pub fn config(&self) -> &IndexConfig;
    pub fn hard_limits(&self) -> HardLimits;
    pub fn to_bytes(&self) -> Result<Bytes>;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>;

    // Pure synchronous stage primitives: zero Runtime or backend dependency.
    pub fn plan_from_sample<I>(
        &self,
        sample: I,
        estimated_items: Option<u64>,
        scatter_units: u32,
        build_options: BulkBuildOptions,
        worker_options: &BulkWorkerOptions,
    ) -> Result<BuildPlan>
    where
        I: IntoIterator<Item = Result<Record>>;
    pub fn plan_coarse<I>(
        &self,
        sample: I,
        estimated_items: Option<u64>,
        scatter_units: u32,
        build_options: BulkBuildOptions,
        worker_options: &BulkWorkerOptions,
    ) -> Result<CoarsePlan>
    where
        I: IntoIterator<Item = Result<Record>>;
    pub fn route_plan_sample<I, F>(
        &self,
        coarse: &CoarsePlan,
        sample: I,
        emit_row: F,
    ) -> Result<u64>
    where
        I: IntoIterator<Item = Result<Record>>,
        F: FnMut(u32, &[u8]) -> Result<()>;
    pub fn train_plan_bucket<I>(
        &self,
        coarse: &CoarsePlan,
        bucket: u32,
        rows: I,
        worker_options: &BulkWorkerOptions,
    ) -> Result<PlanBucket>
    where
        I: IntoIterator<Item = Result<Bytes>>;
    pub fn finish_plan(
        &self,
        coarse: &CoarsePlan,
        buckets: &[PlanBucket],
    ) -> Result<BuildPlan>;
    pub fn scatter_records<I, F>(
        &self,
        plan: &BuildPlan,
        scatter_unit: u32,
        records: I,
        emit_row: F,
    ) -> Result<ScatterSummary>
    where
        I: IntoIterator<Item = Result<Record>>,
        F: FnMut(u32, &[u8]) -> Result<()>;
    pub fn merge_summaries(
        &self,
        plan: &BuildPlan,
        summaries: &[ScatterSummary],
    ) -> Result<ScatterSummary>;
    pub fn shard_map(
        &self,
        plan: &BuildPlan,
        summaries: &[ScatterSummary],
    ) -> Result<ShardMap>;
}

/// Re-iterable local Bulk Build record source (`Fn() -> impl Iterator<Item = Result<Record>>`
/// implements `BulkSource` with full-scan Pass 1 sampling; return `Some((sample, estimated_items))`
/// from `sample` to skip Pass 1's full scan).
pub trait BulkSource: Send + Sync + 'static {
    type Records: Iterator<Item = Result<Record>>;
    type Sample: Iterator<Item = Result<Record>>;
    fn records(&self) -> Self::Records;
    fn sample(&self) -> Option<(Self::Sample, u64)> { None }
    fn splits(&self) -> Option<Vec<Box<dyn Iterator<Item = Result<Record>> + Send>>> { None }
}
pub struct SampledSource<F, S> { /* records, sample, estimated_items */ }
impl<F, I, S, SI> SampledSource<F, S> {
    pub fn new(records: F, sample: S, estimated_items: u64) -> Result<Self>;
}
impl<F, S> SampledSource<F, S> {
    pub fn estimated_items(&self) -> u64;
}

impl<B: Backend> BulkBuildJob<B> {
    pub fn name(&self) -> &IndexName;
    pub fn logical_index_id(&self) -> LogicalIndexId;
    pub fn config(&self) -> &IndexConfig;
    pub fn build_spec(&self) -> BuildSpec;
    pub async fn status(&self) -> Result<BulkBuildStatus>;
    pub async fn complete<S: BulkSource>(
        &self,
        source: S,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<Index<B>>;
    pub async fn complete_with_report<S: BulkSource>(
        &self,
        source: S,
        build_options: BulkBuildOptions,
        worker_options: BulkWorkerOptions,
    ) -> Result<(Index<B>, BulkBuildReport)>;
    pub async fn abort(&self) -> Result<()>;

    // Epoch, typed Build Unit emission, and publication.
    pub async fn claim(&self, shard_map: &ShardMap) -> Result<WriterGrant>;
    pub async fn emit_shard<I>(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        rows: I,
        options: &BulkWorkerOptions,
    ) -> Result<ShardOutput>
    where
        I: IntoIterator<Item = Result<Bytes>> + Send + 'static;
    pub async fn emit_tree_top(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        uppers: Vec<ShardUpper>,
        options: &BulkWorkerOptions,
    ) -> Result<UnitReceipt>;
    pub async fn emit_records<L, R>(
        &self,
        grant: &WriterGrant,
        shard_map: &ShardMap,
        unit: u32,
        locations: L,
        records: R,
        options: &BulkWorkerOptions,
    ) -> Result<UnitReceipt>
    where
        L: IntoIterator<Item = Result<Bytes>> + Send + 'static,
        R: IntoIterator<Item = Result<Record>> + Send + 'static;
    pub async fn publish(&self, receipts: Vec<UnitReceipt>) -> Result<Index<B>>;
}

/// Barrier and upper-centroid tokens share one versioned, checksummed `to_bytes`/`from_bytes` frame.
impl CoarsePlan {
    pub fn digest(&self) -> [u8; 32];
    pub fn scatter_units(&self) -> u32;
    pub fn options(&self) -> BulkBuildOptions;
    pub fn plan_buckets(&self) -> u32;
    pub fn target_sample_rows(&self) -> u64;
    pub fn should_sample_id(&self, record_id: &[u8]) -> bool;
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}
impl PlanBucket {
    pub fn bucket(&self) -> u32;
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}
impl BuildPlan {
    pub fn digest(&self) -> [u8; 32];
    pub fn scatter_units(&self) -> u32;
    pub fn options(&self) -> BulkBuildOptions;
    pub fn id_buckets(&self) -> u32;
    pub fn id_bucket(&self, record_id: &[u8]) -> u32;
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}
impl ScatterSummary {
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}
impl ShardMap {
    pub fn digest(&self) -> [u8; 32];
    pub fn total_rows(&self) -> u64;
    pub fn units(&self) -> &[UnitSpec];
    pub fn remap_shard(&self, source_shard: u32) -> Option<u32>;
    pub fn shard_unit(&self, source_shard: u32) -> Option<u32>;
    pub fn tree_top_unit(&self, tree: u32) -> Option<u32>;
    pub fn records_unit(&self, bucket: u32) -> Option<u32>;
    pub fn id_buckets(&self) -> u32;
    pub fn id_bucket(&self, record_id: &[u8]) -> u32;
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}
impl ShardUpper {
    pub fn tree(&self) -> u32;
    pub fn shard(&self) -> u32;
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: Bytes) -> Result<Self>;
}

pub struct UnitSpec { pub id: u32, pub wave: u8, pub kind: UnitKind }

#[non_exhaustive]
pub enum UnitKind {
    EmitShard { shard: u32 },
    EmitTreeTop { tree: u32 },
    EmitRecords { bucket: u32 },
}

/// Fence for one claimed epoch.
pub struct WriterGrant { /* epoch, map_epoch, shard_map digest */ }
impl WriterGrant {
    pub fn epoch(&self) -> u64;
    pub fn map_epoch(&self) -> u64;
    pub fn shard_map(&self) -> [u8; 32];
    pub fn to_bytes(&self) -> Bytes;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>;
}

#[non_exhaustive]
pub struct ShardOutput {
    pub receipt: UnitReceipt,
    pub locations: Vec<(u32, Bytes)>,
    pub upper: Option<ShardUpper>,
}

/// Opaque canonical record of what one unit attempt wrote; `to_bytes`/`from_bytes` are canonical.
pub struct UnitReceipt { /* private */ }
impl UnitReceipt {
    pub fn map_epoch(&self) -> u64;
    pub fn shard_map(&self) -> [u8; 32];
    pub fn unit(&self) -> u32;
    pub fn attempt(&self) -> u64;
    pub fn records(&self) -> u64;
    pub fn leaf_entries(&self) -> u64;
    pub fn kvs(&self) -> u64;
    pub fn to_bytes(&self) -> Result<Bytes>;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>;
}
```

`start_bulk_build`, `open_bulk_build`, `status`, `complete`, `claim`,
`emit_shard`, `emit_tree_top`, `emit_records`, `publish`, and `abort` run under
the handle's `with_operation` control; the async emit primitives also cancel
when their future is dropped. Repeating `start_bulk_build` with the same
`(name, config)` recovers the `Building` reservation (a different config or an
already-`Active` index returns `IndexAlreadyExists`); `open_bulk_build` recovers
an in-flight `Building` job without source I/O and rejects already-`Active`
indexes with `InvalidArgument`. Incomplete builds are rejected by ordinary
serving calls with `IndexBuilding`. Primitive argument errors (another index's
plan or Shard Map, a grant of another map, an unknown or wrong-kind unit,
missing or extra inputs) return `InvalidArgument` and are never persisted.

- **`BulkBuildOptions`** (`new()` / `Default`): deterministic preparation options
  pinned into `BuildPlan` and `ShardMap` — `with_sample_items` (default `1,024`,
  `>= 2`) and `with_refinement_rounds` (`u8`, default `4`, range `0..=5`, where
  `0` disables intra-shard balanced Lloyd refinement).
  `recommended_sample_items(config, estimated_items, worker_options)` returns
  the target uniform sample size retained by shard planning for callers drawing
  a bounded sample via `BulkSource::sample`, `SampledSource`, or
  `BuildSpec::plan_from_sample` (`0` when `estimated_items == 0`,
  `LimitExceeded` if `worker_options.memory_bytes()` cannot hold the minimum
  planning working set).
- **`BulkSource` / `SampledSource`**: local-driver source contract. Plain
  closures `Fn() -> impl Iterator<Item = Result<Record>>` implement
  `BulkSource` with full-scan Pass 1 reservoir sampling. Returning
  `Some((sample, estimated_items))` from `BulkSource::sample` (or wrapping
  closures with `SampledSource::new`) skips Pass 1's full scan; `estimated_items
  == 0` or an empty/malformed sample fails closed with `InvalidArgument`. Like
  `records`, `sample` must be repeatable across retry attempts (for example
  after `BulkBuildSuperseded`).
- **`BulkWorkerOptions`** (`new()` / `Default`): execution bounds for one
  driver or primitive call, with validated consuming builders and read-only
  getters. `plan_coarse` pins `memory_bytes` into `CoarsePlan` so heterogeneous
  Stage 0b `train_plan_bucket` workers retain identical reservoirs; emission
  unit calls stream serving KVs directly through transaction-budget chunk
  buffers:

| Setting | Default | Validation / contract |
| --- | --- | --- |
| `workspace` (`with_workspace`) | `None` | Local driver only. `None` enforces zero-disk resident execution (`LimitExceeded` if spill is needed). `Some(dir)` supplies an existing absolute local directory (`<= 3,900` UTF-8 bytes) under which each spilling attempt creates and removes a private `ktann-bulk-*` scratch directory |
| `parallelism` (`with_parallelism`) | `available_parallelism.clamp(1, 32)` | `1..=256`; per-call CPU and backend-write concurrency; never changes output bytes |
| `memory_bytes` (`with_memory_bytes`) | `512 MiB` | `> 0`; sizes samples, Coarse Shards, Record-ID buckets, and resident vs. spill mode in `plan_from_sample`, `plan_coarse`, and `complete`; `plan_coarse` pins it in `CoarsePlan` and `train_plan_bucket` checks it as a worker ceiling against the pinned bucket working set (`LimitExceeded` if insufficient) |
| `scratch_bytes` (`with_scratch_bytes`) | `64 GiB` | Local driver only. `> 0`; workspace disk-scratch ceiling |
| `max_txn_mutations` / `max_txn_bytes` (`with_txn_limits`) | `5,000` / `4 MiB` | `max_mutations >= 2`, `max_bytes > 0`; capped by adapter admission budgets |

- **`BulkBuildStatus`**: `Building`, `Published`, and `Aborted`.
- **`BulkBuildReport`** exposes per-phase durations (`plan`, `ingest`,
  `construct`, `emit`, `publish`), emitted counts (`records`, `trees`,
  `partitions`, `entries`), scratch bytes (`scratch_written_bytes`,
  `peak_scratch_bytes`), `in_memory_mode`, and `rotation_seed`.

The [Bulk Build design](bulk-build.md) defines source-agnostic record streams,
stages, artifacts, the Shard Map, receipts, failure recovery, and publication.

### 7.3 Verification

`Index::verify`, `Index::verify_tree`, and `Index::verify_partition` return a
bounded `VerifyReport` with `complete`, coarse issue kinds, safe redacted
identifiers, decoded logical-object counts, and topology counts. Each issue
names its Logical Index ID and a Tree Key hash (all zero when no Tree Key is
known); its Partition Key and Record ID are `None` when the issue is not
attributable to one partition or Vector Record. Scoped
`verify_tree` and `verify_partition` accept `tree_key: &[Value]` (matching
`config.tree_key_fields()`, `&[]` for zero-Tree-Key indexes) and validate it
before touching storage.

For parallel multi-worker verification of 1B–10B clusters,
`Index::plan_verify_shards` builds a complete, disjoint, gapless schedule of
`VerifyShardRange` (`Metadata`, `Records { start, end }`, and
`Partitions { start, end }` keyed by `(TreeId, PartitionKey)`),
`Index::verify_shard` audits one range in `O(1)` RAM and returns a compact
`VerifyShardSummary`, and the pure reducer `merge_verify_shards` validates
coverage and evaluates all global conservation equations into a `VerifyReport`.
Both `VerifyShardRange` and `VerifyShardSummary` expose canonical versioned,
checksummed `to_bytes`/`from_bytes` wire codecs and redact Record IDs in
`Debug`.

`VerifyOptions` bounds issues, visited logical objects, and resident memory,
and selects the snapshot mode (`VerifyMode::SingleSnapshot` default or
`VerifyMode::Quiescent`); deadline and cancellation come from the handle
(`Index::with_operation`). Defaults/hard caps are
100/10,000 issues, 1,000,000/`u64::MAX` visited logical objects, and
64 MiB/1 GiB resident memory. `verify_partition` always audits one single
snapshot regardless of `VerifyMode`. There is no continuation or repair API.

## 8. Contract validation

- Compile tests protect constructors, builder ownership, non-exhaustive enums,
  `Send`/`Sync` requirements, and redacted formatting.
- Focused tests cover record/schema/predicate boundaries, batch ordering,
  cancellation-before-commit, commit-result priority, search metadata, and
  lifecycle idempotency.
- Public tests assert behavior, not private cache, task, or codec structure.
