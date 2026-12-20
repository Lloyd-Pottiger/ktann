# Changelog

All notable changes to KTANN will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
During `0.x` releases, APIs and persistent formats may change without backward
compatibility.

## [0.1.0] - 2026-12-20

Initial early preview release of KTANN (**K-means Tree Approximate Nearest
Neighbor**).

> **Pre-1.0 notice:** `v0.1.0` is an early preview distributed via Git tag
> (`tag = "v0.1.0"`) and is not yet published to crates.io. Public APIs and
> persistent storage format version `1` (`storage::FORMAT_VERSION = 1`) are not
> guaranteed to remain compatible across `0.x` releases.

### Added

#### Core Engine & Public API (`ktann`)

- **Transactional index lifecycle & CRUD**: `Runtime` and `Index` handles with
  `create_index`, `open_index`, `drop_index`, orderly `Runtime::shutdown`,
  single-record `insert`/`upsert`/`delete`, atomic `batch_mutate`, and
  consistent-snapshot `get`/`batch_get` with explicit `PayloadProjection`.
- **Metrics & storage precision**: `Metric::L2`, `Metric::Cosine`, and
  `Metric::InnerProduct` with default `VectorPrecision::F32` and opt-in
  `VectorPrecision::F16` vector storage.
- **Typed filtering & Tree-Key sharding**: positional typed schemas (`Bool`,
  `I64`, `F64`, `String`, nullable fields), disjoint Tree-Key forest routing,
  conservative Tree-Key range planning, and exact SQL three-valued-logic
  (`WHERE`) pre-filtering over columnar Leaf Entries.
- **Quantized SIMD search & exact reranking**: wide internal partitions with
  tiled `i8`/`u4` SIMD routing, center-relative dimension-adaptive 1/2-bit
  RaBitQ FastScan leaf screening with probabilistic bounds, exact `f64`
  reranking over original vectors, snapshot-validated `PartitionCache`, and
  explicit `SearchBudgets` / truncation reporting.
- **Demand-driven Structure Maintenance**: incremental atomic splits (with
  expose-then-drain fallback) and single-transaction merges coordinated via
  advisory `MaintenanceHint` keys without durable work queues, leaders, or
  leases.
- **Resumable Bulk Build**: local `BulkBuildJob::complete` /
  `complete_with_report` (zero-disk in-memory fast path and bounded local
  scratch spill), stateless `BuildSpec` and two-wave distributed primitives
  (`claim`, `emit_shard`, `emit_tree_top`, `emit_records`, `publish`), and
  receipt-verified atomic publication.
- **Read-only Verification**: `O(1)`-RAM streaming `verify`, `verify_tree`,
  bit-exact `verify_partition`, and distributed range-sharded
  `plan_verify_shards` / `verify_shard` / `merge_verify_shards`, supporting both
  `VerifyMode::SingleSnapshot` and `VerifyMode::Quiescent`.
- **Operations & Observability**: bounded admission control, handle-scoped
  deadlines and cancellation (`OperationOptions`), structured metrics, and
  privacy-redacted tracing.

#### Storage Adapters

- **`ktann-foundationdb`**: FoundationDB 7.3 distributed transactional KV
  adapter (primary large-scale target) with `PriorityBatch` background hints,
  `ReadYourWritesDisable` bulk writes, native `ADD`, covering write-conflict
  ranges for sorted bulk runs, and opt-in GRV cache.
- **`ktann-rocksdb`**: Embedded single-node RocksDB adapter with inline
  block-cache probes, bounded blocking pool, WAL-synced leader-follower group
  commits, transactional `delete_range_cf`, and direct external SST ingestion
  for Bulk Build.
- **`ktann-memory`**: Ephemeral in-process transactional adapter backed by
  `imbl` with optional `test-support` fault and conflict controls.

#### Benchmarks & Examples

- Benchmark harness (`ktann-bench`), VectorDBBench bridge, Cohere 1M/10M and
  SIFT1M quality profiles, plus `ktann-mutable-tree` and `ktann-multi-tenant`
  experiment runners.
- Runnable examples covering basic usage (`basic`), Tree-Key sharding and SQL
  filtering (`filtered_search`), local Bulk Build + verification (`bulk_build`),
  and RocksDB persistence across restarts (`ktann-rocksdb`'s
  `persistent_index`).

### Known Limitations

- Online migration of schema, metric, dimension, Tree Keys, quantizer, or
  persistent format is not supported.
- Large-scale published benchmark baselines currently cover embedded RocksDB
  (Cohere 1M); multi-node FoundationDB cluster-scale benchmarks are planned for
  subsequent releases.

[0.1.0]: https://github.com/Lloyd-Pottiger/ktann/releases/tag/v0.1.0
