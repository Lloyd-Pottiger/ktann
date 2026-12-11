# VectorDBBench Bridge

`ktann-vdbbench-bridge` (`benchmarks/src/bridge.rs` and
`benchmarks/src/bridge/bulk.rs`) owns one `Runtime`, backend, and Logical Index
across VectorDBBench's loader, optimizer, and search workers. The Python adapter
and process tests live in the
[VectorDBBench repository](https://github.com/Lloyd-Pottiger/VectorDBBench).

For general benchmark profiles and report rules, see the
[benchmark guide](README.md).

## Capabilities and cache policy

The bridge uses Bulk Build with refinement. It supports RocksDB and
FoundationDB, single-tenant IDs-only L2/cosine search, signed 64-bit record
IDs, and native typed predicates: inclusive `id >= threshold` and
`labels == value` (covering Cohere 1M unfiltered, 1% / 99% excluded numeric
cases, official Cohere 1M label cases, and custom unfiltered ANN cases). Label
values are ingested with their vectors; filtering runs inside KTANN search
before exact reranking. Incremental online and read/write workloads are not
supported.

For RocksDB, the bridge assigns one eighth of the Runtime's default decoded
cache budget to a native row cache and leaves seven eighths for
`PartitionCache` (keeping the combined capacity unchanged and the native block
cache independent). Startup logs record the row-cache capacity and companion
reports record the remaining partition capacity; this targets repeated
exact-rerank record reads and can use more resident memory than a partition-only
cache. FoundationDB keeps its default allocation.

## Lifecycle and controls

- **Insert**: Requests capture bounded batches through `InputSnapshotWriter`,
  writing segmented canonical source frames and whole-segment SHA-256 digests
  ([bulk file formats](../docs/design/storage.md#63-build-metadata-and-bulk-file-formats)).
  A successful insert acknowledges capture, not per-batch durability or
  publication. Duplicate IDs are detected globally across segments during
  Optimize; unknown inserts must not be replayed automatically.
- **Optimize**: Checks expected record count and seals the `InputSnapshot`,
  then runs sharded leaf construction with Stage 3 intra-shard balanced Lloyd
  refinement before direct serving KV emission, pipelined multi-lane loading,
  optional pre-activation frozen validation (`validate_before_activate`, default
  `false`), and atomic publication. Repeated successful Optimize returns the
  existing result without rebuilding. Sealed input and the same Bulk Build job
  are retained for transient retries; terminal preparation errors require a
  fresh case.
- **Shutdown**: Cancels at operation checkpoints and waits for admitted work
  before dropping the index (unless `--preserve-index true`); socket timeouts do
  not release exclusive access.

### Configuration and defaults

`reset` requires `refinement_rounds` (`0..=5`, core default `4`) and
`refinement_memory_bytes` (positive; configures `BulkWorkerOptions::memory_bytes`:
ample budgets such as `>= ~4 GiB` on Cohere 1M use zero-disk resident mode,
while smaller budgets down to `512 MiB` spill bounded Coarse Shards to disk).
Optional capacity overrides (`min_leaf_partition_entries`,
`max_leaf_partition_entries`, `min_internal_partition_entries`,
`max_internal_partition_entries`) default to `IndexConfig` defaults; lowering a
maximum below twice its minimum requires lowering that minimum explicitly.

Construction uses a training sample cap of `1,024`, `1 GiB` tree memory, `64 GiB`
scratch ceiling, and `IndexConfig` graph defaults (`M = 16`,
`ef_construction = 200`, `seed = 7`). Search uses `PartitionLocalHnsw` with
`ef_search = 64` and `DEFAULT_LEAF_BEAM_SIZE = 384` unless overridden, with
engine-owned exact-rerank sizing for `k`.

## Running

```sh
cargo build --release -p ktann-benchmarks --bin ktann-vdbbench-bridge
target/release/ktann-vdbbench-bridge --backend rocksdb \
  --socket /tmp/ktann-bench.sock --database /tmp/ktann-bench-db \
  --report /tmp/ktann-bridge.json
```

Use a fresh bridge and dedicated backend location per case (for FoundationDB,
build with `--all-features` and pass the Backend Namespace as `--database`).
The bridge creates a temporary workspace (`TMPDIR`) and cleans it on normal exit;
startup never unlinks a preexisting socket.

From the VectorDBBench checkout:

```sh
vectordbbench ktann --socket-path /tmp/ktann-bench.sock \
  --dataset-identity cohere-1m --case-type Performance768D1M \
  --load-concurrency 1 --insert-batch-size 50 --k 100 \
  --refinement-rounds 2 --refinement-memory-bytes 34359738368
```

For an official 1% matching label workload, start a fresh bridge and run:

```sh
vectordbbench ktann --socket-path /tmp/ktann-bench.sock \
  --dataset-identity cohere-1m-labels --case-type LabelFilterPerformanceCase \
  --dataset-with-size-type 'Medium Cohere (768dim, 1M)' \
  --label-percentage 0.01 --load-concurrency 1 --insert-batch-size 50 --k 100 \
  --refinement-rounds 2 --refinement-memory-bytes 12884901888
```

This queries `labels == "label_1p"` against `neighbors_labels_label_1p.parquet`
with labels from `scalar_labels.parquet`. The bridge accepts `--routing-experiment
JSON` ([routing experiments](routing-experiments.md)) at startup.

### Reusing a frozen index

`--partition-cache-bytes N` overrides the Runtime's `PartitionCache` budget
(RocksDB still gives one eighth of it to the row cache), for measuring serving
with a cache smaller than the working set.

Start the bridge with `--preserve-index true` so shutdown closes `Runtime`
without dropping the Logical Index. Restart with the same database path and
routing configuration, then send operation `resume` with `dataset`, `records`,
and `leaf_beam` to open the published `vdbbench` index without rebuilding. A
running bridge accepts only one `reset` or `resume`.

On FoundationDB, warm the storage servers' page cache before timing a session
that follows a Bulk Build or a cluster restart. Run one full pass over the
query set, or wait until storage disk reads fall to about zero. Until the
cache is warm, searches with a `PartitionCache` smaller than the working set
are bound by random disk reads. They can take seconds and fail with `Backend`
(`1007 transaction_too_old`) when the snapshot outlives FoundationDB's
read window. On the local redwood setup with 8c32g offload disks, warming took
4–7 minutes ([#308](https://github.com/Lloyd-Pottiger/ktann/issues/308)).

## Private wire protocol

The private Unix-socket protocol is unversioned (update client and bridge
together). Frames use a big-endian `u32` length, an `8 MiB` frame limit, and at
most `128` concurrent connections:

- **Control/search**: JSON payloads. `reset` carries `with_scalar_labels`
  (default `false`, selecting `id: I64` vs adding non-null `labels: String`),
  `refinement_rounds`, `refinement_memory_bytes`, and optional capacity
  overrides. Search carries `filter: null` (or omitted),
  `{"type":"num_ge","value":123}` (field `0`), or
  `{"type":"str_equal","value":"label_1p"}` (field `1`); each request supplies
  its complete predicate.
- **Binary inserts** (JSON inserts are rejected): prefix `KTI`, big-endian `u32`
  count and dimension, little-endian `i64` IDs and row-major `f32` values (`<= 50`
  records/batch), plus a mandatory trailing presence byte (`0` = no labels, `1`
  followed by one big-endian `u16` byte length + UTF-8 bytes `<= 1,024` per
  record). Malformed UTF-8, truncation, and trailing bytes fail before import.

## Measurements and tests

Canonical insert time measures input capture; Optimize time includes Bulk Build,
refinement, and router preparation (broken out in companion reports as
`phases.input_staging_seconds`, `phases.optimize_seconds`, `plan_seconds`,
`ingest_seconds`, `construct_seconds`, `emit_seconds`, `prepare_load_seconds`,
`validate_publish_cleanup_seconds`, `in_memory_mode`, scratch bytes, counts,
and `ready_peak_rss_bytes`). Compare identical datasets, settings, and backend
budgets; do not compare receipt-only insert time with online committed
throughput.

Run Python process tests against the matching bridge binary:

```sh
export KTANN_BRIDGE_BIN=/path/to/ktann/target/release/ktann-vdbbench-bridge
python -m unittest discover -s tests -p 'test_ktann_bridge.py' -v
KTANN_TEST_BACKEND=foundationdb python -m unittest discover \
  -s tests -p 'test_ktann_bridge.py' -v
```
