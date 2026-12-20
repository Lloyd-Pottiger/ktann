# VectorDBBench Bridge

`ktann-vdbbench-bridge` (`benchmarks/src/bridge.rs` and
`benchmarks/src/bridge/bulk.rs`) owns one `Runtime`, backend, and Logical Index
across VectorDBBench's loader, optimizer, and search workers. The Python adapter
and process tests live in KTANN's
[VectorDBBench fork](https://github.com/Lloyd-Pottiger/VectorDBBench).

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

Both RocksDB and FoundationDB keep the Runtime's full `PartitionCache`
allocation (RocksDB's native row cache is incompatible with `DeleteRange` and
is left disabled; its block cache remains independent).

## Lifecycle and controls

- **Insert**: Requests capture bounded batches into the bridge's in-memory buffer,
  spilling sequentially to an un-fsynced local `records.bin` file only when the
  captured bytes exceed half of `refinement_memory_bytes`. A successful insert
  acknowledges capture, not per-batch durability or publication. Duplicate IDs
  are detected globally during Optimize; unknown inserts must not be replayed
  automatically.
- **Optimize**: Checks expected record count, seals the captured record stream,
  reserves the Bulk Build via `Runtime::start_bulk_build`, and runs sharded leaf
  construction with intra-shard balanced Lloyd refinement before direct
  serving KV emission, pipelined multi-lane loading, and atomic publication.
  Repeated successful Optimize returns the existing result without rebuilding.
  Captured input and the same Bulk Build job are retained for transient retries;
  terminal preparation errors require a fresh case.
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

Construction uses a training sample cap of `1,024`, worker memory budget from
`refinement_memory_bytes`, and a `64 GiB` scratch ceiling. Search uses exact
internal routing with `DEFAULT_LEAF_BEAM_SIZE = 196` unless overridden, with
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
JSON` ([routing experiments](routing-experiments.md)) and `--vector-precision
f32|f16` (default `f32`) at startup.

### Reusing a frozen index

`--partition-cache-bytes N` overrides the Runtime's `PartitionCache` budget for
measuring serving with a cache smaller than the working set.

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
read window. Warming duration depends on storage throughput and dataset size,
typically taking several minutes on multi-core SSD/NVMe clusters.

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

## Cohere 1M results (RocksDB)

Embedded RocksDB on 8-vCPU / 16 GiB Xeon (`VectorDBBench`, `k=100`,
`leaf_beam=196`, `refinement_rounds=2`, `PartitionCache=3.91 GiB`, `c=1..80`;
default `F32` vs opt-in `F16`, which emits ~1.66–1.68 GiB to RocksDB):

| Case | Precision | Peak QPS (conc) | Recall@100 | Load: Insert / Opt (s) | Peak-conc p50 / p95 / p99 (ms) | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unfiltered (`Performance768D1M`) | `F32` | 2,279.37 (c=10) | 0.9548 | 86.89 / 54.00 | 4.06 / 6.88 / 8.65 | 7.43 GiB |
| Unfiltered (`Performance768D1M`) | `F16` | **2,325.66** (c=10) | 0.9546 | 86.91 / 31.16 | 3.98 / 6.75 / 8.53 | 7.42 GiB |
| `id >= 10000` (99% match, `1P`) | `F32` | 1,930.13 (c=30) | 0.9548 | 87.53 / 42.18 | 15.12 / 21.86 / 25.96 | 7.62 GiB |
| `id >= 10000` (99% match, `1P`) | `F16` | **2,146.92** (c=10) | 0.9546 | 84.94 / 35.57 | 4.33 / 7.22 / 8.95 | 7.47 GiB |
| `id >= 990000` (1% match, `99P`) | `F32` | 1,561.05 (c=20) | 0.9518 | 85.00 / 38.69 | 12.50 / 17.22 / 19.91 | 7.65 GiB |
| `id >= 990000` (1% match, `99P`) | `F16` | **1,596.30** (c=10) | 0.9557 | 84.30 / 45.21 | 5.88 / 9.20 / 11.08 | 7.48 GiB |
| `labels == "label_1p"` (1% match) | `F32` | 1,332.17 (c=10) | 0.9576 | 80.97 / 39.13 | 7.07 / 10.79 / 13.09 | 7.36 GiB |
| `labels == "label_1p"` (1% match) | `F16` | **1,358.99** (c=20) | 0.9538 | 86.00 / 45.21 | 14.44 / 19.07 / 21.73 | 7.50 GiB |
| `labels == "label_50p"` (50% match) | `F32` | **1,530.47** (c=20) | 0.9589 | 81.30 / 35.74 | 12.75 / 17.62 / 20.46 | 7.68 GiB |
| `labels == "label_50p"` (50% match) | `F16` | 1,525.60 (c=20) | 0.9594 | 91.43 / 56.66 | 12.78 / 17.76 / 20.59 | 7.56 GiB |

On 1M vectors with a 3.91 GiB `PartitionCache`, `F32` vectors (~3.07 GiB)
already fit in memory, so `F16` delivers modest warm QPS gains while nearly
halving persisted vector bytes and doubling `Record` cache capacity (with larger
I/O and hit-rate gains under tighter cache budgets, larger datasets, or
distributed FoundationDB).

Compared with Milvus 2.6.27 Standalone (8-vCPU / 32 GiB Xeon, single segment,
2026-12-13):

| Metric | KTANN (`F32`) | KTANN (`F16`) | Milvus `HNSW_SQ` (`SQ4U+FP16`) | Milvus `IVF_RABITQ` |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered QPS @ Recall@100 | 2,279.4 @ 0.9548 | **2,325.7** @ 0.9546 | 2,015.8 @ 0.9549 | 1,022.1 @ 0.9510 (`p192`) |
| `int1p` QPS @ Recall@100 | 1,930.1 @ 0.9548 | **2,146.9** @ 0.9546 | 1,910.1 @ 0.9542 | 806.7 @ 0.9689 (`p256`) |
| `int99p` QPS @ Recall@100 | 1,561.0 @ 0.9518 | 1,596.3 @ 0.9557 | **1,797.8** @ 0.9976 | 1,137.4 @ 0.7351 (`p256`) |
| `label1p` QPS @ Recall@100 | 1,332.2 @ 0.9576 | 1,359.0 @ 0.9538 | **1,363.7** @ 0.9976 | — |
| Load (Insert + Optimize) | 120–141 s | **118–148 s** | 1,020.8 s | 849.3 s |
| Peak / Serving RSS | 7.4–7.7 GiB / 3.91 GiB cache | **7.4–7.6 GiB** / 3.91 GiB cache | 11.25 / **2.54 GiB** | 13.16 / 3.76 GiB |

Why KTANN pulls ahead on Cohere 1M:

- **Sequential access over a memory-bound path:** vector search is primarily
  memory-bound, so even though KTANN executes more arithmetic than HNSW, wide
  internal partitions (`i8`/`u4` tiled SIMD) and leaf partitions (center-relative
  1/2-bit RaBitQ FastScan with error bounds) are scanned sequentially rather than
  following HNSW's random graph hops, keeping hot partitions, vectors (`F32` or
  compact `F16`), and norms in `PartitionCache` before exact `f64` reranking.
- **No graph build or segment merge (7–8.6x faster load):** sharded K-means Bulk
  Build emits RocksDB SSTs directly instead of building an HNSW graph or merging
  multi-segment indexes.
- **Single-process execution:** embedded RocksDB serves reads directly with
  inline block-cache probing, without Standalone RPC or service-layer overhead.
- **Filter-aware traversal:** exact columnar Leaf Entry filtering refills an
  effective-leaf beam instead of exhausting a fixed `nprobe` budget (keeping
  `int99p` recall at `0.9518–0.9557` vs `IVF_RABITQ`'s `0.7351`).
- **Even wider gap under continuous updates:** KTANN updates records and leaf
  membership atomically in place and maintains partition balance via incremental
  splits and merges, without sealed-segment immutability, multi-segment search
  fan-out, or HNSW rebuilds/compaction.

## Measurements and tests

Canonical insert time measures input capture; Optimize time includes Bulk Build
and intra-shard refinement (broken out in companion reports as
`phases.input_staging_seconds`, `phases.optimize_seconds`, `snapshot_seconds`,
`plan_seconds`, `ingest_seconds`, `construct_seconds`, `emit_seconds`,
`prepare_load_seconds`, `publish_seconds`, `in_memory_mode`, scratch bytes,
counts, and `ready_peak_rss_bytes`). Compare identical datasets, settings, and
backend budgets; do not compare receipt-only insert time with online committed
throughput.

Run Python process tests against the matching bridge binary:

```sh
export KTANN_BRIDGE_BIN=/path/to/ktann/target/release/ktann-vdbbench-bridge
python -m unittest discover -s tests -p 'test_ktann_bridge.py' -v
KTANN_TEST_BACKEND=foundationdb python -m unittest discover \
  -s tests -p 'test_ktann_bridge.py' -v
```
