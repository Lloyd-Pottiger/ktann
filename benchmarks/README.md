# KTANN benchmarks

`ktann-bench` measures ANN quality and resource costs through the public
`Runtime` and `Index` APIs. It writes JSON reports for reproducible, same-host
comparisons. Results are empirical measurements, not an SLA.

## Choosing a benchmark

| Entry point | Evidence | When to run |
| --- | --- | --- |
| `ktann-bench run --profile smoke` | Runner, adapter, cache, routing, contention, and lifecycle functionality | CI and quick checks; timings are not performance baselines |
| `ktann-bench run --profile full` | Synthetic distribution/cache baselines, mixed read/write costs, and SIFTsmall online import lifecycle | Relevant query, storage, runtime, or maintenance changes on an idle host |
| `ktann-bench run --profile large` | Cohere 1M / SIFT1M recall versus query cost | Main evidence for ANN quality and routing decisions |
| `ktann-bench run --profile xlarge` | Cohere 10M streaming Bulk Build and recall versus query cost | Opt-in 10M-scale construction and serving evaluation |
| `ktann-bench run --profile diagnostic` | Fashion-MNIST high-dimensional queries and sustained admission saturation | On demand for relevant query or admission changes |
| [`ktann-vdbbench-bridge`](vdbbench.md) | Bulk Build phase costs and VectorDBBench query/filter workloads | Construction changes and external benchmark comparisons |

Frozen-layout routing sweeps are documented in
[Routing experiments](routing-experiments.md). Keep exact-rerank budgets fixed
when comparing partition sizing and routing.

Note on workload focus: `SIFTsmall` provides a quick real-data lifecycle signal,
`Fashion-MNIST` has only 20 queries in `diagnostic`, and mixed workloads toggle
one vector component of existing records to measure transaction costs rather than
sustained topology evolution: the 95/5 mix updates a different record each time,
while the hot 50/50 mix cycles through eight records to add write contention.

## Run

Build and run with optimizations enabled (each scenario runs in a fresh
subprocess to isolate metrics, `PartitionCache`, and peak RSS; `--scenario NAME`
runs one scenario and `--worker-threads N` sets Tokio worker threads):

```sh
cargo run --release -p ktann-benchmarks --bin ktann-bench -- \
  run --backend rocksdb --profile smoke --output rocksdb-smoke.json
```

| Profile | Scenarios | Purpose |
| --- | --- | --- |
| `smoke` (6) | `ann-warm-cache`, `quality-routing-smoke`, `ann-cache-disabled`, `mixed-search50-update50-hot`, `backend-admission-saturated`, `import-to-search-lifecycle` | Functional CI checks |
| `full` (7) | `ann-clustered`, `ann-skewed`, `ann-duplicates`, `ann-cache-disabled`, `mixed-search95-update5`, `mixed-search50-update50-hot`, `import-to-search-lifecycle` | Performance comparisons on an idle host |
| `large` (2) | `quality-cohere-1m`, `quality-sift-1m` | Recall vs search cost on supplied ground truth |
| `xlarge` (1) | `quality-cohere-10m` | Opt-in 10M streaming Bulk Build + recall curve |
| `diagnostic` (2) | `ann-fashion-mnist`, `backend-admission-saturated` | Opt-in high-dimensional / saturation diagnostics |

`diagnostic` is excluded from `full`; select one via `--scenario` or run both:

```sh
cargo run --release -p ktann-benchmarks --bin ktann-bench -- \
  run --backend rocksdb --profile diagnostic --scenario ann-fashion-mnist \
  --output .benchmark-data/results/fashion-mnist.json
```

### FoundationDB

FoundationDB requires a reachable cluster on a disk-backed storage engine, its
native client library, and `fdbcli` on `PATH` (set `FDB_CLUSTER_FILE` when
needed). `.github/scripts/setup-foundationdb.sh server` installs a single-process
`ssd-redwood-1` cluster. The runner records the server version and storage
engine via `fdbcli --exec status json`, rejects the `memory` engine (a full
store throttles every read and write to a standstill rather than failing), and
clears each worker's
process-unique Backend Namespace on exit (`blocking_resource_limit` applies only
to RocksDB):

```sh
cargo run --release -p ktann-benchmarks \
  --no-default-features --features foundationdb --bin ktann-bench -- \
  run --backend foundationdb --profile smoke --output foundationdb-smoke.json
```

### Large and xlarge datasets

Prepare the pinned files described in [datasets/README.md](datasets/README.md)
and set `KTANN_BENCH_DATASET_CACHE` (default `/tmp/vectordb_bench/dataset`):

```sh
cargo run --release -p ktann-benchmarks --bin ktann-bench -- \
  run --backend rocksdb --profile large --worker-threads 8 \
  --output rocksdb-large.json
```

For Cohere 10M (`--profile xlarge`, scenario `quality-cohere-10m`), base
Parquet shards stream directly into Bulk Build (`2 GiB` default worker memory,
`64 GiB` scratch ceiling, overridable via `--refinement-rounds` and
`--routing-experiment`) without loading the full 10M corpus into RAM. Use
`--rocksdb-path` to persist the built fixture and `--reuse-index true` to
re-measure queries across cache or beam settings (base shards are not required
on disk when reusing a full-corpus fixture):

```sh
cargo run --release -p ktann-benchmarks --bin ktann-bench -- \
  run --backend rocksdb --profile xlarge --scenario quality-cohere-10m \
  --refinement-rounds 2 --rocksdb-path /path/to/cohere-10m-fixture \
  --worker-threads 8 --output rocksdb-cohere-10m.json
```

Each curve uses `k=100`, 1,000 held-out queries, 1,000 warmups, 16 concurrent
clients, 10,000 measured operations per beam, 50-record import batches, and leaf
beams `1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 192, 256, 384`. Defaults use
library `IndexConfig` and `RuntimeConfig` settings (exact reranking uses KTANN's
engine-sized certified candidate pool derived from `k`; see
[Search](../docs/design/search.md#63-candidate-selection)). Workers assert an internal root over leaves (at least two
topology levels) and variation in recall and visited Leaf Entries. The
[large ANN workflow](../.github/workflows/large-ann-quality.yml) runs weekly on
GitHub Actions.

### Diagnostic options

- **Sizing & query windows**: `--write-beam-size N`, `--base-vectors N`,
  `--query-vectors N`, `--query-offset N`, `--min-leaf-partition-entries N`,
  `--max-leaf-partition-entries N`, `--min-internal-partition-entries N`, and
  `--max-internal-partition-entries N` (lowering a max below twice its min
  requires lowering that min too).
- **Concurrency, beams, & counts**: `--query-concurrency 1,4,16,4,1`,
  `--leaf-beam-size N`, `--measured-operations N`, and `--warmup-operations N`.
- **Caches & IO**: `--partition-cache-bytes N` (`0` disables `PartitionCache`,
  which caches decoded partition bodies, snapshot-validated canonical
  little-endian `f32`/`f16` `Arc<[u8]>` record vectors paired with exact `f64`
  norms, and immutable `LeafCenter`s, independently of RocksDB's block cache
  and FoundationDB's server cache); `--rocksdb-block-cache-bytes N`
  (default `8 MiB`). Process `physical_read_bytes` and `physical_write_bytes`
  come from OS accounting (excluding separate FoundationDB server processes and
  OS page-cache hits).
- **RocksDB fixtures**: `--rocksdb-path /absolute/new-dir` with one explicit
  `--scenario` persists a verified fixture; subsequent runs pass `--reuse-index
  true` (`construction: null`, checking dataset checksum, settings, and verified
  topology before queries).
- **Import lifecycle**: `--maintenance-workers N` (zero allowed) and
  `--import-batch-size N` apply to `large` and `import-to-search-lifecycle`.
  Online loads submit batches sequentially; see
  [the mutation contract](../docs/design/api.md).

## Measurements

Reports emit one tagged payload per scenario (`steady_state`, `lifecycle`, or
`quality_sweep`) covering throughput, p50/p95/p99 latency, Recall@k against
exact/ground-truth truth, `SearchBudgetUsage` and exhaustion, `PartitionCache`
hits, CPU, process peak RSS (whole-worker high-water mark), backend logical
reads/scans/bytes, transaction attempts, logical write amplification, admission
waits, and Fixup drain counts.

Steady-state timing excludes setup, import, oracle construction, warmup, and
warmup drain. Search Budget limits distinguish defaults, overrides, and effective
limits for `scanned_tree_keys` and `visited_partitions`; exact reranking is
engine-sized ([Search](../docs/design/search.md#63-candidate-selection)) and
reported observationally in `exact_rerank_candidates`.

- **`quality_sweep`**: Construction spans import through the first converged
  audit. Compare actual operating points at equal or better recall (excluding
  worker-wide peak RSS from per-beam comparisons).
- **Accepted outcomes**: `run` and `compare` refuse a report with an unexpected
  failure. Every search must succeed; writes may also end in `ContentionExhausted`
  or `CommitOutcomeUnknown`, but some must succeed. Only
  `backend-admission-saturated` may additionally reject operations at admission.
- **`backend-admission-saturated`**: Submits concurrent waves requiring `>= 100`
  accepted searches and writes with `25–75%` overall rejection.
- **`import-to-search-lifecycle`**: Measures continuous phases: `import`
  (all batches accepted) -> `immediate_search` -> `convergence` (Fixup Backlog
  drained and the first settled topology audit) -> `cache_reset` (reopen in new
  `Runtime`) -> `stable_cold_search` -> `stable_warm_search`.

## Compare

Compare baseline and candidate reports captured on the same otherwise idle host
with matching hardware, build flags, backend limits, scenario configuration, and
dataset checksum (`git_revision` appends `-dirty` when modified):

```sh
cargo run --release -p ktann-benchmarks --bin ktann-bench -- \
  compare --baseline baseline.json --candidate candidate.json \
  --output comparison.json
```

`compare` and `summarize-routing` need no Backend adapter; add
`--no-default-features` to build them without RocksDB or FoundationDB.

Default regression thresholds (overridable via
`--maximum-relative-regression`, `--maximum-recall-drop`, and
`--maximum-rejection-rate-increase`):

| Measure | Threshold |
| --- | --- |
| p95 latency (`>= 1 ms` abs), throughput, CPU, peak RSS, logical write amp | `> 20%` relative regression |
| Mean recall | `> 0.02` absolute drop |
| Overall admission rejection rate | `> 0.05` absolute increase |

Other compared costs use the same relative threshold. Because one split or a few
conflicts can multiply a small baseline, an increase must also reach a floor:
1 ms for durations, 32 for transactions, retries, Fixups, and cache installs,
1,024 for keys and mutations, 64 KiB for logical IO (both spread over the writes
for write amplification), or 0.01 for the cache miss ratio. A p95 needs 32
candidate samples, and a wait or commit series that recorded nothing counts as
zero. Failed operations, commits, and Fixup steps, exhausted Search Budgets, and
truncated searches have no floor. The minimum recall of any one query may drop by
one neighbor, and otherwise follows the mean recall threshold.

## Harness source layout

- `benchmarks/src/scenario.rs`: deterministic scenario matrix and validated configuration.
- `benchmarks/src/routing.rs`: frozen-layout routing experiment settings.
- `benchmarks/src/runner.rs`: dataset loading, measurement dispatch, and report assembly,
  split into `benchmarks/src/runner/construction.rs`, `benchmarks/src/runner/workload.rs`,
  `benchmarks/src/runner/lifecycle.rs`, and `benchmarks/src/runner/quality.rs`.
- `benchmarks/src/cli.rs` and `benchmarks/src/cli/suite.rs`: command dispatch, report
  comparison, and the `run` suite orchestrator with its isolated scenario workers.
- `benchmarks/src/bridge.rs` and `benchmarks/src/bridge/bulk.rs`: VectorDBBench Unix socket bridge.

Keep setup, warmup, timed execution, resource sampling, maintenance waits, and
verification in order so report comparability stays intact.
