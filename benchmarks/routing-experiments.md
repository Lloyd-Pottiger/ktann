# Routing Experiments and Mutable Trees

This guide covers controlled frozen-layout routing sweeps and multi-round
mutable tree lifecycle measurements. For main benchmark profiles and report
comparison rules, see the [benchmark guide](README.md).

## Frozen-layout routing experiments

`ktann-bench run --routing-experiment JSON` holds the dataset and leaf layout
fixed across query comparisons while using production Bulk Build (including
Stage 3 intra-shard refinement). Indexes built by these runs still support
online writes after publication; the frozen workload is an experimental control.

Supported on `large` quality scenarios and `quality-routing-smoke`. JSON rejects
unknown fields and records every resolved setting in the report:

```sh
cargo build --release -p ktann-benchmarks --bin ktann-bench
mkdir -p .benchmark-data/results
B=target/release/ktann-bench
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"sample_items":1024}' \
  --rocksdb-path .benchmark-data/results/routing-fixture \
  --leaf-beam-size 4 --refinement-rounds 0 \
  --output .benchmark-data/results/routing-beam4.json
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"sample_items":1024}' \
  --rocksdb-path .benchmark-data/results/routing-fixture --reuse-index true \
  --leaf-beam-size 8 --refinement-rounds 0 \
  --output .benchmark-data/results/routing-beam8.json
$B summarize-routing --inputs .benchmark-data/results/routing-beam4.json,.benchmark-data/results/routing-beam8.json
```

Use a **new** fixture directory per construction configuration; `--reuse-index
true` validates base-vector identity, capacities, refinement, and sample size,
while allowing independent `--query-offset` / `--query-vectors`, cache
capacities, concurrency, and beam sweeps. Compare
`routing_setup.leaf_layout_sha256` (supports one Tree Key and up to `262,144`
reachable partitions, independent of Partition Key gaps) to verify identical
leaf layouts across runs.

| Field | Default | Meaning |
| --- | ---: | --- |
| `routing_working_bytes` | `268435456` | Per-operation routing memory admission |
| `sample_items` | `1024` | Construction training sample size |
| `build_memory_bytes` | `1073741824` | Per-worker Bulk Build memory budget |
| `build_scratch_bytes` | `68719476736` | Bulk Build workspace disk-scratch ceiling |

### Measurement semantics

Reports record construction phases, process peak RSS, topology, and query
latency/QPS/CPU. Routing counters record distances, per-level parent visits
(`33+` aggregates levels above 32), tree-beam merge candidates, and per-parent
compute/merge timing. Untimed `quality_diagnostics` run after all timed
snapshots and record per-query true-neighbor leaf coverage, RaBitQ candidate
coverage, rerank coverage, final recall, and `truth_leaves`.
`summarize-routing` emits TSV rows for matched recall comparisons (without
automatically declaring a winner).

## Mutable-tree update history (`ktann-mutable-graph`)

`ktann-mutable-graph` exercises ordinary online writes and real background
split/merge maintenance on a bounded prefix of `sift-1m` or `cohere-1m`:

```sh
KTANN_BENCH_DATASET_CACHE=/Users/lloyd/projects/ktann/.benchmark-data/vectordb_bench/dataset \
  cargo run --release -p ktann-benchmarks --bin ktann-mutable-graph -- \
  sift-1m .benchmark-data/results/mutable-sift-65536 65536 8
```

The output directory must be new. Defaults are `65,536` records and `8` rounds,
with optional trailing `INTERNAL_MIN:MAX` (default `64:2048`, e.g. `64:4096`).
Each round rotates update/delete windows, updates 10% from reserved rows,
deletes 10%, settles maintenance, reinserts that count with fresh IDs, and
settles again. One hundred held-out queries (`offset 100`) run at the first
beam in `8/16/32/64/128/256` that reaches `>= 92%` mean recall@100 on a 50-query
calibration window (`offset 0`), keeping the exact-rerank pool fixed at `125`.

`report.json` records initial, per-round, and fresh-rebuild recall@100 against
exact ground truth, latency/CPU/RSS, uncached topology verification, attempted
logical mutation bytes/commits/conflicts, maintenance steps, and mutation
throughput.
