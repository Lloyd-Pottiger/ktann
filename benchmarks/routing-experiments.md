# Routing Experiments, Mutable Graphs, and Micro-Diagnostics

This guide covers controlled frozen-layout routing sweeps, multi-round mutable
graph lifecycle measurements, and targeted `--ignored` CPU/scheduling
diagnostics. For main benchmark profiles and report comparison rules, see the
[benchmark guide](README.md).

## Frozen-layout routing experiments

`ktann-bench run --routing-experiment JSON` holds the dataset and leaf layout
fixed across query comparisons while using production Bulk Build (including
Stage 3 intra-shard refinement before graph construction). Graph indexes built by
these runs still support online writes after publication; the frozen workload is
an experimental control.

Supported on `large` quality scenarios and `quality-routing-smoke`. JSON rejects
unknown fields and records every resolved setting in the report:

```sh
cargo build --release -p ktann-benchmarks --bin ktann-bench
mkdir -p .benchmark-data/results
B=target/release/ktann-bench
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"mode":"exact","m":16,"ef_construction":200,"graph_seed":7,"ef_search":64}' \
  --rocksdb-path .benchmark-data/results/routing-fixture \
  --leaf-beam-size 4 --refinement-rounds 0 \
  --output .benchmark-data/results/routing-exact.json
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"mode":"partition-local-hnsw","m":16,"ef_construction":200,"graph_seed":7,"ef_search":64}' \
  --rocksdb-path .benchmark-data/results/routing-fixture --reuse-index true \
  --leaf-beam-size 4 --refinement-rounds 0 \
  --output .benchmark-data/results/routing-local.json
$B summarize-routing --inputs .benchmark-data/results/routing-exact.json,.benchmark-data/results/routing-local.json
```

Use a **new** fixture directory per construction configuration; `--reuse-index
true` validates base-vector identity, capacities, graph parameters/seed,
refinement, and sample size, while allowing independent `--query-offset` /
`--query-vectors`, cache capacities, concurrency, and beam sweeps. Compare
`routing_setup.leaf_layout_sha256` (supports one Tree Key and up to `262,144`
allocated Header slots) to verify identical leaf layouts across runs.

| Field | Default | Meaning |
| --- | ---: | --- |
| `mode` | `exact` | Explicit routing policy (`exact` or `partition-local-hnsw`) |
| `m`, `ef_construction` | `16`, `200` | Persisted graph construction parameters |
| `graph_seed` | `0` | `u64` little-endian into first 8 of 32 seed bytes |
| `ef_search` | `200` | Requested HNSW expansion; effective per-parent values are recorded |
| `routing_working_bytes` | `268435456` | Per-operation routing memory admission |
| `sample_items` | `1024` | Construction training sample size |
| `build_memory_bytes` | `1073741824` | Per-worker Bulk Build memory budget |
| `build_scratch_bytes` | `68719476736` | Bulk Build workspace disk-scratch ceiling |
| `validate_before_activate` | `false` | Enables pre-activation frozen backend validation |

### Measurement semantics

Reports record construction phases, per-graph build/encode wall durations,
native graph build peaks, encoded payload bytes, process peak RSS, topology, and
query latency/QPS/CPU. Routing counters separate distances, graph expansions,
per-level parent visits (`33+` aggregates levels above 32), tree-beam merge
candidates, restore counts, encoded miss bytes, and decoded body bytes.
Untimed `quality_diagnostics` run after all timed snapshots and record per-query
true-neighbor leaf coverage, RaBitQ candidate coverage, rerank coverage, final
recall, and `truth_leaves`. `summarize-routing` emits TSV rows for matched
recall comparisons (without automatically declaring a winner).

## Local-graph update history (`ktann-mutable-graph`)

`ktann-mutable-graph` exercises ordinary online writes and real background
split/merge maintenance on a bounded prefix of `sift-1m` or `cohere-1m`:

```sh
KTANN_BENCH_DATASET_CACHE=/Users/lloyd/projects/ktann/.benchmark-data/vectordb_bench/dataset \
  cargo run --release -p ktann-benchmarks --bin ktann-mutable-graph -- \
  sift-1m .benchmark-data/results/mutable-sift-65536 65536 8
```

The output directory must be new. Defaults are `65,536` records and `8` rounds,
with optional trailing `INTERNAL_MIN:MAX` (default `64:2048`, e.g. `64:4096`).
Internal partitions persist local graphs only at `GRAPH_MIN_NODES` (1,024)
children or more.
Each round rotates update/delete windows, updates 10% from reserved rows,
deletes 10%, settles maintenance, reinserts that count with fresh IDs, and
settles again. One hundred held-out queries (`offset 100`) run at the first
beam in `8/16/32/64/128/256` that reaches `>= 92%` mean recall@100 on a 50-query
calibration window (`offset 0`), keeping the exact-rerank pool fixed at `125`.

`report.json` records initial, per-round, and fresh-rebuild recall@100 against
exact ground truth, latency/CPU/RSS, uncached topology/graph verification,
attempted logical mutation bytes/commits/conflicts, maintenance steps, and
mutation throughput.

## Targeted micro-diagnostics

Run these `--ignored` tests on an otherwise idle host to isolate specific CPU or
executor costs:

- **Local graph CPU and scratch**:
  `cargo test --release -p ktann --lib local_routing_performance -- --ignored --nocapture`
  Constructs deterministic local graphs at 512, 4,096, and 16,384 nodes (128D
  and 768D) and reports timed search rounds, workspace bytes, and result
  digests without backend IO.
- **Candidate membership**:
  `cargo test --release -p ktann --all-features --lib candidate_membership_performance -- --ignored --nocapture`
  Benchmarks collection/validation of 32,768 unique IDs across 64 rounds outside
  scoring, routing, and backend IO.
- **Search executor scheduling**:
  `cargo test --release -p ktann --test search_scheduling -- --ignored --nocapture`
  Runs cold/warm latency, sequential throughput, and a 1 ms timer check on a
  1-worker multi-thread Tokio runtime (maintenance disabled) for 32x8D and
  4096x768D leaves.
