# Routing Experiments

This guide covers controlled frozen-layout routing sweeps. For main benchmark
profiles and report comparison rules, see the [benchmark guide](README.md).

## Frozen-layout routing experiments

`ktann-bench run --routing-experiment JSON` holds the dataset and leaf layout
fixed across query comparisons while using production Bulk Build (including
intra-shard balanced Lloyd refinement). Indexes built by these runs still support
online writes after publication; the frozen workload is an experimental control.

Supported on `large` and `xlarge` quality scenarios and `quality-routing-smoke`. JSON rejects
unknown fields and records every resolved setting in the report:

```sh
cargo build --release -p ktann-benchmarks --bin ktann-bench
mkdir -p /tmp/ktann-routing
B=target/release/ktann-bench
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"sample_items":1024}' \
  --rocksdb-path /tmp/ktann-routing/routing-fixture \
  --leaf-beam-size 4 --refinement-rounds 0 \
  --output /tmp/ktann-routing/routing-beam4.json
$B run --backend rocksdb --profile smoke --scenario quality-routing-smoke \
  --routing-experiment '{"sample_items":1024}' \
  --rocksdb-path /tmp/ktann-routing/routing-fixture --reuse-index true \
  --leaf-beam-size 8 --refinement-rounds 0 \
  --output /tmp/ktann-routing/routing-beam8.json
$B summarize-routing --inputs /tmp/ktann-routing/routing-beam4.json,/tmp/ktann-routing/routing-beam8.json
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
| `routing_working_bytes` | `536870912` | Per-operation routing memory admission |
| `sample_items` | `1024` | Construction training sample size |
| `build_memory_bytes` | `1073741824` | Per-worker Bulk Build memory budget |
| `build_scratch_bytes` | `68719476736` | Bulk Build workspace disk-scratch ceiling |

### Measurement semantics

Reports record construction phases, process peak RSS, topology, and query
latency/QPS/CPU. Routing counters record exact internal routing distances.
Untimed `quality_diagnostics` run after all timed snapshots and record per-query
true-neighbor leaf coverage, rerank candidate coverage, final recall, and
`truth_leaves`. `summarize-routing` emits TSV rows for matched recall
comparisons (without automatically declaring a winner).
