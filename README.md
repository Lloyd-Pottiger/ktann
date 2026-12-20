# KTANN

KTANN (**K-means Tree Approximate Nearest Neighbor**) is an embeddable Rust
library for approximate nearest-neighbor search with typed metadata filtering
and transactional updates. It keeps vectors and index membership in sync under
continuous online writes, targeting distributed transactional KV storage at scale
alongside embedded and in-memory adapters.

**Status:** `v0.1.0` early preview ([CHANGELOG.md](CHANGELOG.md)). APIs and
persistent formats are pre-1.0 and may change without backward compatibility
across `0.x` releases.

## Quick start

Run the examples with the latest stable Rust toolchain:

```sh
cargo run --example basic
cargo run --example filtered_search
cargo run --example bulk_build
cargo run -p ktann-rocksdb --example persistent_index
```

Core usage (from [examples/basic.rs](examples/basic.rs)):

```rust
let runtime = Runtime::new(MemoryBackend::new(), RuntimeConfig::default())?;
let index = runtime
    .create_index("vectors", IndexConfig::new(3, Metric::L2)?)
    .await?;

index
    .insert(Record::new(
        Bytes::from_static(b"first"),
        vec![1.0, 0.0, 0.0],
        vec![],
    )?)
    .await?;

let result = index
    .search(SearchRequest::new(vec![1.0, 0.0, 0.0], 1)?)
    .await?;
```

To embed KTANN `v0.1.0`, depend on `ktann` and a storage adapter:

```toml
[dependencies]
ktann = { git = "https://github.com/Lloyd-Pottiger/ktann", tag = "v0.1.0" }
ktann-rocksdb = { git = "https://github.com/Lloyd-Pottiger/ktann", tag = "v0.1.0" }
```

See the [API guide](docs/design/api.md) for schemas, filters, mutations, and
search options, and [Bulk Build](docs/design/bulk-build.md) for loading initial
datasets.

## Capabilities

- **Transactional consistency:** Every Foreground Mutation commits the vector,
  metadata, and leaf membership atomically; each search runs read-only over one
  consistent snapshot.
- **Continuous online updates:** Insert, upsert, delete, and atomic batches run
  on live indexes while background splits and merges keep every committed state
  searchable.
- **Typed SQL filtering and sharding:** Combine vector similarity with SQL
  `WHERE` predicates. **Tree Keys** route queries directly to tenant or
  collection trees, and exact predicates filter columnar **Leaf Entries** before
  candidate selection.
- **Partitioned SIMD search without a graph:** Wide internal partitions
  (`i8`/`u4` SIMD) and compact 1/2-bit RaBitQ leaves screen candidates before
  exact `f64` reranking (L2, cosine, inner product), accelerated by a
  runtime-owned **Partition Cache**.
- **Pluggable transactional KV storage:** FoundationDB, RocksDB, and Memory
  adapters share one logical transaction contract and index API.
- **Restartable Bulk Build:** Builds indexes from finite record streams with
  digest verification and atomic publication, spilling to local scratch or
  running deterministic stage primitives across external workers.

## Architecture

Your application embeds KTANN through `Runtime` and `Index` and owns backend
lifecycle. Search, Foreground Mutations, Structure Maintenance, and Bulk Build
all share the transactional KV contract.

![KTANN architecture: search, foreground mutations, structure maintenance, and Bulk Build share a transactional storage contract backed by Memory, RocksDB, or FoundationDB.](docs/images/architecture.svg)

Queries never mutate index state, while Structure Maintenance recovers pending
splits and merges from advisory hints across restarts. See the
[architecture overview](docs/design/overview.md) and
[runtime design](docs/design/runtime-operations.md).

## How indexing works

Each Logical Index is a Sharded Forest of centroid-routing trees separated by
optional **Tree Keys**. Internal partitions route by child centroids; leaves
hold **Leaf Entries** (Vector Record references, non-Tree-Key filter fields, and
RaBitQ codes) pointing to the underlying **Vector Records**.

![KTANN K-means tree: internal partitions route by child centroids to leaf partitions, whose entries identify Vector Records.](docs/images/k-means-tree.svg)

Combining [C-SPANN](https://www.cockroachlabs.com/blog/cspann-real-time-indexing-billions-vectors/)-style
partitioned trees with the broader centroid exploration of
[SPANN](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/11/SPANN_finalversion1.pdf)
and [SPFresh](https://arxiv.org/html/2410.14452v1), KTANN uses wide internal
partitions ([index configuration](docs/design/api.md#41-index-configuration)) so
the tree stays the sole storage and maintenance unit. Search is bounded and
approximate, with exact `f64` reranking and explicit `SearchBudgets` exhaustion
reporting ([search design](docs/design/search.md)).

## Storage backends

| Backend | Use | Setup |
| --- | --- | --- |
| [FoundationDB](ktann-foundationdb/README.md) | Distributed transactional storage (primary large-scale target) | FoundationDB 7.3 client library and a running cluster |
| [RocksDB](ktann-rocksdb/README.md) | Embedded single-node storage for smaller datasets | C++ toolchain and Clang/libclang for builds |
| [Memory](ktann-memory/README.md) | Ephemeral indexes and local development | No external service; data is lost on restart |

Shut down the KTANN runtime before the backend. Physical index data is not
portable between backends.

## Project goals

- **Day-0 distributed scale:** Target billion- to ten-billion-vector datasets on
  distributed transactional KV storage (FoundationDB) with continuous online
  updates and concurrent multi-node readers and writers—no temporary or
  single-node-first designs.
- **Scoped embedded & ephemeral adapters:** Pursue extreme single-node
  performance on RocksDB within small-to-medium dataset scope, and keep Memory
  for ephemeral/local use, sharing one logical contract and core algorithms.
- **Coordinator-free scale-out:** Run Bulk Build as deterministic stage
  primitives (local memory-bounded driver with scratch spill, or external
  distributed engines without an embedded scheduler) and online Demand-Driven
  Maintenance through short atomic transactions and advisory hints without a
  durable queue, leader, or lease.
- **Read/write separation:** Keep queries strictly read-only over one snapshot
  so read capacity scales independently, subject to shared-storage contention.
- **Performance without accidental complexity:** Within required capabilities
  and correctness guarantees, prioritize faster Bulk Build, higher QPS, and
  lower latency at comparable recall while ensuring every non-trivial mechanism
  earns its keep. Engineering rules live in [AGENTS.md](AGENTS.md).

## Benchmarks

Cohere 1M (`768d`, `k=100`, `leaf_beam=196`, `PartitionCache=3.91 GiB`) on
embedded RocksDB (8-vCPU / 16 GiB Xeon) vs Milvus 2.6.27 Standalone (8-vCPU /
32 GiB Xeon, single segment, 2026-12-13):

| Metric | KTANN (`F32`) | KTANN (`F16`) | Milvus `HNSW_SQ` (`SQ4U+FP16`) | Milvus `IVF_RABITQ` |
| --- | ---: | ---: | ---: | ---: |
| Unfiltered QPS @ Recall@100 | 2,279.4 @ 0.9548 | **2,325.7** @ 0.9546 | 2,015.8 @ 0.9549 | 1,022.1 @ 0.9510 (`p192`) |
| `int1p` QPS @ Recall@100 | 1,930.1 @ 0.9548 | **2,146.9** @ 0.9546 | 1,910.1 @ 0.9542 | 806.7 @ 0.9689 (`p256`) |
| `int99p` QPS @ Recall@100 | 1,561.0 @ 0.9518 | 1,596.3 @ 0.9557 | **1,797.8** @ 0.9976 | 1,137.4 @ 0.7351 (`p256`) |
| `label1p` QPS @ Recall@100 | 1,332.2 @ 0.9576 | 1,359.0 @ 0.9538 | **1,363.7** @ 0.9976 | — |
| Load (Insert + Optimize) | 120–141 s | **118–148 s** | 1,020.8 s | 849.3 s |
| Peak / Serving RSS | 7.4–7.7 GiB / 3.91 GiB cache | **7.4–7.6 GiB** / 3.91 GiB cache | 11.25 / **2.54 GiB** | 13.16 / 3.76 GiB |

Sequential SIMD/RaBitQ partition scans avoid HNSW's random graph hops on a
memory-bound path, direct SST Bulk Build loads 7–8.6x faster without graph
construction or segment merges, and filter-aware traversal preserves recall
under selective predicates. See
[Cohere 1M results](benchmarks/vdbbench.md#cohere-1m-results-rocksdb) for full
`F32`/`F16` latency breakdowns and analysis, and the
[benchmark guide](benchmarks/README.md) for reproducible harnesses.

## Development and documentation

```sh
make verify      # Format, lint, and test without FoundationDB
make bench       # Run the RocksDB smoke benchmark
make help        # List targets, including FoundationDB checks
```

- [Documentation guide](docs/README.md) — module designs and ADRs
- [CONTEXT.md](CONTEXT.md) — canonical domain terminology and invariants
- [Benchmark guide](benchmarks/README.md) and [VectorDBBench bridge](benchmarks/vdbbench.md)

## License

[MIT](LICENSE).
