# KTANN

KTANN (**K-means Tree Approximate Nearest Neighbor**) is an embeddable Rust
library that combines approximate nearest-neighbor search, typed metadata
filtering, and transactional updates. It keeps vectors and their index membership
in sync under continuous online writes, targeting distributed transactional KV
storage at scale alongside embedded and in-memory adapters.

**Status:** active development, with no stable release. Search, filtering, online
updates, resumable initial builds, and FoundationDB, RocksDB, and Memory adapters
are implemented. APIs and persistent formats may change without backward
compatibility. Product positioning and scalability goals are described under
[Project goals](#project-goals).

## Quick start

From a checkout, using the latest stable Rust toolchain:

```sh
cargo run --example basic
```

The [complete example](examples/basic.rs) creates an in-memory index, inserts a
three-dimensional vector, searches it, and shuts down the runtime. Its main
operations are:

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

To embed KTANN, use the `ktann` crate and a storage adapter from this checkout as
path dependencies. Start with the [FoundationDB](ktann-foundationdb/README.md),
[RocksDB](ktann-rocksdb/README.md), or [Memory](ktann-memory/README.md) adapter
guide, then see the [API guide](docs/design/api.md) for schemas, filters,
updates, and search options. For initial datasets, see
[Bulk Build](docs/design/bulk-build.md).

## Capabilities

- **Keep search current with your data.** A mutation commits the vector, metadata,
  and index membership together. Each query reads a consistent snapshot, including
  filtering and reranking, so it does not observe partially applied updates.
- **Update continuously without rebuilding the index.** Insert, upsert, delete,
  and atomic batches work on a live index. Background splits and merges adapt its
  structure while keeping every committed state searchable.
- **Search within the data that matters.** Combine vector similarity with typed
  metadata predicates using SQL `WHERE` semantics. Route directly to trees via
  **Tree Keys** and evaluate exact filters over columnar **Leaf Entries** before
  candidate selection. Filtered traversal fills an effective-leaf beam per tree
  while unfiltered searches use level-scaled beam traversal.
- **Combine partitioned storage with quantized SIMD routing.** Wide internal
  partitions score quantized `i8`/`u4` child centroids directly via tiled SIMD
  without maintaining any persisted or resident graph. Compact dimension-adaptive
  1/2-bit RaBitQ codes, relative to a per-leaf center, screen leaf candidates
  with probabilistic error bounds before exact `f64` reranking over original
  vectors, backed by a runtime-owned **Partition Cache**. L2, cosine, and
  inner-product metrics are supported.
- **Choose storage to fit the deployment.** Use FoundationDB for distributed
  transactional storage, RocksDB for embedded persistence on smaller datasets,
  or Memory for ephemeral indexes, through the same index API and logical
  transaction contract.
- **Load existing datasets with restartable builds.** Bulk Build constructs an index
  directly from source-agnostic record streams, verifies exact-membership and
  tree-closure digests, and publishes the index atomically. Local builds run zero-disk
  when resident or spill to private local scratch, and distributed engines re-run only
  lost deterministic units.

## Architecture

Your application embeds KTANN through `Runtime` and `Index` and owns backend
initialization. Search, Foreground Mutations, Structure Maintenance, and Bulk
Build share the storage contract and use the selected backend.

![KTANN architecture: search, foreground mutations, structure maintenance, and Bulk Build share a transactional storage contract backed by Memory, RocksDB, or FoundationDB.](docs/images/architecture.svg)

Records and index entries live in the same transactional backend. Foreground
writes update them atomically; background maintenance splits and merges partitions
without making committed data unsearchable. Queries run strictly read-only over
one consistent snapshot while pending maintenance recovers from persistent
advisory hints across restarts. Bulk Build loads a hidden `Building` Logical
Index directly from finite record streams, verifies internal conservation
digests, and atomically publishes it as `Active`.

See the [architecture overview](docs/design/overview.md) for component ownership
and the [runtime design](docs/design/runtime-operations.md) for execution and
resource boundaries.

## How indexing works

KTANN organizes vectors in centroid-routing trees. Optional metadata fields called
**Tree Keys** separate records into disjoint trees, so a query can first select
the relevant tenant or collection. Within each tree, internal partitions route
by centroid distance and leaves hold vector entries.

![KTANN K-means tree: internal partitions route by child centroids to leaf partitions, whose entries identify Vector Records.](docs/images/k-means-tree.svg)

The diagram shows one tree with illustrative two-dimensional vectors. Each
Child Entry holds a child Partition Key and its centroid; each Leaf Entry
identifies a Vector Record and stores its non-Tree-Key filter fields alongside its
RaBitQ code. The rows below the leaves show the associated records, not an
additional tree level.

The design combines
[C-SPANN](https://www.cockroachlabs.com/blog/cspann-real-time-indexing-billions-vectors/)-style
partitioned trees with the broader centroid exploration of
[SPANN](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/11/SPANN_finalversion1.pdf)
and [SPFresh](https://arxiv.org/html/2410.14452v1). KTANN uses wide internal
partitions (see [index configuration](docs/design/api.md#41-index-configuration))
scored directly with tiled `i8`/`u4` SIMD so more child centroids compete at
each routing step while keeping the tree as the sole storage and maintenance
unit.

Search is approximate: exact `f64` reranking scores an engine-sized candidate
pool rather than guaranteeing global top-k results. Caller-configurable
`SearchBudgets` bound Tree Key enumeration and visited partitions, reporting
exhaustion when pending work is prevented. See the
[architecture overview](docs/design/overview.md) and
[search design](docs/design/search.md) for details.

## Storage backends

Choose a backend for the deployment. All adapters share the logical transaction
contract and core index algorithms.

| Backend | Use | Setup |
| --- | --- | --- |
| [FoundationDB](ktann-foundationdb/README.md) | Distributed transactional storage (primary large-scale target) | FoundationDB 7.3 client library and a running cluster |
| [RocksDB](ktann-rocksdb/README.md) | Embedded single-node storage for smaller datasets | C++ toolchain and Clang/libclang for builds |
| [Memory](ktann-memory/README.md) | Ephemeral indexes and local development | No external service; data is lost on restart |

Your application owns backend initialization and lifetime. Shut down the KTANN
runtime before the backend. Physical index data is not portable between backends.

## Project goals

Strong scalability, query and filtering capabilities, continuous updates, and
ease of use define the product requirements. KTANN targets large-scale datasets
(billion- to ten-billion-vector scale) on distributed transactional KV storage
(such as FoundationDB) from day one, with continuous online updates and
concurrent multi-node readers and writers. RocksDB is scoped specifically to
embedded single-node small and medium datasets while pursuing extreme
single-node performance, and Memory supports ephemeral indexes and local
development. All adapters share the logical transaction contract and core
algorithms; where trade-offs arise, distributed multi-reader/multi-writer KV
scalability is the highest priority, with no temporary or single-node-first
intermediate designs.

Bulk Build runs as deterministic stage primitives: a memory-bounded local driver
runs a job on one machine, spilling to local scratch when the input exceeds
memory, and external engines run the same primitives across machines rather
than an embedded scheduler. On the online path,
concurrent writers commit atomic Foreground Mutations while Demand-Driven
Maintenance advances partition splits and merges through short atomic
transactions and advisory Maintenance Hints, without a durable work queue,
leader, or lease.

Strict read/write separation keeps queries free of index mutations and Structure
Maintenance over a single consistent snapshot, supporting independent read
scaling alongside concurrent writers subject to shared-storage contention.

Within the required capabilities and correctness guarantees, performance and
scalability take precedence over implementation simplicity: continuously pursue
faster Bulk Build, higher query throughput, and lower latency at comparable
recall on both distributed FoundationDB and embedded RocksDB. At the same time,
keep the design as simple and clean as possible—every piece of complexity must
earn its keep through a required capability, distributed fault tolerance, or a
meaningful, measured performance benefit; when outcomes are comparable, choose
the simpler design. Observability supports validation and operation.
[AGENTS.md](AGENTS.md) records the engineering rules.

## Development and benchmarks

```sh
make verify      # Format, lint, and test without FoundationDB
make bench       # Run the RocksDB smoke benchmark
make help        # List targets, including FoundationDB checks
```

Smoke benchmarks check the harness, not performance. Use the
[benchmark guide](benchmarks/README.md) for full runs, datasets, recall comparisons,
and VectorDBBench integration. Performance claims should include workload,
recall, latency, throughput, and resource costs.

The [documentation guide](docs/README.md) links the module designs and architectural
decisions. [CONTEXT.md](CONTEXT.md) defines domain terminology and system invariants.

## License

[MIT](LICENSE).
