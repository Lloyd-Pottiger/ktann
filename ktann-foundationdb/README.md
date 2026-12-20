# KTANN FoundationDB adapter

This crate maps KTANN's backend-neutral transactional KV interface onto
FoundationDB 7.3. It compiles against API version 730 and requires the
FoundationDB 7.3 client library at build and runtime.

The embedding process must start the FoundationDB network exactly once, keep
its network guard alive longer than every `FoundationDbBackend`, and pass an
already-open `foundationdb::Database` to the adapter. Each adapter instance
adds a physical prefix containing its caller-selected Backend
Namespace; logical codecs and index algorithms remain in `ktann`.

## Quick start

Add `ktann`, `ktann-foundationdb`, `foundationdb`, `bytes`, and Tokio (with
`macros` and `rt-multi-thread`) to your application via the `v0.1.0` Git tag
(or as path dependencies from a checkout). Boot the FoundationDB network once,
open a `Database`, wrap it in `FoundationDbBackend`, and call
`runtime.shutdown().await` before dropping the network guard:

```rust
use bytes::Bytes;
use ktann::api::{IndexConfig, Metric, Record, RuntimeConfig, SearchRequest};
use ktann::runtime::Runtime;
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};

# async fn run(database: foundationdb::Database) -> ktann::api::Result<()> {
let namespace = BackendNamespace::new("example")?;
let runtime = Runtime::new(
    FoundationDbBackend::new(database, namespace),
    RuntimeConfig::default(),
)?;
let index = runtime.create_index("vectors", IndexConfig::new(3, Metric::L2)?).await?;

index
    .insert(Record::new(Bytes::from_static(b"first"), vec![1.0, 0.0, 0.0], vec![])?)
    .await?;
let outcome = index.search(SearchRequest::new(vec![1.0, 0.0, 0.0], 1)?).await?;
assert_eq!(outcome.hits.len(), 1);

runtime.shutdown().await?;
# Ok(())
# }
```

## Physical key format

Every FoundationDB key has this exact physical prefix before its opaque KTANN
logical key:

```text
00 6b 74 61 6e 6e <namespace-length:u8> <namespace-bytes> <logical-key>
```

`00 6b 74 61 6e 6e` is the KTANN marker. The Index Manifest stores the
persistent format version governing this encoding. Backend Namespaces are
limited to 255 bytes. Length delimiting keeps adjacent namespace values
disjoint, and the adapter subtracts the complete prefix length from
FoundationDB's 10,000-byte physical-key limit.

The adapter exposes FoundationDB's 100,000-byte value limit and applies the
accepted conservative defaults of 10,000 mutations, 9,000,000 bytes of physical mutation
bytes, and 4 MiB per scan page. Native affected-data accounting remains the
final authority and maps an oversized transaction to `TransactionTooLarge`.

## Configuration and transaction options

Use `FoundationDbBackend::with_config(database, namespace, config)` to customize
`FoundationDbConfig`:

- `FoundationDbConfig::with_use_grv_cache(bool)` (default `false`): enables
  FoundationDB's client-side GRV cache (`TransactionOption::UseGrvCache`) on
  read transactions. Leaving this disabled preserves strict read-after-write
  consistency across transactions; enabling it reduces GRV proxy load at the
  cost of serving read snapshots up to 5 seconds stale relative to concurrent
  commits.

The adapter also applies transaction hints automatically:
- `TxnPriority::Background` (Bulk Build and Structure Maintenance) sets
  `TransactionOption::PriorityBatch` so background work does not starve
  foreground operations under Ratekeeper pressure.
- `WriteMode::BlindBulk` (Bulk Build `put_sorted_run` chunks) sets
  `TransactionOption::ReadYourWritesDisable` to avoid client-side write-map
  bookkeeping on write-only batches.

## Local integration test

1. Install a FoundationDB 7.3 client and a local single-node server from the
   [FoundationDB releases](https://github.com/apple/foundationdb/releases).
   The client package must provide `libfdb_c` to the linker.
2. Start the server and verify it with `fdbcli --exec status`.
3. If the cluster file is not in FoundationDB's platform-default location, set
   `FDB_CLUSTER_FILE` to its absolute path.
4. Run the ignored adapter and fault tests:

   ```sh
   cargo test -p ktann-foundationdb \
     --test foundationdb_adapter --test foundationdb_faults -- --ignored
   ```

The tests use dedicated Backend Namespaces and clear their test keys after
execution. The adapter test runs every in-process case from the unchanged shared
backend suite, including snapshot consistency, read-your-writes, point conflict
ranges, item/byte-bounded ordered scan pagination, rollback, and atomic range clear. It also lowers the native transaction-size limit on one
database handle to prove the adapter's `TransactionTooLarge` mapping without
generating a large cluster workload.

The separate fault-test process enables FoundationDB's Client Buggify facility.
It makes at most 256 small commits and requires one transaction that is applied
by the real cluster while the client reports `CommitOutcomeUnknown`; the test
then disables fault injection, verifies the committed key, and clears the
namespace. FoundationDB cannot deterministically stage each exact commit result,
so the shared suite declares controlled fault injection unavailable for this
adapter. `ktann-memory` (with `test-support`) remains the exhaustive evidence for both
applied and unapplied unknown outcomes.

Durability uses a separate two-phase test because restarting a client handle is
not evidence that the server durably stored an acknowledged commit. Run the
write phase, restart the same FoundationDB server without deleting its data
directory, then run the verify phase:

```sh
KTANN_FDB_DURABILITY_PHASE=write \
  cargo test -p ktann-foundationdb --test foundationdb_durability -- --ignored

# Restart FoundationDB here, preserving its data directory.

KTANN_FDB_DURABILITY_PHASE=verify \
  cargo test -p ktann-foundationdb --test foundationdb_durability -- --ignored
```

CI performs this service restart explicitly. The in-process shared harness
therefore declares controlled fault injection and backend restart unsupported;
the fault and durability binaries provide the adapter-specific evidence instead
of silently weakening those shared cases.
