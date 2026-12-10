# KTANN RocksDB adapter

This crate maps KTANN's backend-neutral transactional KV interface onto
RocksDB's `OptimisticTransactionDB`. It uses explicit snapshots, adapter-validated
protected-key conflicts, merge-operator adds, WAL-backed writes, and synchronous
commits. Each live
write transaction holds one permit of a bounded native worker pool through
cleanup, while read transactions own their snapshot directly and acquire a
blocking permit only across each short native read call without pinning a
worker thread across `.await` points.

The caller opens an `OptimisticTransactionDB` with an explicit default column
family and passes it, or a shared `Arc` containing it, to `RocksDbBackend`. Each adapter instance adds a
RocksDB-specific physical prefix containing its caller-selected Backend
Namespace; logical codecs and index algorithms remain in `ktann`.

## Quick start

Add `ktann`, `ktann-rocksdb`, `rocksdb`, `bytes`, and Tokio (with `macros` and
`rt-multi-thread`) to your application. Open a RocksDB `OptimisticTransactionDB`,
wrap it in `RocksDbBackend`, create a `Runtime`, and call `runtime.shutdown().await`
before dropping or reopening the database:

```rust
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{IndexConfig, Metric, Record, RuntimeConfig, SearchRequest};
use ktann::runtime::Runtime;
use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
use rocksdb::{ColumnFamilyDescriptor, DEFAULT_COLUMN_FAMILY_NAME, OptimisticTransactionDB, Options};

# async fn run() -> ktann::api::Result<()> {
let mut options = Options::default();
options.create_if_missing(true);
ktann_rocksdb::configure_column_family(&mut options);
let default_cf = ColumnFamilyDescriptor::new(DEFAULT_COLUMN_FAMILY_NAME, options.clone());
let db = Arc::new(
    OptimisticTransactionDB::open_cf_descriptors(&options, "/tmp/ktann-rocksdb-quickstart", [default_cf])
        .unwrap(),
);
let namespace = BackendNamespace::new("example")?;
let runtime = Runtime::new(RocksDbBackend::new(db, namespace)?, RuntimeConfig::default())?;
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

Every RocksDB key has this exact physical prefix before its opaque KTANN
logical key:

```text
00 6b 74 61 6e 6e 2d 72 6f 63 6b 73 64 62
<namespace-length:u8> <namespace-bytes> <logical-key>
```

The marker identifies the RocksDB adapter. The Index Manifest stores the
persistent format version governing this encoding. Backend Namespaces are
limited to 255 bytes. Length delimiting keeps adjacent namespace values
disjoint. The logical key bytes follow the namespace unchanged.

## Database configuration

Open the database with an explicit default column family, as in the quick
start. Read-snapshot `batch_get` uses RocksDB's batched `MultiGet` (sorted
input, pinned values) on that handle, and `OptimisticTransactionDB::open` or
`open_default` leaves it unavailable, so `RocksDbBackend` construction rejects
such a database with `InvalidArgument`. RocksDB configures the column family
from the descriptor's `Options`, not the database `Options`, so put block-based
table, memtable, and prefix-extractor settings in the descriptor (cloning the
database `Options` keeps them identical). The descriptor must also carry the
merge operator that `ktann_rocksdb::configure_column_family` installs: KTANN's
commutative adds are stored as merge operands, and reading one without the
operator fails.

## Transactions and conflicts

A write transaction reads one snapshot with read-your-writes through a native
`OptimisticTransaction`, but the adapter never commits that native
transaction. Commit instead validates the transaction's protected keys
against the adapter's in-process conflict history and publishes the buffered
write batch with WAL enabled and `sync=true`. A commit aborts with
`RetryableAbort` only when another commit wrote a protected key after its
snapshot; blind writes and adds never conflict, matching FoundationDB. Every
write to the adapter's Backend Namespace must therefore go through one
`RocksDbBackend` instance; commits within that instance publish one at a time.

The database must use a comparator whose ordering and equality exactly match
lexicographic byte ordering. A comparator with different semantics is
unsupported: it can make distinct physical namespaces compare equal or break
the ordered ranges required by KTANN scans. Prefix extractors and hash-based
memtables are supported; the adapter forces total-order seeks for every
contractual range scan.

For repeated point reads, the caller can set a RocksDB row cache with
`rocksdb::Options::set_row_cache`. It stores encoded record results and avoids
repeated SST/block lookups, including in MultiGet. RocksDB owns snapshot
visibility and invalidation; KTANN still decodes and validates authoritative
records. Charge this cache alongside the native block cache and
`RuntimeConfig::partition_cache_bytes` when choosing the total memory budget.
A larger row cache can consume more resident memory as it warms, and its value
depends on record reuse.

The adapter keeps WAL enabled and sets `sync=true` for every transaction. It
uses conservative defaults of 10,000 mutations, 9,000,000 bytes of physical mutation
bytes, and 1 MiB per scan page. RocksDB v1 reports transactional range clear
as unsupported, so higher layers use bounded point deletes.

The adapter requires a Tokio runtime; both multi-thread and current-thread
runtimes are supported (write transactions also support `LocalSet` callers and
nonblocking drop). `RocksDbConfig::blocking_resource_limit` bounds
concurrent native blocking work (live write actors plus in-flight blocking read
calls) and defaults to the host's available parallelism. For write transactions,
the adapter spawns worker threads on demand up to that limit and reuses them:
each write transaction's actor lifecycle is one job on one pooled thread,
keeping one permit from admission through native cleanup. Existing write
transactions hold their permit for ordinary calls, commit, rollback, and
destruction, so retaining the configured maximum cannot deadlock those
transactions; only another admission waits asynchronously. Read transactions
own their native snapshot directly and execute each short RocksDB read under a
bounded blocking permit via `tokio::task::block_in_place` on multi-threaded
runtimes (or inline on `current_thread` runtimes), releasing the permit
immediately when each call returns.

Cancelling before admission removes the semaphore waiter and queues no job.
Dropping an ordinary operation may discard a native call that already started;
if the worker observes a cancelled call it abandons that transaction. This
applies to reads issued through a write transaction as well as mutations: the
job retires on any closed response, so a cancelled read-through-write
does not leave the transaction in an ambiguous partially-mutated state.
Dropping a commit future before its job claims commit ownership abandons the
transaction. After the claim, commit runs to completion and the usual
unknown-outcome rule applies to the dropped caller. Handle `Drop` only closes
the bounded command channel. Snapshot or transaction destruction therefore never
waits synchronously on an async executor thread, including from a `LocalSet`,
task cancellation, panic unwinding, or Tokio runtime shutdown.

Call `RocksDbBackend::shutdown().await` before immediately reopening or
destroying the underlying database when deterministic cleanup completion is
required by a direct adapter user. KTANN Runtime invokes the backend cleanup
hook automatically after foreground drain, so successful `Runtime::shutdown`
already includes this barrier. Native worker threads are detached from Tokio
and may outlive an ungraceful runtime drop; they exit when the pool closes
with the adapter.

## Local tests

RocksDB is built statically by `rust-rocksdb`. A local C++17 compiler, Clang
with a loadable `libclang` shared library, and the platform tools required by
the `cc` crate must be installed. No external RocksDB server or system RocksDB
installation is needed.

Run the focused adapter tests with:

```sh
cargo test -p ktann-rocksdb
```

The tests use temporary databases and cover namespace isolation, snapshot
consistency, read-your-writes, point conflicts, item/byte-bounded ordered scan
pagination, rollback, unsupported range clear, admission limits, cancellation and slow-cleanup scheduling, runtime shutdown, panic
cleanup, and visibility after orderly adapter shutdown and database reopening.

Each test owns a `tempfile` directory that is removed when the test finishes
and binds a dedicated Backend Namespace, so databases are isolated from each
other and from any caller-owned database; keys and values are bounded and
small. The adapter test runs every in-process case from the unchanged shared
backend suite and adds adapter-specific checks: namespace isolation across one
database, the 1 MiB scan-page ceiling, admission-budget rejection, a real
optimistic protected-create conflict mapping to `RetryableAbort`, one open
snapshot paginating consistently across concurrent commits, decoupled read
snapshots under a single blocking slot, `current_thread` runtime support,
sorted `batch_get` result ordering with duplicates, rejection of a database
opened without the default column family handle, and the blocking resource
limit delaying a new write transaction until a live one releases its slot.

The fault test flushes one value into an on-disk SST, truncates the file, and
requires both a point read and a range scan to surface `Corruption`, proving
the adapter's error classification against a real RocksDB failure. RocksDB
cannot deterministically stage a controlled commit outcome, so the shared suite
declares controlled fault injection unavailable for this adapter. The
deterministic backend remains the exhaustive evidence for both applied and
unapplied unknown outcomes, and the commit-error mapping table is unit-tested.

Durability uses a separate two-phase test because only a fresh process proves
that an acknowledged WAL-synced commit is recovered on open. Run the write
phase, then the verify phase from a new process against the same directory:

```sh
KTANN_ROCKSDB_DURABILITY_PHASE=write \
  KTANN_ROCKSDB_DURABILITY_PATH=/tmp/ktann-rocksdb-durability \
  cargo test -p ktann-rocksdb --test rocksdb_durability -- --ignored

KTANN_ROCKSDB_DURABILITY_PHASE=verify \
  KTANN_ROCKSDB_DURABILITY_PATH=/tmp/ktann-rocksdb-durability \
  cargo test -p ktann-rocksdb --test rocksdb_durability -- --ignored
```

The write phase clears any previous database at the path before writing two
bounded keys; the verify phase destroys the database directory when it
finishes. CI runs both phases explicitly. The in-process shared harness
therefore declares controlled fault injection and backend restart unsupported;
the fault and durability binaries provide the adapter-specific evidence instead
of silently weakening those shared cases.
