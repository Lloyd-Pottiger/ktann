# KTANN RocksDB adapter

This crate maps KTANN's backend-neutral transactional KV interface onto plain
`rocksdb::DB`. It uses explicit immutable snapshots, an in-memory
read-your-writes overlay, adapter-validated protected-key conflicts (including
range clears), adds folded into plain puts at group commit, atomic
`WriteBatch::delete_range_cf` range clears, WAL-backed writes, and async
leader-follower group commits that sync the WAL unless every commit in the
group writes only sorted put runs.
Both read and write transactions own their native snapshot directly. Point reads
served from the memtable or block cache run inline; reads that need storage IO,
scans, and group commits acquire a short-lived blocking permit only across each
synchronous native call, without pinning a permit or worker thread across
`.await` points.

The caller opens a `RocksDbDatabase` with an explicit default column family
via `ktann_rocksdb::open_database` (cloning cheaply via `Arc` when sharing one
database across namespaces) and passes it to `RocksDbBackend`. Each adapter
instance adds a RocksDB-specific physical prefix containing its caller-selected
Backend Namespace; logical codecs and index algorithms remain in `ktann`.

## Quick start

Add `ktann`, `ktann-rocksdb`, `rocksdb`, `bytes`, and Tokio (with `macros` and
`rt-multi-thread`) to your application. Open a `rocksdb::DB` with
`ktann_rocksdb::open_database`, wrap it in `RocksDbBackend`, create a `Runtime`,
and call `runtime.shutdown().await` before dropping or reopening the database:

```rust
use bytes::Bytes;
use ktann::api::{IndexConfig, Metric, Record, RuntimeConfig, SearchRequest};
use ktann::runtime::Runtime;
use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
use rocksdb::Options;

# async fn run() -> ktann::api::Result<()> {
let mut options = Options::default();
options.create_if_missing(true);
let db = ktann_rocksdb::open_database(&options, "/tmp/ktann-rocksdb-quickstart").unwrap();
let namespace = BackendNamespace::new("example")?;
let runtime = Runtime::new(RocksDbBackend::new(db, namespace), RuntimeConfig::default())?;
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

Open the database with `ktann_rocksdb::open_database`, as in the quick start.
It returns a `RocksDbDatabase` bundling the opened `rocksdb::DB` (with its
explicit default column family handle) and the normalized `Options` used to
open it. Both read and write
`batch_get` calls read through that handle: a small batch first probes keys
inline at the memory-only block-cache tier (see below), and the keys the
probe cannot serve, or a whole larger batch, use RocksDB's batched `MultiGet`
(sorted input, pinned values). `clear_range` uses `WriteBatch::delete_range_cf`,
and Bulk Build SST ingestion uses `DB::ingest_external_file_cf_opts`. Because
`RocksDbBackend` accepts only a `RocksDbDatabase` produced by `open_database`,
databases missing the explicit default column family handle cannot be passed.
`open_database` applies the given `Options` to both the database and the
default column family, so block-based table, memtable, compression, and
prefix-extractor settings take effect for both live writes and Bulk Build SST
files. The database holds only plain values: the group-commit
leader, the only writer of its Backend Namespace, folds each commutative add
onto the key's current value in exact validation order and writes a put.
Folding is exact only if a group whose WAL write or sync failed (reported as
`CommitOutcomeUnknown`) can never replay after a later group, so
`open_database` forces `paranoid_checks`. RocksDB then treats the failure as a
background error that stops writes until it recovers by flushing past that WAL
or the database reopens. Once RocksDB acquires the exclusive database lock,
`open_database` also removes any orphaned `.ktann-sst-staging/` directory left
by a previous process crash during Bulk Build.

## Transactions and conflicts

A write transaction captures a native `rocksdb::DB` snapshot and stages puts,
deletes, adds, and range clears in an in-memory read-your-writes overlay.
Commit validates the transaction's protected keys and protected key ranges
(`protect` and `protect_range`) against the adapter's in-process conflict
history (covering point writes, cleared ranges, and the covering range of each
sorted put run and ingested `BulkRun`) and publishes validated mutations
through an async leader-follower group commit with WAL enabled (or a solo
conflict-validated `ingest_bulk_run` commit for staged external SSTs), merging
queued commits into one ordered `WriteBatch` per WAL write while keeping
transaction opens and queued followers off the sync path. The write syncs the
WAL (`sync=true`) unless every commit in the group staged only sorted put runs
(see below). A commit aborts with `RetryableAbort` only when another commit
wrote, cleared, or ingested a key overlapping a protected key or protected
range after its snapshot; blind writes and adds never conflict, matching
FoundationDB. Every write to the adapter's Backend Namespace must therefore go
through one `RocksDbBackend` instance.

The database must use a comparator whose ordering and equality exactly match
lexicographic byte ordering. A comparator with different semantics is
unsupported: it can make distinct physical namespaces compare equal or break
the ordered ranges required by KTANN scans. Prefix extractors and hash-based
memtables are supported; the adapter forces total-order seeks for both
contractual range scans and sorted resident point-read probes.

Do not configure a RocksDB row cache (`rocksdb::Options::set_row_cache`):
RocksDB rejects `WriteBatch::delete_range_cf` with `NotSupported` whenever a
row cache is enabled, which breaks `WriteTxn::clear_range`. Use RocksDB's block
cache alongside KTANN's `RuntimeConfig::partition_cache_bytes` instead.

The adapter keeps WAL enabled and sets `sync=true` for every transaction
except one that staged nothing but sorted put runs (inline Bulk Build chunks),
which is acknowledged after its unsynced WAL write; any put, delete, add, or
clear makes the commit synced, even inside a run's range. `Backend::sync_commits`
syncs the WAL (`DB::flush_wal(true)`) before a Bulk Build unit returns its
receipt, so `open_database` forces `allow_mmap_writes` off (RocksDB cannot sync
a memory-mapped WAL that way). Larger Bulk Build families promote to external
SST files (`Backend::begin_bulk_run` / `WriteTxn::ingest_bulk_run`), staged
under `<db_path>/.ktann-sst-staging/` at `64 MiB` target size and ingested as
solo conflict-validated commits (`move_files`, `snapshot_consistency`,
`allow_global_seqno`, `allow_blocking_flush`), bypassing the WAL and memtable
while staying crash-durable (`SstFileWriter::finish` syncs each SST and
ingestion syncs the DB directory and `MANIFEST`). The adapter
uses conservative defaults of 10,000 mutations, 9,000,000 bytes of physical
mutation bytes, and 4 MiB per scan page. Transactional `clear_range` is
supported natively via `WriteBatch::delete_range_cf` in the same synced WAL
write as puts and deletes.

The adapter requires a Tokio runtime; both multi-thread and current-thread
runtimes are supported. Point reads (`get`, `batch_get`, and
the point half of a `batch_get_and_scan` whose ranges are all empty or that
runs in a write transaction with staged writes, where points and scans are read
separately) up to 1,024 keys first run inline on the async worker at RocksDB's
memory-only `ReadTier::BlockCache` (per-key `Get`s for tiny batches, and a
1-key cold cutoff plus sorted `DBRawIterator` chunks of at most 256 keys with
cooperative yields between chunks for larger batches): such reads are served
from the memtable or block cache and never issue storage IO, so they need no
permit or worker hand-off. Batched `MultiGet` is not used for this probe
because it does not honor that tier (it still reads uncached first data
blocks). The probe stops at the first key it cannot serve; unresolved keys (or
a whole batch exceeding 1,024 keys) are read from the same snapshot under a
blocking permit, so results are unchanged. The batch-size cap and fallback
read sizes are specified in the
[storage design](../docs/design/storage.md#33-rocksdb). With
`allow_mmap_reads`, a probe of a memory-mapped SST may still page-fault, so
leave mmap reads off when async workers must not block on storage.
`RocksDbConfig::blocking_resource_limit` bounds concurrent in-flight native
RocksDB calls that may block on storage (those point-read fallbacks, scans,
`sync_commits` WAL syncs, and active group-commit leaders) and defaults to the
host's available parallelism. Each such call executes under a bounded blocking
permit via `tokio::task::block_in_place` on multi-threaded runtimes (or inline
on `current_thread` runtimes), releasing the permit immediately when the call
returns. Queued group-commit followers await an async `oneshot` without
holding a blocking permit or worker thread, so concurrent reads are not starved
during WAL syncs.

Cancelling a write transaction before commit begins drops its snapshot and
staged overlay without writing. Dropping a commit future while waiting in the
group-commit queue cancels admission (and hands off leadership if needed); once
a leader enters synchronous `DB::write_opt`, commit runs to completion.

Call `RocksDbBackend::shutdown().await` before immediately reopening or
destroying the underlying database when deterministic teardown is required by a
direct adapter user. KTANN Runtime invokes the backend cleanup hook
automatically after foreground drain, so successful `Runtime::shutdown` already
includes this barrier.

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
consistency, read-your-writes (including range clears and adds), point and
range-clear conflicts, item/byte-bounded ordered scan pagination, rollback,
admission limits, group-commit serializability and leadership handoff,
in-group folding of adds interleaved with puts, deletes, and `DeleteRange`
across flush and compaction, and
visibility after orderly adapter shutdown and database reopening.

The fault test flushes one value into an on-disk SST, truncates the file, and
requires both a point read and a range scan to surface `Corruption`, proving
the adapter's error classification against a real RocksDB failure. RocksDB
cannot deterministically stage a controlled commit outcome, so the shared suite
declares controlled fault injection unavailable for this adapter.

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
