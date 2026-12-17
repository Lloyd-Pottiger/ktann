# Require one transactional KV interface

KTANN supports FoundationDB, RocksDB, and Memory through adapters that provide
consistent snapshots, atomic multi-key transactions, ordered range scans,
transactional range clears, conflicts established only by explicitly protected
keys and protected key ranges, commutative little-endian adds, transaction
limits, and explicit
commit-outcome classification (see
[ADR 0024](0024-production-memory-adapter.md) and
[ADR 0032](0032-protect-structure-add-aggregates.md)). This is a Rust behavioral
interface, not a cross-backend storage protocol. Each adapter owns its physical
keyspace and transaction mapping. Adapters do not implement index algorithms;
the typed index-storage module owns logical key/value types, canonical value
codecs, algorithmic validation, and atomic record/partition operations. Reusing
those codecs is an implementation choice and does not make persisted indexes
transferable. Native dependencies stay isolated in `ktann-foundationdb` and
`ktann-rocksdb` workspace crates around `ktann`, while `ktann-memory` provides
an ephemeral production adapter and optional deterministic test controls.

The Rust interface uses static backend polymorphism: `Runtime<B: Backend>` and
`Index<B: Backend>`, with transaction handles represented by generic associated
types rather than trait objects or a closed adapter enum. `ReadTxn<'backend>`
and `WriteTxn<'backend>` are `Send` but not required to be `Sync` and borrow
their `Backend`, accurately matching native snapshot/transaction lifetimes
without per-operation virtual dispatch, boxed futures, self-referential handles,
or lifetime-erasing unsafe code. Trait async methods return
`impl Future + Send` directly, and independent `ReadTxn` and
`WriteTxn: ReadOps` traits ensure read-only index paths never receive mutation
capabilities.

RocksDB uses plain `rocksdb::DB` with explicit immutable snapshots, WAL enabled,
and WAL-synced commits (sorted-run-only Bulk Build commits are synced later by
`Backend::sync_commits`) rather than `OptimisticTransactionDB` or private worker
threads: write transactions stage changes in an in-memory read-your-writes
overlay, validate protected keys and protected key ranges (including cleared
ranges and ingested bulk-run bounds) against the adapter's bounded in-process
conflict history, and publish validated batches
through an async leader-follower group commit via
`DB::write_opt(WriteBatch, write_options)`. Large Bulk Build runs may bypass
the WAL and memtable by staging external SST files out of band via
`Backend::begin_bulk_run` and publishing each file as a solo, conflict-validated
`WriteTxn::ingest_bulk_run` commit (`DB::ingest_external_file_cf_opts`). Because
that single publication leader is the only writer of its namespace, it folds
commutative adds into plain puts instead of storing merge operands, which would
add read amplification on hot counters.
Synchronous FFI calls that may block on storage acquire a short-lived blocking
permit only around each native call (`block_in_place` on multi-thread Tokio
runtimes, inline on `current_thread`) without pinning a permit or OS thread
across `.await`; point reads served from the memtable or block cache run inline
without one. FoundationDB, RocksDB, and Memory all
implement transactional `clear_range` natively, so partition retirement and full
index drop execute as atomic range clears across every backend without optional
capability flags or point-delete fallbacks.

Adapters distinguish stable backend hard limits from conservative adapter
admission budgets so core operations can reject or bound work early while
native size enforcement remains final authority (`TransactionTooLarge`). Create
validates the worst-case encoded key and value sizes against the selected
adapter's real codec lengths so create success guarantees every schema-valid
single Record fits that adapter. Ordered scans use half-open physical ranges
with explicit item/byte limits and a derived lexicographic `next_start` key on
non-terminal pages rather than opaque transaction-bound cursors, preventing
empty non-terminal loops and keeping pagination stateless.

Once KTANN starts committing a transaction, cancellation cannot establish
whether the commit applied; an admitted commit runs to completion under a
runtime in-flight guard and ignores subsequent deadline or cancellation changes
so local timeout policy does not manufacture `CommitOutcomeUnknown`, while
external task abortion during commit remains observationally equivalent to
`CommitOutcomeUnknown`. See [Storage](../design/storage.md) and
[Public API](../design/api.md#6-operation-control-and-errors).
