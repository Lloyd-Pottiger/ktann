# Require one transactional KV interface

The restriction of in-memory implementations to tests below is superseded by
[ADR 0024](0024-production-memory-adapter.md). The transactional interface and
persistent-adapter decisions remain in force.

KTANN supports FoundationDB and RocksDB through adapters that provide consistent
snapshots, atomic multi-key transactions, ordered range scans, conflicts
established only by explicitly protected keys, commutative little-endian adds,
transaction limits, and explicit commit-outcome classification (see
[ADR 0032](0032-protect-structure-add-aggregates.md)). This is a Rust behavioral interface, not a cross-backend
storage protocol. Each adapter owns its physical keyspace and transaction
mapping. Adapters do not implement index algorithms; the typed index-storage
module owns logical key/value types, canonical value codecs, algorithmic
validation, and atomic record/partition operations. Reusing those codecs is an
implementation choice and does not make persisted indexes transferable.

The first stable release ships FoundationDB and RocksDB adapters. A later TiKV
adapter would implement the same Rust operations without adding a migration or
interchange contract with an existing adapter. Native dependencies are isolated in separate
`ktann-foundationdb` and `ktann-rocksdb` workspace crates around `ktann`. A
deterministic in-memory implementation exists only inside tests for behavioral
contract, conflict, unknown-commit, and crash-point injection; it is neither a
public production backend nor a persistent-format commitment.

The Rust interface uses static backend polymorphism: `Runtime<B: Backend>` and `Index<B: Backend>`, with transaction handles represented by generic associated types rather than trait objects or a closed adapter enum. `ReadTxn<'backend>` and `WriteTxn<'backend>` are Send but not required to be Sync and borrow their Backend, accurately matching libraries such as `rust-rocksdb`, whose transaction lifetime is tied to its TransactionDB. Runtime tasks clone the owning `Arc<B>` and only then begin transactions within their own async stack; a transaction may cross awaits but cannot escape that backend borrow. This exposes the backend type and transaction lifetime in internal signatures in exchange for an extensible, safe seam with no per-operation virtual dispatch, boxed futures, self-referential handles, or lifetime-erasing unsafe code.

RocksDB uses plain `rocksdb::DB` with explicit snapshots for every read,
WAL enabled, and synchronous commits. Because RocksDB's native optimistic
validation also aborts blind write-write overlap, the adapter avoids
`OptimisticTransactionDB` and private worker threads altogether: write
transactions hold an immutable native snapshot plus an in-memory read-your-writes
overlay, validate protected keys (including cleared ranges) against the adapter's
bounded in-process conflict history, and publish validated batches through an
async leader-follower group commit via `DB::write_opt(WriteBatch, write_options)`.
Adds use the `ktann.add_le` merge operator installed on the default column
family, and transactional range clears use `WriteBatch::delete_range_cf`.
Synchronous FFI calls are permit-bounded, and no unsafe lifetime erasure is
introduced. FoundationDB, RocksDB, and Memory all support transactional
`clear_range`, so partition retirement and full index drop execute as atomic
range clears across every backend.

KTANN explicitly targets Tokio, and the RocksDB adapter supports both
current-thread and multi-thread runtimes. One public per-adapter limit bounds
concurrent in-flight native RocksDB calls (snapshot reads and active group-commit
syncs). Both read and write transactions own their immutable native snapshot
directly, whose creation only records a sequence number, and acquire a short-lived
blocking permit only around each synchronous native call (running under
`block_in_place` on a multi-thread runtime and inline on a current-thread runtime)
without pinning a permit or OS thread across `.await`. Only the active group-commit
leader acquires a permit during `DB::write_opt`; queued followers await a `oneshot`
without consuming permits or starving concurrent reads. Dropping a transaction
handle only releases its in-memory snapshot registration. Runtime calls the backend
shutdown hook after foreground drain and waits for in-flight native calls before
releasing the adapter. Direct adapter users consume it with the same asynchronous
barrier before orderly database reopen or teardown.

Adapters distinguish backend hard limits from adapter admission budgets. Stable
native key, value, and optional affected-data ceilings are facts; positive
mutation-byte, mutation-count, and scan-page budgets are conservative policy.
The typed IndexTxn exactly counts its own encoded mutations and abandons work
that exceeds an admission budget, but does not claim this predicts every native
charge such as FoundationDB conflict ranges. Backend-native size rejection
maps to TransactionTooLarge and remains final authority. Caller batches remain
atomic and are never split automatically, while structural maintenance chooses
bounded chunks before opening each write transaction. FoundationDB defaults to
a 9 MB mutation-byte budget, 10,000 mutations, and a 1 MiB scan page cap rather
than treating its 10 MB affected-data ceiling as a safe working target.

Adapters also expose hard maximum encoded key and value sizes. Create uses only
the selected adapter's limits. A smaller limit restricts configurations on that
backend rather than preventing adapter initialization. Create validates the
worst-case key and every value kind implied by IndexConfig, while each actual
encoding is checked again before entering a transaction. Validation covers
every persistent key/value kind and uses that adapter's real codec encoded-
length calculation with maximum Tree Key, Record ID, dimension, and field values
rather than a parallel hand-maintained estimate.
Create success guarantees that every schema-valid single Record fits this
adapter's limits; aggregate batch limits remain TransactionTooLarge. An
oversized logical key or value is InvalidArgument with its key/value kind in
structured context.

Ordered `scan` accepts a complete physical half-open byte range plus item and byte limits and returns ordered key/value items with an explicit terminal or non-terminal page state. A nonterminal page always contains at least one item, and its `next_start` is the byte-lexicographic successor of the page's last key — the smallest key strictly greater than it within the backend's key-length limit — which the page type derives rather than the adapter supplying an arbitrary cursor. A caller resumes by passing `next_start` back with the original end bound, so no key strictly between the last key and its successor is skipped and no returned key is duplicated. An empty nonterminal page is unrepresentable: the page constructor rejects it as a Backend error rather than a loop every caller must defend. This deliberately avoids a separate opaque transaction-bound continuation concept. Page byte accounting is exact encoded key plus value size. One item larger than the requested page byte limit may be returned alone, subject to backend hard limits, so pagination cannot make a valid value unreadable. Typed key codecs, not adapters, construct exact prefix ends. Core consumers request the next page only after confirming remaining search, transaction, or deletion capacity and perform no budget-external prefetch.

WriteTxn requires an atomic logical `clear_range`. A range clear composes with
the transaction's other reads and mutations, makes prior keys invisible to new
snapshots after commit, conflicts with concurrent transactions that protected
any key inside the range, follows native affected-data accounting and adapter
budgets (charging only range boundaries, not cleared contents), and makes no
promise about physical space reclamation. All three adapters (FoundationDB,
RocksDB via `WriteBatch::delete_range_cf`, and Memory) implement `clear_range`
directly, eliminating optional capability flags and point-delete fallbacks.

Trait async methods return `impl Future + Send` directly, since static dispatch removes any object-safety need for `async_trait` boxing or explicit future GATs. Transaction operations uniformly take `&mut self`, serializing requests within one transaction; deliberate parallelism is exposed only through batch primitives with interface-defined semantics. A small `ReadOps` trait owns snapshot get/batch-get/ordered-scan, while independent ReadTxn and `WriteTxn: ReadOps` traits ensure read-only index paths never receive mutation capabilities.

Dropping a mutation future before commit begins abandons its transaction. Once commit begins, cancellation cannot establish whether it committed; the operation is not cancellation-safe and is observationally equivalent to CommitOutcomeUnknown. Replaying a complete idempotent upsert or delete can recover, while insert-if-absent requires the caller to read the authoritative record before deciding whether to retry. In RocksDB, a queued commit claims ownership immediately before `CommitStart::begin`; cancellation before that claim removes the waiter (and hands off group-commit leadership if needed), while an admitted synchronous commit runs to completion. Cancelling reads stops scheduling new work and drops the snapshot transaction. An explicitly cancelled Search returns Cancelled; an expired Search returns DeadlineExceeded. Neither returns partial hits.

Runtime admission therefore installs an owned foreground in-flight guard before commit can begin. The completion path holds that guard until the backend commit finishes even if the caller drops its future. Shutdown stops new admission and waits for these guards; it never replaces an admitted operation's real result with RuntimeClosed.

Public operation control carries an optional monotonic Instant deadline and a cloneable `tokio_util::sync::CancellationToken`. Before commit, an expired deadline returns the distinct stable DeadlineExceeded kind and explicit token cancellation returns Cancelled; internal work stops scheduling new reads, routing, or backoff. Once KTANN itself starts commit, it deliberately ignores subsequent deadline/token changes and awaits the definite backend result, so its own timeout policy does not manufacture an unknown outcome. This does not make a future safe for external task abortion: dropping it during commit retains the unknown-outcome rule above.
