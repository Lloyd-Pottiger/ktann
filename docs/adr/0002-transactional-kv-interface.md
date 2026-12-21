# Require one transactional KV interface

KTANN must serve FoundationDB, RocksDB, and Memory with one set of index
algorithms and one correctness contract. Every adapter therefore implements the
same Rust behavioral interface: consistent snapshots, atomic multi-key writes,
ordered bounded scans, transactional range clears, conflicts established only
by explicitly protected keys and ranges, commutative adds
([ADR 0032](0032-protect-structure-add-aggregates.md)), declared limits, and
explicit commit-outcome classification. It is not a cross-backend storage
protocol: each adapter owns its physical keyspace and native mapping, while the
core owns logical keys, canonical codecs, validation, and atomic index
operations. Native dependencies stay isolated in their adapter crates, and
persisted indexes are not portable between backends.

- **Static polymorphism.** `Runtime<B: Backend>` with generic associated
  transaction types matches native snapshot and transaction lifetimes without
  per-operation virtual dispatch, boxed futures, self-referential handles, or
  lifetime-erasing `unsafe`. Separate read and write traits keep mutation
  capabilities out of read-only paths.
- **Uniform capabilities instead of flags.** Every backend supports
  transactional `clear_range`, so partition retirement and index drop are
  atomic range clears with no capability flags or point-delete fallbacks.
- **Embedded adapters validate their own conflicts.** RocksDB uses plain
  `rocksdb::DB` with snapshots, its own protected-key validation, and
  leader-follower group commit, so it matches FoundationDB's protect-only
  conflict semantics; the single commit leader folds commutative adds into
  plain puts instead of storing merge operands that would add read
  amplification on hot counters. Blocking native calls hold a permit only for
  the call itself, never across `.await`.
- **Early, conservative admission.** Adapters separate native hard limits from
  conservative admission budgets so the core can bound or reject work before
  committing, while native enforcement stays final. Create checks worst-case
  encoded sizes so a created index accepts every schema-valid Record.
- **Stateless pagination.** Scans use half-open ranges with explicit item/byte
  bounds and a derived `next_start` key rather than transaction-bound cursors.
- **Commits are not cancellable.** Once a commit starts, cancellation cannot
  establish whether it applied, so an admitted commit runs to completion
  rather than letting local timeouts manufacture `CommitOutcomeUnknown`.

Contracts, adapter mappings, and limits live in
[Storage](../design/storage.md); operation control lives in
[Public API](../design/api.md#6-operation-control-and-errors).
