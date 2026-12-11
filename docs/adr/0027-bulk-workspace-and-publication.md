# Private spill scratch and direct Bulk Build publication

Filesystem scratch cannot commit atomically with KV transactions, and a backend
scan of every serving key before activation costs as much as the load itself
(tens of TiB at `10B` vectors).

- **Spill scratch is process-private.** A spilling attempt creates one
  `ktann-bulk-{id}-{random}` directory under the caller's workspace root, no
  other attempt or process reads it, and the attempt removes it when it ends,
  including on error or cancellation. No KV ledger, advisory lock, or `fsync`
  guards it; only a process crash leaves a directory for the caller to delete.
  Caller-owned workspace roots and `InputSnapshot` directories are never removed.
- **Publication trusts committed serving writes.** Like online mutations, Bulk
  Build trusts the transactional durability of the KVs its fenced epoch
  committed. Its stage conservation digests prove the builder emitted exactly
  the planned records, memberships, and tree edges before sealing `Loaded`;
  activation then atomically deletes `BuildState` and flips the Index Manifest
  to `Active` without re-reading serving data. Offline
  [`Index::verify`](0019-fail-closed-and-verify-offline.md) audits persistent
  invariants on demand.

See [Bulk Build](../design/bulk-build.md#4-verification-and-publication).
