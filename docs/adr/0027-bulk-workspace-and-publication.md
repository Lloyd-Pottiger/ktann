# Private spill scratch and receipt-verified Bulk Build publication

Filesystem scratch cannot commit atomically with KV transactions, and a backend
scan of every serving key before activation costs as much as the load itself
(tens of TiB at `10B` vectors).

- **Local spill scratch is process-private.** A spilling local-driver attempt
  creates one `ktann-bulk-{id}-{random}` directory under the caller's workspace
  root, no other attempt or process reads it, and the attempt removes it when
  it ends, including on error or cancellation. No KV ledger, advisory lock,
  `fsync`, or redundant per-frame/per-file checksumming guards it; only a
  process crash leaves a directory for the caller to delete. Caller-owned
  workspace roots are never removed. External drivers own the storage of their
  barrier tokens, plain row shuffles, and source splits.
- **Publication trusts committed serving writes and verifies receipts against
  per-unit attempts.** Like online mutations, Bulk Build trusts the
  transactional durability of the KVs its fenced units committed. Unit-local
  emitters verify root binding before flushing final tails and self-contained
  units verify tree edge closure when building their receipt tally, while
  publication checks the complete set of fixed-size Unit Receipts in one
  O(units) pass — covering binding, completeness, per-role counts, `max_key_id`
  headroom, heavy-tree pairing counts, and 128-bit membership/edge conservation
  deltas — then in one atomic transaction
  range-protects and scans the compact `0x09` `UnitAttempt` family to prove
  exact `0..units` attempt agreement (preventing activation across a concurrent
  retry or slice clear), initializes the index-wide `KeyAllocator`, deletes
  `BuildState`, range-clears `UnitAttempt`, and flips the Index Manifest to
  `Active` without re-reading serving data. Offline
  [`Index::verify`](0019-fail-closed-and-verify-offline.md) audits persistent
  invariants on demand.

See [Bulk Build](../design/bulk-build.md#35-unit-receipts-and-publication).
