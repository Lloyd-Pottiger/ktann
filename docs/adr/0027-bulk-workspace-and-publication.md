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
  Stage Artifacts and source splits.
- **Publication trusts committed serving writes and verifies receipts.** Like
  online mutations, Bulk Build trusts the transactional durability of the KVs
  its fenced epoch committed. Unit-local emitters verify root binding before
  flushing final tails and self-contained units verify tree edge closure when
  building their receipt tally, while publication checks the complete set of
  O(1)-size Unit Receipts in O(units) memory — covering bounds, identifier
  disjointness, heavy-tree pairing, counts, and cross-unit conservation
  digests — then atomically initializes the index-wide `KeyAllocator`, deletes
  `BuildState`, and flips the Index Manifest to `Active` without re-reading
  serving data. Offline
  [`Index::verify`](0019-fail-closed-and-verify-offline.md) audits persistent
  invariants on demand.

See [Bulk Build](../design/bulk-build.md#35-unit-receipts-and-publication).
