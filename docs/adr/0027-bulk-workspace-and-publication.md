# ADR 0027: Durable workspace ownership and exact Bulk Build publication

Status: Accepted; amended 2026-11-30 and 2026-12-01. Monolithic offline
`ForestArtifact`/`ServingArtifact` files and single-lane sequential loading/proof
cursors are superseded by [ADR 0030](0030-sharded-collaborative-bulk-build.md)
(whose 2026-12-01 amendment also made pre-activation frozen backend validation
opt-in via `BulkWorkerOptions::with_validate_before_activate(bool)`, default
`false`); [ADR 0028](0028-automatic-bulk-scheduling.md) (built-in KV scheduling)
was subsequently superseded in favor of caller-driven collaboration.

## Context

An initial Bulk Build must survive worker replacement and uncertain commits,
prove exact source membership before visibility, and reclaim files after the
index prefix has disappeared. Filesystem work cannot commit atomically with KV.

## Decision

Use one epoch-fenced preparation task, one fenced load task and a paged proof.
The accepted immutable Serving Artifact seals the complete finite inventory.
Core preparation proves exact joins; frozen backend validation compares every
serving key/value against that artifact before one Active Manifest commit.
This avoids independent task-registration and proof-reduction state machines.

Persist workspace ownership in a namespace record outside the index prefix.
Register a random token-owned directory before file creation. All native IO
holds a shared root advisory lock; cleanup takes that lock exclusively, deletes
the owned directory durably, then deletes its record. This orders reclamation
against stale writers, including detached blocking work. Caller-owned roots and
source snapshots are never reclaimed by the job.

Retain constant-size descriptor/load/proof records in Active indexes for
identity-bound recovery. Reclaim workspace records/files separately. Explicit
worker invocation/takeover is supported; automatic scheduling and intra-job
parallel construction are deferred. No stable format compatibility is required.

## Consequences

Publication is small and atomic; recovery and cleanup need no live coordinator.
A busy root can delay cleanup of other jobs sharing that root. Reliable advisory
locks, rename, and fsync are deployment requirements. Multi-host filesystem
qualification is separate from transactional adapter tests. Repeated prefix
reads and exact validation are deliberate IO costs for recovery and integrity.

## Implementation refinement (2026-10-15)

The completed load checkpoint is the permanent writer fence: later claims cannot
change it, and stale chunks must match their exact predecessor before committing.
Validation therefore needs only its own proof record; a separate sealed bit and
unchanged Manifest/Load writes add no guarantee. The manual complete operation
uses publication's phase checks and starts a worker only when publication is not
ready. Loading and validation keep separate checkpoints because they describe
distinct progress and terminal evidence.

## Amendment (2026-11-30)

- **Zero-disk `in_memory_mode` and optional workspace**: `BulkWorkerOptions`
  uses `#[non_exhaustive]` private fields, validated `with_*` builders, and
  `workspace: Option<PathBuf>` defaulting to `None` (resident-only zero-disk
  execution; `LimitExceeded` if spill is required, `InvalidArgument` if
  `distributed_workers > 1`). Single-worker builds that fit in `memory_bytes`
  never touch the workspace filesystem — no `.ktann-build-lock`, no
  `{root}/{token}` directory creation or `fsync`, and no namespace
  `BuildWorkspace` KV record.
- **Unified `BuildState` (`0x05`) and minimal `BuildWorkspace`**: `BuildDescriptor`
  and `BuildProgress` collapsed into one index-scoped `LogicalKey::BuildState`
  (`0x05`, value `0x0d`) embedding the immutable request descriptor alongside
  mutable `BuildPhase`, attempt `epoch` (`0` when reserved, `>= 1` once claimed),
  active `writer_token`, terminal `failure`, topology/entry counts, expected
  `LtHash`, and validation splitters. `BuildWorkspace` (`[0x00, 0x02] || id`,
  value `0x0f`) is slimmed to the minimal disk-scratch ledger
  `{ root, token, collaborative }`, persisted only when disk scratch is created;
  local `memory_bytes` and worker tuning budgets are no longer persisted or
  equality-gated on `BuildWorkspace` now that `target_shard_rows` and
  `max_halo_leaves` are bound in `plan.bin`.
- **Compact tagged `BuildUnit` (`0x06`) and activation reclamation**:
  `BuildUnit` shifted to key kind `0x06` as a compact fail-closed tagged enum
  (`Leased` ~50 B / `Complete` ~266 B). `activate()` atomically deletes
  `BuildState` (`0x05`) alongside the `Building -> Active` Manifest transition,
  and reclaims `BuildUnit` (`0x06`) keys inline (via `clear_range` or
  exact-budget point deletes on single-worker non-`clear_range` backends) or
  defers remaining `0x06` reclamation to `cleanup()`. Post-activation
  `BulkBuildJob::status` and `complete` retries resolve `Active` from
  `IndexManifest` alone, and `Runtime::open_bulk_build` rejects an already-`Active`
  index with `InvalidArgument`.
- **Shared-filesystem cleanup guard**: Under the exclusive root lock,
  `cleanup()` runs a read-only ownership pre-check verifying non-`Building`
  Manifest, (for `collaborative` builds) no unexpired `BuildUnit` lease in
  `[0x06..0x07)`, and matching `BuildWorkspace`, deletes `{root}/{token}`
  outside KV transactions, then removes `BuildWorkspace` in a single write
  transaction.
