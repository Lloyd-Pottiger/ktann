# Reselect merge targets through bounded same-level routing

A merge starts only on an undersized non-root `Ready` partition when at least
one other `Ready` same-level target exists, and the start update-protects that
witness so concurrent starts cannot leave a level without a `Ready` partition;
roots never merge or collapse. Quiet
undersized non-root level-1 leaves that fit the transaction admission budget
with unchanged `cache_epoch` and `Ready` targets (or an update-protected `Ready`
witness peer when empty) relocate and retire in a single atomic transaction
(`merge_leaf_atomic`), falling back in the same transaction to `Merging` on
concurrent edits, target state changes, or tight budgets. Internal merges and
fallback leaf merges transition the source to `Merging`, which remains
searchable, supports exact delete, rejects new inserts, and forces upserts to
relocate atomically to a current `Ready` peer.

Each drain batch and write-side merge redirect dynamically selects a current
`Ready` target via bounded O(log N) cached/HNSW top-`K` (`K = 16`) descent to
the source's level — excluding the `Merging` source and reading `Header`s only
for the top-`K` candidate peers — rather than persisting a fixed target,
keeping a drain cursor, or scanning the entire level. If every top-`K`
candidate is non-`Ready` (or ineligible), selection falls back to a bounded
stop-on-first-`Ready` peer scan so `NoReadyTarget` is reported if and only if
no legal `Ready` peer exists anywhere at that level. If no `Ready` target
remains, the source stays searchable in `Merging` until later work retries.
Once exact `Header` count reaches zero, completion validates the source's
unique incoming edge and removes the source atomically (via transactional range
clear or bounded point deletes of its fixed metadata keys) without changing
target state or leaving tombstones. See
[Maintenance](../design/maintenance.md#5-merge) and
[Storage](../design/storage.md#8-partition-deletion).
