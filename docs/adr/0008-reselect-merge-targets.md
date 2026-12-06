# Reselect merge targets through same-level routing

A merge starts only on an undersized non-root `Ready` partition when at least
one other `Ready` same-level target exists; roots never merge or collapse. The
source transitions to `Merging`, remains searchable, supports exact delete,
rejects new inserts, and forces upserts to relocate atomically to a current
`Ready` peer.

Each drain batch dynamically reselects the nearest current `Ready` target via
same-level routing rather than persisting a fixed target or drain cursor. If no
`Ready` target remains, the source stays searchable in `Merging` until later
work retries. Once exact `Header` count reaches zero, completion validates the
source's unique incoming edge and removes the source atomically (via
transactional range clear or bounded point deletes of its fixed metadata keys)
without changing target state or leaving tombstones. See
[Maintenance](../design/maintenance.md#5-merge) and
[Storage](../design/storage.md#8-partition-deletion).
