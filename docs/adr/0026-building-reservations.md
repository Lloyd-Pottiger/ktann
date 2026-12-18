# Reserve Bulk Builds through the Index lifecycle

Bulk Build needs a durable, name-claimed identity before loading serving data
without exposing incomplete indexes to serving operations or risking an abort
following name reuse. Reservation (`Runtime::start_bulk_build(name, config)`)
allocates a never-reused `LogicalIndexId`, claims `IndexName`, and atomically
persists a `Building` `IndexManifest` alongside an unclaimed index-scoped
`BuildState` (`epoch = 0`), matching `create_index`'s idempotency on `(name,
config)` without requiring callers to know exact record counts before scanning
or supply a manual request token; authoritative `total_items` is locked into
`BuildState` when a driver claims a `ShardMap`.

Ordinary serving operations reject `Building` indexes with `IndexBuilding`, job
handles bind to the resolved `LogicalIndexId`, and `abort` operates only on
unpublished `Building` identities via one atomic range clear while leaving
caller-owned data and workspace directories intact. See
[Bulk Build](../design/bulk-build.md#1-reservation-epochs-and-drivers) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
