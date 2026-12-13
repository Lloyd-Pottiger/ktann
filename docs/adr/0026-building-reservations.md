# Reserve Bulk Builds through the Index lifecycle

Bulk Build needs a durable, name-claimed identity before loading serving data
without exposing incomplete indexes to serving operations or risking an abort
following name reuse. Create/reservation allocates a never-reused
`LogicalIndexId`, claims `IndexName`, and atomically persists a `Building`
`IndexManifest` alongside an index-scoped `BuildState` carrying the caller's
idempotent `request_id` and `expected_items`.

Ordinary serving operations reject `Building` indexes with `IndexBuilding`, job
handles bind to the resolved `LogicalIndexId`, and `abort` operates only on
unpublished `Building` identities via one atomic range clear while leaving
caller-owned data and workspace directories intact. See
[Bulk Build](../design/bulk-build.md#1-reservation-epochs-and-drivers) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
