# Reserve Bulk Builds through the Index lifecycle

Bulk Build needs a durable, name-claimed identity before loading serving data
without exposing incomplete indexes to serving operations or risking an abort
following name reuse. Create/reservation allocates a never-reused
`LogicalIndexId`, claims `IndexName`, and atomically persists a `Building`
`IndexManifest` alongside an index-scoped `BuildState` carrying the immutable
source identity and options.

Ordinary serving operations reject `Building` indexes with `IndexBuilding`, job
handles bind to the resolved `LogicalIndexId`, and `abort` operates only on
unpublished `Building` identities via the `Dropping` lifecycle while leaving
caller-owned `InputSnapshot` files intact. See
[Bulk Build](../design/bulk-build.md#2-reservation-claims-and-execution-modes) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).
