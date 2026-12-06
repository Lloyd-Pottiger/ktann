# Reuse committed internal bodies during foreground routing

Pre-mutation grouped foreground write routing (`visit_internal_bodies`) shares
the Runtime's `PartitionCache` and unified `scan_bodies_lockstep` pipeline with
search traversal (`load_bodies_lockstep`), wrapping decoded internal projections
in shared `Arc<InternalBody>` (which also shares cleanly across
`Internal -> InternalGraph` upgrades and maintenance planning).

Because grouped write routing runs before any internal body changes are staged,
all scanned Child Entries reflect committed snapshot data even if the later
mutation aborts. Each consumer still reads its own transaction's snapshot
Headers (and update-protects each selected leaf Header and incoming edge) so
cache hits never substitute for commit conflict protection, and disabled or
oversized bodies fall back cleanly to the same bounded lockstep scan without
cache installation. See
[Search](../design/search.md#62-bounded-io-and-prefetching) and
[Maintenance](../design/maintenance.md#1-foreground-mutation-protocol).
