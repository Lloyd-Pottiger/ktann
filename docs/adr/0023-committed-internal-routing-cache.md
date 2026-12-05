# Reuse committed internal bodies during foreground routing

Status: Accepted; amended (2026-12-05) to unify body loading onto
`scan_bodies_lockstep` and shared `Arc<InternalBody>` projections.

## Amendment (2026-12-05)

- **Unified `scan_bodies_lockstep`**: the separate streaming-without-caching
  and body-load paths (`BodyScan::read`, `load_bodies_lockstep`,
  `visit_internal_bodies`) are replaced by one unified `scan_bodies_lockstep`
  pipeline (`BODY_PREFETCH_BATCH = 64` misses per wave, soft decoded-byte cap
  `BODY_PREFETCH_MAX_BYTES = 16 MiB`, `batch_scan_raw_validated` across
  continuation pages, yielding cooperatively only on synchronous multi-page
  ready-only scans). When cache retention is disabled or a body exceeds cache
  capacity, the same bounded lockstep scan decodes and validates the body and
  serves it without cache installation.
- **Shared `Arc<InternalBody>`**: loaded internal projections are wrapped in
  `Arc<InternalBody>` and shared across `Internal -> InternalGraph` cache
  upgrades and maintenance transition sources without deep-cloning centroids.

See [Search Design §6.2](../design/search.md#62-bounded-io-and-prefetching) and
[Maintenance Design §1](../design/maintenance.md#1-foreground-mutation-protocol).

The Foreground Mutation preparation phase may reuse and fill the Runtime's
existing Partition Cache for internal bodies. It still reads each partition's
Header and State from its own consistent transaction snapshot, and reuses a
body only when its identity, kind and cache epoch match that Header.

Foreground cache fills are restricted to grouped pre-mutation routing. At that point no
internal body changes have been staged: lazy Tree Key creation can create only
a new leaf root. All cached Child Entries therefore describe committed snapshot
data even if the later mutation aborts. General-purpose write routing, which can
run after arbitrary staged writes, does not use this cache. Leaf bodies, mutable
State and update-protected membership validation are not cached by routing.

A miss retains the existing lockstep bounded scans. Complete bodies must match
the snapshot Header's exact count before publication; an over-count fails early.
The existing byte capacity and eviction policy govern retained bodies, and the
sum of one wave's prospective fill buffers is also bounded by that capacity.
Exact routing streams plain bodies when retention is disabled or the body exceeds
cache capacity. HNSW routing requires a complete validated graph body within the
routing working-byte limit even when it cannot retain that body in the cache.
Historical snapshots cannot replace a newer cached epoch. Both paths share the
same cache; they need no pinned root or persistent cache metadata.

Commit safety remains at the existing owner: routing update-protects each
selected leaf Header and incoming Child Entry. Concurrent topology changes
therefore abort and retry the complete mutation; a cache hit never substitutes
for that validation. A cache miss or eviction changes work, not routing choices.
