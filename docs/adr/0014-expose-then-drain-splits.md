# Atomic leaf splits with expose-then-drain fallback

A split runs deterministic K-means training over a read-only snapshot of an
over-maximum `Ready` source outside write locks and reserves never-reused
identities from the process-local index-wide key pool before opening a write
transaction (two keys `(left, right)` for a non-root split, or three keys
`(new_root, left, right)` for a root split).

For cold and warm level-1 leaves (`level == 1`), `split_or_expose` commits the
entire split in a single write transaction whenever the source's Leaf Counter
`cache_epoch` is unchanged since the read snapshot and the full mutation set
fits the transaction's admission budget. Because every membership change to a
leaf advances that epoch, an unchanged epoch proves all snapshot `LeafEntry`s
and `RecordLocation`s remain current under a strict conflict set
(`Manifest`, `Header(L)`, `LeafCounter(L)`, plus `[Header(P), ChildEntry(P, L)]`
for non-root or `TreeManifest` for root).
The single transaction creates both `Ready` targets with exact counts,
`LeafCenter`s quantized from the trained centroids, re-encoded `LeafEntry` codes,
and repointed `RecordLocation`s; deletes `MaintenanceHint(L)`; switches topology
(installing `ChildEntry(P, left/right)` and removing `ChildEntry(P, L)` with one
`+2/-1` parent `ChildDelta` for non-root, or installing a new level-2 `Ready`
root holding `[left, right]` and updating `TreeManifest.root = new_root` for
root); and retires `L` via transactional range clear (for both root and
non-root).

When a level-1 leaf mutated concurrently (`cache_epoch` advanced), when an
atomic leaf split would exceed the transaction admission budget, or for any
internal partition (`level > 1`), the exact same write transaction falls back
— reusing the already-trained centroids and reserved keys — to atomically
exposing both `ReceivingSplit { source }` targets, installing their incoming
`ChildEntry` edges (into the existing parent for non-root, or into a newly
installed level `L + 1` `Ready` root holding `[old_root, left, right]` with
`TreeManifest.root = new_root` and `old_root.parent_hint = Some(new_root)` for
root), and transitioning `source` directly to `DrainingSplit { left, right }`.
Because targets always have incoming `ChildEntry` edges (and leaf targets have
immutable `LeafCenter`s quantized from their trained centroids), no transient
`Centroid` key is needed.
Because concurrent foreground writes may commit while training runs, exposed
centroids are routing models rather than exact snapshots of later membership,
and exact atomic moves during draining preserve membership correctness.

Exposure and drain batches protect only partition structure, and leaf counts
move through commutative Leaf Counter adds
([ADR 0032](0032-protect-structure-add-aggregates.md)). Redirected foreground
writes validate only `Header(target)`'s inline `ReceivingSplit { source }`, so
they never conflict with draining except on the same moved entry, and a
continuously written source still exposes and drains. Exact source count zero,
read with the source's Leaf Counter protected, is the sole proof of emptiness;
completion always runs the exact same non-root path, promoting both targets to
`Ready` by rewriting only their structure and removing the retired source
without entry rescans or in-place root conversion.
See [Maintenance](../design/maintenance.md#4-split).
