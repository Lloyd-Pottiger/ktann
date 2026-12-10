# Atomic leaf splits with expose-then-drain fallback

A split runs deterministic K-means training over a read-only snapshot of an
over-maximum `Ready` source outside write locks and reserves two never-reused
target identities from the process-local key pool before opening a write
transaction.

For cold and warm level-1 leaves (`level == 1`), `split_leaf_atomic` commits the
entire split in a single write transaction whenever the source's Leaf Counter
`cache_epoch` is unchanged since the read snapshot and the full mutation set
fits the transaction's admission budget. Because every membership change to a
leaf advances that epoch, an unchanged epoch proves all snapshot `LeafEntry`s
and `RecordLocation`s remain current under a strict 5-key conflict set
(`Manifest`, `Header(L)`, `LeafCounter(L)`, `Header(P)`, `ChildEntry(P, L)`;
or 3 keys for root).
The single transaction creates both `Ready` targets with exact counts, exact
`PartitionSynopsis`es, `LeafCenter`s quantized from the trained centroids,
re-encoded `LeafEntry` codes, repointed `RecordLocation`s,
and no transient centroids; emits one `+2/-1` parent `ChildDelta`
(or promotes root `PartitionKey(1)` in place using point deletes only); deletes
`MaintenanceHint(L)`; and retires a non-root source via transactional range
clear or point deletes.

When a level-1 leaf mutated concurrently (`cache_epoch` advanced), when an
atomic leaf split would exceed the transaction admission budget, or for any
internal partition (`level > 1`), the exact same write transaction falls back
— reusing the already-trained centroids and reserved target keys — to
atomically exposing both `ReceivingSplit { source }` targets with transient
`LogicalKey::Centroid` keys, installing their incoming `ChildEntry` edges, and
transitioning the source from `Ready` to `DrainingSplit { left, right }`.
Because concurrent foreground writes may commit while training runs, exposed
centroids are routing models rather than exact snapshots of later membership,
and exact atomic moves during draining preserve membership correctness.

Exposure and drain batches protect only partition structure, and leaf counts
move through commutative Leaf Counter adds
([ADR 0032](0032-protect-structure-add-aggregates.md)). Redirected foreground
writes validate only `Header(target)`'s inline `ReceivingSplit { source }`, so
they never conflict with draining except on the same moved entry or a shared
`Synopsis` expansion, and a continuously written source still exposes and
drains. Exact source count zero, read with the source's Leaf Counter protected,
is the sole proof of emptiness; completion deletes both targets' transient
`Centroid` keys, promotes both targets to `Ready` by rewriting only their
structure, and removes a non-root source or converts root `PartitionKey(1)` in
place without entry rescans. See [Maintenance](../design/maintenance.md#4-split).
