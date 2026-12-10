# Atomic leaf splits with expose-then-drain fallback

A split runs deterministic K-means training over a read-only snapshot of an
over-maximum `Ready` source outside write locks and reserves two never-reused
target identities from the process-local key pool before opening a write
transaction.

For cold and warm level-1 leaves (`level == 1`), `split_leaf_atomic` commits the
entire split in a single write transaction whenever `Header(source).cache_epoch()`
is unchanged since the read snapshot and the full mutation set fits the
transaction's admission budget. Because every mutation to a `Ready` leaf bumps
`cache_epoch`, an unchanged epoch proves all snapshot `LeafEntry`s and
`RecordLocation`s remain current under a strict 4-key read-conflict set
(`Manifest`, `Header(L)`, `Header(P)`, `ChildEntry(P, L)`; or 2 keys for root).
The single transaction creates both `Ready` targets with exact counts, exact
`PartitionSynopsis`es, `LeafCenter`s quantized from the trained centroids,
re-encoded `LeafEntry` codes, repointed `RecordLocation`s,
and zero sidecars or transient centroids; emits one `+2/-1` parent `ChildDelta`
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

To eliminate write-write contention between redirected foreground inserts and
background split draining on hot level-1 targets, `ReceivingSplit` leaves carry
`DrainHeader { source }` and `DrainSynopsis` sidecars updated exclusively by
draining (validating `drain.source() == source` without reading `Header(target)`),
while redirected foreground writes validate only `Header(target)`'s inline
`ReceivingSplit { source }` without locking `Header(source)`. Exact source
`Header` count zero is the sole proof of emptiness; completion deletes both
targets' transient `Centroid` keys, folds level-1 `DrainHeader`/`DrainSynopsis`
into primary `Header`/`Synopsis`, promotes both targets to `Ready`, and removes
a non-root source or converts root `PartitionKey(1)` in place without entry
rescans. See [Maintenance](../design/maintenance.md#4-split).
