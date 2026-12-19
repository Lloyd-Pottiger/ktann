# Atomic leaf splits with expose-then-drain fallback

A split runs deterministic K-means training over a read-only snapshot of an
over-maximum `Ready` source outside write locks and reserves never-reused
identities from the index-wide key pool before opening a write transaction.

For cold and warm leaves, `split_or_expose` commits the entire split in a
single write transaction whenever the source's Leaf Counter `cache_epoch` is
unchanged since the read snapshot and the mutation set fits the transaction's
admission budget. Because every membership change advances that epoch, an
unchanged epoch proves all snapshot entries and locations remain current under
a small structural + counter conflict set, avoiding intermediate states and
drain round trips on quiet leaves.

When a leaf mutated concurrently, when an atomic split would exceed the
transaction admission budget, or for any internal partition, the same write
transaction falls back—reusing the trained centroids and reserved keys—to
atomically exposing both `ReceivingSplit` targets and transitioning the source
to `DrainingSplit` (for a root split, installing a fresh `Ready` root one level
higher and demoting the former root into a non-root draining child). Because
concurrent foreground writes may commit while training runs, exposed centroids
are routing models rather than exact snapshots of later membership, and exact
atomic moves during draining preserve membership correctness.

Exposure and drain batches protect only partition structure while leaf counts
move through commutative Leaf Counter adds
([ADR 0032](0032-protect-structure-add-aggregates.md)), so redirected
foreground writes conflict with draining only on the same moved entry and a
continuously written source still finishes splitting. Exact source count zero
proves emptiness, and completion always follows the uniform non-root path
without entry rescans or in-place root conversion. Full lock sets and batch
rules live in [Maintenance](../design/maintenance.md#4-split).
