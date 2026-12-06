# Expose split targets before draining their source

A split reserves two target identities in `Splitting`, runs deterministic
K-means training over a read-only snapshot outside write locks, and then
atomically creates both `ReceivingSplit` targets, installs their incoming
`ChildEntry` edges, and transitions the source to `DrainingSplit`. Because
concurrent foreground writes may continue while `Splitting`, target centroids
are routing models rather than exact snapshots of later membership, and exact
atomic moves during draining preserve membership correctness.

To avoid write-write contention between redirected foreground inserts and
background split draining on hot level-1 target metadata, `ReceivingSplit`
leaves carry `DrainHeader` and `DrainSynopsis` sidecars updated exclusively by
draining and folded atomically into primary `Header` and `Synopsis` on split
completion. Exact source `Header` count zero is the sole proof of emptiness;
completion removes a non-root source or converts root `PartitionKey(1)` in place
without entry rescans. See [Maintenance](../design/maintenance.md#4-split).
