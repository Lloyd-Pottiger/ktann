# Publish bounded local graph replacements atomically

A Local Graph Index keeps every committed split and merge state searchable by
preparing complete flat-CSR graph replacements privately outside write
transactions and publishing replacement descriptors, chunks, and obsolete tail
deletes in the same transaction as the topology and `Header::cache_epoch`
update (state-only transitions preserve epoch and graph bytes). This avoids a
separate graph generation, staging namespace, or asynchronous graph cleanup
protocol.

Internal partitions below `GRAPH_MIN_NODES` (64) persist no graph records;
crossing that threshold builds or deletes graph records atomically. Bounded
internal capacity, single-receiver drains, and a shared authority envelope
keep complete graph/topology replacements within backend transaction limits.
Stale sources or unknown commit outcomes return to topology rediscovery rather
than replaying prepared mutations, and prepared immutable bodies enter
`PartitionCache` only after known successful commit. See
[Partition-local HNSW](../design/partition-local-hnsw.md) and
[Maintenance](../design/maintenance.md#7-graph-aware-topology).
