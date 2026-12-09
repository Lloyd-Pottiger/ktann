# Store partition authority and entries as independent KV values

A partition stores one single-key `Header` (combining exact count, cache epoch,
advisory `parent_hint`, inline transition state, and internal graph/digest
metadata), optional `Synopsis`, transient `ReceivingSplit`-only `Centroid`, and
each `ChildEntry` or `LeafEntry` (key-identified without duplicated IDs inside
the value body) as independently addressable KV values (with level-1
`ReceivingSplit` `DrainHeader`/`DrainSynopsis` sidecars for drain isolation;
see [ADR 0014](0014-expose-then-drain-splits.md)) rather than one monolithic
partition blob. `VectorRecord`, `RecordLocation`, and `OpaquePayload` are
likewise separate keys under each Record ID so structural moves update only
locations and entries without rewriting vectors or payloads.

Every index-scoped key begins with the big-endian `LogicalIndexId` so index
drop owns one contiguous range, while tree-local keys group by canonical
`TreeKey` and `PartitionKey` so one partition forms one clearable prefix. See
[Storage](../design/storage.md#5-logical-keyspace).
