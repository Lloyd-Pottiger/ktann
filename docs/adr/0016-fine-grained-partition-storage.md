# Store partition authority and entries as independent KV values

A partition stores one structural `Header` (advisory `parent_hint`, inline
transition state, and for internal partitions exact count, cache epoch, and
`child_digest` metadata), a level-1 `LeafCounter` holding the leaf's exact count
and cache epoch ([ADR 0032](0032-protect-structure-add-aggregates.md)), an
immutable level-1 `LeafCenter`, internal `ChildDelta` epoch logs, and each
`ChildEntry` or `LeafEntry` (key-identified without duplicated IDs inside the
value body) as independently addressable KV values rather than one monolithic
partition blob. `VectorRecord`, `RecordLocation`, and `OpaquePayload` are
likewise separate keys under each Record ID so structural moves update only
locations and entries without rewriting vectors or payloads.

Every index-scoped key begins with the big-endian `LogicalIndexId` so index
drop owns one contiguous range, while tree-local keys group by immutable
8-byte `TreeId` and `PartitionKey` so one partition forms one clearable prefix
with fixed-size keys independent of `TreeKey` length, alongside one immutable
`TreeReverse` entry (`0x04 / [tree_id] / [0u64]`) per tree binding `TreeId`
back to its canonical `TreeKey`. See
[Storage](../design/storage.md#5-logical-keyspace).
