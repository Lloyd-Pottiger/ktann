# Store an engine-owned Vector Record with the index

KTANN owns and versions the Vector Record containing the vector (`f32` by
default, or opt-in canonical IEEE 754 binary16 via `VectorPrecision::F16`)
and typed filter fields, while an optional Opaque Payload is stored separately
and fetched only explicitly. The Vector Record, Opaque Payload, Record Location,
and affected index entries commit in the same backend transaction; this rejects
caller-defined source-value encoding in exchange for correctness, exact
reranking, and atomic source/index mutation without callbacks into application
storage.

An existing empty payload (`Some(empty)`) remains distinct from `None`; because
upsert is a full replacement, `None` deletes any previous payload value.
Bounded payload size and vector dimension keep RaBitQ encoding, rotation,
reranking, and complete-source split training bounded across adapters; Create
additionally validates the selected backend's admission limit. See
[Public API](../design/api.md#21-records-and-atomic-mutations) and
[Index configuration](../design/api.md#41-index-configuration).
