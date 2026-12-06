# Store an engine-owned Vector Record with the index

KTANN owns and versions the Vector Record containing the original `f32` vector
and typed filter fields, while an optional Opaque Payload is stored separately
and fetched only explicitly. The Vector Record, Opaque Payload, Record Location,
and affected index entries commit in the same backend transaction; this rejects
caller-defined source-value encoding in exchange for correctness, exact
reranking, and atomic source/index mutation without callbacks into application
storage.

Opaque Payload accepts `0..=64 KiB` raw bytes. `Some(empty)` is an existing
empty payload and remains distinct from `None`; because upsert is a full
replacement, `None` deletes any previous payload value. Dimension is bounded to
`1..=16,384` as an algorithm and resource-safety cap so RaBitQ encoding,
rotation, reranking, and complete-source split training stay bounded; Create
additionally validates the selected backend's admission limit.
