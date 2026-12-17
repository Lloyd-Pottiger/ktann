# Share one persistent format version across index storage and bulk artifacts

The Persistent Format defines Logical Keys, stored values, adapter physical
keys, and byte-determining algorithms (including RaBitQ payloads and Bulk Build
framed boundary tokens: `BuildSpec`, `BuildPlan`, `ScatterSummary`, `ShardMap`,
`ShardUpper`, `WriterGrant`, and `UnitReceipt`). One format version
(`storage::FORMAT_VERSION`) is stored as a big-endian `u16` in the Index
Manifest and in Bulk Build framed boundary tokens because they share index
encodings and change together.

Loading an Index Manifest or Bulk Build boundary token validates its format
version and returns `UnsupportedFormat` on mismatch; malformed or noncanonical
bytes return `Corruption`. See
[Storage](../design/storage.md#61-manifests-and-serving-values).
