# Share one persistent format version across index storage and bulk artifacts

The Persistent Format defines Logical Keys, stored values, adapter physical
keys, and byte-determining algorithms (including RaBitQ payloads,
partition-local graphs, and Bulk Build snapshots and files). One format version
(`storage::FORMAT_VERSION`) is stored as a big-endian `u16` in the Index
Manifest and in Bulk Build manifests and file headers because bulk artifacts
share index encodings and change together.

Loading an Index Manifest or bulk file validates its format version and returns
`UnsupportedFormat` on mismatch; malformed or noncanonical bytes return
`Corruption`. See [Storage](../design/storage.md#61-manifests-and-serving-values).
