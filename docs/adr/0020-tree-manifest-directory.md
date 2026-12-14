# Use Tree Manifests as the forest directory and root authority

Each lazily created Tree Key atomically installs one `TreeManifest`
(`tree_key -> (tree_id, root)`), one immutable reverse binding `TreeReverse`
(`tree_id -> tree_key`), and its initial `PartitionKey(1)` leaf root.
`TreeManifest` serves both as the ordered directory entry for predicate-planned
tree enumeration and as the authoritative pointer to the tree's immutable
8-byte `TreeId` and current `Ready` root `PartitionKey`. When a root splits,
`TreeManifest.root` advances atomically to a freshly allocated level `L + 1`
root while `TreeManifest.tree_id` never changes, so every partition's level is
immutable and the root never enters `DrainingSplit`.

Both `TreeId`s (for keyed indexes; zero-Tree-Key indexes use fixed `TreeId(1)`)
and `PartitionKey`s are allocated from one index-wide `KeyAllocator`
([ADR 0013](0013-stable-partition-identity.md)). All partition keys,
`LeafCounter`s, `MaintenanceHint`s, and `RecordLocation`s embed the fixed
8-byte `TreeId` instead of repeating variable-length `TreeKey` bytes, keeping
partition and location keys compact and independent of up-to-8 KiB `TreeKey`s.
A process-local, byte-bounded two-generation advisory `RootHintCache`
(`(LogicalIndexId, TreeKey) -> (TreeId, root)`) keeps single-tree reads and
writes on cached trees at zero extra round trips. The cost of compact keys is
that a keyed tree missing from the cache, or whose hint is stale, needs one
extra round trip to learn its `TreeId` and root from `TreeManifest`.

Create validates that the worst-case encoded Tree Key fits within the 8 KiB
limit; empty trees, their manifests, and their reverse bindings remain until
index drop. See [Storage](../design/storage.md#61-manifests-and-serving-values).
