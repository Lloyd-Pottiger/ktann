# Use Tree Manifests as the forest directory and root authority

Each lazily created Tree Key atomically installs one `TreeManifest`
(`tree_key -> (tree_id, root)`), one immutable reverse binding `TreeReverse`
(`tree_id -> tree_key`), and its initial leaf root. `TreeManifest` serves both
as the ordered directory entry for predicate-planned tree enumeration and as
the authoritative pointer to the tree's immutable fixed-width `TreeId` and
current `Ready` root `PartitionKey`. When a root splits, `TreeManifest.root`
advances atomically to a freshly allocated higher-level root while
`TreeManifest.tree_id` never changes, so every partition's level is immutable
and the root never enters `DrainingSplit`.

Both `TreeId`s (for keyed indexes) and `PartitionKey`s are allocated from one
index-wide `KeyAllocator` ([ADR 0013](0013-stable-partition-identity.md)). All
partition, counter, hint, and location keys embed the fixed 8-byte `TreeId`
instead of repeating variable-length `TreeKey` bytes, keeping serving keys
compact independently of `TreeKey` length. Process-local advisory root hints
(a `PartitionCache` tier) keep single-tree reads and writes on cached trees at
zero extra round trips; the trade-off is one extra round trip on a cold or
stale keyed-tree hint to read `TreeManifest`.

Empty trees, their manifests, and their reverse bindings remain until index
drop. Key layouts, initial IDs, and `TreeKey` size bounds live in
[Storage](../design/storage.md#5-logical-keyspace) and
[Public API](../design/api.md#41-index-configuration).
