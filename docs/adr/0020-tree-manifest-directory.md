# Use Tree Manifests as the forest directory and root authority

Each lazily created Tree Key has one `TreeManifest` atomically installed with
its initial `PartitionKey(1)` leaf root, serving both as the directory entry
for broad-query enumeration and as the authoritative pointer to the tree's
current `Ready` root `PartitionKey`. When a root splits, `TreeManifest`
advances atomically to a freshly allocated level `L + 1` root so every
partition's level is immutable and the root never enters `DrainingSplit`.
Partition Key allocation is decoupled into one index-wide
`PartitionKeyAllocator` ([ADR 0013](0013-stable-partition-identity.md)). KTANN
omits a separate Tree ID: the canonical memcomparable Tree Key is embedded
directly in tree, partition, and entry logical keys and stored in
`RecordLocation`, trading repeated key bytes for zero directory lookup on
point routing, while a process-local advisory `RootHintCache` keeps
steady-state single-tree reads and writes at zero extra round trips.

Create validates that the worst-case encoded Tree Key fits within the 8 KiB
limit; empty trees and their manifests remain until index drop. See
[Storage](../design/storage.md#61-manifests-and-serving-values).
