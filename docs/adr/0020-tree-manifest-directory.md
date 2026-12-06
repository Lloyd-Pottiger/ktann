# Use Tree Manifests as the forest directory

Each lazily created Tree Key has one `TreeManifest` atomically installed with
its fixed `PartitionKey(1)` root, serving both as the key-only directory entry
for broad-query enumeration and as the per-tree `PartitionKey` allocator
high-water mark. KTANN omits a separate Tree ID: the canonical memcomparable
Tree Key is embedded directly in tree, partition, and entry logical keys and
stored in `RecordLocation`, trading repeated key bytes for zero directory
lookup on point routing.

Create validates that the worst-case encoded Tree Key fits within the 8 KiB
limit, and `TreeManifest` reserves Partition Key ranges without per-partition
write locks; empty trees and their manifests remain until index drop. See
[Storage](../design/storage.md#61-manifests-and-serving-values).
