# Allocate non-reusable Logical Index IDs and govern them with manifests

A caller names an index, but the persistent identity is a Logical Index ID
allocated from a monotonic high-water mark and never reused. A recreated index
therefore receives a fresh physical key range, so no incarnation number or
per-ID retirement tombstone is needed, and a stale handle can never retarget a
same-name replacement: every operation validates that its ID-keyed Index
Manifest is still Active with the expected identity.

The manifest is the single authority for an index's immutable configuration and
persistent format version. Open takes only the Index Name and reconstructs
everything from the manifest; schema, metric, quantizer, or Tree Key changes
require a new Logical Index rather than online migration. Create and drop are
single atomic transactions whose unknown outcomes recover by re-reading the
name mapping and manifest — never by allocating another ID, because absence
cannot prove that an uncertain commit will not become visible.

Lifecycle rules live in
[Storage](../design/storage.md#4-persistent-identity-and-lifecycle);
configuration ownership lives in
[Public API](../design/api.md#4-immutable-and-runtime-configuration).
