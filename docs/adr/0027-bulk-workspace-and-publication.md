# Durable workspace ownership and exclusive-lock reclamation

Filesystem scratch created during disk-backed or multi-worker Bulk Builds
cannot commit atomically with KV transactions and must still be reclaimed safely
if the index prefix is aborted or dropped. Whenever a build spills to disk or
runs collaboratively, Bulk Build persists a minimal namespace-scoped
`BuildWorkspace` ledger (outside the index prefix) naming a random token-owned
directory under the configured workspace root.

Native workspace I/O holds a shared advisory lock on the workspace root;
cleanup acquires an exclusive advisory lock, verifies in KV that the index is no
longer `Building` and no unexpired collaborative `BuildUnit` lease remains,
durably deletes the token directory, and then deletes the `BuildWorkspace`
ledger. Caller-owned workspace roots and `InputSnapshot` directories are never
removed. See [Bulk Build](../design/bulk-build.md#6-abort-and-cleanup) and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).
