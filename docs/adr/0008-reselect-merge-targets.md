# Atomic single-transaction merges with bounded same-level routing

Every leaf and internal merge executes atomically in a single write transaction
(`Ready -> retired`), with no persisted `Merging` state. Index configuration
validation caps `min_leaf_partition_entries` and
`min_internal_partition_entries` against the index's worst-case schema byte
size so every eligible undersized partition (`entry_count < min`) fits within a
single transaction's mutation, physical-byte (`<= 2 MiB`), and affected-byte
(`<= 8 MiB`) limits on all supported backends.

Before writing, a non-empty undersized non-root `Ready` source reads all of its
entries from one read snapshot at `snapshot_epoch` and dynamically selects a
current same-level `Ready` target per entry via bounded O(log N) cached
top-`K` (`K = 16`) descent to the source's level — excluding the source and
reading `Header`s only for top-`K` candidate peers, falling back to a bounded
stop-on-first-`Ready` peer scan only when all top-`K` candidates are
non-`Ready`. Inside the write transaction, the merge protects the source's
exact authority (`Header` plus `LeafCounter` for leaves) and checks
`cache_epoch == snapshot_epoch`, protects every chosen target's structural
`Header` (requiring all to remain `Ready` at the source's level), moves every
entry atomically (updating `RecordLocation`s and commutative `LeafCounter`s for
leaves, or target `Header`s and `ChildDelta`s for internals), removes the
source's unique incoming `ChildEntry` from its parent with one `ChildDelta`,
and retires the source prefix via transactional `clear_range` without leaving
tombstones. Empty sources probe their entry range fail-closed and
update-protect one legal same-level `Ready` witness peer so concurrent
retirements never leave a level without a `Ready` partition.

If no `Ready` target exists, the source remains `Ready` and writable and
reports `FixupExecution::Stalled`. Under concurrent churn (`EpochChanged` on a
hot underfull leaf or exhausted target/parent retries), the merge defers via
`FixupExecution::Contended` into a bounded per-partition exponential cooldown
(`500 ms -> 30 s`, bypassed if the partition grows above its split threshold),
and contended internal merges narrow their retry onto a single nearest `Ready`
peer of the source's mean centroid. Level-1 leaf roots never merge; when an
internal (`level > 1`) `Ready` root drops to a single child, a single atomic
transaction promotes that sole `Ready` child to `TreeManifest.root` and retires
the old root so shrinking trees do not retain permanent single-child levels.
See [Maintenance](../design/maintenance.md#5-merge) and
[Storage](../design/storage.md#8-partition-deletion).
