# Keep exact filter projections and strong leaf synopses

Status: Amended (2026-12-05). `PartitionSynopsis` tracks only synopsis-tracked
non-Tree-Key fields (`MinMax` or `MinMaxBloom`, excluding `SynopsisConfig::None`
and Tree Key fields) in ascending schema order; `IndexConfig::validate` rejects
`MinMaxBloom` on Tree Key fields because per-tree predicate specialization folds
Tree Key fields away before leaf traversal. Schemas with zero synopsis-tracked
non-Tree-Key fields persist neither `Synopsis` nor `DrainSynopsis` keys, and
stray synopsis keys fail closed as `Corruption`. Multi-probe Bloom bit/hash
counts are derived deterministically from `IndexConfig` (without persisting
them redundantly in `IndexManifest`), using enhanced double hashing
`probe(i) = (h1 + i*h2 + i*(i+1)/2) mod m` over both 64-bit halves of
`XXH3-128`, and one unified 64 KiB worst-case encoded synopsis cap is enforced
across `IndexConfig` and `IndexManifest`; see
[Filtering Design](../design/filtering.md#5-partition-synopsis-classification)
and [Storage Design](../design/storage.md#62-deterministic-persistent-algorithms).

## Amendment (2026-12-05)

- **Persisted `LeafEntry` omits Tree Key fields**: Format v1 `LeafEntry` stores
  only non-Tree-Key declared fields in ascending schema order without a count
  prefix (including `SynopsisConfig::None` fields; zero field bytes on
  pure-vector and Tree-Key-only indexes), because Tree Key values are already
  encoded in the enclosing `LogicalKey::LeafEntry` and folded away per tree by
  predicate specialization. `Index::verify` cross-checks both non-Tree-Key
  `LeafEntry` fields and `LogicalKey::LeafEntry` Tree Key against `VectorRecord`.
- **`SynopsisConfig::None` opt-out**: non-Tree-Key fields may configure
  `SynopsisConfig::None` (wire tag `2`) to opt out of `PartitionSynopsis` /
  `DrainSynopsis` maintenance while keeping exact values in `LeafEntry` for
  exact filtering; terms over `None` fields bind to
  `SynopsisSlot::Unindexed { nullable }` and never prune unsafely.
- **`DrainSynopsis` retained**: level-1 `ReceivingSplit` leaves retain the
  `DrainSynopsis` sidecar (subkey `0x09`) whenever the schema has at least one
  synopsis-tracked non-Tree-Key field so background split draining stays
  conflict-isolated from foreground writes to primary `Synopsis` and folds
  atomically on split completion. See
  [Storage Design](../design/storage.md#61-manifests-and-serving-values).

Each Leaf Entry duplicates the record's exact typed filter fields, while each leaf stores a strong conservative synopsis using NULL flags, per-field persisted min-max configuration, and at most four explicitly configured Bloom filters. Values have one explicit NULL representation; strings compare by raw UTF-8 bytes without collation or normalization, and finite f64 values canonicalize negative zero so comparison, Tree Key encoding, and Bloom hashing agree within an index. A schema-ordered binary codec stores each field's synopsis kind, NULL flags, canonical typed extrema, and optional Bloom parameters and bits. Predicate evaluation and synopsis extrema share the same typed comparator: `false < true`, numeric order for i64 and finite f64, raw UTF-8 byte order for strings, and no min/max value for NULL.

Synopsis evaluation internally returns a bit mask of SQL truth values that may occur among the leaf's entries: TRUE, FALSE, and UNKNOWN. The mask ranges over the monotonic historical Synopsis, which is a superset of current entries. Atomic comparisons derive a conservative mask from NULL flags and min-max; Bloom evidence may exclude a value and help prove NoMatch but a hit never proves presence or TRUE. AND, OR, and NOT combine masks with the SQL three-valued truth tables, so NOT swaps TRUE and FALSE possibilities but preserves UNKNOWN. The public pruning result is `NoMatch` if TRUE is impossible, `AllMatch` if TRUE is the only possibility, and `MayMatch` otherwise. Stale extrema/NULL history can weaken AllMatch but cannot make it unsound. Search may omit per-entry predicate evaluation for `AllMatch`; all other visited entries still use their exact Leaf Entry fields. This retains correct arbitrary-NOT behavior that a direct three-state negation cannot provide when NULL is present.

Bloom configuration exposes expected distinct values and target false-positive rate, deterministically persists derived bit/hash counts, and never makes capacity or saturation a correctness or split condition. Creation rejects a configuration whose complete encoded synopsis would exceed 64 KiB rather than silently weakening the requested false-positive rate. Canonical typed values are hashed with a domain-separated XXH3-128 seed defined by the Persistent Format; its two halves drive double hashing `h1 + i*h2`. Saturation only reduces pruning until entries move into newly empty split partitions. Foreground writes serialize synopsis expansion with entry changes, and delete/update never shrink a source synopsis. A new split target starts from the canonical empty synopsis; every actual Leaf Entry move atomically expands only its actual target, and merge uses the same rule. No completion-time rescan or whole-source union occurs, so unrelated source values do not contaminate several targets. An empty leaf has an empty possible-truth mask and therefore yields NoMatch. The added write contention and storage make pre-filter pruning safe without reading source records, while exact Leaf Entry evaluation guarantees the returned filter contract. Every field, including a Tree Key field, maintains its configured leaf synopsis so predicates not fully captured by Tree Key range planning retain the same pruning contract without a separate disabled state.
