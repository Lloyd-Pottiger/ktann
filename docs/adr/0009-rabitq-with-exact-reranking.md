# Use absolute RaBitQ leaves with exact reranking

Leaf Entries store centroid-independent absolute RaBitQ codes over rotated
vectors rather than partition-centroid-relative codes so split and merge
relocations copy entries verbatim without re-encoding. Each entry persists a
compact 8-byte header (`scale`, `code_norm_squared`) and contiguous signed `i8`
codes in `[-127, 127]`, paired with a ChaCha8-seeded orthogonal dyadic Fast
Walsh-Hadamard rotation to flatten outlier coordinates deterministically
without `unsafe` or large pair tables.

Approximate search quantizes the rotated query once into signed `i8` components
and scores leaf entries with exact overflow-free `i32` dot accumulation (no
conservative-interval pass), retaining an engine-sized global candidate heap for
original-vector `f64` exact reranking. Lower-bit screening stays out of the
persistent format: cached leaf bodies derive a leaf-centered 1-bit sketch from
the `i8` codes, so entries whose bounded estimate cannot enter the heap skip
`i8` scoring without centroid-relative persistent codes. See
[Search](../design/search.md#2-absolute-rabitq-format) and
[Storage](../design/storage.md#62-deterministic-persistent-algorithms).
