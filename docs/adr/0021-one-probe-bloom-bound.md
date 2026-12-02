# Use one-probe Bloom sizing for an explicit false-positive bound

Status: Superseded in Format v2. Format v2 replaces one-probe sizing
(`m = ceil(n / p)`) with compact enhanced double-hashed multi-probe Bloom
summaries reusing both 64-bit halves `(h1, h2)` of `XXH3-128`:
`m = ceil(-n * ln(p) / (ln 2)^2)` bits (clamped to `1..=u32::MAX`),
`k = round((m / n) * ln 2)` probes (clamped to `1..=255`), and
`probe(i) = (h1 + i*h2 + i*(i+1)/2) mod m` (wrapping `u64` arithmetic).
This reduces Bloom storage by ~5–10x at typical false-positive rates while
eliminating repeated-probe degeneracy. Format v2 also derives `(m, k)`
deterministically from `IndexConfig` rather than persisting them in
`IndexManifest`, enforces one unified 64 KiB worst-case encoded `PartitionSynopsis`
limit across `IndexConfig` and `IndexManifest`, and restricts `MinMaxBloom` to
non-Tree-Key fields. See
[Storage Design](../design/storage.md#62-deterministic-persistent-algorithms)
and [Filtering Design](../design/filtering.md#5-partition-synopsis-classification).

Historical v1 rationale:

MinMaxBloom uses one XXH3 probe and derives `m = ceil(n / p)` persisted bits
from expected distinct count `n` and target false-positive rate `p`. At the
configured cardinality, at most `n` bits can be occupied, so a uniformly hashed
absent value has false-positive probability at most `n / m <= p`. This direct
bound avoids the repeated-probe behavior that makes the usual independent-probe
approximation unsafe for small double-hashed Bloom summaries.

The cost is a larger Synopsis than an optimally sized multi-probe Bloom filter.
Logical Index creation rejects configurations whose complete encoded Synopsis
would exceed 64 KiB instead of weakening the requested rate. Inserting more
than the expected number of distinct values may saturate the Bloom summary and
weaken pruning, but remains conservative; it never becomes a correctness or
split condition. The bit count and single hash count are persisted v1 format
parameters and must be reproduced canonically when reopening the Index
Manifest.
