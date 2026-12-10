# Use center-relative 1-bit RaBitQ leaves with certified exact reranking

Leaf scans dominate query cost and, on distributed KV storage where leaf bodies
do not stay cached, read bytes from storage on every query. Leaf Entries
therefore persist 1-bit RaBitQ codes (sign bits plus five `f32` factors,
`20 + D / 8` bytes) instead of byte-per-dimension codes, cutting scanned bytes
about sevenfold at `D = 768`. Codes are relative to a per-leaf immutable
encoding center stored once per leaf as an absolute `i8` RaBitQ code: centering
is what makes one bit per dimension precise on real embeddings (absolute sign
codes need over ten times more exact work in a Cohere 1M simulation), while an
`i8` center performs identically to an `f32` one. Bulk Build and splits center
each leaf on its (trained) centroid, and every relocation re-encodes moved
entries from planning-snapshot routing vectors, so no write transaction reads
Vector Records. A ChaCha8-seeded orthogonal dyadic Fast
Walsh-Hadamard rotation flattens outlier coordinates deterministically.

Search does not keep a separate refinement code. Probabilistic (`2 σ`) error
bounds from the RaBitQ estimator screen for every entry that may be among the
`M` nearest, and the retained set (about 2% of scanned entries at `k = 100`) is
reranked exactly
over original `f64` vectors in ascending optimistic-bound order, stopping once
no remaining bound can beat the `k`-th exact distance. See
[Search](../design/search.md#2-leaf-codes) and
[Storage](../design/storage.md).
