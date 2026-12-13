# Use center-relative dimension-adaptive RaBitQ leaves with certified exact reranking

Leaf scans dominate query cost and, on distributed KV storage where leaf bodies
do not stay cached, read bytes from storage on every query. Leaf Entries
therefore persist center-relative RaBitQ codes (five `f32` factors plus `B`
bit-planes, `20 + B * 8 * ceil(D / 64)` bytes) instead of byte-per-dimension
codes, with bit-width chosen internally by vector dimension:

- **High dimensions (`D > 256`, `B = 1`)**: 1-bit sign codes (`116` bytes at
  `D = 768`), cutting scanned bytes about sevenfold relative to `i8`. At high
  dimensions, 2-bit codes enlarge leaf bodies by ~67% and regress constrained
  cache and cold FoundationDB scans (`-43%` to `-59%` RocksDB / `-51%` FDB at
  64 MiB cache, `+45%` cold FDB SSD p95).
- **Low dimensions (`D <= 256`, `B = 2`)**: 2-bit Extended RaBitQ codes
  (`g_i ∈ {-3, -1, +1, +3}`, `52` bytes at `D = 128`, only `+16` bytes / `+2%`
  DB size over 1-bit). Because estimator error scales as `1 / sqrt(D - 1)`,
  1-bit bounds blow up at low dimensions and amplify random `VectorRecord`
  point reads; exact `O(D log D)` 2-bit magnitude assignment halves statistical
  error and improves SIFT1M throughput across every measured regime (`+53%`
  cold FDB Redwood SSD with fewer `1007` timeouts, `+135%` warm-leaf FDB,
  `+65%` to `+133%` warm RocksDB, `+18%` uncached RocksDB) while reusing the
  same FastScan SIMD bit-plane kernels.

Codes are relative to a per-leaf immutable encoding center stored once per leaf
as an absolute `i8` RaBitQ code: centering is what makes compact codes precise
on real embeddings (absolute sign codes need over ten times more exact work in
a Cohere 1M simulation), while an `i8` center performs identically to an `f32`
one. Bulk Build and splits center each leaf on its (trained) centroid, and
every relocation re-encodes moved entries from planning-snapshot routing
vectors, so no write transaction reads Vector Records. A ChaCha8-seeded
orthogonal dyadic Fast Walsh-Hadamard rotation flattens outlier coordinates
deterministically.

Search does not keep a separate refinement code. Probabilistic (`2 σ`) error
bounds from the RaBitQ estimator screen for every entry that may be among the
`M` nearest, and the retained set is reranked exactly over original `f64`
vectors in ascending optimistic-bound order. Reranking fetches records in
chunks starting at `min(record_load_batch, max(5 * k, 32))` and following with
`max(2 * k, 32)` doubling up to `record_load_batch`, stopping once no remaining
bound can beat the `k`-th exact distance—clearing typical early-stopping points
in 1–2 remote RTTs (`-26%` to `-33%` p50 on RTT-realistic FDB at `k = 100`)
without over-reading on local backends. See
[Search](../design/search.md#2-leaf-codes) and
[Storage](../design/storage.md).
