# Use center-relative dimension-adaptive RaBitQ leaves with certified exact reranking

Leaf scans dominate query cost and, on distributed KV storage where leaf bodies
do not stay cached, read bytes from storage on every query. Leaf Entries
therefore persist compact center-relative RaBitQ codes instead of
byte-per-dimension codes, selecting bit-width internally by vector dimension:

- **High dimensions (1-bit sign codes)**: cut scanned bytes roughly sevenfold
  relative to `i8`. At high dimensions, 2-bit codes enlarge leaf bodies by ~67%
  and regress constrained cache and cold FoundationDB scans (`-43%` to `-59%`
  RocksDB / `-51%` FDB at 64 MiB cache, `+45%` cold FDB SSD p95).
- **Low dimensions (2-bit Extended RaBitQ)**: because estimator error scales as
  `1 / sqrt(D - 1)`, 1-bit bounds blow up at low dimensions and amplify random
  `VectorRecord` point reads; exact `O(D log D)` 2-bit magnitude assignment
  halves statistical error with minimal DB-size overhead (`+2%` on SIFT1M) and
  improves throughput across every measured regime (`+53%` cold FDB Redwood SSD,
  `+135%` warm-leaf FDB, `+65%` to `+133%` warm RocksDB) while reusing the same
  FastScan SIMD bit-plane kernels.

Codes are relative to a per-leaf immutable `i8` encoding center: centering is
what makes compact codes precise on real embeddings (absolute sign codes need
over ten times more exact work on Cohere 1M), while an `i8` center performs
identically to `f32`. Bulk Build and splits center each leaf on its trained
centroid, and relocations re-encode moved entries from planning-snapshot
routing vectors so write transactions never read Vector Records. A seeded
orthogonal dyadic Fast Walsh-Hadamard rotation flattens outlier coordinates
deterministically.

Search keeps no separate refinement code: probabilistic error bounds screen for
entries that may be among the nearest set, and certified candidates are
reranked exactly over original `f64` vectors in ascending optimistic-bound
order using geometrically growing read chunks that stop once no remaining bound
can beat the `k`-th exact distance—clearing typical early-stopping points in
1–2 remote RTTs (`-26%` to `-33%` p50 on RTT-realistic FDB at `k = 100`) without
over-reading on local backends. Exact bit-width cutoffs, wire layouts, error
formulas, and chunk sizes live in [Search](../design/search.md#2-leaf-codes)
and [Storage](../design/storage.md).
