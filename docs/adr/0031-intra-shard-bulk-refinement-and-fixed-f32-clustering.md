# Intra-shard Bulk Build refinement and fixed-order `f32` clustering

## Context

Cross-shard halo refinement created an 80–90% Bulk Build bottleneck on 1M
benchmarks and a single-tree proposal-memory bottleneck at 10B scale, while
scalar `f64` scoring slowed Bulk Build and risked ISA-dependent rounding
differences if naively switched to `f32`.

## Decision

1. **Run intra-shard flat balanced Lloyd inside Stage 3 (`Leaves`).** Replace
   cross-shard halo refinement with bounded intra-shard neighbor discovery,
   exact `f64` mover verification, capacity-safe greedy moves and 2-way mutual
   swaps, dirty-leaf centroid updates, clean-leaf skipping, and early stopping
   (`refinement_rounds: u8` in `0..=5`, default `4`). Partition-local HNSW is
   used exclusively for serving internal routing graphs, never during leaf
   construction or refinement.
2. **Train on one bit-deterministic fixed eight-chain non-FMA `f32` kernel
   with `f64` fallback.** Structured as two contiguous `[f32; 4]` SIMD
   accumulators with fail-closed eight-chain `f64` fallback on overflow or
   subnormal-risk magnitudes, this kernel guarantees bit-identical results
   across x86 and ARM ISAs for Bulk Build clustering and split training over
   `f32` centroids. Persisted routing centroids are quantized `i8` codes scored
   with exact integer dots ([Search](../design/search.md#1-vector-and-distance-semantics)),
   which are bit-identical by construction and 4x smaller to read, cache, and
   scan than `f32` centroids. Cosine normalization, preprocessing, RaBitQ
   quantization, centroid means, `leaf_dispersion`, and `ExactQuery` reranking
   remain strictly in `f64`.

See [Bulk Build](../design/bulk-build.md#3-sharded-pipeline) and
[Search](../design/search.md#1-vector-and-distance-semantics).
