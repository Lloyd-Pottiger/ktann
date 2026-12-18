# Intra-shard Bulk Build refinement and fixed-order `f32` clustering

## Context

Cross-shard halo refinement creates severe write/compute bottlenecks on 1M
benchmarks and a single-tree proposal-memory bottleneck at 10B scale, while
scalar `f64` scoring slows Bulk Build and naive `f32` scoring risks
ISA-dependent rounding differences.

## Decision

1. **Run intra-shard flat balanced Lloyd inside Wave 0 (`EmitShard`).** Use
   bounded intra-shard neighbor discovery rather than cross-shard halo
   refinement, with exact `f64` mover verification, capacity-safe greedy moves
   and 2-way mutual swaps, dirty-leaf centroid updates, clean-leaf skipping,
   and early stopping (`refinement_rounds: u8` in `0..=5`, default `4`).
2. **Train on one bit-deterministic fixed eight-chain non-FMA `f32` kernel
   with `f64` fallback.** Structured as two contiguous `[f32; 4]` SIMD
   accumulators with fail-closed eight-chain `f64` fallback on overflow or
   subnormal-risk magnitudes, this kernel guarantees bit-identical results
   across x86 and ARM ISAs for Bulk Build clustering and split training over
   `f32` centroids. Persisted routing centroids, `CoarsePlan` L1 super-centers,
   `PlanBucket` shard centers, and `BuildPlan` coarse centers (plus optional
   super-centers) are quantized `i8`/`u4` codes (`u4` for level-2 `ChildEntry`s
   when `D > 256`, `i8` for `D <= 256`, upper internal levels `level >= 3`, and
   planning coarse/super centers) scored with exact integer dots
   ([Search](../design/search.md#1-vector-and-distance-semantics)), which are
   bit-identical by construction and 4x–8x smaller to read, broadcast, cache,
   and scan than `f32` centroids. Cosine normalization, preprocessing, RaBitQ
   quantization, centroid means, `leaf_dispersion`, and `ExactQuery` reranking
   remain strictly in `f64`.

See [Bulk Build](../design/bulk-build.md#2-sharded-pipeline) and
[Search](../design/search.md#1-vector-and-distance-semantics).
