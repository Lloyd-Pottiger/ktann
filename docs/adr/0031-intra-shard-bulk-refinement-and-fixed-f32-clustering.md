# ADR 0031: Intra-shard Bulk Build refinement and fixed-order `f32` clustering

Status: Accepted. Partially supersedes items 2 and 5 of
[ADR 0030](0030-sharded-collaborative-bulk-build.md) (removing cross-shard halo
refinement and `max_halo_leaves`). Authoritative contracts live in
[Public API](../design/api.md#72-bulk-build),
[Bulk Build](../design/bulk-build.md), and
[Storage](../design/storage.md#63-build-metadata-and-bulk-file-formats).

## Context

In [ADR 0030](0030-sharded-collaborative-bulk-build.md), Stage 4 cross-shard
halo refinement required per-shard HNSW construction over neighboring shards,
global tree-wide proposal arbitration, cross-shard outbound row slicing, and
multi-round collaborative stage barriers. On 1M-vector benchmarks (`Cohere 1M`
768D Cosine and `SIFT 1M` 128D L2), Stage 4 accounted for 80–90% of total Bulk
Build wall time while imposing a single-tree proposal-memory bottleneck at
10B-vector scale. At the same time, Bulk Build distance scoring during
`ShardPlan` training, Scatter routing, recursive leaf splitting, and refinement
ran in scalar `f64` despite operating on finite `f32` routing vectors.

Controlled same-revision idle-host experiments on Cohere 1M and SIFT 1M showed
that upgrading `ShardPlan` (larger training sample, K-means++ coarse seeding,
exact direct routing up to 256 shards) and running flat balanced Lloyd strictly
inside each Coarse Shard during Stage 3 matches or beats cross-shard Stage 4
halo recall at `r = 2..4` while running 4.9×–9.6× faster overall, lowering peak
RSS, and eliminating all cross-shard refinement coordination.

## Decision

1. **Replace Stage 4 cross-shard halo refinement with Stage 3 intra-shard flat
   balanced Lloyd.**
   - Remove Stage 4 (`STAGE_REFINE_BASE`, `max_halo_leaves` in `plan.bin`,
     cross-shard proposal/outbound scratch files, `BulkBuildReport::refine`, and
     the legacy `src/refinement` HNSW module). Bump `plan.bin` magic to
     `KTANNPL4`.
   - Run flat balanced Lloyd inline inside Stage 3 (`Leaves`) for every shard
     (both heavy and light) using pure-Rust intra-shard neighbor discovery
     (exhaustive for `L_s <= 64`, exact tiled `f32` top-48 for
     `64 < L_s <= 4,096`, and 2-level coarse bucketing for `L_s > 4,096`),
     exact `f64` gain verification on candidate movers, Pass 1 capacity-safe
     greedy moves with top-2 fallback, Pass 2 capacity-neutral 2-way mutual
     swaps, dirty-leaf centroid recomputation, clean-leaf skipping, and `< 0.1%`
     early stopping.
   - Keep K-means++ seeding in `ShardPlan` for strong coarse shard boundaries
     while retaining farthest-first seeding inside recursive leaf partitioning
     to preserve balanced leaf occupancy and single-root 2-level trees on 1M
     workloads.
2. **Use fixed-order non-FMA `f32` `4x2` tiled bulk clustering kernels with
   fail-closed `f64` fallback.**
   - Bulk clustering and routing distance kernels (`ShardPlan`, Scatter batch
     routing, recursive leaf splitting, and Stage 3 Lloyd) use pure safe Rust
     eight-chain `[f32; 8]` non-FMA accumulation with a fixed pairwise tree
     reduction so every tile shape (`1x1`, `1x2`, `4x1`, `4x2`) is bit-identical
     across x86 and ARM ISAs and thread counts.
   - Inputs are checked against `safe_for_f32(max_abs <= 1e16_f32, dim)` and
     fail closed to exact `f64` `routing_distances_validated` on extreme
     magnitudes, underflow risk, or non-finite values.
   - Vector preprocessing (`preprocess_into`), `RaBitQ7` quantization, exact
     search reranking (`ExactQuery`), underfull shard remapping
     (`compute_shard_remap`), centroid `mean` accumulation, and
     `leaf_dispersion` remain strictly in `f64`.
3. **Make `BulkBuildOptions::refinement_rounds` a plain `u8` defaulting to
   `4`.**
   - Collapse `Option<u8>` to `u8` in `0..=5` (`0` disables Stage 3 intra-shard
     refinement; default `4` captures the full intra-shard quality gain with
     minimal wall time via clean-leaf skipping and early stopping).
   - Encode `refinement_rounds` as a plain `u8` in `BuildState`, failing closed
     with `Corruption` for values `> 5`.

## Consequences

- Bulk Build has four stages (`Scatter -> Dedup -> Leaves -> Emit`), zero
  cross-shard refinement scratch files or collaborative round barriers, and
  `O(1)` per-worker RAM at 10B-vector scale with default `refinement_rounds = 4`.
- Partition-local HNSW (`src/search/local_hnsw/`) is used exclusively for serving
  partition-local internal routing graphs, never during leaf construction or
  refinement.
- Cross-ISA and multi-thread build determinism is preserved without `unsafe`
  SIMD intrinsics, while all persistent serving encodings and exact-search
  numerics remain unchanged in `f64`.

## Amendment (2026-12-05)

- **Fixed-order eight-chain `f32` with `f64` fallback extended to online
  internal centroid routing and placement**: item 2's bit-deterministic fixed
  eight-chain non-FMA `f32` reduction (structured as two contiguous `[f32; 4]`
  SIMD accumulators) with fail-closed fixed eight-chain `f64` fallback on
  overflow or subnormal-risk magnitudes is unified as one scalar kernel across
  Bulk Build clustering and online routing/placement
  (`MetricKernel::routing_distance_validated` and
  `MetricKernel::placement_distance_validated`, covering Exact internal search
  routing, partition-local HNSW query and write routing, foreground write
  routing, split training, drain placement, and merge target selection, without
  separate `4x2` tiled or const-N batch wrappers). All callers remain
  bit-identical across x86 and ARM ISAs.
- **Exact reranking remains strictly `f64`**: `ExactQuery` (including fused
  canonical little-endian `f32` decoding over raw `VectorRecord` vector bytes),
  Cosine query/vector normalization, vector preprocessing, RaBitQ quantization
  and least-squares scaling, centroid mean accumulation, and `leaf_dispersion`
  remain strictly in fixed eight-chain `f64`.

See [Search Design §1](../design/search.md#1-vector-and-distance-semantics) and
[Partition-local HNSW](../design/partition-local-hnsw.md#local-graph-algorithm).
