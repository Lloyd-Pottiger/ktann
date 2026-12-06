# Use RaBitQ7 leaves with exact reranking

Status: Amended (2026-12-06). Conservative approximate intervals,
`reconstruction_error_upper`, 12-byte headers, `i16` query quantization, the
64-candidate rerank floor, and the three-round Fisher-Yates Givens rotation
below are superseded by the 8-byte contiguous `i8` code format, signed `i8`
query quantization, engine-sized rerank floor of 16, and randomized dyadic
FWHT rotation in [Search Design §2](../design/search.md#2-absolute-rabitq-format),
[§3](../design/search.md#3-query-quantization-and-approximate-scoring),
[§6.3](../design/search.md#63-candidate-selection), and
[Storage Design §6.2](../design/storage.md#62-deterministic-persistent-algorithms).
Historical amendments and the original decision below are retained for context.

## Amendment (2026-12-06)

- **Randomized dyadic FWHT rotation**: replaces the three-round ChaCha8
  Fisher-Yates Givens pair schedule (`u16` pair tables) with a ChaCha8-seeded
  orthogonal dyadic Fast Walsh-Hadamard Transform (exact identity at `d = 1`;
  `3` rounds for small dimensions `2 <= d < 32` so tiny sign spaces cannot
  collapse to a signed permutation; `2` rounds for `d >= 32`; contiguous `u8`
  `0x00`/`0x80` sign masks fused with power-of-2 radix-4 WHT or orthogonal
  half-butterfly + alternating left-to-right / right-to-left dyadic WHT blocks
  for non-power-of-2 dimensions; strict non-FMA IEEE-754 `f32` arithmetic).
  Schedule memory shrinks 3x (`256 B` at `d = 128`, `1,536 B` at `d = 768`,
  `32 KiB` at `d = 16,384`), `Rotation::new` runs ~9–10x faster,
  `Rotation::apply_in_place` runs ~1.2–1.5x faster across `d = 64..16,384`, and
  global mixing materially flattens outlier/spiky dimensions (e.g. +3.97 dB
  Cosine / +3.67 dB IP RaBitQ7 distance SNR and -34% peak-to-norm ratio on real
  Cohere-1M `d = 768`, +0.13 dB SNR / +0.18 pp rough R@10 on real SIFT1M
  `d = 128`, and +5.8–7.3 dB on adversarial spiky distributions).

## Amendment (2026-12-05)

- **Conservative intervals removed**: `rounding.rs`, `interval.rs`,
  `IntervalParams`, `ApproximateDistance`, `RoughScore`,
  `reconstruction_error_upper`, and the post-traversal interval-overlap
  exclusion pass are removed. Global rough top-`M` selection ranks directly on
  the rough RaBitQ distance and exact reranking computes exact `f64` distances
  for every admitted candidate.
- **8-byte persistent header**: persistent contiguous `i8` RaBitQ payloads
  shrink from `12 + dimension` to `8 + dimension` bytes: an 8-byte little-endian
  header (`scale: f32`, `code_norm_squared: u32`) followed directly by
  `dimension` signed `i8` codes in `[-127, 127]` (`0x80` = `-128` rejected
  fail-closed), with single-pass fused decode into columnar SoA `LeafBody`
  buffers (`recon_norm_sq` precomputed for `L2` only).
- **Signed `i8` query quantization**: `RaBitQQuery` quantizes rotated query
  components to `Vec<i8>` in `[-127, 127]` (`s = max(abs(q_i)) / 127`, exact
  overflow-free `i32` dot accumulation up to `MAX_DIMENSION = 16,384`:
  `127 * 127 * 16,384 = 264,257,536 <= i32::MAX`). Safe pure-Rust `dot_i8_i8`
  and 4-way `dot_i8_i8_4` auto-vectorize cleanly to ARM64 NEON `sdot.4s` / x86
  AVX2 `vpdpbusd` with zero recall loss on 1M-scale L2, Cosine, and IP
  benchmarks.
- **Rerank floor lowered to 16**: `DEFAULT_EXACT_RERANK_FLOOR = 16`, sizing the
  exact-rerank candidate pool as `M = min(max(16, k + ceil(k / 4)), 65_536)`
  with fused canonical little-endian `f32` validation and fixed eight-chain
  `f64` reranking directly over raw `VectorRecord` vector bytes (and
  `Ready`-leaf `cache_epoch`-validated cache hits).

Historical notes: the earlier candidate-retention policy adding interval-overlap
entries was previously superseded by the global bounded pool in
[Search Design](../design/search.md#63-candidate-selection), and the scalar-f64
dot policy was superseded by integer query/code scoring in
[Search Design](../design/search.md#3-query-quantization-and-approximate-scoring).
The earlier `i8` code amendment replaced bit-packed 7-bit streams (`[-63, 63]`)
with contiguous two's-complement `i8` codes in `[-127, 127]` (rejecting `-128`
fail-closed), now with the 8-byte header above.

Production leaves use an absolute per-vector RaBitQ7 algorithm rather than a partition-centroid-relative one-bit codec. After metric preprocessing and one persisted index-seeded Givens rotation, each dimension is encoded as one sign bit plus six magnitude bits. The Persistent Format fixes the rotation as three ChaCha8-seeded Fisher-Yates pairing rounds with the fixed f32 coefficient `1/sqrt(2)`, so every process reproduces it. Least-squares rescaling uses the signed integer code (sign applied to magnitude), not the unsigned magnitude. Each Leaf Entry stores its vector-local f32 scale, exact u32 squared integer-code norm, and an upward-rounded f32 reconstruction-error bound. Persisting the integer-code norm makes L2 metadata exactly consistent with the stored scale. No partition quantization parameters exist. Consequently an unchanged entry can copy its RaBitQ7 payload verbatim during split or merge even when the target centroid differs; only insert and a vector-changing upsert re-run preprocessing, rotation, and encoding. KTANN owns and versions the complete codec, rotation generator, and formulas.

Approximate distance and a reconstruction-error bound form a `[lower, upper]` interval for every candidate. Inner product and cosine use query norm times reconstruction error; L2 derives its bound from estimated distance and reconstruction error. Production v1 uses the scalar f64 kernel so the interval has no unaccounted f32/SIMD rounding term. A future optimized kernel is valid only after its proven rounding bound is included in the interval. Non-finite decoded state is Corruption; non-finite arithmetic derived from caller input is InvalidArgument. Rough selection retains the bounded top set plus interval-overlap candidates before original f32 vectors are batch-read and reranked with f64 accumulation; exact rerank ordering within the selected candidates remains distance then RecordId.

The routing pipeline first validates the caller vector, applies cosine normalization when needed while leaving L2 and inner-product vectors unnormalized, and then applies the seeded rotation before RaBitQ7 encoding. Query routing uses the identical preprocessing and rotation. Exact rerank always uses the stored unrotated original vector: cosine recomputes norm/dot in f64, rejects zero vectors, and L2 returns Euclidean distance after squared-distance ranking, while inner product exposes distance as negative dot product. Any non-finite original or derived value is rejected rather than clamped.

The versioned per-entry payload has a fixed 12-byte little-endian header—`scale: f32`, `code_norm_squared: u32`, and `reconstruction_error_upper: f32`—followed by `ceil(dimension / 8)` sign bits and `ceil(6 * dimension / 8)` six-bit magnitude data. Manifest dimension determines the exact payload length, so entries do not repeat dimension or component lengths. Both streams are LSB-first; unused padding must be zero. The Persistent Format also fixes the initial `max_abs / 63` scale, nearest rounding with halfway cases away from zero, positive sign for zero magnitude, the f64 least-squares rescale against fixed integer codes, and the canonical all-zero encoding. Inner-product intervals may be negative. L2 clamps only rough distance and its lower endpoint to zero and requires a finite upper endpoint. Cosine approximate and exact values are not clamped to their theoretical range, so unexpected numeric behavior stays observable rather than hidden.
