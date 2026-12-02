# Use RaBitQ7 leaves with exact reranking

Status: the candidate-retention policy below that adds interval-overlap entries
is superseded by the global bounded pool in
[Search Design](../design/search.md#63-candidate-selection). Current selection
retains at most the global rough-distance budget, then removes nonoverlapping
candidates before exact reads. The codec, conservative interval, and exact
rerank decisions below still apply.

The scalar-f64 approximate-dot policy below is superseded by integer query/code
scoring with conservative bounds for query quantization and final f64 scaling
in [Search Design](../design/search.md#3-conservative-approximate-intervals).

Format v2 revision: the bit-packed 7-bit sign/magnitude streams (`[-63, 63]`)
described below are replaced in Format v2 by contiguous two's-complement `i8`
codes in `[-127, 127]` (`12 + dimension` bytes total, with no redundant `u32`
length prefix on `LeafEntry`), rejecting `-128` (`0x80`) fail-closed on encode
and decode. Initial quantization scales by `max_abs / 127`, integer query
quantization uses `L = min(32767, floor(i32::MAX / (127 * n)))` to preserve
exact `i32` dot accumulation up to `MAX_DIMENSION = 16,384`, and
`reconstruction_error_upper` uses a deterministic 8-lane `f64` sum of squared
residuals `sse` multiplied by an analytical `(1 + 1e-9)` safety factor before
upward-rounded square-root conversion to `f32` (`ceil_sqrt_f32(sse * (1 + 1e-9))`). See
[Search Design](../design/search.md#2-absolute-rabitq-format).

Production leaves use an absolute per-vector RaBitQ7 algorithm rather than a partition-centroid-relative one-bit codec. After metric preprocessing and one persisted index-seeded Givens rotation, each dimension is encoded as one sign bit plus six magnitude bits. The Persistent Format fixes the rotation as three ChaCha8-seeded Fisher-Yates pairing rounds with the fixed f32 coefficient `1/sqrt(2)`, so every process reproduces it. Least-squares rescaling uses the signed integer code (sign applied to magnitude), not the unsigned magnitude. Each Leaf Entry stores its vector-local f32 scale, exact u32 squared integer-code norm, and an upward-rounded f32 reconstruction-error bound. Persisting the integer-code norm makes L2 metadata exactly consistent with the stored scale. No partition quantization parameters exist. Consequently an unchanged entry can copy its RaBitQ7 payload verbatim during split or merge even when the target centroid differs; only insert and a vector-changing upsert re-run preprocessing, rotation, and encoding. KTANN owns and versions the complete codec, rotation generator, and formulas.

Approximate distance and a reconstruction-error bound form a `[lower, upper]` interval for every candidate. Inner product and cosine use query norm times reconstruction error; L2 derives its bound from estimated distance and reconstruction error. Production v1 uses the scalar f64 kernel so the interval has no unaccounted f32/SIMD rounding term. A future optimized kernel is valid only after its proven rounding bound is included in the interval. Non-finite decoded state is Corruption; non-finite arithmetic derived from caller input is InvalidArgument. Rough selection retains the bounded top set plus interval-overlap candidates before original f32 vectors are batch-read and reranked with f64 accumulation; exact rerank ordering within the selected candidates remains distance then RecordId.

The routing pipeline first validates the caller vector, applies cosine normalization when needed while leaving L2 and inner-product vectors unnormalized, and then applies the seeded rotation before RaBitQ7 encoding. Query routing uses the identical preprocessing and rotation. Exact rerank always uses the stored unrotated original vector: cosine recomputes norm/dot in f64, rejects zero vectors, and L2 returns Euclidean distance after squared-distance ranking, while inner product exposes distance as negative dot product. Any non-finite original or derived value is rejected rather than clamped.

The versioned per-entry payload has a fixed 12-byte little-endian header—`scale: f32`, `code_norm_squared: u32`, and `reconstruction_error_upper: f32`—followed by `ceil(dimension / 8)` sign bits and `ceil(6 * dimension / 8)` six-bit magnitude data. Manifest dimension determines the exact payload length, so entries do not repeat dimension or component lengths. Both streams are LSB-first; unused padding must be zero. The Persistent Format also fixes the initial `max_abs / 63` scale, nearest rounding with halfway cases away from zero, positive sign for zero magnitude, the f64 least-squares rescale against fixed integer codes, and the canonical all-zero encoding. Inner-product intervals may be negative. L2 clamps only rough distance and its lower endpoint to zero and requires a finite upper endpoint. Cosine approximate and exact values are not clamped to their theoretical range, so unexpected numeric behavior stays observable rather than hidden.
