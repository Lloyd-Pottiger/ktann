//! Centered 1-bit RaBitQ sketches that pre-screen leaf entries before exact
//! `i8` rough scoring.
//!
//! A [`LeafSketch`] is derived from a decoded leaf body's persistent `i8`
//! codes, never stored: for reconstruction `x̂ = scale * code` and the leaf's
//! own mean reconstruction `c`, it keeps the sign bits of the residual
//! `r = x̂ - c` plus four per-entry factors. Centering on the leaf mean is what
//! makes one bit per dimension precise enough on real embeddings (absolute
//! sign codes need over ten times more `i8` fallbacks), and deriving the center
//! from the body keeps persistent codes centroid-independent, so split and
//! merge still relocate Leaf Entries verbatim (ADR 0009). Building one costs
//! more than a single scan saves, so only leaf bodies decoded into a
//! nonzero-capacity `PartitionCache` derive a sketch.
//!
//! For the quantized query `q̂ = query_scale * a`, the RaBitQ estimator
//! (Gao & Long, SIGMOD 2024) gives
//! `<q̂, x̂> = <q̂, c> + <c, r> + ||r|| * <q̂ - c, r/||r||>`, estimating the last
//! inner product by `<q̂ - c, ō> / <ō, r/||r||>` with `ō = (2b - 1) / sqrt(D)`.
//! Its error is at most `ε · ||q̂ - c|| · ||r|| · sqrt(1 - f²) / (f · sqrt(D - 1))`
//! with high probability, where `f = <ō, r/||r||>`. Search scores an entry
//! exactly only when the optimistic estimate (plus that bound) could still
//! enter the candidate pool, so the sketch changes which entries are scored,
//! never their scores.

use crate::api::Metric;

use super::RaBitQQuery;
use super::score::rough_distance;

/// Confidence multiplier `ε` on the RaBitQ estimator's standard error.
///
/// In an offline Cohere 1M simulation (k = 100, M = 125), `ε = 2.5` lost no
/// Recall@100 while only about 2% of scanned entries reached exact `i8`
/// scoring; `ε = 2.0` lost 0.0001 and `ε = 1.0` lost 0.002.
const BOUND_EPSILON: f64 = 2.5;

/// Smallest leaf that derives a sketch (the default minimum leaf size).
///
/// Only 4-entry batches are screened, and the per-leaf center costs
/// `4 * dimension` bytes, so tiny leaves (for example sparse Tree Keys) would
/// pay cache bytes and build time without saving scans.
pub(crate) const MIN_SKETCH_ENTRIES: usize = 16;

/// Per-entry constants of the centered 1-bit estimator.
#[derive(Clone, Copy, Debug, Default)]
struct EntryFactors {
    /// `<c, r>`.
    center_residual: f32,
    /// `||r||² / sum(|r_i|)`, i.e. `||r|| / (f * sqrt(D))`.
    alpha: f32,
    /// `<c, 2b - 1>`.
    center_signs: f32,
    /// `ε · ||r|| · sqrt(1 - f²) / (f · sqrt(D - 1))`; infinite for entries
    /// that must never be screened.
    error: f32,
}

/// Leaf-centered 1-bit sketch of every entry of one decoded leaf body.
pub(crate) struct LeafSketch {
    /// `u64` words per entry: `dimension.div_ceil(64)`.
    words: usize,
    /// Mean reconstruction `c` of the leaf's entries, zero-padded to `64 * words`.
    center: Box<[f32]>,
    /// `||c||²` in `f64`.
    center_norm_sq: f64,
    /// Residual sign bits, `words` per entry, zero-padded past `dimension`.
    bits: Box<[u64]>,
    factors: Box<[EntryFactors]>,
}

/// Independent `f32` accumulator lanes, so per-entry sums vectorize.
const LANES: usize = 16;

/// `f32` sign bit; a residual is nonnegative (bit set) iff its sign bit is
/// clear, so `-0.0` counts as negative consistently everywhere.
const SIGN_BIT: u32 = 0x8000_0000;

/// Accumulates `[|r|, r², c * r, c * (2b - 1)]` of one 64-component block
/// into lane-parallel sums and returns its packed nonnegative bits.
#[inline(always)]
fn sketch_block(residual: &[f32; 64], center: &[f32; 64], sums: &mut [[f32; LANES]; 4]) -> u64 {
    for (r, c) in residual
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(center.as_chunks::<LANES>().0)
    {
        for lane in 0..LANES {
            sums[0][lane] += r[lane].abs();
            sums[1][lane] += r[lane] * r[lane];
            sums[2][lane] += c[lane] * r[lane];
            // `c * (2b - 1)` by moving the residual's sign bit onto `c`.
            sums[3][lane] += f32::from_bits(c[lane].to_bits() ^ (r[lane].to_bits() & SIGN_BIT));
        }
    }
    // Eight 0/1 flag bytes gather into one byte by a carry-free multiply
    // (`0x0102_0408_1020_4080` moves byte `j`'s low bit to bit `56 + j`).
    let mut flags = [0_u8; 64];
    for (flag, r) in flags.iter_mut().zip(residual) {
        *flag = u8::from(r.to_bits() & SIGN_BIT == 0);
    }
    flags
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .fold(0, |word, (group, &bytes)| {
            let packed = u64::from_le_bytes(bytes).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            word | (packed << (8 * group))
        })
}

/// Per-leaf query terms: `<q̂, c>` and `||q̂ - c||`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SketchProbe {
    query_center: f64,
    distance: f64,
}

impl LeafSketch {
    /// Upper bound on the heap bytes of a sketch over `entries` entries, or
    /// zero when a leaf that size derives none.
    pub(crate) fn estimated_bytes(entries: usize, dimension: usize) -> usize {
        if entries < MIN_SKETCH_ENTRIES {
            return 0;
        }
        let padded = dimension.div_ceil(64) * 64;
        let per_entry = padded / 8 + size_of::<EntryFactors>();
        entries
            .saturating_mul(per_entry)
            .saturating_add(padded * size_of::<f32>())
    }

    /// Derives the sketch of `scales.len()` contiguous `dimension`-wide
    /// validated `i8` codes, or `None` below [`MIN_SKETCH_ENTRIES`].
    pub(crate) fn build(dimension: usize, codes: &[i8], scales: &[f32]) -> Option<Self> {
        if scales.len() < MIN_SKETCH_ENTRIES {
            return None;
        }
        debug_assert_eq!(codes.len(), scales.len() * dimension);
        let len = scales.len();
        let words = dimension.div_ceil(64);
        let padded = words * 64;
        // `f32` loops vectorize; padding past `dimension` stays zero in both
        // `center` and `residual`.
        let mut center = vec![0.0_f32; padded];
        for (code, &scale) in codes.chunks_exact(dimension).zip(scales) {
            for (acc, &component) in center.iter_mut().zip(code) {
                *acc += scale * f32::from(component);
            }
        }
        let inverse_len = 1.0 / len.max(1) as f32;
        center.iter_mut().for_each(|c| *c *= inverse_len);
        let center_norm_sq = center.iter().map(|&c| f64::from(c) * f64::from(c)).sum();

        let mut residual = vec![0.0_f32; padded];
        let mut bits = vec![0_u64; len * words];
        let mut factors = Vec::with_capacity(len);
        let sqrt_dim = (dimension as f64).sqrt();
        let sqrt_dim_m1 = ((dimension.max(2) - 1) as f64).sqrt();
        let tail_mask = match dimension % 64 {
            0 => u64::MAX,
            tail => (1_u64 << tail) - 1,
        };
        for (row, (code, &scale)) in codes.chunks_exact(dimension).zip(scales).enumerate() {
            for ((r, &component), &c) in residual.iter_mut().zip(code).zip(&center) {
                *r = scale * f32::from(component) - c;
            }
            let mut sums = [[0.0_f32; LANES]; 4];
            let row_bits = &mut bits[row * words..(row + 1) * words];
            for ((word, r), c) in row_bits
                .iter_mut()
                .zip(residual.as_chunks::<64>().0)
                .zip(center.as_chunks::<64>().0)
            {
                *word = sketch_block(r, c, &mut sums);
            }
            // Zero padding past `dimension` contributes nothing to the sums
            // but would read as nonnegative.
            row_bits[words - 1] &= tail_mask;
            let [abs_sum, norm_sq, center_residual, center_signs] =
                sums.map(|lanes| lanes.iter().map(|&v| f64::from(v)).sum::<f64>());
            let norm = norm_sq.sqrt();
            let f = abs_sum / (norm * sqrt_dim);
            let gap = (1.0 - f * f).max(0.0);
            let entry = EntryFactors {
                center_residual: center_residual as f32,
                alpha: (norm_sq / abs_sum) as f32,
                center_signs: center_signs as f32,
                error: (BOUND_EPSILON * norm * gap.sqrt() / (f * sqrt_dim_m1)) as f32,
            };
            let finite = [
                entry.center_residual,
                entry.alpha,
                entry.center_signs,
                entry.error,
            ]
            .iter()
            .all(|factor| factor.is_finite());
            // A zero residual leaves no rounding slack, and `f32` overflow or
            // underflow at extreme magnitudes breaks the bound; such entries
            // always reach exact scoring (an infinite error never screens).
            factors.push(if finite && norm_sq > 0.0 && f < 1.0 {
                entry
            } else {
                EntryFactors {
                    error: f32::INFINITY,
                    ..EntryFactors::default()
                }
            });
        }
        Some(Self {
            words,
            center: center.into_boxed_slice(),
            center_norm_sq,
            bits: bits.into_boxed_slice(),
            factors: factors.into_boxed_slice(),
        })
    }

    /// Exact heap bytes owned by this sketch.
    pub(crate) fn heap_bytes(&self) -> u64 {
        (size_of_val(self.center.as_ref())
            + size_of_val(self.bits.as_ref())
            + size_of_val(self.factors.as_ref())) as u64
    }

    /// Computes the per-leaf query terms once before scanning its entries.
    pub(crate) fn probe(&self, query: &RaBitQQuery) -> SketchProbe {
        let query_center = query.scale()
            * query
                .components()
                .iter()
                .zip(self.center.iter())
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum::<f64>();
        let distance_sq = query.quantized_norm_sq() - 2.0 * query_center + self.center_norm_sq;
        SketchProbe {
            query_center,
            distance: distance_sq.max(0.0).sqrt(),
        }
    }

    /// Returns a lower bound (with high probability) on the `i8` rough score
    /// of each of four entries, for screening against the pool cutoff.
    ///
    /// A NaN or infinite result (an unscreenable entry or extreme leaf
    /// magnitudes) must be treated as passing: callers skip an entry only
    /// when the result is strictly worse than the cutoff.
    #[inline(always)]
    pub(crate) fn optimistic_rough4(
        &self,
        metric: Metric,
        query: &RaBitQQuery,
        probe: SketchProbe,
        rows: [usize; 4],
        recon_norm_sq: [f64; 4],
    ) -> [f64; 4] {
        let words = self.words;
        let sums = query.bit_sums(rows.map(|row| &self.bits[row * words..(row + 1) * words]));
        std::array::from_fn(|lane| {
            let entry = self.factors[rows[lane]];
            let sign_dot = query.scale() * f64::from(2 * sums[lane] - query.component_sum());
            let estimate = probe.query_center
                + f64::from(entry.center_residual)
                + f64::from(entry.alpha) * (sign_dot - f64::from(entry.center_signs));
            let upper = estimate + f64::from(entry.error) * probe.distance;
            rough_distance(metric, query.norm_squared(), recon_norm_sq[lane], upper)
        })
    }
}
