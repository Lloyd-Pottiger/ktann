//! Routing distances between preprocessed vectors and `i8` centroid codes.
//!
//! Every persisted routing centroid (Child Entry, transient split Centroid,
//! and leaf encoding center) is an absolute `i8` RaBitQ code `ĉ = t * c`.
//! A [`CentroidQuery`] quantizes one preprocessed vector `x` the same way
//! (`x̂ = s * a`) so routing compares codes with an exact integer dot:
//! `<x̂, ĉ> = s * t * sum(a_i c_i)`. The integer is identical on every kernel
//! and host, so routing order is deterministic without a floating-point
//! reduction-order contract.

use std::fmt;

use super::CentroidCode;
use super::dot::CodeDot;

/// A borrowed canonical `i8` centroid code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CodeRef<'a> {
    /// Dequantization scale `t`.
    pub(crate) scale: f32,
    /// Exact `sum(c_i^2)`.
    pub(crate) code_norm_squared: u32,
    /// Codes `c` in `[-127, 127]`.
    pub(crate) codes: &'a [i8],
}

impl CodeRef<'_> {
    /// Exact `||ĉ||^2 = t^2 * sum(c_i^2)`.
    #[inline(always)]
    pub(crate) fn norm_sq(&self) -> f64 {
        let scale = f64::from(self.scale);
        scale * scale * f64::from(self.code_norm_squared)
    }

    /// Feeds the canonical persistent bytes of this code to `sink` without
    /// allocating (the wire layout of [`CentroidCode`]).
    pub(crate) fn for_each_wire_chunk(&self, mut sink: impl FnMut(&[u8])) {
        sink(&self.scale.to_bits().to_le_bytes());
        sink(&self.code_norm_squared.to_le_bytes());
        // `i8` and `u8` share size and alignment; the bytes are the
        // two's-complement codes.
        let (chunks, tail) = self.codes.as_chunks::<64>();
        for chunk in chunks {
            sink(&chunk.map(|c| c as u8));
        }
        let mut last = [0_u8; 64];
        for (out, &c) in last.iter_mut().zip(tail) {
            *out = c as u8;
        }
        sink(&last[..tail.len()]);
    }

    /// Component `i` of `ĉ` in `f64`, exactly as leaf encoding and
    /// verification use it.
    #[inline]
    pub(crate) fn component(&self, i: usize) -> f64 {
        f64::from(self.scale) * f64::from(self.codes[i])
    }

    /// Appends the dequantized components `t * c_i` as `f32` to `out`, for
    /// training and placement over persisted centroids.
    pub(crate) fn dequantize_into(&self, out: &mut Vec<f32>) {
        let scale = f64::from(self.scale);
        out.extend(self.codes.iter().map(|&c| (scale * f64::from(c)) as f32));
    }
}

/// One preprocessed vector quantized for routing against centroid codes.
#[derive(Clone)]
pub(crate) struct CentroidQuery {
    code: CentroidCode,
    /// Exact `sum(a_i)` of quantized components in `[-127, 127]`, used by
    /// AVX-512 VNNI kernels to avoid recomputing the query bias per centroid.
    code_sum: i32,
    /// Exact `||x||^2` of the unquantized vector.
    norm_sq: f64,
    kernel: CodeDot,
}

impl CentroidQuery {
    /// Quantizes a finite preprocessed vector.
    pub(crate) fn new(vector: &[f32]) -> crate::api::Result<Self> {
        let code = CentroidCode::quantize(vector)?;
        let code_sum = code.code_ref().codes.iter().map(|&c| i32::from(c)).sum();
        let norm_sq = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Ok(Self {
            code,
            code_sum,
            norm_sq,
            kernel: CodeDot::detect(),
        })
    }

    /// Replaces the detected kernel, for cross-kernel parity tests.
    #[cfg(test)]
    pub(super) fn with_kernel(mut self, kernel: CodeDot) -> Self {
        self.kernel = kernel;
        self
    }

    /// Returns the vector dimension.
    pub(crate) fn dimension(&self) -> usize {
        self.code.dimension()
    }

    /// Heap bytes owned by this query.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.code.heap_bytes()
    }

    /// Routing distance to one code of this dimension: squared Euclidean
    /// distance `max(0, ||x||^2 - 2 <x̂, ĉ> + ||ĉ||^2)` when `l2`, else
    /// `-<x̂, ĉ>`.
    #[inline(always)]
    pub(crate) fn distance(&self, l2: bool, code: CodeRef<'_>) -> f64 {
        let left = self.code.code_ref();
        let dot = self
            .kernel
            .dot_with_left_sum(left.codes, self.code_sum, code.codes);
        self.distance_from_dot(l2, code.scale, code.code_norm_squared, dot)
    }

    /// Computes exact integer dots against `out.len()` contiguous centroid
    /// codes packed in `codes` (`codes.len() == out.len() * self.dimension()`).
    #[inline]
    pub(crate) fn dot_batch(&self, codes: &[i8], out: &mut [i32]) {
        self.kernel
            .dot_batch(self.code.code_ref().codes, self.code_sum, codes, out);
    }

    /// Converts one exact integer dot from [`Self::dot_batch`] into the
    /// bit-identical routing distance returned by [`Self::distance`].
    #[inline(always)]
    pub(crate) fn distance_from_dot(
        &self,
        l2: bool,
        right_scale: f32,
        right_code_norm_squared: u32,
        dot: i32,
    ) -> f64 {
        let scaled =
            f64::from(self.code.code_ref().scale) * f64::from(right_scale) * f64::from(dot);
        if l2 {
            let s = f64::from(right_scale);
            let right_norm_sq = s * s * f64::from(right_code_norm_squared);
            (self.norm_sq - 2.0 * scaled + right_norm_sq).max(0.0)
        } else {
            -scaled
        }
    }
}

impl fmt::Debug for CentroidQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CentroidQuery([REDACTED])")
    }
}

/// Code-to-code distances with the dot kernel detected once, for Local HNSW
/// construction over a body's centroid codes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CodeDistance(CodeDot);

impl CodeDistance {
    /// Detects the dot kernel for this host.
    pub(crate) fn detect() -> Self {
        Self(CodeDot::detect())
    }

    /// Distance between two centroid codes of one dimension, with the same
    /// metric convention as [`CentroidQuery::distance`] (both norms exact).
    #[inline(always)]
    pub(crate) fn distance(self, l2: bool, left: CodeRef<'_>, right: CodeRef<'_>) -> f64 {
        let dot = scaled_dot(self.0, left, right);
        finish(l2, left.norm_sq(), dot, right.norm_sq())
    }
}

/// `<l̂, r̂> = t_l * t_r * sum(l_i r_i)` from the exact integer dot.
#[inline(always)]
fn scaled_dot(kernel: CodeDot, left: CodeRef<'_>, right: CodeRef<'_>) -> f64 {
    f64::from(left.scale) * f64::from(right.scale) * f64::from(kernel.dot(left.codes, right.codes))
}

#[inline(always)]
fn finish(l2: bool, left_norm_sq: f64, dot: f64, right_norm_sq: f64) -> f64 {
    if l2 {
        (left_norm_sq - 2.0 * dot + right_norm_sq).max(0.0)
    } else {
        -dot
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::MAX_DIMENSION;
    use crate::search::rabitq::dot::CodeDot;

    /// Deterministic `[-1, 1)` components from a SplitMix64 stream.
    fn vector(seed: u64, dimension: usize) -> Vec<f32> {
        let mut state = seed;
        (0..dimension)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn every_kernel_returns_the_exact_integer_dot() {
        let extreme = |sign: i8, dimension: usize| vec![127 * sign; dimension];
        for dimension in [1, 3, 31, 32, 33, 63, 64, 65, 768, 1_000, MAX_DIMENSION] {
            let left = CentroidCode::quantize(&vector(1, dimension)).unwrap();
            let right = CentroidCode::quantize(&vector(2, dimension)).unwrap();
            let mut pairs = vec![
                (
                    left.code_ref().codes.to_vec(),
                    right.code_ref().codes.to_vec(),
                ),
                // Extreme magnitudes exercise the largest accumulator and bias.
                (extreme(1, dimension), extreme(1, dimension)),
                (extreme(-1, dimension), extreme(1, dimension)),
                (extreme(-1, dimension), extreme(-1, dimension)),
            ];
            pairs.push((
                right.code_ref().codes.to_vec(),
                left.code_ref().codes.to_vec(),
            ));
            for (l, r) in &pairs {
                let expected: i32 = l
                    .iter()
                    .zip(r)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum();
                let left_sum: i32 = l.iter().map(|&v| i32::from(v)).sum();
                for kernel in CodeDot::supported() {
                    assert_eq!(
                        kernel.dot(l, r),
                        expected,
                        "{kernel:?} dimension={dimension}"
                    );
                    assert_eq!(
                        kernel.dot_with_left_sum(l, left_sum, r),
                        expected,
                        "{kernel:?} dot_with_left_sum dimension={dimension}"
                    );
                }
            }
        }
    }

    #[test]
    fn distances_are_kernel_independent_and_close_to_exact() {
        let dimension = 768;
        let x = vector(11, dimension);
        let centroid = CentroidCode::quantize(&vector(12, dimension)).unwrap();
        let reference = CentroidQuery::new(&x).unwrap();
        for l2 in [false, true] {
            let want = reference.distance(l2, centroid.code_ref());
            for kernel in CodeDot::supported() {
                let query = CentroidQuery::new(&x).unwrap().with_kernel(kernel);
                assert_eq!(
                    query.distance(l2, centroid.code_ref()).to_bits(),
                    want.to_bits()
                );
            }
            // Against the exact distance to the dequantized centroid, only the
            // query's own `i8` quantization error remains.
            let c = centroid.dequantize();
            let exact = if l2 {
                x.iter()
                    .zip(c.iter())
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum::<f64>()
            } else {
                -x.iter()
                    .zip(c.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
            };
            // Cauchy-Schwarz bounds the dot error by `||x - x̂|| * ||ĉ||`.
            let xq = CentroidCode::quantize(&x).unwrap().dequantize();
            let error = x
                .iter()
                .zip(xq.iter())
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                .sqrt();
            let bound = error * centroid.code_ref().norm_sq().sqrt() * if l2 { 2.0 } else { 1.0 };
            assert!(
                (want - exact).abs() <= bound + 1e-9,
                "l2={l2} {want} vs {exact}"
            );
        }
        // Code-to-code distances are symmetric.
        let other = CentroidCode::quantize(&vector(13, dimension)).unwrap();
        let codes = CodeDistance::detect();
        for l2 in [false, true] {
            assert_eq!(
                codes
                    .distance(l2, centroid.code_ref(), other.code_ref())
                    .to_bits(),
                codes
                    .distance(l2, other.code_ref(), centroid.code_ref())
                    .to_bits()
            );
        }
    }

    #[test]
    fn batch_dots_and_distances_match_single_across_every_kernel() {
        let extreme = |sign: i8, dimension: usize| vec![127 * sign; dimension];
        for dimension in [
            1,
            3,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            128,
            768,
            MAX_DIMENSION,
        ] {
            let query_vec = vector(41 + dimension as u64, dimension);
            let query = CentroidQuery::new(&query_vec).unwrap();
            let q_codes = query.code.code_ref().codes;
            let q_sum = query.code_sum;
            let counts: &[usize] = if dimension == MAX_DIMENSION {
                &[0, 1, 4, 5]
            } else {
                &[0, 1, 2, 3, 4, 5, 7, 8, 65]
            };
            let max_count = *counts.last().unwrap();
            let mut centroids = Vec::with_capacity(max_count);
            let mut packed = Vec::with_capacity(max_count * dimension);
            for i in 0..max_count {
                let code = match i {
                    0 => CentroidCode::quantize(&vector(100 + i as u64, dimension)).unwrap(),
                    1 => {
                        let v: Vec<f32> =
                            extreme(1, dimension).into_iter().map(f32::from).collect();
                        CentroidCode::quantize(&v).unwrap()
                    }
                    2 => {
                        let v: Vec<f32> =
                            extreme(-1, dimension).into_iter().map(f32::from).collect();
                        CentroidCode::quantize(&v).unwrap()
                    }
                    _ => CentroidCode::quantize(&vector(100 + i as u64, dimension)).unwrap(),
                };
                packed.extend_from_slice(code.code_ref().codes);
                centroids.push(code);
            }

            let expected_dots: Vec<i32> = centroids
                .iter()
                .map(|c| {
                    q_codes
                        .iter()
                        .zip(c.code_ref().codes)
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum()
                })
                .collect();

            for &count in counts {
                let slice = &packed[..count * dimension];
                for kernel in CodeDot::supported() {
                    let mut out = vec![i32::MIN; count];
                    kernel.dot_batch(q_codes, q_sum, slice, &mut out);
                    assert_eq!(
                        out,
                        expected_dots[..count],
                        "{kernel:?} dim={dimension} count={count}"
                    );
                    let qk = CentroidQuery::new(&query_vec).unwrap().with_kernel(kernel);
                    let mut q_out = vec![0_i32; count];
                    qk.dot_batch(slice, &mut q_out);
                    assert_eq!(q_out, expected_dots[..count]);
                    for (idx, &dot) in q_out.iter().enumerate() {
                        let cr = centroids[idx].code_ref();
                        for l2 in [false, true] {
                            assert_eq!(
                                qk.distance_from_dot(l2, cr.scale, cr.code_norm_squared, dot)
                                    .to_bits(),
                                qk.distance(l2, cr).to_bits(),
                                "{kernel:?} dim={dimension} idx={idx} l2={l2}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wire_chunks_decode_to_the_same_code() {
        for dimension in [1, 63, 64, 65, 200] {
            let code = CentroidCode::quantize(&vector(5, dimension)).unwrap();
            let mut bytes = Vec::new();
            code.code_ref()
                .for_each_wire_chunk(|chunk| bytes.extend_from_slice(chunk));
            assert_eq!(
                bytes.len(),
                super::super::center_encoded_len(dimension).unwrap()
            );
            assert_eq!(CentroidCode::decode(&bytes, dimension).unwrap(), code);
        }
    }
}
