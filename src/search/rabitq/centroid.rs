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
}

/// One preprocessed vector quantized for routing against centroid codes.
#[derive(Clone)]
pub(crate) struct CentroidQuery {
    code: CentroidCode,
    /// Exact `sum(a_i)`.
    sum: i32,
    /// Exact `||x||^2` of the unquantized vector.
    norm_sq: f64,
    kernel: CodeDot,
}

impl CentroidQuery {
    /// Quantizes a finite preprocessed vector.
    pub(crate) fn new(vector: &[f32]) -> crate::api::Result<Self> {
        let code = CentroidCode::quantize(vector)?;
        let sum = code.codes().iter().map(|&c| i32::from(c)).sum();
        let norm_sq = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Ok(Self {
            code,
            sum,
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

    /// `<x̂, ĉ>` for each of `N` (1 or 4) codes of this dimension.
    #[inline(always)]
    pub(crate) fn dots<const N: usize>(&self, codes: [CodeRef<'_>; N]) -> [f64; N] {
        let query = self.code.codes();
        let scale = f64::from(self.code.scale());
        let sums = self
            .kernel
            .dot(query, self.sum, codes.map(|code| code.codes));
        std::array::from_fn(|lane| scale * f64::from(codes[lane].scale) * f64::from(sums[lane]))
    }

    /// Routing distance to one code: squared Euclidean distance
    /// `max(0, ||x||^2 - 2 <x̂, ĉ> + ||ĉ||^2)` when `l2`, else `-<x̂, ĉ>`.
    #[inline(always)]
    pub(crate) fn distance(&self, l2: bool, code: CodeRef<'_>) -> f64 {
        let [dot] = self.dots([code]);
        finish(l2, self.norm_sq, dot, code.norm_sq())
    }
}

impl fmt::Debug for CentroidQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CentroidQuery([REDACTED])")
    }
}

/// Distance between two centroid codes of one dimension, with the same
/// metric convention as [`CentroidQuery::distance`] (both norms exact).
pub(crate) fn code_distance(l2: bool, left: CodeRef<'_>, right: CodeRef<'_>) -> f64 {
    let sum = left.codes.iter().map(|&c| i32::from(c)).sum();
    let [dot] = CodeDot::detect().dot(left.codes, sum, [right.codes]);
    let dot = f64::from(left.scale) * f64::from(right.scale) * f64::from(dot);
    finish(l2, left.norm_sq(), dot, right.norm_sq())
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
        for dimension in [1, 3, 31, 32, 33, 63, 64, 65, 768, 1_000] {
            let query = CentroidCode::quantize(&vector(1, dimension)).unwrap();
            let codes: Vec<_> = (0..4)
                .map(|seed| CentroidCode::quantize(&vector(seed + 2, dimension)).unwrap())
                .collect();
            let sum = query.codes().iter().map(|&c| i32::from(c)).sum();
            let expected: Vec<i32> = codes
                .iter()
                .map(|code| {
                    query
                        .codes()
                        .iter()
                        .zip(code.codes())
                        .map(|(&q, &c)| i32::from(q) * i32::from(c))
                        .sum()
                })
                .collect();
            for kernel in CodeDot::supported() {
                let four: [i32; 4] = kernel.dot(
                    query.codes(),
                    sum,
                    std::array::from_fn(|lane| codes[lane].codes()),
                );
                assert_eq!(four.to_vec(), expected, "{kernel:?} dimension={dimension}");
                for (code, &want) in codes.iter().zip(&expected) {
                    assert_eq!(kernel.dot(query.codes(), sum, [code.codes()]), [want]);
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
            let bound = error * centroid.norm_sq().sqrt() * if l2 { 2.0 } else { 1.0 };
            assert!(
                (want - exact).abs() <= bound + 1e-9,
                "l2={l2} {want} vs {exact}"
            );
        }
        // Code-to-code distances are symmetric.
        let other = CentroidCode::quantize(&vector(13, dimension)).unwrap();
        for l2 in [false, true] {
            assert_eq!(
                code_distance(l2, centroid.code_ref(), other.code_ref()).to_bits(),
                code_distance(l2, other.code_ref(), centroid.code_ref()).to_bits()
            );
        }
    }

    #[test]
    fn wire_chunks_match_the_persistent_bytes() {
        for dimension in [1, 63, 64, 65, 200] {
            let code = CentroidCode::quantize(&vector(5, dimension)).unwrap();
            let mut bytes = Vec::new();
            code.code_ref()
                .for_each_wire_chunk(|chunk| bytes.extend_from_slice(chunk));
            assert_eq!(bytes, code.as_bytes().as_ref());
        }
    }
}
