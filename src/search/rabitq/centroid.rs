//! Routing distances between preprocessed vectors and persisted `i8` / `u4`
//! centroid codes.
//!
//! Every leaf encoding center (`LeafCenter`) is an absolute `i8` RaBitQ code
//! `ĉ = t * c`. Routing centroids (`ChildEntry`) use `i8` (`D <= 256` or
//! `level >= 3`) or optimal-clipped 16-level symmetric odd 4-bit codes (`U4`,
//! `g_i = 2 u_i - 15`, `level == 2 && D > 256`).
//! A [`CentroidQuery`] quantizes one preprocessed vector `x` to `i8`
//! (`x̂ = s * a`) so routing compares codes with an exact integer dot:
//! `<x̂, ĉ> = s * t * sum(a_i c_i)`. The integer is identical on every kernel
//! and host, so routing order is deterministic without a floating-point
//! reduction-order contract.

use std::fmt;

use crate::api::{Error, ErrorKind, Result};

use super::codec::{self, CentroidFormat};
use super::dot::CodeDot;

/// A borrowed canonical `i8` code (used by `LeafCenter` RaBitQ encoding and
/// leaf probing without enum dispatch).
#[derive(Clone, Copy, Debug)]
pub(crate) struct I8CodeRef<'a> {
    /// Dequantization scale `t`.
    pub(crate) scale: f32,
    /// Exact `sum(c_i^2)`.
    pub(crate) code_norm_squared: u32,
    /// Signed codes `c` in `[-127, 127]`.
    pub(crate) codes: &'a [i8],
}

impl<'a> I8CodeRef<'a> {
    /// Exact `||ĉ||^2 = t^2 * sum(c_i^2)`.
    #[inline(always)]
    pub(crate) fn norm_sq(&self) -> f64 {
        let scale = f64::from(self.scale);
        scale * scale * f64::from(self.code_norm_squared)
    }

    /// Component `i` of `ĉ` in `f64`, exactly as leaf encoding and
    /// verification use it.
    #[inline]
    pub(crate) fn component(&self, i: usize) -> f64 {
        f64::from(self.scale) * f64::from(self.codes[i])
    }

    /// Widens this `I8` reference into a generic [`CodeRef`].
    #[inline]
    pub(crate) const fn as_code_ref(self) -> CodeRef<'a> {
        CodeRef {
            scale: self.scale,
            code_norm_squared: self.code_norm_squared,
            dimension: self.codes.len(),
            data: CodeData::I8(self.codes),
        }
    }
}

/// Borrowed code payload slice of a [`CodeRef`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum CodeData<'a> {
    /// Contiguous signed `i8` codes (`dimension` bytes).
    I8(&'a [i8]),
    /// Canonical block-128 / 64 / 32 / sequential-pair packed `u4` nibbles
    /// (`dimension.div_ceil(2)` bytes).
    U4(&'a [u8]),
}

/// A borrowed canonical centroid code (`I8` or `U4`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CodeRef<'a> {
    /// Dequantization scale `t`.
    pub(crate) scale: f32,
    /// Exact integer squared norm (`sum(c_i^2)` for `I8`; `sum(g_i^2)` for
    /// nonzero `U4`, `0` for the all-zero `U4` code).
    pub(crate) code_norm_squared: u32,
    /// Vector dimension.
    pub(crate) dimension: usize,
    /// Format-specific code slice.
    pub(crate) data: CodeData<'a>,
}

impl CodeRef<'_> {
    /// Returns the encoding format of this code.
    #[inline]
    pub(crate) const fn format(&self) -> CentroidFormat {
        match self.data {
            CodeData::I8(_) => CentroidFormat::I8,
            CodeData::U4(_) => CentroidFormat::U4,
        }
    }

    /// Exact `||ĉ||^2 = t^2 * code_norm_squared`.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn norm_sq(&self) -> f64 {
        let scale = f64::from(self.scale);
        scale * scale * f64::from(self.code_norm_squared)
    }

    /// Feeds the canonical persistent bytes of this code to `sink` without
    /// allocating (the wire layout of [`super::CentroidCode`] / [`LeafCenter`]).
    pub(crate) fn for_each_wire_chunk(&self, mut sink: impl FnMut(&[u8])) {
        sink(&self.scale.to_bits().to_le_bytes());
        sink(&self.code_norm_squared.to_le_bytes());
        match self.data {
            CodeData::I8(codes) => {
                let (chunks, tail) = codes.as_chunks::<64>();
                for chunk in chunks {
                    sink(&chunk.map(|c| c as u8));
                }
                let mut last = [0_u8; 64];
                for (out, &c) in last.iter_mut().zip(tail) {
                    *out = c as u8;
                }
                sink(&last[..tail.len()]);
            }
            CodeData::U4(packed) => {
                sink(packed);
            }
        }
    }

    /// Component `i` of `ĉ` in `f64`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn component(&self, i: usize) -> f64 {
        match self.data {
            CodeData::I8(codes) => f64::from(self.scale) * f64::from(codes[i]),
            CodeData::U4(packed) => {
                if self.code_norm_squared == 0 {
                    0.0
                } else {
                    let u = codec::unpack_u4_nibble(packed, self.dimension, i);
                    f64::from(self.scale) * f64::from(2 * i32::from(u) - 15)
                }
            }
        }
    }

    /// Appends the dequantized components as `f32` to `out`, for training and
    /// placement over persisted centroids.
    pub(crate) fn dequantize_into(&self, out: &mut Vec<f32>) {
        match self.data {
            CodeData::I8(codes) => {
                let scale = f64::from(self.scale);
                out.extend(codes.iter().map(|&c| (scale * f64::from(c)) as f32));
            }
            CodeData::U4(packed) => {
                codec::dequantize_u4_into(
                    self.scale,
                    self.code_norm_squared,
                    packed,
                    self.dimension,
                    out,
                );
            }
        }
    }
}

/// One preprocessed vector quantized to `i8` for routing against `I8` and `U4`
/// centroid codes.
#[derive(Clone)]
pub(crate) struct CentroidQuery {
    scale: f32,
    codes: Box<[i8]>,
    /// Exact `sum(a_i)` of quantized components in `[-127, 127]`, used by
    /// AVX-512 VNNI `I8` bias removal and `U4` odd-level bias (`-15 * sum(a)`).
    code_sum: i32,
    /// Exact `||x||^2` of the unquantized vector.
    norm_sq: f64,
    kernel: CodeDot,
}

impl CentroidQuery {
    /// Quantizes a finite preprocessed vector.
    pub(crate) fn new(vector: &[f32]) -> Result<Self> {
        let (header, codes, code_sum) = codec::quantize_i8_with_sum(vector)?;
        let norm_sq = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Ok(Self {
            scale: header.scale,
            codes,
            code_sum,
            norm_sq,
            kernel: CodeDot::detect(),
        })
    }

    /// Allocates one reusable query buffer for `dimension` and detects the
    /// fastest supported [`CodeDot`] kernel once; populate it with
    /// [`Self::reload`] or [`Self::reload_code`] before scoring.
    pub(crate) fn new_reusable(dimension: usize) -> Result<Self> {
        CentroidFormat::I8.encoded_len(dimension)?;
        let mut codes = Vec::new();
        codes
            .try_reserve_exact(dimension)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        codes.resize(dimension, 0);
        Ok(Self {
            scale: 0.0,
            codes: codes.into_boxed_slice(),
            code_sum: 0,
            norm_sq: 0.0,
            kernel: CodeDot::detect(),
        })
    }

    /// Builds a query directly from an already-quantized `i8` leaf encoding
    /// center without dequantizing or re-quantizing.
    pub(crate) fn from_i8_center(center: I8CodeRef<'_>) -> Self {
        let code_sum = center.codes.iter().map(|&c| i32::from(c)).sum();
        Self {
            scale: center.scale,
            codes: Box::from(center.codes),
            code_sum,
            norm_sq: center.norm_sq(),
            kernel: CodeDot::detect(),
        }
    }

    /// Quantizes `vector` in place into this buffer, producing bit-identical
    /// routing distances to [`Self::new`] with zero heap allocation.
    #[inline]
    pub(crate) fn reload(&mut self, vector: &[f32]) -> Result<()> {
        let (header, code_sum) = codec::quantize_i8_into(vector, &mut self.codes)?;
        self.scale = header.scale;
        self.code_sum = code_sum;
        self.norm_sq = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Ok(())
    }

    /// Loads an already-quantized `I8` or `U4` centroid code directly into this
    /// buffer without dequantizing to `f32` or re-quantizing.
    #[inline]
    pub(crate) fn reload_code(&mut self, code: CodeRef<'_>) -> Result<()> {
        if code.dimension != self.codes.len() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let s = f64::from(code.scale);
        self.scale = code.scale;
        self.norm_sq = s * s * f64::from(code.code_norm_squared);
        self.code_sum = match code.data {
            CodeData::I8(src) => {
                self.codes.copy_from_slice(src);
                src.iter().map(|&c| i32::from(c)).sum()
            }
            CodeData::U4(packed) => {
                if code.code_norm_squared == 0 {
                    self.codes.fill(0);
                    0
                } else {
                    codec::unpack_u4_to_i8(packed, &mut self.codes)
                }
            }
        };
        Ok(())
    }

    /// Replaces the detected kernel, for cross-kernel parity tests.
    #[cfg(test)]
    pub(super) fn with_kernel(mut self, kernel: CodeDot) -> Self {
        self.kernel = kernel;
        self
    }

    /// Heap bytes owned by this query.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.codes.len()
    }

    /// Routing distance to one code (`I8` or `U4`) of this dimension: squared
    /// Euclidean distance `max(0, ||x||^2 - 2 <x̂, ĉ> + ||ĉ||^2)` when `l2`,
    /// else `-<x̂, ĉ>`.
    #[inline(always)]
    pub(crate) fn distance(&self, l2: bool, code: CodeRef<'_>) -> f64 {
        let dot = match code.data {
            CodeData::I8(right) => self
                .kernel
                .dot_with_left_sum(&self.codes, self.code_sum, right),
            CodeData::U4(packed) => self.kernel.dot_u4_with_left_sum(
                &self.codes,
                self.code_sum,
                packed,
                code.code_norm_squared,
            ),
        };
        self.distance_from_dot(l2, code.scale, code.code_norm_squared, dot)
    }

    /// Computes exact integer dots against `out.len()` contiguous `I8` centroid
    /// codes packed in `codes` (`codes.len() == out.len() * dimension`).
    #[inline]
    pub(crate) fn dot_batch_i8(&self, codes: &[i8], out: &mut [i32]) {
        self.kernel
            .dot_batch(&self.codes, self.code_sum, codes, out);
    }

    /// Computes exact integer dots against `out.len()` contiguous canonical
    /// `U4` packed centroid codes (`packed.len() == out.len() * dimension.div_ceil(2)`).
    #[inline]
    pub(crate) fn dot_batch_u4(&self, packed: &[u8], code_norms: &[u32], out: &mut [i32]) {
        self.kernel
            .dot_batch_u4(&self.codes, self.code_sum, packed, code_norms, out);
    }

    /// Converts one exact integer dot from [`Self::dot_batch_i8`] or
    /// [`Self::dot_batch_u4`] into the bit-identical routing distance returned
    /// by [`Self::distance`].
    #[inline(always)]
    pub(crate) fn distance_from_dot(
        &self,
        l2: bool,
        right_scale: f32,
        right_code_norm_squared: u32,
        dot: i32,
    ) -> f64 {
        let scaled = f64::from(self.scale) * f64::from(right_scale) * f64::from(dot);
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

/// Zero-allocation handle to the runtime-detected exact `i8` centroid dot
/// kernel for code-to-code batch scoring (`assign_super_children`,
/// `compute_shard_remap`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CentroidDot(CodeDot);

impl CentroidDot {
    /// Detects the fastest supported exact `i8` dot kernel once.
    #[inline]
    pub(crate) fn detect() -> Self {
        Self(CodeDot::detect())
    }

    /// Computes exact integer dots of an already-quantized [`I8CodeRef`]
    /// against `out.len()` contiguous `I8` centroid codes without allocating.
    #[inline]
    pub(crate) fn dot_i8_ref_batch(self, left: I8CodeRef<'_>, codes: &[i8], out: &mut [i32]) {
        let left_sum: i32 = left.codes.iter().map(|&c| i32::from(c)).sum();
        self.0.dot_batch(left.codes, left_sum, codes, out);
    }

    /// Converts one exact integer dot between a left code of scale `left_scale`
    /// and a right code of `(right_scale, right_norm_sq)` into its argmin
    /// ranking score (`||ĉ||^2 - 2 <x̂, ĉ>` when `l2`, else `-<x̂, ĉ>`).
    #[inline(always)]
    pub(crate) fn argmin_score_with_scales(
        l2: bool,
        left_scale: f32,
        right_scale: f32,
        right_norm_sq: f64,
        dot: i32,
    ) -> f64 {
        let scaled = f64::from(left_scale) * f64::from(right_scale) * f64::from(dot);
        if l2 {
            right_norm_sq - 2.0 * scaled
        } else {
            -scaled
        }
    }
}

/// Reusable zero-allocation `i8` routing query buffer for batch argmin/top-k
/// placement (Bulk Build scatter routing).
///
/// Reuses one owned `i8` code buffer and one detected [`CodeDot`] kernel across
/// vectors. Ranks `L2` / `InnerProduct` placement by `||ĉ||^2 - 2 <x̂, ĉ>`
/// (dropping the query-constant `||x||^2` term and `.max(0.0)` clamping so
/// nearby centers cannot spuriously tie at zero) and `Cosine` by `-<x̂, ĉ>`.
#[derive(Clone)]
pub(crate) struct CentroidQueryBuf {
    scale: f32,
    code_sum: i32,
    codes: Box<[i8]>,
    kernel: CodeDot,
}

impl CentroidQueryBuf {
    /// Allocates one reusable query buffer for `dimension` and detects the
    /// fastest supported [`CodeDot`] kernel once.
    pub(crate) fn new(dimension: usize) -> Result<Self> {
        CentroidFormat::I8.encoded_len(dimension)?;
        let mut codes = Vec::new();
        codes
            .try_reserve_exact(dimension)
            .map_err(|error| Error::with_source(ErrorKind::LimitExceeded, error))?;
        codes.resize(dimension, 0);
        Ok(Self {
            scale: 0.0,
            code_sum: 0,
            codes: codes.into_boxed_slice(),
            kernel: CodeDot::detect(),
        })
    }

    /// Replaces the detected kernel, for cross-kernel parity tests.
    #[cfg(test)]
    pub(super) fn with_kernel(mut self, kernel: CodeDot) -> Self {
        self.kernel = kernel;
        self
    }

    /// Quantizes one finite preprocessed vector into this buffer in place.
    #[inline]
    pub(crate) fn load(&mut self, vector: &[f32]) -> Result<()> {
        let (header, code_sum) = codec::quantize_i8_into(vector, &mut self.codes)?;
        self.scale = header.scale;
        self.code_sum = code_sum;
        Ok(())
    }

    /// Computes exact integer dots of the currently loaded vector against
    /// `out.len()` contiguous `I8` centroid codes (`codes.len() == out.len() * dim`).
    #[inline]
    pub(crate) fn dot_batch_i8(&self, codes: &[i8], out: &mut [i32]) {
        self.kernel
            .dot_batch(&self.codes, self.code_sum, codes, out);
    }

    /// Computes exact integer dots of the currently loaded vector against
    /// `indices.len()` indexed rows in contiguous `I8` `codes`.
    #[inline]
    pub(crate) fn dot_batch_i8_indexed(&self, codes: &[i8], indices: &[u32], out: &mut [i32]) {
        self.kernel
            .dot_batch_indexed(&self.codes, self.code_sum, codes, indices, out);
    }

    /// Converts one exact integer dot for the currently loaded query into its
    /// argmin ranking score (`||ĉ||^2 - 2 <x̂, ĉ>` when `l2`, else `-<x̂, ĉ>`).
    #[inline(always)]
    pub(crate) fn argmin_score(
        &self,
        l2: bool,
        right_scale: f32,
        right_norm_sq: f64,
        dot: i32,
    ) -> f64 {
        CentroidDot::argmin_score_with_scales(l2, self.scale, right_scale, right_norm_sq, dot)
    }
}

impl fmt::Debug for CentroidQueryBuf {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CentroidQueryBuf([REDACTED])")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::MAX_DIMENSION;
    use crate::search::rabitq::dot::CodeDot;
    use crate::search::rabitq::{CentroidCode, LeafCenter};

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
            let left = LeafCenter::quantize(&vector(1, dimension)).unwrap();
            let right = LeafCenter::quantize(&vector(2, dimension)).unwrap();
            let mut pairs = vec![
                (left.i8_ref().codes.to_vec(), right.i8_ref().codes.to_vec()),
                // Extreme magnitudes exercise the largest accumulator and bias.
                (extreme(1, dimension), extreme(1, dimension)),
                (extreme(-1, dimension), extreme(1, dimension)),
                (extreme(-1, dimension), extreme(-1, dimension)),
            ];
            pairs.push((right.i8_ref().codes.to_vec(), left.i8_ref().codes.to_vec()));
            for (l, r) in &pairs {
                let expected: i32 = l
                    .iter()
                    .zip(r)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum();
                let left_sum: i32 = l.iter().map(|&v| i32::from(v)).sum();
                for kernel in CodeDot::supported() {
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
    fn every_u4_kernel_returns_exact_integer_dot_and_batch_matches_single() {
        for dimension in [
            1,
            3,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            257,
            300,
            384,
            768,
            1_000,
            1_536,
            MAX_DIMENSION,
        ] {
            let query_vec = vector(41 + dimension as u64, dimension);
            let query = CentroidQuery::new(&query_vec).unwrap();
            let q_codes: &[i8] = &query.codes;
            let q_sum = query.code_sum;
            let counts: &[usize] = if dimension == MAX_DIMENSION {
                &[0, 1, 4, 5]
            } else {
                &[0, 1, 2, 3, 4, 5, 7, 8, 65]
            };
            let max_count = *counts.last().unwrap();
            let row_bytes = dimension.div_ceil(2);
            let mut centroids = Vec::with_capacity(max_count);
            let mut packed = Vec::with_capacity(max_count * row_bytes);
            let mut norms = Vec::with_capacity(max_count);
            for i in 0..max_count {
                let code = match i {
                    0 => CentroidCode::quantize_u4(&vec![0.0_f32; dimension]).unwrap(),
                    1 => CentroidCode::quantize_u4(&vec![1.0_f32; dimension]).unwrap(),
                    2 => CentroidCode::quantize_u4(&vec![-1.0_f32; dimension]).unwrap(),
                    _ => CentroidCode::quantize_u4(&vector(200 + i as u64, dimension)).unwrap(),
                };
                let cr = code.code_ref();
                let CodeData::U4(bytes) = cr.data else {
                    panic!("expected U4 code");
                };
                packed.extend_from_slice(bytes);
                norms.push(cr.code_norm_squared);
                centroids.push(code);
            }

            let expected_dots: Vec<i32> = centroids
                .iter()
                .map(|c| {
                    let cr = c.code_ref();
                    if cr.code_norm_squared == 0 {
                        return 0;
                    }
                    let CodeData::U4(bytes) = cr.data else {
                        panic!("expected U4 code");
                    };
                    (0..dimension)
                        .map(|d| {
                            let u = codec::unpack_u4_nibble(bytes, dimension, d);
                            let g = 2 * i32::from(u) - 15;
                            i32::from(q_codes[d]) * g
                        })
                        .sum()
                })
                .collect();

            for &count in counts {
                let slice = &packed[..count * row_bytes];
                let norm_slice = &norms[..count];
                for kernel in CodeDot::supported() {
                    let mut out = vec![i32::MIN; count];
                    kernel.dot_batch_u4(q_codes, q_sum, slice, norm_slice, &mut out);
                    assert_eq!(
                        out,
                        expected_dots[..count],
                        "{kernel:?} u4 dim={dimension} count={count}"
                    );
                    let qk = CentroidQuery::new(&query_vec).unwrap().with_kernel(kernel);
                    let mut q_out = vec![0_i32; count];
                    qk.dot_batch_u4(slice, norm_slice, &mut q_out);
                    assert_eq!(q_out, expected_dots[..count]);
                    for (idx, &dot) in q_out.iter().enumerate() {
                        let cr = centroids[idx].code_ref();
                        for l2 in [false, true] {
                            assert_eq!(
                                qk.distance_from_dot(l2, cr.scale, cr.code_norm_squared, dot)
                                    .to_bits(),
                                qk.distance(l2, cr).to_bits(),
                                "{kernel:?} u4 dim={dimension} idx={idx} l2={l2}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn distances_are_kernel_independent_and_close_to_exact() {
        let dimension = 768;
        let x = vector(11, dimension);
        let reference = CentroidQuery::new(&x).unwrap();
        for centroid in [
            CentroidCode::quantize_i8(&vector(12, dimension)).unwrap(),
            CentroidCode::quantize_u4(&vector(12, dimension)).unwrap(),
            CentroidCode::quantize_u4(&vec![0.0_f32; dimension]).unwrap(),
        ] {
            for l2 in [false, true] {
                let want = reference.distance(l2, centroid.code_ref());
                for kernel in CodeDot::supported() {
                    let query = CentroidQuery::new(&x).unwrap().with_kernel(kernel);
                    assert_eq!(
                        query.distance(l2, centroid.code_ref()).to_bits(),
                        want.to_bits()
                    );
                }
                // Against the exact distance to the dequantized centroid, only
                // the query's own `i8` quantization error remains.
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
                let xq = LeafCenter::quantize(&x).unwrap().dequantize();
                let error = x
                    .iter()
                    .zip(xq.iter())
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let bound =
                    error * centroid.code_ref().norm_sq().sqrt() * if l2 { 2.0 } else { 1.0 };
                assert!(
                    (want - exact).abs() <= bound + 1e-9,
                    "format={:?} l2={l2} {want} vs {exact}",
                    centroid.format()
                );
            }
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
            let q_codes: &[i8] = &query.codes;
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
                    0 => LeafCenter::quantize(&vector(100 + i as u64, dimension)).unwrap(),
                    1 => {
                        let v: Vec<f32> =
                            extreme(1, dimension).into_iter().map(f32::from).collect();
                        LeafCenter::quantize(&v).unwrap()
                    }
                    2 => {
                        let v: Vec<f32> =
                            extreme(-1, dimension).into_iter().map(f32::from).collect();
                        LeafCenter::quantize(&v).unwrap()
                    }
                    _ => LeafCenter::quantize(&vector(100 + i as u64, dimension)).unwrap(),
                };
                packed.extend_from_slice(code.i8_ref().codes);
                centroids.push(code);
            }

            let expected_dots: Vec<i32> = centroids
                .iter()
                .map(|c| {
                    q_codes
                        .iter()
                        .zip(c.i8_ref().codes)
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
                    qk.dot_batch_i8(slice, &mut q_out);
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
        for dimension in [1, 63, 64, 65, 200, 257, 768] {
            let i8_code = CentroidCode::quantize_i8(&vector(5, dimension)).unwrap();
            let mut bytes = Vec::new();
            i8_code
                .code_ref()
                .for_each_wire_chunk(|chunk| bytes.extend_from_slice(chunk));
            assert_eq!(
                bytes.len(),
                CentroidFormat::I8.encoded_len(dimension).unwrap()
            );
            assert_eq!(
                CentroidCode::decode_format(&bytes, dimension, CentroidFormat::I8).unwrap(),
                i8_code
            );

            let u4_code = CentroidCode::quantize_u4(&vector(6, dimension)).unwrap();
            bytes.clear();
            u4_code
                .code_ref()
                .for_each_wire_chunk(|chunk| bytes.extend_from_slice(chunk));
            assert_eq!(
                bytes.len(),
                CentroidFormat::U4.encoded_len(dimension).unwrap()
            );
            assert_eq!(
                CentroidCode::decode_format(&bytes, dimension, CentroidFormat::U4).unwrap(),
                u4_code
            );
        }
    }

    #[test]
    fn indexed_i8_batch_and_query_buf_match_single_across_every_kernel() {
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
            let query_vec = vector(77 + dimension as u64, dimension);
            let reference = CentroidQuery::new(&query_vec).unwrap();
            let q_codes: &[i8] = &reference.codes;
            let row_count = if dimension == MAX_DIMENSION { 6 } else { 19 };
            let mut packed = Vec::with_capacity(row_count * dimension);
            let mut scales = Vec::with_capacity(row_count);
            let mut norm_sqs = Vec::with_capacity(row_count);
            let mut expected_all = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let code = match r {
                    0 => LeafCenter::quantize(&vec![127.0_f32; dimension]).unwrap(),
                    1 => LeafCenter::quantize(&vec![-127.0_f32; dimension]).unwrap(),
                    _ => LeafCenter::quantize(&vector(300 + r as u64, dimension)).unwrap(),
                };
                let cr = code.i8_ref();
                packed.extend_from_slice(cr.codes);
                scales.push(cr.scale);
                norm_sqs.push(cr.norm_sq());
                let dot: i32 = q_codes
                    .iter()
                    .zip(cr.codes)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum();
                expected_all.push(dot);
            }

            let index_sets: Vec<Vec<u32>> = if dimension == MAX_DIMENSION {
                vec![vec![], vec![5], vec![5, 0, 3, 1], vec![4, 2, 4, 0, 5]]
            } else {
                vec![
                    vec![],
                    vec![0],
                    vec![18, 3],
                    vec![7, 1, 14],
                    vec![18, 0, 9, 4],
                    vec![15, 2, 15, 0, 11],
                    (0..65_u32).map(|i| (i * 7) % row_count as u32).collect(),
                ]
            };

            for kernel in CodeDot::supported() {
                let mut buf = CentroidQueryBuf::new(dimension)
                    .unwrap()
                    .with_kernel(kernel);
                buf.load(&query_vec).unwrap();
                let mut full_dots = vec![i32::MIN; row_count];
                buf.dot_batch_i8(&packed, &mut full_dots);
                assert_eq!(full_dots, expected_all, "{kernel:?} dim={dimension}");

                for idxs in &index_sets {
                    let mut got = vec![i32::MIN; idxs.len()];
                    buf.dot_batch_i8_indexed(&packed, idxs, &mut got);
                    let want: Vec<i32> =
                        idxs.iter().map(|&idx| expected_all[idx as usize]).collect();
                    assert_eq!(got, want, "{kernel:?} dim={dimension} idxs={idxs:?}");
                    for (&idx, &dot) in idxs.iter().zip(&got) {
                        let r = idx as usize;
                        assert_eq!(
                            buf.argmin_score(false, scales[r], norm_sqs[r], dot)
                                .to_bits(),
                            reference
                                .distance_from_dot(false, scales[r], 0, dot)
                                .to_bits()
                        );
                        let expected_l2 = norm_sqs[r]
                            - 2.0 * f64::from(buf.scale) * f64::from(scales[r]) * f64::from(dot);
                        assert_eq!(
                            buf.argmin_score(true, scales[r], norm_sqs[r], dot)
                                .to_bits(),
                            expected_l2.to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inline_i8_rounding_matches_f64_round_at_every_half_boundary() {
        for n in 0..=127_u32 {
            let half = f64::from(n) + 0.5;
            for x in [
                half.next_down().next_down(),
                half.next_down(),
                half,
                half.next_up(),
                f64::from(n),
            ] {
                if (0.0..=127.0 + 1e-12).contains(&x) {
                    let want = x.round().clamp(0.0, 127.0) as u8;
                    let got = ((x + codec::HALF_DOWN) as u8).min(127);
                    assert_eq!(got, want, "mismatch at n={n} x={x:?} ({:#x})", x.to_bits());
                }
            }
        }
        for x in [127.0_f64.next_up(), 127.0 + 1e-12] {
            assert_eq!(((x + codec::HALF_DOWN) as u8).min(127), 127);
        }
    }

    #[test]
    fn reusable_and_code_queries_match_exact_dot_math() {
        for dimension in [1, 7, 32, 64, 128, 257, 320, 768] {
            let query_vec = vector(41, dimension);
            let reference = CentroidQuery::new(&query_vec).unwrap();
            let mut reusable = CentroidQuery::new_reusable(dimension).unwrap();
            reusable.reload(&query_vec).unwrap();

            let i8_target = CentroidCode::quantize_i8(&vector(42, dimension)).unwrap();
            let u4_target = CentroidCode::quantize_u4(&vector(43, dimension)).unwrap();
            for l2 in [false, true] {
                assert_eq!(
                    reusable.distance(l2, i8_target.code_ref()).to_bits(),
                    reference.distance(l2, i8_target.code_ref()).to_bits()
                );
                assert_eq!(
                    reusable.distance(l2, u4_target.code_ref()).to_bits(),
                    reference.distance(l2, u4_target.code_ref()).to_bits()
                );
            }

            let center = LeafCenter::quantize(&vector(44, dimension)).unwrap();
            let from_center = CentroidQuery::from_i8_center(center.i8_ref());
            reusable.reload_code(center.code_ref()).unwrap();
            for l2 in [false, true] {
                assert_eq!(
                    reusable.distance(l2, i8_target.code_ref()).to_bits(),
                    from_center.distance(l2, i8_target.code_ref()).to_bits()
                );
                assert_eq!(
                    reusable.distance(l2, u4_target.code_ref()).to_bits(),
                    from_center.distance(l2, u4_target.code_ref()).to_bits()
                );
            }

            // `reload_code` on a U4 code reproduces exact `<ĉ_left, ĉ_right>` across both targets.
            let u4_left = CentroidCode::quantize_u4(&vector(45, dimension)).unwrap();
            reusable.reload_code(u4_left.code_ref()).unwrap();
            let exact_i8_dot: f64 = (0..dimension)
                .map(|i| u4_left.code_ref().component(i) * i8_target.code_ref().component(i))
                .sum();
            assert!(
                (reusable.distance(false, i8_target.code_ref()) - (-exact_i8_dot)).abs() <= 1e-5
            );
            let exact_u4_dot: f64 = (0..dimension)
                .map(|i| u4_left.code_ref().component(i) * u4_target.code_ref().component(i))
                .sum();
            assert!(
                (reusable.distance(false, u4_target.code_ref()) - (-exact_u4_dot)).abs() <= 1e-5
            );

            // All-zero U4 code reloads cleanly to zero distances.
            let u4_zero = CentroidCode::quantize_u4(&vec![0.0_f32; dimension]).unwrap();
            reusable.reload_code(u4_zero.code_ref()).unwrap();
            assert_eq!(reusable.distance(false, u4_target.code_ref()), 0.0);
            assert_eq!(reusable.distance(false, i8_target.code_ref()), 0.0);
        }
    }
}
