use proptest::prelude::*;

use crate::api::{ErrorKind, MAX_DIMENSION, Metric};

use super::dot::DotKernel;
use super::{
    BLOCK, BlockBounds, CentroidCode, CentroidFormat, FOUR_BIT_CENTROID_MIN_DIMENSION, LeafCenter,
    RaBitQQuery, SignBlocks, SignFactors, ValidatedRaBitQ, sign,
};

// ---------------------------------------------------------------------------
// `i8` center codec
// ---------------------------------------------------------------------------

#[test]
fn zero_center_has_the_canonical_all_zero_payload() {
    let center = LeafCenter::quantize(&[0.0, -0.0, 0.0]).expect("zero vector is encodable");
    assert_eq!(wire(&center), [0_u8; 11]);
    assert_eq!(center.code_ref().norm_sq(), 0.0);
}

#[test]
fn center_golden_bytes_and_exact_norm() {
    let center = LeafCenter::quantize(&[-1.0, 1.0, 0.5, -0.5]).expect("vector is encodable");
    let expected: &[u8] = &[
        0xc3, 0xcd, 0x00, 0x3c, 0x02, 0x9e, 0x00, 0x00, 0x81, 0x7f, 0x40, 0xc0,
    ];
    assert_eq!(wire(&center), expected);
    let scale = f64::from((318.0_f64 / 40_450.0_f64) as f32);
    assert_eq!(center.code_ref().norm_sq(), scale * scale * 40_450.0);
}

#[test]
fn malformed_centers_fail_closed() {
    let bytes = wire(&LeafCenter::quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable"));
    assert_corruption(LeafCenter::decode(&bytes[..bytes.len() - 1], 3));
    let mut wrong_norm = bytes.clone();
    wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());
    assert_corruption(LeafCenter::decode(&wrong_norm, 3));
    let mut forbidden = bytes;
    forbidden[8] = 0x80;
    assert_corruption(LeafCenter::decode(&forbidden, 3));
    assert_kind(
        LeafCenter::quantize(&[f32::NAN]),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn u4_centroid_codec_boundary_roundtrip_canonical_zero_and_corruption() {
    assert_eq!(FOUR_BIT_CENTROID_MIN_DIMENSION, 257);
    assert_eq!(CentroidFormat::for_child_level(256, 2), CentroidFormat::I8);
    assert_eq!(CentroidFormat::for_child_level(257, 2), CentroidFormat::U4);
    assert_eq!(CentroidFormat::for_child_level(768, 2), CentroidFormat::U4);
    assert_eq!(CentroidFormat::for_child_level(768, 3), CentroidFormat::I8);
    assert_eq!(CentroidFormat::for_child_level(768, 4), CentroidFormat::I8);
    assert!(!CentroidFormat::U4.is_valid_for_dimension(256));
    assert!(CentroidFormat::U4.is_valid_for_dimension(257));

    // All-zero U4 centroid encodes canonically as all-zero bytes and decodes to exact zeros.
    let zero_u4 = CentroidCode::quantize_u4(&vec![0.0_f32; 257]).expect("zero u4");
    let mut zero_wire = Vec::new();
    zero_u4
        .code_ref()
        .for_each_wire_chunk(|chunk| zero_wire.extend_from_slice(chunk));
    assert_eq!(zero_wire.len(), 8 + 129);
    assert!(zero_wire.iter().all(|&b| b == 0));
    let decoded_zero =
        CentroidCode::decode_format(&zero_wire, 257, CentroidFormat::U4).expect("decode zero u4");
    assert_eq!(decoded_zero, zero_u4);
    assert!(decoded_zero.dequantize().iter().all(|&v| v == 0.0));

    // Odd and block-aligned dimensions roundtrip deterministically and fail closed on corruption.
    for dim in [257_usize, 301, 384, 768, 1_536] {
        let vec: Vec<f32> = (0..dim)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0)
            .collect();
        let code = CentroidCode::quantize_for_parent_level(&vec, 2).expect("quantize u4");
        assert_eq!(code.format(), CentroidFormat::U4);
        let mut raw = Vec::new();
        code.code_ref()
            .for_each_wire_chunk(|chunk| raw.extend_from_slice(chunk));
        assert_eq!(raw.len(), 8 + dim.div_ceil(2));
        let decoded =
            CentroidCode::decode_format(&raw, dim, CentroidFormat::U4).expect("decode u4");
        assert_eq!(decoded, code);

        // Truncated or trailing byte fails closed.
        assert_corruption(CentroidCode::decode_format(
            &raw[..raw.len() - 1],
            dim,
            CentroidFormat::U4,
        ));
        let mut trailing = raw.clone();
        trailing.push(0);
        assert_corruption(CentroidCode::decode_format(
            &trailing,
            dim,
            CentroidFormat::U4,
        ));

        // Wrong code_norm_squared fails closed.
        let mut wrong_norm = raw.clone();
        wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());
        assert_corruption(CentroidCode::decode_format(
            &wrong_norm,
            dim,
            CentroidFormat::U4,
        ));

        // Zero scale with nonzero norm fails closed.
        let mut zero_scale = raw.clone();
        zero_scale[0..4].copy_from_slice(&0.0_f32.to_le_bytes());
        assert_corruption(CentroidCode::decode_format(
            &zero_scale,
            dim,
            CentroidFormat::U4,
        ));

        // Negative or non-finite scale fails closed.
        for bad_scale in [-1.0_f32, -0.0_f32, f32::NAN, f32::INFINITY] {
            let mut bad = raw.clone();
            bad[0..4].copy_from_slice(&bad_scale.to_bits().to_le_bytes());
            assert_corruption(CentroidCode::decode_format(&bad, dim, CentroidFormat::U4));
        }

        // For odd dimensions, any nonzero upper padding nibble in the last byte fails closed.
        if dim % 2 == 1 {
            let mut bad_pad = raw.clone();
            *bad_pad.last_mut().unwrap() |= 0x10;
            assert_corruption(CentroidCode::decode_format(
                &bad_pad,
                dim,
                CentroidFormat::U4,
            ));
        }
    }

    // All-zero norm with nonzero payload byte or `-0.0` scale fails closed.
    let mut noncanonical_zero = zero_wire.clone();
    noncanonical_zero[8] = 0x01;
    assert_corruption(CentroidCode::decode_format(
        &noncanonical_zero,
        257,
        CentroidFormat::U4,
    ));
    let mut neg_zero_scale = zero_wire;
    neg_zero_scale[0..4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
    assert_corruption(CentroidCode::decode_format(
        &neg_zero_scale,
        257,
        CentroidFormat::U4,
    ));

    assert_kind(
        CentroidCode::quantize_u4(&[f32::NAN; 257]),
        ErrorKind::InvalidArgument,
    );
}

// ---------------------------------------------------------------------------
// Sign codes
// ---------------------------------------------------------------------------

#[test]
fn sign_code_lengths_follow_whole_words() {
    for (dimension, expected) in [
        (1, 36),
        (64, 36),
        (65, 52),
        (128, 52),
        (256, 84),
        (257, 60),
        (768, 116),
    ] {
        assert_eq!(super::encoded_len(dimension).unwrap(), expected);
    }
    assert_kind(super::encoded_len(0), ErrorKind::InvalidArgument);
    assert_kind(
        super::encoded_len(MAX_DIMENSION + 1),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn sign_codes_round_trip_with_exact_signs_and_zero_padding() {
    for dimension in [70_usize, 300_usize] {
        let planes = usize::from(sign::bits_for_dimension(dimension));
        let words = dimension.div_ceil(64);
        let (vectors, center) = seeded_leaf(dimension, 4, 3, 1.0);
        for vector in &vectors {
            let code = ValidatedRaBitQ::encode(vector, &center).expect("finite vector encodes");
            let bytes = code.as_bytes();
            let (bits, factors) = decode_bits(&code, dimension);
            assert_eq!(bits.len(), planes * words);
            for plane in 0..planes {
                let tail_word = bits[(plane + 1) * words - 1];
                assert_eq!(
                    tail_word >> (dimension % 64),
                    0,
                    "padding bits are zero in plane {plane}"
                );
            }
            let view = center.code_ref();
            for (i, &x) in vector.iter().enumerate() {
                let residual = f64::from(x) - view.component(i);
                // The MSB plane carries the sign bit for both 1-bit and 2-bit codes.
                let msb_word = bits[(planes - 1) * words + i / 64];
                let bit = msb_word >> (i % 64) & 1 == 1;
                assert_eq!(bit, !residual.is_sign_negative());
            }
            let norm: f64 = (0..dimension)
                .map(|i| (f64::from(vector[i]) - view.component(i)).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!((f64::from(factors.residual_norm) - norm).abs() <= 1e-6 * norm);
            assert!(factors.error_unit.is_finite());
            let again = ValidatedRaBitQ::validate_bytes(bytes.clone(), dimension).unwrap();
            assert_eq!(again, code);
        }
    }
}

#[test]
fn two_bit_golden_encoding_is_deterministic_and_exact_on_magnitudes() {
    let center = LeafCenter::origin(4).unwrap();
    // Magnitudes [4, 4, 1, 1] uniquely select u = [3, 3, 1, 1]:
    // f(all-1) = 10 / (sqrt(34)*2) = 0.8575 vs f(top-2=3) = 26 / (sqrt(34)*sqrt(20)) = 0.9971.
    // g = [+3, -3, +1, -1] -> code_val = [3, 0, 2, 1] -> plane0 = 0b1001, plane1 = 0b0101.
    let vector = [4.0_f32, -4.0, 1.0, -1.0];
    let code = ValidatedRaBitQ::encode(&vector, &center).unwrap();
    let (words, factors) = decode_bits(&code, 4);
    assert_eq!(words, vec![0b1001_u64, 0b0101_u64]);
    assert_eq!(factors.center_residual, 0.0);
    assert!((f64::from(factors.residual_norm) - 34.0_f64.sqrt()).abs() < 1e-5);
    assert!((f64::from(factors.alpha) - (34.0 / 26.0)).abs() < 1e-5);
    assert_eq!(factors.center_signs, 0.0);
    assert!(factors.error_unit > 0.0 && factors.error_unit.is_finite());
    // Re-encoding produces byte-identical persistent output.
    let again = ValidatedRaBitQ::encode(&vector, &center).unwrap();
    assert_eq!(code.as_bytes(), again.as_bytes());
}

#[test]
fn degenerate_residuals_have_exact_estimates() {
    // `[127, -127, 0]` quantizes to scale 1.0, so the center is exact in `f32`.
    let on_center = [127.0, -127.0, 0.0];
    let center = LeafCenter::quantize(&on_center).unwrap();
    let factors = factors_of(&ValidatedRaBitQ::encode(&on_center, &center).unwrap(), 3);
    assert_eq!(factors.error_unit, 0.0);
    assert_eq!(
        (factors.alpha, factors.center_signs, factors.residual_norm),
        (0.0, 0.0, 0.0)
    );

    // At `D = 1`, and whenever every `|r_i|` is equal, `r = alpha (2b - 1)`.
    let one_dim = LeafCenter::quantize(&[0.0]).unwrap();
    let factors = factors_of(&ValidatedRaBitQ::encode(&[2.0], &one_dim).unwrap(), 1);
    assert_eq!(factors.error_unit, 0.0);
    assert_eq!(factors.alpha, 2.0);
    let origin = LeafCenter::quantize(&[0.0; 4]).unwrap();
    let factors = factors_of(
        &ValidatedRaBitQ::encode(&[0.5, -0.5, 0.5, 0.5], &origin).unwrap(),
        4,
    );
    assert_eq!(factors.error_unit, 0.0);
}

#[test]
fn malformed_sign_codes_fail_closed() {
    let center = LeafCenter::quantize(&[0.25; 65]).unwrap();
    let vector: Vec<f32> = (0..65).map(|i| (i as f32 * 0.37).sin()).collect();
    let good = ValidatedRaBitQ::encode(&vector, &center)
        .unwrap()
        .into_bytes()
        .to_vec();
    assert!(super::validate(&good, 65).is_ok());
    assert_corruption(super::validate(&good[..good.len() - 1], 65));
    assert_corruption(super::validate(&good, 64));

    let patch = |factor: usize, value: f32| {
        let mut bytes = good.clone();
        bytes[factor * 4..factor * 4 + 4].copy_from_slice(&value.to_le_bytes());
        bytes
    };
    assert_corruption(super::validate(&patch(0, f32::NAN), 65));
    assert_corruption(super::validate(&patch(0, -0.0), 65));
    assert_corruption(super::validate(&patch(0, f32::INFINITY), 65));
    assert_corruption(super::validate(&patch(1, -1.0), 65));
    assert_corruption(super::validate(&patch(2, -1.0), 65));
    assert_corruption(super::validate(&patch(4, -1.0), 65));
    // An unscreenable marker must zero `alpha` and `center_signs`.
    assert_corruption(super::validate(&patch(4, f32::INFINITY), 65));

    // Nonzero padding bits in either bit-plane fail closed for 2-bit codes.
    let plane_bytes = 8 * 65_usize.div_ceil(64);
    for plane in 0..2 {
        let mut padded = good.clone();
        let tail_byte = sign::SIGN_FACTOR_BYTES + (plane + 1) * plane_bytes - 1;
        padded[tail_byte] |= 0x80;
        assert_corruption(super::validate(&padded, 65));
    }

    // High-dimension 1-bit codes also reject nonzero padding bits.
    let center_hi = LeafCenter::quantize(&[0.25; 300]).unwrap();
    let vec_hi: Vec<f32> = (0..300).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut padded_hi = ValidatedRaBitQ::encode(&vec_hi, &center_hi)
        .unwrap()
        .into_bytes()
        .to_vec();
    let last = padded_hi.len() - 1;
    padded_hi[last] |= 0x80;
    assert_corruption(super::validate(&padded_hi, 300));
}

#[test]
fn encoding_rejects_non_finite_inputs_and_dimension_mismatch() {
    let center = LeafCenter::quantize(&[0.0, 0.0]).unwrap();
    assert_kind(
        ValidatedRaBitQ::encode(&[f32::NAN, 0.0], &center),
        ErrorKind::InvalidArgument,
    );
    assert_kind(
        ValidatedRaBitQ::encode(&[1.0], &center),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn debug_output_redacts_codes_centers_and_queries() {
    let center = LeafCenter::quantize(&[1.0, -2.0]).unwrap();
    let centroid = CentroidCode::quantize_i8(&[1.0, -2.0]).unwrap();
    let code = ValidatedRaBitQ::encode(&[3.0, -4.0], &center).unwrap();
    let query = RaBitQQuery::new(&[3.0, -4.0], Metric::L2).unwrap();
    assert_eq!(
        format!("{code:?}"),
        "ValidatedRaBitQ { dimension: 2, bytes: \"[REDACTED]\" }"
    );
    assert_eq!(format!("{center:?}"), "LeafCenter([REDACTED])");
    assert_eq!(format!("{centroid:?}"), "CentroidCode([REDACTED])");
    assert_eq!(format!("{query:?}"), "RaBitQQuery([REDACTED])");
}

// ---------------------------------------------------------------------------
// Distance bounds
// ---------------------------------------------------------------------------

#[test]
fn bounds_bracket_exact_distances_for_nearly_every_entry() {
    for dimension in [128_usize, 384_usize] {
        let (vectors, center) = seeded_leaf(dimension, 512, 11, 1.0);
        let (queries, _) = seeded_leaf(dimension, 1, 12, 1.0);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let query = RaBitQQuery::new(&queries[0], metric).unwrap();
            let mut violations = 0;
            let mut width = 0.0;
            for vector in &vectors {
                let (optimistic, pessimistic) = entry_bounds(&query, &center, vector);
                let exact = exact_distance(metric, &queries[0], vector);
                assert!(optimistic <= pessimistic, "{dimension}D {metric:?}");
                violations += usize::from(!(optimistic <= exact && exact <= pessimistic));
                width += pessimistic - optimistic;
            }
            // `eps = 2` leaves about 4.6% two-sided violations under the
            // estimator's near-Gaussian error.
            assert!(
                violations <= vectors.len() / 10,
                "{dimension}D {metric:?}: {violations}"
            );
            // Bounds are informative: the mean width is a small fraction of the
            // spread of exact distances.
            let exact: Vec<f64> = vectors
                .iter()
                .map(|v| exact_distance(metric, &queries[0], v))
                .collect();
            let spread = exact.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                - exact.iter().cloned().fold(f64::INFINITY, f64::min);
            assert!(
                width / vectors.len() as f64 <= spread,
                "{dimension}D {metric:?}"
            );
        }
    }
}

#[test]
fn exact_entries_get_tight_bounds() {
    let origin = LeafCenter::quantize(&[0.0; 4]).unwrap();
    let vector = [0.5, -0.5, 0.5, 0.5];
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let query_vector = [0.3, 0.1, -0.2, 0.4];
        let query = RaBitQQuery::new(&query_vector, metric).unwrap();
        let (optimistic, pessimistic) = entry_bounds(&query, &origin, &vector);
        let exact = exact_distance(metric, &query_vector, &vector);
        // Only the `q -> q̂` and rounding slack remain.
        assert!(optimistic <= exact && exact <= pessimistic, "{metric:?}");
        assert!(pessimistic - optimistic < 0.05, "{metric:?}");
    }
}

#[test]
fn unscreenable_entries_get_unbounded_distances() {
    let factors = SignFactors {
        error_unit: f32::INFINITY,
        ..SignFactors::default()
    };
    let center = LeafCenter::quantize(&[0.0; 4]).unwrap();
    for kernel in DotKernel::supported() {
        let query = RaBitQQuery::with_kernel(&[0.3, 0.1, -0.2, 0.4], Metric::L2, kernel);
        let bounds = rows_bounds(&query, &center, &[vec![0_u64, 0_u64]], &[factors]);
        assert_eq!(bounds, [(f64::NEG_INFINITY, f64::INFINITY)]);
    }
}

#[test]
fn extreme_magnitudes_never_produce_false_bounds() {
    for magnitude in [1e30_f32, 1e-30] {
        let dimension = 128;
        let (vectors, center) = seeded_leaf(dimension, 32, 7, magnitude);
        let (queries, _) = seeded_leaf(dimension, 1, 8, magnitude);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let query = RaBitQQuery::new(&queries[0], metric).unwrap();
            for vector in &vectors {
                let Ok(code) = ValidatedRaBitQ::encode(vector, &center) else {
                    continue;
                };
                let (optimistic, pessimistic) = code_bounds(&query, &center, &code);
                let exact = exact_distance(metric, &queries[0], vector);
                use std::cmp::Ordering::{Greater, Less};
                assert_ne!(optimistic.partial_cmp(&exact), Some(Greater), "{metric:?}");
                assert_ne!(pessimistic.partial_cmp(&exact), Some(Less), "{metric:?}");
            }
        }
    }
}

proptest! {
    /// Every supported kernel returns the exact masked query sum of every
    /// entry, including partial last blocks.
    #[test]
    fn bit_sum_kernels_agree_with_reference(
        (query, rows) in (1_usize..=300).prop_flat_map(|dimension| (
            prop::collection::vec(-127_i8..=127, dimension),
            prop::collection::vec(
                prop::collection::vec(any::<u64>(), dimension.div_ceil(64)),
                1..=40,
            ),
        )),
    ) {
        assert_bit_sums(&query, rows);
    }

    /// Prepared queries produce bit-identical bounds under every kernel across
    /// both 2-bit (`D <= 256`) and 1-bit (`D > 256`) dimensions.
    #[test]
    fn bounds_agree_across_kernels(
        entries in prop::collection::vec((-1e3_f32..1e3, -1e3_f32..1e3, -1e3_f32..1e3), 2..=320),
    ) {
        let query: Vec<f32> = entries.iter().map(|e| e.0).collect();
        let vector: Vec<f32> = entries.iter().map(|e| e.1).collect();
        let centroid: Vec<f32> = entries.iter().map(|e| e.2).collect();
        let center = LeafCenter::quantize(&centroid).unwrap();
        let code = ValidatedRaBitQ::encode(&vector, &center).unwrap();
        let reference = code_bounds(
            &RaBitQQuery::new(&query, Metric::L2).unwrap(),
            &center,
            &code,
        );
        for kernel in DotKernel::supported() {
            let prepared = RaBitQQuery::with_kernel(&query, Metric::L2, kernel);
            let bounds = code_bounds(&prepared, &center, &code);
            prop_assert_eq!(bounds.0.to_bits(), reference.0.to_bits());
            prop_assert_eq!(bounds.1.to_bits(), reference.1.to_bits());
        }
    }
}

/// Saturated sums at the largest dimension cross every kernel's widening and
/// flush boundaries.
#[test]
fn bit_sums_stay_exact_at_the_largest_dimension() {
    for value in [127_i8, -127, 0] {
        let words = MAX_DIMENSION / 64;
        let mut mixed = vec![0xaaaa_aaaa_aaaa_aaaa_u64; words];
        mixed[words - 1] = u64::MAX;
        assert_bit_sums(
            &vec![value; MAX_DIMENSION],
            vec![vec![u64::MAX; words], vec![0; words], mixed],
        );
    }
}

/// Every supported kernel returns bit-identical bit sums and bounds for both
/// 2-bit (`D <= 256`) and 1-bit (`D > 256`) codes across boundary dimensions,
/// including dimensions straddling the 136-unit (`4,352`D) NEON `u16` flush
/// boundary and `MAX_DIMENSION` (`16,384`D).
#[test]
fn kernels_agree_across_one_and_two_bit_boundary_dimensions() {
    #[cfg(target_arch = "aarch64")]
    assert!(
        DotKernel::supported().len() >= 2,
        "aarch64 must detect NEON alongside Portable"
    );

    let boundary_dims = [
        1_usize,
        4,
        63,
        64,
        65,
        128,
        255,
        256,
        257,
        768,
        4_352,
        4_416,
        MAX_DIMENSION,
    ];
    for &dimension in &boundary_dims {
        let (vectors, center) = seeded_leaf(dimension, 19, 100 + dimension as u64, 1.0);
        let (queries, _) = seeded_leaf(dimension, 1, 200 + dimension as u64, 1.0);
        let mut rows = Vec::with_capacity(vectors.len());
        let mut factors = Vec::with_capacity(vectors.len());
        for vector in &vectors {
            let code = ValidatedRaBitQ::encode(vector, &center).expect("encodable");
            let (bits, entry_factors) = decode_bits(&code, dimension);
            rows.push(bits);
            factors.push(entry_factors);
        }
        let words = dimension.div_ceil(64);
        let planes = sign::bits_for_dimension(dimension);
        let blocks = SignBlocks::from_plane_rows(words, planes, &rows.concat(), &factors).unwrap();
        let query_i8: Vec<i8> = (0..words * 64)
            .map(|i| {
                if i < dimension {
                    ((i as i32 * 37 + 13) % 255 - 127) as i8
                } else {
                    0
                }
            })
            .collect();

        let kernels = DotKernel::supported();
        let portable_tables = kernels[0].tables(&query_i8);
        let portable_sums: Vec<[i32; BLOCK]> = (0..blocks.block_count())
            .map(|b| kernels[0].block_sums(&portable_tables, blocks.block(b)))
            .collect();
        for &kernel in &kernels[1..] {
            let tables = kernel.tables(&query_i8);
            for (b, expected) in portable_sums.iter().enumerate() {
                assert_eq!(
                    kernel.block_sums(&tables, blocks.block(b)),
                    *expected,
                    "bit-sum mismatch at {dimension}D (planes={planes}, block={b}) for {kernel:?}"
                );
            }
        }

        let portable_query = RaBitQQuery::with_kernel(&queries[0], Metric::L2, kernels[0]);
        let portable_bounds = rows_bounds(&portable_query, &center, &rows, &factors);
        for &kernel in &kernels[1..] {
            let simd_query = RaBitQQuery::with_kernel(&queries[0], Metric::L2, kernel);
            let simd_bounds = rows_bounds(&simd_query, &center, &rows, &factors);
            for (i, (&p, &s)) in portable_bounds.iter().zip(&simd_bounds).enumerate() {
                assert_eq!(
                    (s.0.to_bits(), s.1.to_bits()),
                    (p.0.to_bits(), p.1.to_bits()),
                    "bounds mismatch at {dimension}D entry {i} for {kernel:?}"
                );
            }
        }
    }
}

/// Every lane of a multi-block leaf gets bit-identical bounds under every
/// kernel and metric, equal to the per-entry estimator evaluated directly.
#[test]
fn block_bounds_match_the_scalar_estimator_across_kernels() {
    for dimension in [200_usize, 320_usize] {
        let (vectors, center) = seeded_leaf(dimension, 37, 21, 1.0);
        let (queries, _) = seeded_leaf(dimension, 1, 22, 1.0);
        let mut rows = Vec::new();
        let mut factors = Vec::new();
        for vector in &vectors {
            let code = ValidatedRaBitQ::encode(vector, &center).unwrap();
            let (bits, entry_factors) = decode_bits(&code, dimension);
            factors.push(entry_factors);
            rows.push(bits);
        }
        factors[5] = SignFactors {
            error_unit: f32::INFINITY,
            ..SignFactors::default()
        };
        let as_bits = |bounds: &[(f64, f64)]| -> Vec<(u64, u64)> {
            bounds
                .iter()
                .map(|b| (b.0.to_bits(), b.1.to_bits()))
                .collect()
        };
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let reference: Vec<(f64, f64)> = rows
                .iter()
                .zip(&factors)
                .map(|(row, &factor)| scalar_bounds(metric, &queries[0], &center, row, factor))
                .collect();
            for kernel in DotKernel::supported() {
                let query = RaBitQQuery::with_kernel(&queries[0], metric, kernel);
                let bounds = rows_bounds(&query, &center, &rows, &factors);
                assert_eq!(
                    as_bits(&bounds),
                    as_bits(&reference),
                    "{dimension}D {kernel:?} {metric:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Builds `len` deterministic pseudo-random vectors sharing a common offset
/// (like real embeddings), scaled by `magnitude`, and a center quantized from
/// their mean.
fn seeded_leaf(
    dimension: usize,
    len: usize,
    seed: u64,
    magnitude: f32,
) -> (Vec<Vec<f32>>, LeafCenter) {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f32 / (1_u64 << 31) as f32) - 0.5
    };
    let offset: Vec<f32> = (0..dimension).map(|_| next()).collect();
    let vectors: Vec<Vec<f32>> = (0..len)
        .map(|_| {
            offset
                .iter()
                .map(|&o| magnitude * (o + 0.5 * next()))
                .collect()
        })
        .collect();
    let mean: Vec<f32> = (0..dimension)
        .map(|i| vectors.iter().map(|v| v[i]).sum::<f32>() / len as f32)
        .collect();
    (vectors, LeafCenter::quantize(&mean).expect("finite mean"))
}

/// Canonical persistent bytes of a leaf encoding center.
fn wire(code: &LeafCenter) -> Vec<u8> {
    let mut bytes = Vec::new();
    code.code_ref()
        .for_each_wire_chunk(|chunk| bytes.extend_from_slice(chunk));
    bytes
}

/// Sign words and factors of a canonical Leaf Entry code.
fn decode_bits(code: &ValidatedRaBitQ, dimension: usize) -> (Vec<u64>, SignFactors) {
    let factors = sign::validate(code.as_bytes(), dimension).expect("canonical");
    let words = code.as_bytes()[sign::SIGN_FACTOR_BYTES..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&word| u64::from_le_bytes(word))
        .collect();
    (words, factors)
}

fn factors_of(code: &ValidatedRaBitQ, dimension: usize) -> SignFactors {
    decode_bits(code, dimension).1
}

/// Optimistic and pessimistic bounds of one encoded entry.
fn code_bounds(query: &RaBitQQuery, center: &LeafCenter, code: &ValidatedRaBitQ) -> (f64, f64) {
    let (bits, factors) = decode_bits(code, query.dimension());
    rows_bounds(query, center, &[bits], &[factors])[0]
}

/// Bounds of every row through `query`'s kernel and the FastScan layout.
fn rows_bounds(
    query: &RaBitQQuery,
    center: &LeafCenter,
    rows: &[Vec<u64>],
    factors: &[SignFactors],
) -> Vec<(f64, f64)> {
    let words = query.dimension().div_ceil(64);
    let planes = sign::bits_for_dimension(query.dimension());
    let blocks = SignBlocks::from_plane_rows(words, planes, &rows.concat(), factors).unwrap();
    for (entry, row) in rows.iter().enumerate() {
        assert_eq!(&blocks.row(entry), row);
    }
    let probe = query.probe(center.i8_ref());
    let mut out = BlockBounds::default();
    let mut bounds = Vec::new();
    for block in 0..blocks.block_count() {
        query.block_bounds(probe, blocks.block(block), &mut out);
        let lanes = (factors.len() - block * BLOCK).min(BLOCK);
        bounds.extend((0..lanes).map(|lane| (out.optimistic[lane], out.pessimistic[lane])));
    }
    bounds
}

/// The per-entry estimator bounds evaluated directly from the rotated query,
/// without kernels, tables, or blocks.
fn scalar_bounds(
    metric: Metric,
    rotated: &[f32],
    center: &LeafCenter,
    row: &[u64],
    factors: SignFactors,
) -> (f64, f64) {
    if factors.error_unit.is_infinite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let q: Vec<f64> = rotated.iter().map(|&c| f64::from(c)).collect();
    let norm_sq: f64 = q.iter().map(|q| q * q).sum();
    let max = q.iter().fold(0.0_f64, |m, q| m.max(q.abs()));
    let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
    let a: Vec<i32> = q
        .iter()
        .map(|&q| i32::from((q / scale).round().clamp(-127.0, 127.0) as i8))
        .collect();
    let quantization_error = q
        .iter()
        .zip(&a)
        .map(|(&q, &a)| {
            let residual = q - scale * f64::from(a);
            residual * residual
        })
        .sum::<f64>()
        .sqrt();
    let planes = sign::bits_for_dimension(q.len());
    let words = q.len().div_ceil(64);
    let mut bit_sum = 0_i32;
    for i in 0..q.len() {
        let mut code_val = 0_i32;
        for plane in 0..usize::from(planes) {
            if row[plane * words + i / 64] >> (i % 64) & 1 == 1 {
                code_val |= 1 << plane;
            }
        }
        bit_sum += a[i] * code_val;
    }
    let max_level = (1_i32 << planes) - 1;
    // `<q, ĉ>` in the probe's fixed eight-lane order.
    let view = center.i8_ref();
    let mut lanes = [0.0_f64; 8];
    let blocks = q.len() / 8 * 8;
    for i in 0..blocks {
        lanes[i % 8] += q[i] * f64::from(view.codes[i]);
    }
    let tail: f64 = (blocks..q.len())
        .map(|i| q[i] * f64::from(view.codes[i]))
        .sum();
    let query_center = f64::from(view.scale) * (lanes.iter().sum::<f64>() + tail);
    let distance = (norm_sq - 2.0 * query_center + center.code_ref().norm_sq())
        .max(0.0)
        .sqrt();
    let sign_dot = scale * f64::from(2 * bit_sum - max_level * a.iter().sum::<i32>());
    let center_residual = f64::from(factors.center_residual);
    let residual_norm = f64::from(factors.residual_norm);
    let correction = f64::from(factors.alpha) * (sign_dot - f64::from(factors.center_signs));
    let estimate = query_center + center_residual + correction;
    let statistical = distance * f64::from(factors.error_unit);
    let deterministic = quantization_error * residual_norm
        + 4.0
            * f64::from(f32::EPSILON)
            * (query_center.abs() + center_residual.abs() + correction.abs());
    let vector_norm_sq =
        center.code_ref().norm_sq() + 2.0 * center_residual + residual_norm * residual_norm;
    let rank = |dot: f64| match metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => (norm_sq + vector_norm_sq - 2.0 * dot).max(0.0),
    };
    (
        rank(estimate + 2.0 * statistical + deterministic),
        rank(estimate - 2.0 * statistical - deterministic),
    )
}

/// Checks every kernel's block sums of `rows` (trimmed to `query.len()`
/// dimensions) against the scalar reference.
fn assert_bit_sums(query: &[i8], rows: Vec<Vec<u64>>) {
    let dimension = query.len();
    let words = dimension.div_ceil(64);
    let mut padded = query.to_vec();
    padded.resize(words * 64, 0);
    let rows: Vec<Vec<u64>> = rows
        .into_iter()
        .map(|mut row| {
            if !dimension.is_multiple_of(64) {
                row[words - 1] &= (1_u64 << (dimension % 64)) - 1;
            }
            row
        })
        .collect();
    let expected: Vec<i32> = rows
        .iter()
        .map(|row| {
            (0..dimension)
                .filter(|&i| row[i / 64] >> (i % 64) & 1 == 1)
                .map(|i| i32::from(query[i]))
                .sum()
        })
        .collect();
    let factors = vec![SignFactors::default(); rows.len()];
    let blocks = SignBlocks::from_rows(words, &rows.concat(), &factors).unwrap();
    for kernel in DotKernel::supported() {
        let tables = kernel.tables(&padded);
        let mut sums = Vec::new();
        for block in 0..blocks.block_count() {
            let block_sums = kernel.block_sums(&tables, blocks.block(block));
            let lanes = (rows.len() - block * BLOCK).min(BLOCK);
            assert!(
                block_sums[lanes..].iter().all(|&sum| sum == 0),
                "{kernel:?}"
            );
            sums.extend_from_slice(&block_sums[..lanes]);
        }
        assert_eq!(sums, expected, "{kernel:?}");
    }
}

fn entry_bounds(query: &RaBitQQuery, center: &LeafCenter, vector: &[f32]) -> (f64, f64) {
    code_bounds(
        query,
        center,
        &ValidatedRaBitQ::encode(vector, center).unwrap(),
    )
}

fn exact_distance(metric: Metric, query: &[f32], vector: &[f32]) -> f64 {
    let dot: f64 = query
        .iter()
        .zip(vector)
        .map(|(&q, &x)| f64::from(q) * f64::from(x))
        .sum();
    match metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => query
            .iter()
            .zip(vector)
            .map(|(&q, &x)| (f64::from(q) - f64::from(x)).powi(2))
            .sum(),
    }
}

fn assert_corruption<T>(result: crate::api::Result<T>) {
    assert_kind(result, ErrorKind::Corruption);
}

fn assert_kind<T>(result: crate::api::Result<T>, expected: ErrorKind) {
    match result {
        Ok(_) => panic!("expected {expected:?}"),
        Err(error) => assert_eq!(error.kind(), expected),
    }
}

/// The vectorized admission mask keeps exactly the lanes the scalar
/// certification test `!(optimistic > threshold) || pessimistic < threshold`
/// admits, including unscreenable `(-inf, +inf)` lanes, bounds tied with the
/// threshold, and NaN bounds.
#[test]
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "the oracle is the scalar certification test, NaN behavior included"
)]
fn admission_mask_matches_the_scalar_certification_test() {
    let threshold = 1.0;
    let lanes = [
        (0.5, 2.0),
        (1.0, 1.0),
        (1.5, 2.0),
        (1.5, 0.5),
        (f64::NEG_INFINITY, f64::INFINITY),
        (2.0, 3.0),
        (f64::NAN, 3.0),
        (2.0, f64::NAN),
    ];
    let mut bounds = BlockBounds::default();
    for lane in 0..BLOCK {
        let (optimistic, pessimistic) = lanes[lane % lanes.len()];
        bounds.optimistic[lane] = optimistic;
        bounds.pessimistic[lane] = pessimistic;
    }
    for threshold in [threshold, f64::INFINITY, f64::NEG_INFINITY] {
        let expected = (0..BLOCK)
            .filter(|&lane| {
                !(bounds.optimistic[lane] > threshold) || bounds.pessimistic[lane] < threshold
            })
            .fold(0_u32, |mask, lane| mask | (1 << lane));
        assert_eq!(bounds.admission_mask(threshold), expected);
    }
}
