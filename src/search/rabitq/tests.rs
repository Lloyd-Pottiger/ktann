use proptest::prelude::*;

use crate::api::{ErrorKind, MAX_DIMENSION, Metric};

use bytes::Bytes;

use super::dot::{DotKernel, bit_planes};
use super::{LeafSketch, RaBitQQuery, ValidatedRaBitQ, score_rough, score_rough_batch4};

#[test]
fn zero_vector_has_the_canonical_all_zero_payload() {
    let encoded = quantize(&[0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .expect("zero vector is encodable");
    assert_eq!(encoded.len(), 17);
    assert!(encoded.iter().all(|byte| *byte == 0));

    let components = [1.0; 9];
    let query = RaBitQQuery::new(&components, Metric::InnerProduct).expect("valid query");
    assert_eq!(rough(&encoded, &query), 0.0);
}

#[test]
fn signed_extremes_and_half_step_ties_have_golden_bytes() {
    let encoded = quantize(&[-1.0, 1.0, 0.5, -0.5]).expect("vector is encodable");
    assert_eq!(
        independently_decode_codes(&encoded, 4),
        [-127, 127, 64, -64]
    );
    let expected_scale = ((318.0_f64 / 40_450.0_f64) as f32).to_bits().to_le_bytes();
    let expected_norm = 40_450_u32.to_le_bytes();
    assert_eq!(&encoded[0..4], &expected_scale);
    assert_eq!(&encoded[4..8], &expected_norm);
    assert_eq!(&encoded[8..12], &[0x81, 0x7f, 0x40, 0xc0]);
    let expected: &[u8] = &[
        0xc3, 0xcd, 0x00, 0x3c, 0x02, 0x9e, 0x00, 0x00, 0x81, 0x7f, 0x40, 0xc0,
    ];
    assert_eq!(encoded.as_ref(), expected);

    super::validate(&encoded, 4).expect("golden payload decodes");
}

#[test]
fn malformed_payloads_fail_closed() {
    let bytes = quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable");

    assert_corruption(super::validate(&bytes[..bytes.len() - 1], 3));
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert_corruption(super::validate(&trailing, 3));

    let mut wrong_norm = bytes.to_vec();
    wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());
    assert_corruption(super::validate(&wrong_norm, 3));

    let mut non_finite_scale = bytes.to_vec();
    non_finite_scale[0..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_corruption(super::validate(&non_finite_scale, 3));

    let mut negative_scale = bytes.to_vec();
    negative_scale[0..4].copy_from_slice(&(-1.0_f32).to_bits().to_le_bytes());
    assert_corruption(super::validate(&negative_scale, 3));

    let mut negative_zero_scale = bytes.to_vec();
    negative_zero_scale[0..4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
    assert_corruption(super::validate(&negative_zero_scale, 3));

    let mut noncanonical_zero = vec![0_u8; 9];
    noncanonical_zero[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
    assert_corruption(super::validate(&noncanonical_zero, 1));
}

#[test]
fn decode_into_preserves_existing_output_on_corruption() {
    let valid = quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable");
    let expected_codes = independently_decode_codes(&valid, 3);
    let prefix = [42_i8, -17_i8];

    let mut trailing = valid.to_vec();
    trailing.push(0);

    let mut wrong_norm = valid.to_vec();
    wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());

    let mut non_finite_scale = valid.to_vec();
    non_finite_scale[0..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());

    let mut negative_scale = valid.to_vec();
    negative_scale[0..4].copy_from_slice(&(-1.0_f32).to_bits().to_le_bytes());

    let mut negative_zero_scale = valid.to_vec();
    negative_zero_scale[0..4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());

    let mut noncanonical_zero = vec![0_u8; 8 + 3];
    noncanonical_zero[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());

    let mut forbidden_code = vec![0_u8; 8 + 3];
    forbidden_code[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
    forbidden_code[4..8].copy_from_slice(&(128_u32 * 128_u32).to_le_bytes());
    forbidden_code[8 + 1] = i8::MIN as u8;

    let mut codes = prefix.to_vec();
    for bad in [
        &valid[..valid.len() - 1],
        &trailing,
        &wrong_norm,
        &non_finite_scale,
        &negative_scale,
        &negative_zero_scale,
        &noncanonical_zero,
        &forbidden_code,
    ] {
        assert_corruption(super::decode_into(bad, 3, &mut codes));
        assert_eq!(codes, prefix);
    }

    let header = super::decode_into(&valid, 3, &mut codes).expect("valid payload appends");
    assert_eq!(header.scale.to_bits(), read_u32_le(&valid, 0));
    assert_eq!(header.code_norm_squared, read_u32_le(&valid, 4));
    assert_eq!(&codes[..prefix.len()], &prefix);
    assert_eq!(&codes[prefix.len()..], expected_codes.as_slice());
}

#[test]
fn decode_rejects_min_i8_at_every_position_even_with_matching_norm() {
    for dimension in [1, 4, 15, 16, 17, 32, 33] {
        let zero = independently_encode_payload(&vec![0; dimension], 0.0);
        super::validate(&zero, dimension).expect("canonical zero code");
        for index in 0..dimension {
            // Even when header code_norm_squared equals (-128)^2 = 16,384, -128
            // (raw byte 0x80) must be rejected fail-closed as Corruption.
            let mut forbidden = vec![0_u8; 8 + dimension];
            forbidden[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
            forbidden[4..8].copy_from_slice(&(128_u32 * 128_u32).to_le_bytes());
            forbidden[8 + index] = i8::MIN as u8;
            assert_corruption(super::validate(&forbidden, dimension));
            let mut codes = Vec::new();
            assert_corruption(super::decode_into(&forbidden, dimension, &mut codes));
            assert!(codes.is_empty());

            // Unaccounted nonzero code byte with zero header norm also fails.
            let mut wrong_norm = zero.clone();
            wrong_norm[8 + index] = 1;
            assert_corruption(super::validate(&wrong_norm, dimension));
        }
    }
}

#[test]
fn caller_input_and_query_validation_fail_as_invalid_argument() {
    assert_kind(quantize(&[]), ErrorKind::InvalidArgument);
    assert_kind(quantize(&[f32::NAN]), ErrorKind::InvalidArgument);

    let encoded = quantize(&[1.0, -1.0]).expect("fixture is encodable");
    for dimension in [0, MAX_DIMENSION + 1] {
        assert_corruption(super::validate(&encoded, dimension));
    }
    assert_kind(
        RaBitQQuery::new(&[1.0, f32::INFINITY], Metric::L2),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn finite_subnormal_and_maximum_components_remain_encodable() {
    for vector in [[f32::from_bits(1)], [f32::MAX], [-f32::MAX]] {
        let encoded = quantize(&vector).expect("every finite f32 component is encodable");
        let query = RaBitQQuery::new(&[1.0], Metric::InnerProduct).expect("valid query");
        assert!(rough(&encoded, &query).is_finite());
    }

    assert_eq!(super::encoded_len(1).expect("valid dimension"), 9);
    assert_eq!(
        super::encoded_len(MAX_DIMENSION).expect("maximum dimension"),
        16_392
    );
    assert_kind(super::encoded_len(0), ErrorKind::InvalidArgument);
}

#[test]
fn debug_output_redacts_codes_and_query_components() {
    let code = ValidatedRaBitQ::quantize(&[1.0, -2.0]).expect("fixture is encodable");
    let components = [3.0, -4.0];
    let query = RaBitQQuery::new(&components, Metric::L2).expect("query is valid");
    assert_eq!(
        format!("{code:?}"),
        "ValidatedRaBitQ { dimension: 2, bytes: \"[REDACTED]\" }"
    );
    assert_eq!(format!("{query:?}"), "RaBitQQuery([REDACTED])");
}

#[test]
fn encoded_scores_match_expanded_reference_at_layout_and_numeric_boundaries() {
    let query_values = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        0.1,
        -7.0,
        f32::MAX,
        -f32::MAX,
    ];
    for dimension in [
        1,
        2,
        3,
        4,
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        33,
        65,
        127,
        128,
        129,
        768,
        MAX_DIMENSION,
    ] {
        let codes: Vec<i8> = (0..dimension)
            .map(|index| ((index * 37 % 255) as i16 - 127) as i8)
            .collect();
        let components: Vec<f32> = (0..dimension)
            .map(|index| query_values[index % query_values.len()])
            .collect();
        for scale in [0.0, f32::from_bits(1), 1.0, f32::MAX] {
            let encoded = independently_encode_payload(&codes, scale);
            assert_validated_parity(&encoded, &components);
        }
        let zero = quantize(&vec![0.0; dimension]).expect("zero vector is encodable");
        assert_validated_parity(&zero, &components);
    }
}

#[test]
fn decoded_scores_preserve_encoded_bits_at_numeric_and_layout_boundaries() {
    let values = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        0.1,
        -7.0,
        f32::MAX,
        -f32::MAX,
    ];
    for dimension in [
        1,
        2,
        3,
        4,
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        33,
        65,
        127,
        128,
        129,
        768,
        MAX_DIMENSION,
    ] {
        let components: Vec<f32> = (0..dimension)
            .map(|index| values[index % values.len()])
            .collect();
        let payloads: [_; 4] = std::array::from_fn(|lane| {
            let codes: Vec<i8> = (0..dimension)
                .map(|index| (((index * 37 + lane * 19) % 255) as i16 - 127) as i8)
                .collect();
            let scale = [0.0, f32::from_bits(1), 1.0, f32::MAX][lane];
            independently_encode_payload(&codes, scale)
        });
        let mut components_buffer = Vec::with_capacity(4 * dimension);
        let headers = payloads
            .each_ref()
            .map(|payload| super::decode_into(payload, dimension, &mut components_buffer).unwrap());
        assert_eq!(components_buffer.len(), 4 * dimension);
        let scales = headers.map(|h| h.scale);
        let recons = headers.map(|h| h.recon_norm_sq());
        let slices: [&[i8]; 4] =
            std::array::from_fn(|i| &components_buffer[i * dimension..(i + 1) * dimension]);
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let query = RaBitQQuery::new(&components, metric).unwrap();
            let batch_rough = score_rough_batch4(metric, scales, recons, slices, &query);
            for (lane, payload) in payloads.iter().enumerate() {
                let single_rough = score_rough(scales[lane], recons[lane], slices[lane], &query);
                assert!(single_rough.is_finite());
                assert_eq!(
                    single_rough.to_bits(),
                    expanded_reference_rough(payload, &components, metric).to_bits()
                );
                assert_eq!(batch_rough[lane].to_bits(), single_rough.to_bits());
            }
        }
    }
}

/// Long, same-sign dots exercise the i32 accumulation limit without cancellation.
#[test]
fn integer_scores_cover_maximum_partial_sums() {
    for dimension in [1, 515, 516, 1032, MAX_DIMENSION] {
        for code in [-127, 127] {
            let encoded = independently_encode_payload(&vec![code; dimension], 1.0);
            let components = vec![f32::MAX; dimension];
            assert_validated_parity(&encoded, &components);
        }
    }
}

#[test]
fn i8_query_quantization_bounds_memory_and_is_exact_at_max_dimension() {
    let query_vec: Vec<f32> = (0..MAX_DIMENSION)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let query = RaBitQQuery::new(&query_vec, Metric::InnerProduct).expect("valid query");
    assert_eq!(query.dimension(), MAX_DIMENSION);
    assert!(query.heap_bytes() >= MAX_DIMENSION * size_of::<i8>());
    // `i8` components plus, for popcount kernels, eight bit planes.
    assert!(query.heap_bytes() <= 2 * MAX_DIMENSION * size_of::<i8>());

    // Extreme same-sign and alternating-sign dots hit +/- 127 * 127 * MAX_DIMENSION
    // = +/- 264_257_536, well within i32::MIN..=i32::MAX without overflow.
    for code_sign in [-127_i8, 127_i8] {
        let codes: Vec<i8> = query_vec
            .iter()
            .map(|&q| if q >= 0.0 { code_sign } else { -code_sign })
            .collect();
        let expected_sum = i64::from(127) * i64::from(code_sign) * (MAX_DIMENSION as i64);
        assert!(i32::try_from(expected_sum).is_ok());
        let encoded = independently_encode_payload(&codes, 1.0);
        let dist = rough(&encoded, &query);
        let single = score_rough(
            1.0,
            f64::from(127_u32 * 127 * MAX_DIMENSION as u32),
            &codes,
            &query,
        );
        let batch = score_rough_batch4(
            Metric::InnerProduct,
            [1.0; 4],
            [f64::from(127_u32 * 127 * MAX_DIMENSION as u32); 4],
            [&codes, &codes, &codes, &codes],
            &query,
        );
        // `query.scale = 1.0 / 127.0`, so `dot = expected_sum / 127.0 = code_sign * MAX_DIMENSION`.
        let expected_dot = (expected_sum as f64) * (1.0 / 127.0);
        assert_eq!(dist.to_bits(), (-expected_dot).to_bits());
        assert_eq!(single.to_bits(), dist.to_bits());
        assert!(batch.iter().all(|&v| v.to_bits() == dist.to_bits()));
    }
}

#[test]
fn integer_screening_covers_full_accumulators_and_quantization_ties() {
    for query in [
        vec![1.0; MAX_DIMENSION],
        vec![-1.0; MAX_DIMENSION],
        vec![127.0, 0.5, -0.5, 1.5, -1.5],
    ] {
        for code in [-127, 127] {
            let encoded = independently_encode_payload(&vec![code; query.len()], 1.0);
            assert_validated_parity(&encoded, &query);
        }
    }
}

/// Every supported kernel matches the portable dot at the accumulator extremes,
/// with and without a partial SIMD tail.
#[test]
fn dot_kernels_agree_at_maximum_partial_sums() {
    for dimension in [MAX_DIMENSION - 1, MAX_DIMENSION] {
        let alternating: Vec<i8> = (0..dimension)
            .map(|i| if i % 2 == 0 { 127 } else { -127 })
            .collect();
        for query in [vec![127; dimension], vec![-127; dimension], alternating] {
            for code in [127, -127] {
                let codes = vec![code; dimension];
                assert_kernels_agree(&query, [&codes, &query, &codes, &query]);
            }
        }
    }
}

/// Asserts that every supported kernel returns the portable one- and four-code
/// dots for one query, and that query preparation selects a supported kernel.
fn assert_kernels_agree(query: &[i8], codes: [&[i8]; 4]) {
    let query_sum = query.iter().map(|&q| i32::from(q)).sum();
    let expected = DotKernel::PORTABLE.dot(query, query_sum, codes);
    let supported = DotKernel::supported();
    assert!(supported.contains(&DotKernel::detect()));
    for kernel in supported {
        assert_eq!(kernel.dot(query, query_sum, codes), expected, "{kernel:?}");
        for (code, expected) in codes.into_iter().zip(expected) {
            assert_eq!(
                kernel.dot(query, query_sum, [code]),
                [expected],
                "{kernel:?}"
            );
        }
    }
}

/// Builds a deterministic leaf of `len` quantized pseudo-random vectors
/// sharing a common offset (like real embeddings), returning its codes and
/// scales.
fn seeded_leaf(dimension: usize, len: usize, seed: u64) -> (Vec<i8>, Vec<f32>) {
    seeded_leaf_scaled(dimension, len, seed, 1.0)
}

/// [`seeded_leaf`] with every component multiplied by `magnitude`.
fn seeded_leaf_scaled(
    dimension: usize,
    len: usize,
    seed: u64,
    magnitude: f32,
) -> (Vec<i8>, Vec<f32>) {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f32 / (1_u64 << 31) as f32) - 0.5
    };
    let offset: Vec<f32> = (0..dimension).map(|_| next()).collect();
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    for _ in 0..len {
        let vector: Vec<f32> = offset
            .iter()
            .map(|&o| magnitude * (o + 0.5 * next()))
            .collect();
        let encoded = quantize(&vector).expect("finite vector is encodable");
        scales.push(f32::from_le_bytes(
            encoded[0..4].try_into().expect("4 bytes"),
        ));
        codes.extend(independently_decode_codes(&encoded, dimension));
    }
    (codes, scales)
}

/// Exact `i8` rough score of entry `row` and its optimistic sketch bound.
fn sketch_and_exact(
    sketch: &LeafSketch,
    query: &RaBitQQuery,
    codes: &[i8],
    scales: &[f32],
    row: usize,
) -> (f64, f64) {
    let dimension = query.dimension();
    let code = &codes[row * dimension..(row + 1) * dimension];
    let norm: i64 = code.iter().map(|&c| i64::from(c) * i64::from(c)).sum();
    let recon = if query.metric() == Metric::L2 {
        f64::from(scales[row]).powi(2) * norm as f64
    } else {
        0.0
    };
    let exact = score_rough(scales[row], recon, code, query);
    let probe = sketch.probe(query);
    let [optimistic, ..] =
        sketch.optimistic_rough4(query.metric(), query, probe, [row; 4], [recon; 4]);
    (optimistic, exact)
}

#[test]
fn sketch_bounds_hold_for_nearly_every_entry_and_screen_most() {
    let dimension = 256;
    let (codes, scales) = seeded_leaf(dimension, 512, 11);
    let sketch = LeafSketch::build(dimension, &codes, &scales).expect("leaf is large enough");
    let (query_codes, query_scales) = seeded_leaf(dimension, 1, 12);
    let components: Vec<f32> = query_codes
        .iter()
        .map(|&c| f32::from(c) * query_scales[0])
        .collect();
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let query = RaBitQQuery::new(&components, metric).expect("valid query");
        let mut scored: Vec<(f64, f64)> = (0..scales.len())
            .map(|row| sketch_and_exact(&sketch, &query, &codes, &scales, row))
            .collect();
        let violations = scored.iter().filter(|(opt, exact)| opt > exact).count();
        assert!(
            violations <= scales.len() / 100,
            "{metric:?}: {violations} violations"
        );
        // Screening against the 10th-best exact score discards most of the leaf.
        scored.sort_by(|a, b| a.1.total_cmp(&b.1));
        let cutoff = scored[9].1;
        let kept = scored.iter().filter(|(opt, _)| *opt <= cutoff).count();
        assert!(kept < scales.len() / 2, "{metric:?}: kept {kept}");
    }
}

/// Asserts that no entry of the leaf would be wrongly screened: every
/// optimistic bound is at least as good as (or not comparable to) its exact
/// rough score.
fn assert_never_screened(codes: &[i8], scales: &[f32], components: &[f32]) {
    let dimension = components.len();
    let sketch = LeafSketch::build(dimension, codes, scales).expect("leaf is large enough");
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let query = RaBitQQuery::new(components, metric).expect("valid query");
        for row in 0..scales.len() {
            let (optimistic, exact) = sketch_and_exact(&sketch, &query, codes, scales, row);
            assert_ne!(
                optimistic.partial_cmp(&exact),
                Some(std::cmp::Ordering::Greater),
                "{metric:?} row {row}"
            );
        }
    }
}

#[test]
fn small_leaves_derive_no_sketch() {
    let (codes, scales) = seeded_leaf(64, 15, 4);
    assert!(LeafSketch::build(64, &codes, &scales).is_none());
}

#[test]
fn entries_equal_to_their_center_are_never_screened() {
    let dimension = 70;
    let (one_code, one_scale) = seeded_leaf(dimension, 1, 5);
    // Identical entries all equal the leaf mean, so every residual is zero.
    let codes = one_code.repeat(16);
    let scales = [one_scale[0]; 16];
    let (query_codes, _) = seeded_leaf(dimension, 1, 6);
    let components: Vec<f32> = query_codes.iter().map(|&c| f32::from(c)).collect();
    assert_never_screened(&codes, &scales, &components);
}

#[test]
fn extreme_magnitudes_are_never_wrongly_screened() {
    for magnitude in [1e30_f32, 1e-30] {
        let (codes, scales) = seeded_leaf_scaled(128, 32, 7, magnitude);
        let (query_codes, query_scales) = seeded_leaf_scaled(128, 1, 8, magnitude);
        let components: Vec<f32> = query_codes
            .iter()
            .map(|&c| f32::from(c) * query_scales[0])
            .collect();
        assert_never_screened(&codes, &scales, &components);
    }
}

proptest! {
    /// Every supported kernel returns the exact masked query sum.
    #[test]
    fn bit_sum_kernels_agree_with_reference(
        (query, rows) in (1_usize..=300).prop_flat_map(|dimension| (
            prop::collection::vec(-127_i8..=127, dimension),
            prop::collection::vec(prop::collection::vec(any::<u64>(), dimension.div_ceil(64)), 4),
        )),
    ) {
        let dimension = query.len();
        let words = dimension.div_ceil(64);
        let mut padded = query.clone();
        padded.resize(words * 64, 0);
        let planes = bit_planes(&padded);
        let rows: Vec<Vec<u64>> = rows
            .into_iter()
            .map(|mut row| {
                if dimension % 64 != 0 {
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
        let bits: [&[u64]; 4] = std::array::from_fn(|lane| rows[lane].as_slice());
        for kernel in DotKernel::supported() {
            prop_assert_eq!(kernel.bit_sums(&padded, &planes, bits).to_vec(), expected.clone());
            prop_assert_eq!(kernel.bit_sums(&padded, &planes, [bits[1]]), [expected[1]]);
        }
    }

    #[test]
    fn dot_kernels_agree_on_generated_codes(
        rows in (1_usize..=300).prop_flat_map(|dimension| {
            prop::collection::vec(prop::collection::vec(-127_i8..=127, dimension), 5)
        }),
    ) {
        assert_kernels_agree(&rows[0], [&rows[1], &rows[2], &rows[3], &rows[4]]);
    }

    /// Prepared queries score identically under every supported kernel.
    #[test]
    fn rough_scores_agree_across_dot_kernels(
        entries in prop::collection::vec((-1e3_f32..1e3, -127_i8..=127), 1..200),
    ) {
        let (components, codes): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
        let query = RaBitQQuery::new(&components, Metric::L2).expect("generated query is valid");
        let expected = score_rough(0.5, 2.0, &codes, &query.with_kernel(DotKernel::PORTABLE));
        for kernel in DotKernel::supported() {
            let query = RaBitQQuery::new(&components, Metric::L2)
                .expect("generated query is valid")
                .with_kernel(kernel);
            prop_assert_eq!(score_rough(0.5, 2.0, &codes, &query).to_bits(), expected.to_bits());
            let batch = score_rough_batch4(Metric::L2, [0.5; 4], [2.0; 4], [&codes; 4], &query);
            prop_assert!(batch.iter().all(|score| score.to_bits() == expected.to_bits()));
        }
    }

    #[test]
    fn payloads_are_deterministic_and_match_reference_rough_scores(
        pairs in prop::collection::vec((-10_000_i16..=10_000, -10_000_i16..=10_000), 1..65)
    ) {
        let vector: Vec<f32> = pairs.iter().map(|(value, _)| f32::from(*value) / 8.0).collect();
        let query: Vec<f32> = pairs.iter().map(|(_, value)| f32::from(*value) / 16.0).collect();
        let first = quantize(&vector).expect("generated vector is encodable");
        let second = quantize(&vector).expect("same vector is encodable");
        prop_assert_eq!(&first, &second);

        for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
            let prepared = RaBitQQuery::new(&query, metric).expect("generated query is valid");
            let rough = rough(&first, &prepared);
            prop_assert!(rough.is_finite());
            prop_assert_eq!(
                rough.to_bits(),
                expanded_reference_rough(&first, &query, metric).to_bits()
            );
        }
    }

    #[test]
    fn rough_scores_stay_finite_across_f32_exponents(
        vector in finite_f32(),
        query in finite_f32(),
    ) {
        let encoded = quantize(&[vector]).expect("finite scalar is encodable");
        for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
            let components = [query];
            let prepared = RaBitQQuery::new(&components, metric).expect("finite query is valid");
            let rough = rough(&encoded, &prepared);
            prop_assert!(rough.is_finite());
            prop_assert_eq!(
                rough.to_bits(),
                expanded_reference_rough(&encoded, &components, metric).to_bits(),
            );
        }
    }

    #[test]
    fn integer_scores_cover_generated_fast_path_scores(
        entries in prop::collection::vec((-1e20_f32..1e20_f32, -127_i8..=127), 1..257),
        scale in 0.0_f32..1e20_f32,
    ) {
        let (components, codes): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
        // All-zero codes require a canonical zero header, independently of the query.
        let scale = if codes.iter().all(|&code| code == 0) {
            0.0
        } else {
            scale
        };
        let encoded = independently_encode_payload(&codes, scale);
        assert_validated_parity(&encoded, &components);
    }
}

/// Quantizes a fixture vector into canonical RaBitQ bytes.
fn quantize(vector: &[f32]) -> crate::api::Result<Bytes> {
    ValidatedRaBitQ::quantize(vector).map(ValidatedRaBitQ::into_bytes)
}

/// Scores `encoded` through the production decode-then-score path.
fn rough(encoded: &[u8], query: &RaBitQQuery) -> f64 {
    let mut codes = Vec::with_capacity(query.dimension());
    let header =
        super::decode_into(encoded, query.dimension(), &mut codes).expect("fixture is canonical");
    score_rough(header.scale, header.recon_norm_sq(), &codes, query)
}

/// Checks the production decode-then-score path against the reference.
fn assert_validated_parity(encoded: &[u8], components: &[f32]) {
    for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
        let query = RaBitQQuery::new(components, metric).expect("finite query is valid");
        let distance = rough(encoded, &query);
        assert!(distance.is_finite());
        assert_eq!(
            distance.to_bits(),
            expanded_reference_rough(encoded, components, metric).to_bits(),
        );
    }
}

/// Independently writes the canonical contiguous `i8` payload.
fn independently_encode_payload(codes: &[i8], scale: f32) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(8 + codes.len());
    let norm: u32 = codes
        .iter()
        .map(|code| u32::from(code.unsigned_abs()).pow(2))
        .sum();
    encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
    encoded.extend_from_slice(&norm.to_le_bytes());
    encoded.extend(codes.iter().map(|&code| code as u8));
    encoded
}

/// Independent decoding and wide integer accumulation check rough scores.
fn expanded_reference_rough(encoded: &[u8], components: &[f32], metric: Metric) -> f64 {
    let signed_codes = independently_decode_codes(encoded, components.len());
    let scale = f64::from(f32::from_bits(read_u32_le(encoded, 0)));
    let code_norm_squared = f64::from(read_u32_le(encoded, 4));
    let norm_squared = components
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>();
    let maximum = components
        .iter()
        .map(|&v| f64::from(v).abs())
        .fold(0.0, f64::max);
    let query_limit = 127.0_f64;
    let query_scale = if maximum == 0.0 {
        1.0
    } else {
        maximum / query_limit
    };
    let sum: i64 = components
        .iter()
        .zip(&signed_codes)
        .map(|(&q, &c)| {
            let quantized = (f64::from(q) / query_scale)
                .round()
                .clamp(-query_limit, query_limit) as i64;
            quantized * i64::from(c)
        })
        .sum();
    let dot = sum as f64 * query_scale * scale;
    match metric {
        Metric::InnerProduct => -dot,
        Metric::Cosine => 1.0 - dot,
        Metric::L2 => (norm_squared + scale * scale * code_norm_squared - 2.0 * dot).max(0.0),
    }
}

fn finite_f32() -> impl Strategy<Value = f32> {
    any::<u32>().prop_filter_map("finite f32", |bits| {
        let value = f32::from_bits(bits);
        value.is_finite().then_some(value)
    })
}

fn independently_decode_codes(encoded: &[u8], dimension: usize) -> Vec<i8> {
    assert_eq!(encoded.len(), 8 + dimension);
    encoded[8..].iter().map(|&byte| byte as i8).collect()
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn assert_corruption<T>(result: crate::api::Result<T>) {
    assert_kind(result, ErrorKind::Corruption);
}

fn assert_kind<T>(result: crate::api::Result<T>, expected: ErrorKind) {
    let error = result.err().expect("operation must fail");
    assert_eq!(error.kind(), expected);
}
