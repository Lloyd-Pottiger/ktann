use proptest::prelude::*;

use crate::api::{ErrorKind, MAX_DIMENSION, Metric};

use super::{RaBitQ, RaBitQQuery, score_rough, score_rough_batch4};

#[test]
fn zero_vector_has_the_canonical_all_zero_payload() {
    let encoded = RaBitQ::quantize(&[0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .expect("zero vector is encodable");
    assert_eq!(encoded.len(), 17);
    assert!(encoded.iter().all(|byte| *byte == 0));

    let decoded = RaBitQ::decode(&encoded, 9).expect("zero payload is canonical");
    let components = [1.0; 9];
    let query = RaBitQQuery::new(&components, Metric::InnerProduct).expect("valid query");
    assert_eq!(decoded.approximate_distance(&query), 0.0);
}

#[test]
fn signed_extremes_and_half_step_ties_have_golden_bytes() {
    let encoded = RaBitQ::quantize(&[-1.0, 1.0, 0.5, -0.5]).expect("vector is encodable");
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

    RaBitQ::decode(&encoded, 4).expect("golden payload decodes");
}

#[test]
fn malformed_payloads_fail_closed() {
    let bytes = RaBitQ::quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable");

    assert_corruption(RaBitQ::decode(&bytes[..bytes.len() - 1], 3));
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert_corruption(RaBitQ::decode(&trailing, 3));

    let mut wrong_norm = bytes.to_vec();
    wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());
    assert_corruption(RaBitQ::decode(&wrong_norm, 3));

    let mut non_finite_scale = bytes.to_vec();
    non_finite_scale[0..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&non_finite_scale, 3));

    let mut negative_scale = bytes.to_vec();
    negative_scale[0..4].copy_from_slice(&(-1.0_f32).to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&negative_scale, 3));

    let mut negative_zero_scale = bytes.to_vec();
    negative_zero_scale[0..4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&negative_zero_scale, 3));

    let mut noncanonical_zero = vec![0_u8; 9];
    noncanonical_zero[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&noncanonical_zero, 1));
}

#[test]
fn decode_into_preserves_existing_output_on_corruption() {
    let valid = RaBitQ::quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable");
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

    let decoded = RaBitQ::decode(&valid, 3).expect("fixture is canonical");
    let header = super::decode_into(&valid, 3, &mut codes).expect("valid payload appends");
    assert_eq!(header.scale.to_bits(), decoded.header.scale.to_bits());
    assert_eq!(header.code_norm_squared, decoded.header.code_norm_squared);
    assert_eq!(&codes[..prefix.len()], &prefix);
    assert_eq!(&codes[prefix.len()..], expected_codes.as_slice());
}

#[test]
fn decode_rejects_min_i8_at_every_position_even_with_matching_norm() {
    for dimension in [1, 4, 15, 16, 17, 32, 33] {
        let zero = independently_encode_payload(&vec![0; dimension], 0.0);
        RaBitQ::decode(&zero, dimension).expect("canonical zero code");
        for index in 0..dimension {
            // Even when header code_norm_squared equals (-128)^2 = 16,384, -128
            // (raw byte 0x80) must be rejected fail-closed as Corruption.
            let mut forbidden = vec![0_u8; 8 + dimension];
            forbidden[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
            forbidden[4..8].copy_from_slice(&(128_u32 * 128_u32).to_le_bytes());
            forbidden[8 + index] = i8::MIN as u8;
            assert_corruption(RaBitQ::decode(&forbidden, dimension));
            let mut codes = Vec::new();
            assert_corruption(super::decode_into(&forbidden, dimension, &mut codes));
            assert!(codes.is_empty());

            // Unaccounted nonzero code byte with zero header norm also fails.
            let mut wrong_norm = zero.clone();
            wrong_norm[8 + index] = 1;
            assert_corruption(RaBitQ::decode(&wrong_norm, dimension));
        }
    }
}

#[test]
fn caller_input_and_query_validation_fail_as_invalid_argument() {
    assert_kind(RaBitQ::quantize(&[]), ErrorKind::InvalidArgument);
    assert_kind(RaBitQ::quantize(&[f32::NAN]), ErrorKind::InvalidArgument);

    let encoded = RaBitQ::quantize(&[1.0, -1.0]).expect("fixture is encodable");
    for dimension in [0, MAX_DIMENSION + 1] {
        assert_corruption(RaBitQ::decode(&encoded, dimension));
    }
    assert_kind(
        RaBitQQuery::new(&[1.0, f32::INFINITY], Metric::L2),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn finite_subnormal_and_maximum_components_remain_encodable() {
    for vector in [[f32::from_bits(1)], [f32::MAX], [-f32::MAX]] {
        let encoded = RaBitQ::quantize(&vector).expect("every finite f32 component is encodable");
        let decoded =
            RaBitQ::decode(&encoded, 1).expect("encoder emits a canonical extreme payload");
        let query = RaBitQQuery::new(&[1.0], Metric::InnerProduct).expect("valid query");
        let rough = decoded.approximate_distance(&query);
        assert!(rough.is_finite());
    }

    assert_eq!(RaBitQ::encoded_len(1).expect("valid dimension"), 9);
    assert_eq!(
        RaBitQ::encoded_len(MAX_DIMENSION).expect("maximum dimension"),
        16_392
    );
    assert_kind(RaBitQ::encoded_len(0), ErrorKind::InvalidArgument);
}

#[test]
fn debug_output_redacts_codes_and_query_components() {
    let encoded = RaBitQ::quantize(&[1.0, -2.0]).expect("fixture is encodable");
    let code = RaBitQ::decode(&encoded, 2).expect("fixture is canonical");
    let components = [3.0, -4.0];
    let query = RaBitQQuery::new(&components, Metric::L2).expect("query is valid");
    assert_eq!(format!("{code:?}"), "RaBitQ([REDACTED])");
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
        let zero = RaBitQ::quantize(&vec![0.0; dimension]).expect("zero vector is encodable");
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
        let codes = payloads
            .each_ref()
            .map(|payload| RaBitQ::decode(payload, dimension).unwrap());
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
            for (lane, code) in codes.iter().enumerate() {
                let encoded_dist = code.approximate_distance(&query);
                let single_rough = score_rough(scales[lane], recons[lane], slices[lane], &query);
                assert!(single_rough.is_finite());
                assert_eq!(single_rough.to_bits(), encoded_dist.to_bits());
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
    assert!(query.heap_bytes() < MAX_DIMENSION * size_of::<i16>());
    assert!(
        query
            .components()
            .iter()
            .all(|&c| (-127..=127).contains(&c))
    );
    assert!(query.components().iter().all(|&c| c != i8::MIN));

    // Extreme same-sign and alternating-sign dots hit +/- 127 * 127 * MAX_DIMENSION
    // = +/- 264_257_536, well within i32::MIN..=i32::MAX without overflow.
    for code_sign in [-127_i8, 127_i8] {
        let codes: Vec<i8> = query
            .components()
            .iter()
            .map(|&q| if q >= 0 { code_sign } else { -code_sign })
            .collect();
        let expected_sum = i64::from(127) * i64::from(code_sign) * (MAX_DIMENSION as i64);
        assert!(i32::try_from(expected_sum).is_ok());
        let encoded = independently_encode_payload(&codes, 1.0);
        let decoded = RaBitQ::decode(&encoded, MAX_DIMENSION).expect("valid payload");
        let dist = decoded.approximate_distance(&query);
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

proptest! {
    #[test]
    fn payloads_are_deterministic_and_match_reference_rough_scores(
        pairs in prop::collection::vec((-10_000_i16..=10_000, -10_000_i16..=10_000), 1..65)
    ) {
        let vector: Vec<f32> = pairs.iter().map(|(value, _)| f32::from(*value) / 8.0).collect();
        let query: Vec<f32> = pairs.iter().map(|(_, value)| f32::from(*value) / 16.0).collect();
        let first = RaBitQ::quantize(&vector).expect("generated vector is encodable");
        let second = RaBitQ::quantize(&vector).expect("same vector is encodable");
        prop_assert_eq!(&first, &second);
        let decoded = RaBitQ::decode(&first, vector.len())
            .expect("encoder emits canonical bytes");

        for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
            let prepared = RaBitQQuery::new(&query, metric).expect("generated query is valid");
            let rough = decoded.approximate_distance(&prepared);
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
        let encoded = RaBitQ::quantize(&[vector]).expect("finite scalar is encodable");
        let decoded = RaBitQ::decode(&encoded, 1).expect("encoded scalar is canonical");
        for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
            let components = [query];
            let prepared = RaBitQQuery::new(&components, metric).expect("finite query is valid");
            let rough = decoded.approximate_distance(&prepared);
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

/// Exercises the same trusted constructor used after a validated body load.
fn assert_validated_parity(encoded: &[u8], components: &[f32]) {
    RaBitQ::validate(encoded, components.len()).expect("fixture is canonical");
    let code = RaBitQ::from_validated_leaf_bytes(encoded, components.len());
    let mut expanded_codes = Vec::with_capacity(components.len());
    let header = super::decode_into(encoded, components.len(), &mut expanded_codes)
        .expect("fixture decodes");
    let recon = header.recon_norm_sq();
    for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
        let query = RaBitQQuery::new(components, metric).expect("finite query is valid");
        let distance = code.approximate_distance(&query);
        let cached = score_rough(header.scale, recon, &expanded_codes, &query);
        assert!(distance.is_finite());
        assert_eq!(cached.to_bits(), distance.to_bits());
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
