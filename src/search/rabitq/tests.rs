use num_bigint::BigInt;
use proptest::prelude::*;

use crate::api::{ErrorKind, MAX_DIMENSION, Metric};

use super::{ApproximateDistance, RaBitQ, RaBitQQuery, score_rough_batch4};

#[test]
fn zero_vector_has_the_canonical_all_zero_payload() {
    let encoded = RaBitQ::quantize(&[0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .expect("zero vector is encodable");
    assert_eq!(encoded.len(), 21);
    assert!(encoded.iter().all(|byte| *byte == 0));

    let decoded = RaBitQ::decode(&encoded, 9).expect("zero payload is canonical");
    let components = [1.0; 9];
    let query = RaBitQQuery::new(&components, Metric::InnerProduct).expect("valid query");
    let distance = decoded
        .approximate_distance(&query)
        .expect("zero code has a finite distance");
    assert_eq!(distance.rough(), 0.0);
    assert!(distance.lower() <= 0.0 && distance.upper() >= 0.0);
}

#[test]
fn signed_extremes_and_half_step_ties_have_golden_bytes() {
    let encoded = RaBitQ::quantize(&[-1.0, 1.0, 0.5, -0.5]).expect("vector is encodable");
    assert_eq!(
        independently_decode_codes(&encoded, 4),
        [-127, 127, 64, -64]
    );
    assert_error_is_conservative_upper(&[-1.0, 1.0, 0.5, -0.5], &encoded);
    let expected_scale = ((318.0_f64 / 40_450.0_f64) as f32).to_bits().to_le_bytes();
    let expected_norm = 40_450_u32.to_le_bytes();
    assert_eq!(&encoded[0..4], &expected_scale);
    assert_eq!(&encoded[4..8], &expected_norm);
    assert_eq!(&encoded[12..16], &[0x81, 0x7f, 0x40, 0xc0]);
    let expected: &[u8] = &[
        0xc3, 0xcd, 0x00, 0x3c, 0x02, 0x9e, 0x00, 0x00, 0x16, 0xed, 0xa2, 0x3b, 0x81, 0x7f, 0x40,
        0xc0,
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

    let mut negative_zero_error = bytes.to_vec();
    negative_zero_error[8..12].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&negative_zero_error, 3));

    let mut noncanonical_zero = vec![0_u8; 13];
    noncanonical_zero[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
    assert_corruption(RaBitQ::decode(&noncanonical_zero, 1));
}

#[test]
fn decode_rejects_min_i8_at_every_position_even_with_matching_norm() {
    for dimension in [1, 4, 15, 16, 17, 32, 33] {
        let zero = independently_encode_payload(&vec![0; dimension], 0.0, 0.0);
        RaBitQ::decode(&zero, dimension).expect("canonical zero code");
        for index in 0..dimension {
            // Even when header code_norm_squared equals (-128)^2 = 16,384, -128
            // (raw byte 0x80) must be rejected fail-closed as Corruption.
            let mut forbidden = vec![0_u8; 12 + dimension];
            forbidden[0..4].copy_from_slice(&1.0_f32.to_bits().to_le_bytes());
            forbidden[4..8].copy_from_slice(&(128_u32 * 128_u32).to_le_bytes());
            forbidden[12 + index] = i8::MIN as u8;
            assert_corruption(RaBitQ::decode(&forbidden, dimension));
            let mut codes = Vec::new();
            assert_corruption(super::DecodedRaBitQ::decode_and_append(
                &forbidden, dimension, &mut codes,
            ));
            assert!(codes.is_empty());

            // Unaccounted nonzero code byte with zero header norm also fails.
            let mut wrong_norm = zero.clone();
            wrong_norm[12 + index] = 1;
            assert_corruption(RaBitQ::decode(&wrong_norm, dimension));
        }
    }
}

#[test]
fn caller_input_and_arithmetic_fail_as_invalid_argument() {
    assert_kind(RaBitQ::quantize(&[]), ErrorKind::InvalidArgument);
    assert_kind(RaBitQ::quantize(&[f32::NAN]), ErrorKind::InvalidArgument);

    let encoded = RaBitQ::quantize(&[1.0, -1.0]).expect("fixture is encodable");
    for dimension in [0, MAX_DIMENSION + 1] {
        assert_corruption(RaBitQ::decode(&encoded, dimension));
    }
    let code = RaBitQ::decode(&encoded, 2).expect("fixture decodes");
    let short_query = RaBitQQuery::new(&[1.0], Metric::L2).expect("finite query");
    assert_kind(
        code.approximate_distance(&short_query),
        ErrorKind::InvalidArgument,
    );
    assert_kind(
        RaBitQQuery::new(&[1.0, f32::INFINITY], Metric::L2),
        ErrorKind::InvalidArgument,
    );
}

#[test]
fn finite_subnormal_and_maximum_components_remain_encodable() {
    for vector in [[f32::from_bits(1)], [f32::MAX], [-f32::MAX]] {
        let encoded = RaBitQ::quantize(&vector).expect("every finite f32 component is encodable");
        assert_error_is_conservative_upper(&vector, &encoded);
        let decoded =
            RaBitQ::decode(&encoded, 1).expect("encoder emits a canonical extreme payload");
        let query = RaBitQQuery::new(&[1.0], Metric::InnerProduct).expect("valid query");
        let interval = decoded
            .approximate_distance(&query)
            .expect("extreme payload keeps finite scalar-f64 bounds");
        let exact = -f64::from(vector[0]);
        assert!(interval.lower() <= exact && exact <= interval.upper());
    }

    assert_eq!(RaBitQ::encoded_len(1).expect("valid dimension"), 13);
    assert_eq!(
        RaBitQ::encoded_len(crate::api::MAX_DIMENSION).expect("maximum dimension"),
        16_396
    );
    assert_kind(RaBitQ::encoded_len(0), ErrorKind::InvalidArgument);
}

#[test]
fn stored_error_is_rounded_above_an_independent_reconstruction() {
    let vector = [13.25_f32, -8.75, 0.125, 91.0, -44.5, 2.0, -0.0];
    let encoded = RaBitQ::quantize(&vector).expect("fixture is encodable");
    assert_error_is_conservative_upper(&vector, &encoded);
}

#[test]
fn maximum_dimension_error_bound_covers_exact_rational_reconstruction() {
    let mut vector = vec![f32::from_bits(0x4a5d_13d5); crate::api::MAX_DIMENSION];
    vector[0] = f32::from_bits(0xe76a_fd68);
    let encoded = RaBitQ::quantize(&vector).expect("maximum dimension is encodable");
    assert_error_is_conservative_upper(&vector, &encoded);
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
fn conservative_intervals_cover_mixed_exponents_and_dot_cancellation() {
    let vector = [
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
    ];
    let query = [
        f32::MAX,
        f32::MAX,
        -f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        -1.0,
        1.0,
    ];
    let encoded = RaBitQ::quantize(&vector).expect("mixed-exponent vector is encodable");
    assert_error_is_conservative_upper(&vector, &encoded);
    let decoded = RaBitQ::decode(&encoded, vector.len()).expect("payload is canonical");
    let dot = query
        .iter()
        .zip(vector)
        .map(|(&left, right)| f64::from(left) * f64::from(right))
        .sum::<f64>();
    let squared_l2 = query
        .iter()
        .zip(vector)
        .map(|(&left, right)| {
            let difference = f64::from(left) - f64::from(right);
            difference * difference
        })
        .sum::<f64>();
    for (metric, exact) in [
        (Metric::InnerProduct, -dot),
        (Metric::Cosine, 1.0 - dot),
        (Metric::L2, squared_l2),
    ] {
        let prepared = RaBitQQuery::new(&query, metric).expect("query is valid");
        let interval = decoded
            .approximate_distance(&prepared)
            .expect("interval stays finite");
        assert!(interval.lower() <= exact && exact <= interval.upper());
    }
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
        for (scale, error) in [
            (0.0, 0.0),
            (0.0, f32::from_bits(1)),
            (f32::from_bits(1), f32::MIN_POSITIVE),
            (1.0, 0.0),
            (f32::MAX, f32::MAX),
        ] {
            let encoded = independently_encode_payload(&codes, scale, error);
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
            let (scale, error) = [
                (0.0, 0.0),
                (f32::from_bits(1), f32::MIN_POSITIVE),
                (1.0, 0.1),
                (f32::MAX, f32::MAX),
            ][lane];
            independently_encode_payload(&codes, scale, error)
        });
        let codes = payloads
            .each_ref()
            .map(|payload| RaBitQ::decode(payload, dimension).unwrap());
        let mut components_buffer = Vec::with_capacity(4 * dimension);
        let decoded = payloads.each_ref().map(|payload| {
            super::DecodedRaBitQ::decode_and_append(payload, dimension, &mut components_buffer)
                .unwrap()
        });
        assert_eq!(components_buffer.len(), 4 * dimension);
        let views = decoded.each_ref().map(|code| code.view(&components_buffer));
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let query = RaBitQQuery::new(&components, metric).unwrap();
            let params = query.interval_params();
            let batch_rough = score_rough_batch4(
                [
                    decoded[0].view(&components_buffer),
                    decoded[1].view(&components_buffer),
                    decoded[2].view(&components_buffer),
                    decoded[3].view(&components_buffer),
                ],
                &query,
            )
            .unwrap();
            for (lane, (code, (entry, view))) in
                codes.iter().zip(decoded.iter().zip(&views)).enumerate()
            {
                let distance = view.score(&query, None).unwrap().unwrap();
                let encoded_dist = code.approximate_distance(&query).unwrap();
                assert_distance_bits_equal(distance, encoded_dist);
                let single_rough = view.score_rough(&query).unwrap();
                assert_eq!(
                    batch_rough[lane].rough().to_bits(),
                    single_rough.rough().to_bits()
                );
                let deferred = entry.finish_interval(&params, batch_rough[lane]).unwrap();
                assert_distance_bits_equal(deferred, encoded_dist);
            }
        }
    }
}

/// Long, same-sign dots exercise the i32 accumulation limit without cancellation.
#[test]
fn integer_scores_cover_maximum_partial_sums() {
    for dimension in [1, 515, 516, 1032, MAX_DIMENSION] {
        for code in [-127, 127] {
            let encoded = independently_encode_payload(&vec![code; dimension], 1.0, 0.0);
            let components = vec![f32::MAX; dimension];
            assert_validated_parity(&encoded, &components);
            assert_exact_reconstructed_dot(&encoded, &components);
        }
    }
}

#[test]
fn decoded_scores_reject_dimension_mismatch_even_with_a_cutoff() {
    let payload = RaBitQ::quantize(&[1.0]).unwrap();
    let query = RaBitQQuery::new(&[1.0, -1.0], Metric::L2).unwrap();
    let mut components = Vec::new();
    let code = super::DecodedRaBitQ::decode_and_append(&payload, 1, &mut components).unwrap();
    for cutoff in [None, Some(-f64::MAX)] {
        assert_kind(
            code.view(&components).score(&query, cutoff),
            ErrorKind::InvalidArgument,
        );
    }
}

#[test]
fn integer_cutoff_preserves_equal_scores_at_numeric_boundaries() {
    for dimension in [1, 2, 3, 4, 7, 8, 17, 65, 768, MAX_DIMENSION] {
        let signed: Vec<i8> = (0..dimension)
            .map(|i| (((i * 37) % 255) as i16 - 127) as i8)
            .collect();
        for magnitude in [
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            1e20,
            f32::MAX / (256.0 * dimension as f32),
            f32::MAX,
        ] {
            let components: Vec<f32> = (0..dimension)
                .map(|i| magnitude * ((i % 7) as f32 / 3.0 - 1.0))
                .collect();
            let mut buffer = Vec::new();
            let decoded = [0.0, f32::from_bits(1), 1.0, f32::MAX].map(|scale| {
                let payload = independently_encode_payload(&signed, scale, 0.0);
                super::DecodedRaBitQ::decode_and_append(&payload, dimension, &mut buffer).unwrap()
            });
            let codes = decoded.each_ref().map(|code| code.view(&buffer));
            for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
                let query = RaBitQQuery::new(&components, metric).unwrap();
                for code in &codes {
                    let distance = code.score(&query, None).unwrap().unwrap();
                    assert!(distance.rough().is_finite());
                    let equal = code.score(&query, Some(distance.rough())).unwrap().unwrap();
                    assert_distance_bits_equal(equal, distance);
                    assert!(
                        code.score(&query, Some(distance.rough().next_down()))
                            .unwrap()
                            .is_none()
                    );
                }
            }
        }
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
            let encoded = independently_encode_payload(&vec![code; query.len()], 1.0, 0.0);
            assert_validated_parity(&encoded, &query);
        }
    }
}

proptest! {
    #[test]
    fn payloads_are_deterministic_and_intervals_cover_brute_force(
        pairs in prop::collection::vec((-10_000_i16..=10_000, -10_000_i16..=10_000), 1..65)
    ) {
        let vector: Vec<f32> = pairs.iter().map(|(value, _)| f32::from(*value) / 8.0).collect();
        let query: Vec<f32> = pairs.iter().map(|(_, value)| f32::from(*value) / 16.0).collect();
        let first = RaBitQ::quantize(&vector).expect("generated vector is encodable");
        let second = RaBitQ::quantize(&vector).expect("same vector is encodable");
        prop_assert_eq!(&first, &second);
        assert_error_is_conservative_upper(&vector, &first);
        let decoded = RaBitQ::decode(&first, vector.len())
            .expect("encoder emits canonical bytes");

        let dot = query.iter().zip(&vector)
            .map(|(&left, &right)| f64::from(left) * f64::from(right))
            .sum::<f64>();
        let squared_l2 = query.iter().zip(&vector)
            .map(|(&left, &right)| {
                let difference = f64::from(left) - f64::from(right);
                difference * difference
            })
            .sum::<f64>();
        for (metric, exact) in [
            (Metric::InnerProduct, -dot),
            (Metric::Cosine, 1.0 - dot),
            (Metric::L2, squared_l2),
        ] {
            let prepared = RaBitQQuery::new(&query, metric).expect("generated query is valid");
            let interval = decoded.approximate_distance(&prepared)
                .expect("generated distance is finite");
            assert_rough_bits_equal(interval, expanded_reference_rough(&first, &query, metric));
            prop_assert!(interval.lower() <= exact,
                "lower {} excluded exact {} for {:?}", interval.lower(), exact, metric);
            prop_assert!(exact <= interval.upper(),
                "upper {} excluded exact {} for {:?}", interval.upper(), exact, metric);
        }
    }

    #[test]
    fn intervals_cover_brute_force_across_f32_exponents(
        vector in finite_f32(),
        query in finite_f32(),
    ) {
        let encoded = RaBitQ::quantize(&[vector]).expect("finite scalar is encodable");
        assert_error_is_conservative_upper(&[vector], &encoded);
        let decoded = RaBitQ::decode(&encoded, 1).expect("encoded scalar is canonical");
        let dot = f64::from(query) * f64::from(vector);
        let difference = f64::from(query) - f64::from(vector);
        for (metric, exact) in [
            (Metric::InnerProduct, -dot),
            (Metric::Cosine, 1.0 - dot),
            (Metric::L2, difference * difference),
        ] {
            let components = [query];
            let prepared = RaBitQQuery::new(&components, metric).expect("finite query is valid");
            let interval = decoded.approximate_distance(&prepared)
                .expect("f32 inputs stay finite in scalar f64");
            assert_rough_bits_equal(
                interval,
                expanded_reference_rough(&encoded, &components, metric),
            );
            prop_assert!(interval.lower() <= exact && exact <= interval.upper());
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
        let encoded = independently_encode_payload(&codes, scale, 0.0);
        assert_validated_parity(&encoded, &components);
    }

    #[test]
    fn aggregate_dot_intervals_cover_exact_generated_reconstructions(
        entries in prop::collection::vec((finite_f32(), -127_i8..=127), 1..129)
            .prop_filter("nonzero reconstruction", |entries| entries.iter().any(|(_, c)| *c != 0)),
        scale in finite_f32().prop_filter("positive scale", |scale| *scale > 0.0),
    ) {
        let (components, codes): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
        let encoded = independently_encode_payload(&codes, scale, 0.0);
        assert_exact_reconstructed_dot(&encoded, &components);
        assert_validated_parity(&encoded, &components);
    }
}

/// Exercises the same trusted constructor used after a validated body load.
fn assert_validated_parity(encoded: &[u8], components: &[f32]) {
    RaBitQ::validate(encoded, components.len()).expect("fixture is canonical");
    let code = RaBitQ::from_validated_leaf_bytes(encoded, components.len());
    let mut expanded_codes = Vec::with_capacity(components.len());
    let expanded =
        super::DecodedRaBitQ::decode_and_append(encoded, components.len(), &mut expanded_codes)
            .expect("fixture decodes");
    let expanded = expanded.view(&expanded_codes);
    for metric in [Metric::InnerProduct, Metric::Cosine, Metric::L2] {
        let query = RaBitQQuery::new(components, metric).expect("finite query is valid");
        let distance = code
            .approximate_distance(&query)
            .expect("distance is finite");
        let cached = expanded
            .score(&query, None)
            .expect("cached distance is finite")
            .unwrap();
        assert_distance_bits_equal(cached, distance);
        assert_rough_bits_equal(
            distance,
            expanded_reference_rough(encoded, components, metric),
        );
    }
}

fn assert_rough_bits_equal(actual: ApproximateDistance, expected: f64) {
    assert_eq!(actual.rough().to_bits(), expected.to_bits());
}

fn assert_distance_bits_equal(actual: ApproximateDistance, expected: ApproximateDistance) {
    assert_eq!(
        [
            actual.rough().to_bits(),
            actual.lower().to_bits(),
            actual.upper().to_bits()
        ],
        [
            expected.rough().to_bits(),
            expected.lower().to_bits(),
            expected.upper().to_bits()
        ],
    );
}

/// Independently writes the canonical contiguous `i8` payload.
fn independently_encode_payload(codes: &[i8], scale: f32, error: f32) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(12 + codes.len());
    let norm: u32 = codes
        .iter()
        .map(|code| u32::from(code.unsigned_abs()).pow(2))
        .sum();
    encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
    encoded.extend_from_slice(&norm.to_le_bytes());
    encoded.extend_from_slice(&error.to_bits().to_le_bytes());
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
    let query_limit = (32767_usize.min(i32::MAX as usize / (127 * components.len()))) as f64;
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
    assert_eq!(encoded.len(), 12 + dimension);
    encoded[12..].iter().map(|&byte| byte as i8).collect()
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Proves via exact integer arithmetic that the stored `reconstruction_error_upper`
/// is always conservative (`stored^2 >= exact_sse`) and preserves exact zero.
fn assert_error_is_conservative_upper(vector: &[f32], encoded: &[u8]) {
    let scale = scaled_f32_integer(f32::from_bits(read_u32_le(encoded, 0)));
    let signed_codes = independently_decode_codes(encoded, vector.len());
    let exact_squared_error = vector.iter().zip(signed_codes).fold(
        BigInt::from(0_u8),
        |sum, (&component, signed_code)| {
            let difference = scaled_f32_integer(component) - &scale * signed_code;
            sum + &difference * &difference
        },
    );

    let stored_bits = read_u32_le(encoded, 8);
    let stored = scaled_f32_integer(f32::from_bits(stored_bits));
    assert!(
        &stored * &stored >= exact_squared_error,
        "stored error upper bound fell below exact rational squared error"
    );
    if exact_squared_error == BigInt::from(0_u8) {
        assert_eq!(stored_bits, 0);
    }
}

fn scaled_f32_integer(value: f32) -> BigInt {
    let bits = value.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let fraction = bits & 0x7f_ffff;
    let significand = if exponent == 0 {
        fraction
    } else {
        (1 << 23) | fraction
    };
    let shift = if exponent == 0 { 0 } else { exponent - 1 };
    let integer = BigInt::from(significand) << shift as usize;
    if bits >> 31 == 0 { integer } else { -integer }
}

fn assert_corruption<T>(result: crate::api::Result<T>) {
    assert_kind(result, ErrorKind::Corruption);
}

fn assert_kind<T>(result: crate::api::Result<T>, expected: ErrorKind) {
    let error = result.err().expect("operation must fail");
    assert_eq!(error.kind(), expected);
}

/// Exact integer dot products exercise cancellation and the full f32 exponent
/// range without relying on a floating-point oracle's own rounding error.
#[test]
fn aggregate_dot_bound_covers_exact_rational_reconstruction() {
    let values = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        f32::MAX,
        -f32::MAX,
    ];
    for dimension in [1, 2, 3, 4, 7, 8, 127, 128, 784, MAX_DIMENSION] {
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
            let codes: Vec<i8> = (0..dimension)
                .map(|i| (((i * 19) % 255) as i16 - 127) as i8)
                .collect();
            let components: Vec<f32> = (0..dimension)
                .map(|i| values[(i * 37 + 3) % values.len()])
                .collect();
            let encoded = independently_encode_payload(&codes, scale, 0.0);
            assert_exact_reconstructed_dot(&encoded, &components);
        }
    }
}

/// The exact reconstructed dot uses integer arithmetic in units of 2^-298;
/// shifting by 776 puts it in the same units as the f64 endpoint oracle.
fn assert_exact_reconstructed_dot(encoded: &[u8], components: &[f32]) {
    let code = RaBitQ::decode(encoded, components.len()).expect("canonical reconstruction");
    let query = RaBitQQuery::new(components, Metric::InnerProduct).expect("query");
    let distance = code.approximate_distance(&query).expect("bounded dot");
    let scale = scaled_f32_integer(f32::from_bits(read_u32_le(encoded, 0)));
    let codes = independently_decode_codes(encoded, components.len());
    let exact = -components
        .iter()
        .zip(codes)
        .fold(BigInt::from(0), |sum, (&q, c)| {
            sum + scaled_f32_integer(q) * &scale * c
        })
        << 776_usize;
    assert!(scaled_f64_integer(distance.lower()) <= exact);
    assert!(exact <= scaled_f64_integer(distance.upper()));
}

/// Represents a finite f64 exactly in units of 2^-1074.
fn scaled_f64_integer(value: f64) -> BigInt {
    assert!(value.is_finite());
    let bits = value.to_bits();
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1 << 52) - 1);
    let significand = if exponent == 0 {
        fraction
    } else {
        (1 << 52) | fraction
    };
    let shift = if exponent == 0 { 0 } else { exponent - 1 };
    let integer = BigInt::from(significand) << shift as usize;
    if bits >> 63 == 0 { integer } else { -integer }
}
