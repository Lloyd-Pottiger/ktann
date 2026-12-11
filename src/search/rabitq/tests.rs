use bytes::Bytes;
use proptest::prelude::*;

use crate::api::{ErrorKind, MAX_DIMENSION, Metric};

use super::dot::{DotKernel, bit_planes};
use super::{LeafCenter, RaBitQQuery, SignFactors, ValidatedRaBitQ, bounds4, codec};

// ---------------------------------------------------------------------------
// `i8` center codec
// ---------------------------------------------------------------------------

#[test]
fn zero_center_has_the_canonical_all_zero_payload() {
    let center = LeafCenter::quantize(&[0.0, -0.0, 0.0]).expect("zero vector is encodable");
    assert_eq!(center.as_bytes().as_ref(), &[0_u8; 11]);
    assert_eq!(center.norm_sq(), 0.0);
}

#[test]
fn center_golden_bytes_and_exact_norm() {
    let center = LeafCenter::quantize(&[-1.0, 1.0, 0.5, -0.5]).expect("vector is encodable");
    let expected: &[u8] = &[
        0xc3, 0xcd, 0x00, 0x3c, 0x02, 0x9e, 0x00, 0x00, 0x81, 0x7f, 0x40, 0xc0,
    ];
    assert_eq!(center.as_bytes().as_ref(), expected);
    let scale = f64::from((318.0_f64 / 40_450.0_f64) as f32);
    assert_eq!(center.norm_sq(), scale * scale * 40_450.0);
}

#[test]
fn malformed_centers_fail_closed() {
    let bytes = codec::quantize(&[-1.0, 0.25, 0.0]).expect("fixture is encodable");
    assert_corruption(LeafCenter::decode(bytes.slice(..bytes.len() - 1), 3));
    let mut wrong_norm = bytes.to_vec();
    wrong_norm[4..8].copy_from_slice(&0_u32.to_le_bytes());
    assert_corruption(LeafCenter::decode(Bytes::from(wrong_norm), 3));
    let mut forbidden = bytes.to_vec();
    forbidden[8] = 0x80;
    assert_corruption(LeafCenter::decode(Bytes::from(forbidden), 3));
    assert_kind(
        LeafCenter::quantize(&[f32::NAN]),
        ErrorKind::InvalidArgument,
    );
}

// ---------------------------------------------------------------------------
// Sign codes
// ---------------------------------------------------------------------------

#[test]
fn sign_code_lengths_follow_whole_words() {
    for (dimension, expected) in [(1, 28), (64, 28), (65, 36), (768, 116)] {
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
    let dimension = 70;
    let (vectors, center) = seeded_leaf(dimension, 4, 3, 1.0);
    for vector in &vectors {
        let code = ValidatedRaBitQ::encode(vector, &center).expect("finite vector encodes");
        let bytes = code.as_bytes();
        let mut bits = Vec::new();
        let factors = super::decode_into(bytes, dimension, &mut bits).expect("canonical");
        assert_eq!(bits.len(), 2);
        assert_eq!(bits[1] >> (dimension % 64), 0, "padding bits are zero");
        let view = center.view();
        for (i, &x) in vector.iter().enumerate() {
            let residual = f64::from(x) - view.component(i);
            let bit = bits[i / 64] >> (i % 64) & 1 == 1;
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

    let mut padded = good.clone();
    let last = padded.len() - 1;
    padded[last] |= 0x80;
    assert_corruption(super::validate(&padded, 65));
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
    let code = ValidatedRaBitQ::encode(&[3.0, -4.0], &center).unwrap();
    let query = RaBitQQuery::new(&[3.0, -4.0], Metric::L2).unwrap();
    assert_eq!(
        format!("{code:?}"),
        "ValidatedRaBitQ { dimension: 2, bytes: \"[REDACTED]\" }"
    );
    assert_eq!(format!("{center:?}"), "CentroidCode([REDACTED])");
    assert_eq!(format!("{query:?}"), "RaBitQQuery([REDACTED])");
}

// ---------------------------------------------------------------------------
// Distance bounds
// ---------------------------------------------------------------------------

#[test]
fn bounds_bracket_exact_distances_for_nearly_every_entry() {
    let dimension = 256;
    let (vectors, center) = seeded_leaf(dimension, 512, 11, 1.0);
    let (queries, _) = seeded_leaf(dimension, 1, 12, 1.0);
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let query = RaBitQQuery::new(&queries[0], metric).unwrap();
        let mut violations = 0;
        let mut width = 0.0;
        for vector in &vectors {
            let (optimistic, pessimistic) = entry_bounds(&query, &center, vector);
            let exact = exact_distance(metric, &queries[0], vector);
            assert!(optimistic <= pessimistic, "{metric:?}");
            violations += usize::from(!(optimistic <= exact && exact <= pessimistic));
            width += pessimistic - optimistic;
        }
        // `eps = 2` leaves about 4.6% two-sided violations under the
        // estimator's near-Gaussian error.
        assert!(violations <= vectors.len() / 10, "{metric:?}: {violations}");
        // Bounds are informative: the mean width is a small fraction of the
        // spread of exact distances.
        let exact: Vec<f64> = vectors
            .iter()
            .map(|v| exact_distance(metric, &queries[0], v))
            .collect();
        let spread = exact.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - exact.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(width / vectors.len() as f64 <= spread, "{metric:?}");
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
    let query = RaBitQQuery::new(&[0.3, 0.1, -0.2, 0.4], Metric::L2).unwrap();
    let probe = query.probe(center.view(), center.norm_sq());
    let bits = [0_u64];
    let [bounds, ..] = bounds4(Metric::L2, &query, probe, [&bits[..]; 4], [factors; 4]);
    assert_eq!(
        (bounds.optimistic, bounds.pessimistic),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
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

    /// Prepared queries produce bit-identical bounds under every kernel.
    #[test]
    fn bounds_agree_across_kernels(
        entries in prop::collection::vec((-1e3_f32..1e3, -1e3_f32..1e3, -1e3_f32..1e3), 2..200),
    ) {
        let query: Vec<f32> = entries.iter().map(|e| e.0).collect();
        let vector: Vec<f32> = entries.iter().map(|e| e.1).collect();
        let centroid: Vec<f32> = entries.iter().map(|e| e.2).collect();
        let center = LeafCenter::quantize(&centroid).unwrap();
        let code = ValidatedRaBitQ::encode(&vector, &center).unwrap();
        let reference = code_bounds(
            &RaBitQQuery::new(&query, Metric::L2).unwrap().with_kernel(DotKernel::detect()),
            &center,
            &code,
        );
        for kernel in DotKernel::supported() {
            let prepared = RaBitQQuery::new(&query, Metric::L2).unwrap().with_kernel(kernel);
            let bounds = code_bounds(&prepared, &center, &code);
            prop_assert_eq!(bounds.0.to_bits(), reference.0.to_bits());
            prop_assert_eq!(bounds.1.to_bits(), reference.1.to_bits());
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

fn factors_of(code: &ValidatedRaBitQ, dimension: usize) -> SignFactors {
    super::decode_into(code.as_bytes(), dimension, &mut Vec::new()).expect("canonical")
}

/// Optimistic and pessimistic bounds of one encoded entry.
fn code_bounds(query: &RaBitQQuery, center: &LeafCenter, code: &ValidatedRaBitQ) -> (f64, f64) {
    let mut bits = Vec::new();
    let factors = super::decode_into(code.as_bytes(), query.dimension(), &mut bits).unwrap();
    let probe = query.probe(center.view(), center.norm_sq());
    let [bounds, ..] = bounds4(query.metric(), query, probe, [&bits; 4], [factors; 4]);
    (bounds.optimistic, bounds.pessimistic)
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
