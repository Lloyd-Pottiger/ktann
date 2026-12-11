//! Canonical persistent-value codec contract tests.

use std::num::NonZeroU32;

use crate::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric,
    PartitionKey, SynopsisConfig, Value,
};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    BloomParameters, ChildEntry, IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry,
    LeafCounter, LeafCounterDelta, LeafEntry, OpaquePayload, PartitionCentroid, PartitionHeader,
    PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, StoredHeader,
    TreeManifest, ValueCodec, VectorRecord,
};
use bytes::Bytes;

/// A canonical all-zero sign code for the 1-dimensional test manifest
/// (20 factor bytes plus one sign word).
const ZERO_CODE: [u8; 28] = [0; 28];

fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("test Logical Index ID is nonzero")
}

fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

// Golden codec fixtures use fixed configuration independent of tuning defaults.
fn minimal_manifest() -> IndexManifest {
    IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .without_local_graph()
            .with_leaf_partition_entries(16, 512)
            .and_then(|config| config.with_internal_partition_entries(8, 128))
            .expect("fixed codec configuration"),
        [0; 32],
    )
    .expect("valid manifest")
}

fn rich_manifest() -> IndexManifest {
    let tenant = FieldSchema::new("tenant", DataType::String).expect("valid field");
    let score = FieldSchema::new("score", DataType::F64)
        .expect("valid field")
        .nullable()
        .with_synopsis(SynopsisConfig::MinMaxBloom {
            expected_distinct: NonZeroU32::new(10).expect("nonzero"),
            false_positive_rate: 0.5,
        })
        .expect("valid synopsis");
    let config = IndexConfig::new(2, Metric::Cosine)
        .expect("valid config")
        .with_fields(vec![tenant, score])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid Tree Key fields")
        .with_leaf_partition_entries(2, 4)
        .and_then(|config| config.with_internal_partition_entries(2, 4))
        .expect("valid partition limits");
    let mut seed = [0_u8; 32];
    for (value, byte) in seed.iter_mut().zip(0_u8..) {
        *value = byte;
    }
    IndexManifest::new(IndexLifecycle::Dropping, id(7), config, seed).expect("valid manifest")
}

fn index_codec(manifest: &IndexManifest) -> ValueCodec<'_> {
    ValueCodec::for_index(manifest)
}

fn rich_synopsis(manifest: &IndexManifest) -> PartitionSynopsis {
    let mut synopsis = PartitionSynopsis::empty(manifest);
    // `tenant` is a Tree Key field and is omitted from leaf projections; only
    // non-Tree-Key field `score` is passed to `expand`.
    for fields in [
        vec![Value::Null],
        vec![Value::f64(1.0).expect("finite")],
        vec![Value::f64(2.0).expect("finite")],
    ] {
        synopsis.expand(manifest, &fields).expect("expand synopsis");
    }
    synopsis
}

fn decode(
    codec: ValueCodec<'_>,
    key: &LogicalKey,
    bytes: &[u8],
) -> crate::api::Result<PersistentValue> {
    codec.decode(key, Bytes::copy_from_slice(bytes))
}

fn key_for_value(index: LogicalIndexId, value: &PersistentValue) -> LogicalKey {
    let tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");
    match value {
        PersistentValue::IndexIdAllocator(_) => LogicalKey::IndexIdAllocator,
        PersistentValue::IndexNameEntry(_) => {
            LogicalKey::IndexNameDirectory(IndexName::new("index").expect("valid Index Name"))
        }
        PersistentValue::IndexManifest(value) => LogicalKey::Manifest(value.logical_index_id()),
        PersistentValue::TreeManifest(_) => LogicalKey::TreeManifest { index, tree_key },
        PersistentValue::VectorRecord(_) => LogicalKey::Record {
            index,
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::OpaquePayload(_) => LogicalKey::Payload {
            index,
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::RecordLocation(_) => LogicalKey::Location {
            index,
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::PartitionHeader(header) => LogicalKey::Header {
            index,
            tree_key,
            partition: if header.parent_hint().is_none() {
                pk(1)
            } else {
                pk(2)
            },
        },
        PersistentValue::LeafCounter(_) => LogicalKey::LeafCounter {
            index,
            tree_key,
            partition: pk(2),
        },
        PersistentValue::PartitionCentroid(_) => LogicalKey::Centroid {
            index,
            tree_key,
            partition: pk(2),
        },
        PersistentValue::ChildEntry(_) => LogicalKey::ChildEntry {
            index,
            tree_key,
            partition: pk(1),
            child: pk(2),
        },
        PersistentValue::LeafEntry(_) => LogicalKey::LeafEntry {
            index,
            tree_key,
            partition: pk(1),
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::PartitionSynopsis(_) => LogicalKey::Synopsis {
            index,
            tree_key,
            partition: pk(1),
        },
        PersistentValue::MaintenanceHint => LogicalKey::MaintenanceHint {
            index,
            tree_key,
            partition: pk(1),
        },
        _ => panic!("test helper does not support this persistent value"),
    }
}

fn decode_value(
    codec: ValueCodec<'_>,
    index: LogicalIndexId,
    value: &PersistentValue,
    bytes: &[u8],
) -> crate::api::Result<PersistentValue> {
    decode(codec, &key_for_value(index, value), bytes)
}

fn round_trip(codec: ValueCodec<'_>, index: LogicalIndexId, value: &PersistentValue) {
    let bytes = codec.encode(value).expect("encode");
    let key = key_for_value(index, value);
    assert_eq!(decode(codec, &key, &bytes).expect("decode"), *value);
}

fn assert_corrupt(result: crate::api::Result<PersistentValue>) {
    assert_eq!(
        result.expect_err("must fail closed").kind(),
        ErrorKind::Corruption
    );
}

#[test]
fn leaf_entry_codec_rejects_noncanonical_nested_rabitq() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);

    // A NaN factor and a set padding bit are noncanonical sign codes, rejected
    // on encode as InvalidArgument and on decode as Corruption.
    let mut nan_factor = ZERO_CODE;
    nan_factor[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut padding_bit = ZERO_CODE;
    padding_bit[27] = 0x80;
    let valid = PersistentValue::LeafEntry(LeafEntry::new(
        Vec::<Value>::new(),
        Bytes::from_static(&ZERO_CODE),
    ));
    for malformed_code in [nan_factor, padding_bit] {
        let malformed = PersistentValue::LeafEntry(LeafEntry::new(
            Vec::<Value>::new(),
            Bytes::copy_from_slice(&malformed_code),
        ));
        assert_eq!(
            codec
                .encode(&malformed)
                .expect_err("encode must reject a noncanonical code")
                .kind(),
            ErrorKind::InvalidArgument
        );
        let mut bytes = codec.encode(&valid).expect("encode valid Leaf Entry");
        let payload_start = bytes.len() - ZERO_CODE.len();
        bytes[payload_start..].copy_from_slice(&malformed_code);
        assert_corrupt(decode_value(codec, id(1), &valid, &bytes));
    }
}

#[test]
fn namespace_and_manifest_golden_bytes() {
    let codec = ValueCodec::bootstrap();
    assert_eq!(
        codec
            .encode(&PersistentValue::IndexIdAllocator(IndexIdAllocator::new(0)))
            .expect("encode"),
        b"\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::IndexNameEntry(IndexNameEntry::new(id(1))))
            .expect("encode"),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01"
    );

    let mut expected = vec![0x02, 0x00, 0x01, 0x00];
    expected.extend_from_slice(&1_u64.to_be_bytes());
    expected.extend_from_slice(&1_u32.to_be_bytes());
    expected.push(0x00);
    expected.extend_from_slice(&0_u16.to_be_bytes());
    expected.extend_from_slice(&0_u16.to_be_bytes());
    expected.extend_from_slice(&16_u32.to_be_bytes());
    expected.extend_from_slice(&512_u32.to_be_bytes());
    expected.extend_from_slice(&8_u32.to_be_bytes());
    expected.extend_from_slice(&128_u32.to_be_bytes());
    expected.push(0); // mutable mode
    expected.extend_from_slice(&[0; 32]);
    let graph_free = PersistentValue::IndexManifest(Box::new(minimal_manifest()));
    assert_eq!(codec.encode(&graph_free).expect("encode"), expected);
    assert_eq!(
        decode_value(codec, id(1), &graph_free, &expected).expect("decode graph-free manifest"),
        graph_free,
        "stored absence of a graph must override construction defaults"
    );
}

#[test]
fn index_value_family_golden_bytes() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let empty_tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");

    // TreeManifest: 1B tag + 8B high-water mark (root is fixed at PartitionKey(1)).
    assert_eq!(
        codec
            .encode(&PersistentValue::TreeManifest(TreeManifest::new(pk(1_024))))
            .expect("encode"),
        b"\x03\x00\x00\x00\x00\x00\x00\x04\x00"
    );
    // VectorRecord: no embedded Record ID, no u32 dimension prefix, no u16 field count.
    assert_eq!(
        codec
            .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                vec![1.5_f32],
                Vec::<Value>::new()
            )))
            .expect("encode"),
        b"\x04\x00\x00\xc0\x3f"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::OpaquePayload(
                OpaquePayload::new(Bytes::from_static(b"abc")).expect("valid payload")
            ))
            .expect("encode"),
        b"\x05\x00\x00\x00\x03abc"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::RecordLocation(RecordLocation::new(
                empty_tree_key,
                pk(2)
            )))
            .expect("encode"),
        b"\x06\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02"
    );
    // Leaf PartitionHeader: tag 0x07 + level + parent_hint(0=root) + state(0=Ready);
    // its count and epoch persist in its Leaf Counter.
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(1, 3, 4, None, PartitionTransition::Ready)
                    .expect("valid Header")
            )))
            .expect("encode"),
        b"\x07\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    // LeafCounter: tag 0x16 + little-endian count + little-endian epoch.
    assert_eq!(
        codec
            .encode(&PersistentValue::LeafCounter(LeafCounter::new(3, 4)))
            .expect("encode"),
        b"\x16\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00"
    );
    // PartitionHeader DrainingSplit with inline targets and advisory parent_hint.
    let mut draining = vec![0x07];
    draining.extend_from_slice(&1_u32.to_be_bytes());
    draining.extend_from_slice(&1_u64.to_be_bytes()); // parent_hint = 1
    draining.push(2); // DrainingSplit
    draining.extend_from_slice(&3_u64.to_be_bytes()); // left
    draining.extend_from_slice(&4_u64.to_be_bytes()); // right
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(
                    1,
                    5,
                    7,
                    Some(pk(1)),
                    PartitionTransition::DrainingSplit {
                        left: pk(3),
                        right: pk(4),
                    },
                )
                .expect("valid DrainingSplit Header")
            )))
            .expect("encode"),
        draining
    );
    // PartitionCentroid: `i8` centroid code (LE `f32` scale, LE `u32` exact
    // squared code norm, codes) + BE f64 dispersion; no dimension prefix.
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionCentroid(
                PartitionCentroid::new(&[2.0_f32]).unwrap()
            ))
            .expect("encode"),
        b"\x08\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    // ChildEntry: the same payload (no child PK, no dimension prefix).
    assert_eq!(
        codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::new([2.0_f32])))
            .expect("encode"),
        b"\x09\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00"
    );

    // LeafEntry: no embedded Record ID, 0 field bytes on pure-vector indexes, 9B RaBitQ at dim=1.
    let mut leaf = vec![0x0a];
    leaf.extend_from_slice(&ZERO_CODE);
    assert_eq!(
        codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                Vec::<Value>::new(),
                Bytes::from_static(&ZERO_CODE),
            )))
            .expect("encode"),
        leaf
    );
    // Empty-schema index has no non-Tree-Key fields: encoding a PartitionSynopsis
    // is rejected and decoding any persisted Synopsis bytes fails closed as Corruption.
    let empty_synopsis = PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest));
    assert_eq!(
        codec
            .encode(&empty_synopsis)
            .expect_err("empty-schema index forbids persisting PartitionSynopsis")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_corrupt(decode_value(codec, id(1), &empty_synopsis, b"\x0b\x00\x00"));

    // Tree-Key-only index also forbids persisting or decoding PartitionSynopsis.
    let tk_only = IndexManifest::new(
        IndexLifecycle::Active,
        id(2),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(vec![
                FieldSchema::new("tenant", DataType::I64).expect("field"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree keys"),
        [0; 32],
    )
    .expect("valid manifest");
    assert!(!tk_only.has_synopsis());
    let tk_codec = index_codec(&tk_only);
    let tk_synopsis = PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&tk_only));
    assert_eq!(
        tk_codec
            .encode(&tk_synopsis)
            .expect_err("Tree-Key-only index forbids persisting PartitionSynopsis")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_corrupt(decode_value(tk_codec, id(2), &tk_synopsis, b"\x0b\x00\x00"));
    // Tree-Key-only index also emits 0 field bytes on LeafEntry.
    let tk_leaf = PersistentValue::LeafEntry(LeafEntry::new(
        Vec::<Value>::new(),
        Bytes::from_static(&ZERO_CODE),
    ));
    assert_eq!(
        tk_codec.encode(&tk_leaf).expect("encode tk-only leaf"),
        leaf
    );
    round_trip(tk_codec, id(2), &tk_leaf);
}

#[test]
fn incrementally_constructed_synopsis_has_golden_bytes_and_round_trips() {
    let manifest = rich_manifest();
    let synopsis = rich_synopsis(&manifest);
    // Tree Key field `tenant` is omitted; only non-Tree-Key field `score` is tracked.
    assert_eq!(synopsis.fields().len(), 1);
    let value = PersistentValue::PartitionSynopsis(synopsis);
    let bytes = index_codec(&manifest).encode(&value).expect("encode");
    // tag 0x0b, field_count 1, flags 0x03 (has_null|has_extrema), min F64(1.0),
    // max F64(2.0), bloom_len 2 (m=15 bits, k=1), plus exact deterministic Bloom bytes.
    assert_eq!(
        bytes,
        b"\x0b\x00\x01\x03\x03\x3f\xf0\x00\x00\x00\x00\x00\x00\x03\x40\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x08\x10"
    );
    assert_eq!(
        decode_value(index_codec(&manifest), id(7), &value, &bytes).expect("decode"),
        value
    );

    // Multi-probe (k = 7, m = 154 bits -> 20 bytes) golden wire bytes locking down
    // enhanced double hashing `probe(i) = (h1 + i*h2 + i*(i+1)/2) mod m` across processes.
    let multi_config = IndexConfig::new(2, Metric::L2)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64)
                .expect("field")
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(16).expect("nonzero"),
                    false_positive_rate: 0.01,
                })
                .expect("valid bloom"),
        ])
        .expect("fields");
    let multi_manifest =
        IndexManifest::new(IndexLifecycle::Active, id(8), multi_config, [0; 32]).expect("manifest");
    let params = multi_manifest.bloom_parameters()[0].expect("multi-probe params");
    assert_eq!(params.bit_count(), 154);
    assert_eq!(params.hash_count(), 7);
    let mut multi_synopsis = PartitionSynopsis::empty(&multi_manifest);
    multi_synopsis
        .expand(&multi_manifest, &[Value::I64(-7)])
        .expect("expand");
    let multi_value = PersistentValue::PartitionSynopsis(multi_synopsis);
    let multi_bytes = index_codec(&multi_manifest)
        .encode(&multi_value)
        .expect("encode multi-probe");
    // tag 0x0b, field_count 1, flags 0x02 (has_extrema), min I64(-7), max I64(-7),
    // bloom_len 20 (m=154, k=7), and 20-byte enhanced double-hashed Bloom for I64(-7)
    // (golden XXH3-128 = 0x53b7_79fe_8cda_6696_20e4_eebe_2bf2_55d3).
    assert_eq!(
        multi_bytes,
        b"\x0b\x00\x01\x02\x02\xff\xff\xff\xff\xff\xff\xff\xf9\x02\xff\xff\xff\xff\xff\xff\xff\xf9\x00\x00\x00\x14\x00\x10\x00\x00\x02\x00\x80\x00\x00\x00\x00\x40\x00\x00\x40\x00\x04\x80\x00\x00"
    );
    assert_eq!(
        decode_value(
            index_codec(&multi_manifest),
            id(8),
            &multi_value,
            &multi_bytes
        )
        .expect("decode multi-probe"),
        multi_value
    );
}

#[test]
fn derived_bloom_shape_meets_the_configured_false_positive_bound() {
    let manifest = rich_manifest();
    let parameters = manifest.bloom_parameters()[1].expect("score Bloom");
    // n=10, p=0.5 -> m = ceil(-10*ln(0.5)/ln(2)^2) = 15, k = round(1.5*ln(2)) = 1.
    assert_eq!((parameters.bit_count(), parameters.hash_count()), (15, 1));
    let fpr = (1.0
        - (-10.0 * f64::from(parameters.hash_count()) / f64::from(parameters.bit_count())).exp())
    .powi(i32::from(parameters.hash_count()));
    assert!(fpr <= 0.5, "theoretical FPR {fpr} exceeds 0.5");

    // n=1, p=0.01 -> m = ceil(-ln(0.01)/ln(2)^2) = 10, k = round(10*ln(2)) = 7.
    let strict = SynopsisConfig::MinMaxBloom {
        expected_distinct: NonZeroU32::new(1).expect("nonzero"),
        false_positive_rate: 0.01,
    };
    let strict = BloomParameters::derive(&strict)
        .expect("derive strict Bloom")
        .expect("Bloom parameters");
    assert_eq!((strict.bit_count(), strict.hash_count()), (10, 7));

    // n=128, p=0.01 -> m = 1227 (154 bytes), k = 7.
    let leaf = SynopsisConfig::MinMaxBloom {
        expected_distinct: NonZeroU32::new(128).expect("nonzero"),
        false_positive_rate: 0.01,
    };
    let leaf = BloomParameters::derive(&leaf)
        .expect("derive leaf Bloom")
        .expect("Bloom parameters");
    assert_eq!((leaf.bit_count(), leaf.hash_count()), (1_227, 7));
    assert_eq!(leaf.bit_count().div_ceil(8), 154);
}

#[test]
fn synopsis_size_limit_is_unified_across_config_and_manifest() {
    // Tag (1), field count (2), flags (1), two Bool extrema (4), and Bloom length (4)
    // take 12 bytes, leaving 65_524 bytes (524_192 bits) for the Bloom bitset.
    // Under multi-probe sizing at fpr=0.5 (m = ceil(n / ln 2)):
    //   n = 363_342 -> m = 524_192 bits -> 65_524 bytes (exact 65_536-byte limit).
    //   n = 363_343 -> m = 524_194 bits -> 65_525 bytes (65_537 bytes, rejected!).
    for (expected_distinct, should_fit) in [(363_342_u32, true), (363_343_u32, false)] {
        let field = FieldSchema::new("flag", DataType::Bool)
            .expect("valid field")
            .with_synopsis(SynopsisConfig::MinMaxBloom {
                expected_distinct: NonZeroU32::new(expected_distinct).expect("nonzero"),
                false_positive_rate: 0.5,
            })
            .expect("valid synopsis");
        let config_result = IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(vec![field]);
        if !should_fit {
            assert_eq!(
                config_result
                    .expect_err("one byte over limit must be rejected by IndexConfig")
                    .kind(),
                ErrorKind::InvalidArgument
            );
            continue;
        }
        let config = config_result.expect("exactly at limit");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, id(1), config, [0; 32]).expect("fits");
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        synopsis
            .expand(&manifest, &[Value::Bool(false)])
            .expect("expand synopsis");
        synopsis
            .expand(&manifest, &[Value::Bool(true)])
            .expect("expand synopsis");
        let value = PersistentValue::PartitionSynopsis(synopsis);
        let codec = index_codec(&manifest);
        let bytes = codec.encode(&value).expect("encode maximum Synopsis");
        assert_eq!(bytes.len(), 65_536);
        assert_eq!(
            decode_value(codec, id(1), &value, &bytes).expect("decode"),
            value
        );
    }
}

#[test]
fn every_value_family_round_trips() {
    let bootstrap = ValueCodec::bootstrap();
    let manifest = rich_manifest();
    round_trip(
        bootstrap,
        id(1),
        &PersistentValue::IndexIdAllocator(IndexIdAllocator::new(u64::MAX)),
    );
    round_trip(
        bootstrap,
        id(1),
        &PersistentValue::IndexNameEntry(IndexNameEntry::new(id(u64::MAX))),
    );
    round_trip(
        bootstrap,
        id(1),
        &PersistentValue::IndexManifest(Box::new(manifest.clone())),
    );

    let codec = index_codec(&manifest);
    let tree_key = TreeKey::encode(
        &[DataType::String],
        &[Value::string("tenant-a").expect("valid String")],
    )
    .expect("valid Tree Key");
    let synopsis = rich_synopsis(&manifest);
    let values = [
        PersistentValue::TreeManifest(TreeManifest::new(pk(1_024))),
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![1.0_f32, -2.0],
            vec![
                Value::string("tenant-a").expect("valid String"),
                Value::f64(1.5).expect("finite"),
            ],
        )),
        PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::new()).expect("valid empty payload"),
        ),
        PersistentValue::RecordLocation(RecordLocation::new(tree_key, pk(9))),
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(
                2,
                u32::MAX,
                u64::MAX,
                Some(pk(1)),
                PartitionTransition::DrainingSplit {
                    left: pk(10),
                    right: pk(11),
                },
            )
            .expect("valid Header"),
        )),
        PersistentValue::LeafCounter(LeafCounter::new(7, 11)),
        PersistentValue::PartitionCentroid(PartitionCentroid::new(&[0.5_f32, -0.5]).unwrap()),
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.25_f32, -0.25])),
        PersistentValue::LeafEntry(LeafEntry::new(
            vec![Value::Null],
            Bytes::from_static(&ZERO_CODE),
        )),
        PersistentValue::PartitionSynopsis(synopsis),
    ];
    for value in &values {
        round_trip(codec, id(7), value);
    }
}

fn assert_malformed_framing(codec: ValueCodec<'_>, index: LogicalIndexId, value: &PersistentValue) {
    let bytes = codec.encode(value).expect("encode corpus value");
    for cut in 0..bytes.len() {
        assert_corrupt(decode_value(codec, index, value, &bytes[..cut]));
    }
    for tag in 0..=u8::MAX {
        if tag != bytes[0] {
            let mut wrong_tag = bytes.clone();
            wrong_tag[0] = tag;
            assert_corrupt(decode_value(codec, index, value, &wrong_tag));
        }
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert_corrupt(decode_value(codec, index, value, &trailing));
}

#[test]
fn every_value_family_rejects_malformed_framing() {
    let bootstrap = ValueCodec::bootstrap();
    let manifest = minimal_manifest();
    for value in [
        PersistentValue::IndexIdAllocator(IndexIdAllocator::new(1)),
        PersistentValue::IndexNameEntry(IndexNameEntry::new(id(1))),
        PersistentValue::IndexManifest(Box::new(manifest.clone())),
    ] {
        assert_malformed_framing(bootstrap, id(1), &value);
    }

    let codec = index_codec(&manifest);
    let values = [
        PersistentValue::TreeManifest(TreeManifest::new(pk(2))),
        PersistentValue::VectorRecord(VectorRecord::new(vec![1.0_f32], Vec::<Value>::new())),
        PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"x")).expect("valid payload"),
        ),
        PersistentValue::RecordLocation(RecordLocation::new(
            TreeKey::encode(&[], &[]).expect("empty Tree Key"),
            pk(1),
        )),
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
        )),
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(
                1,
                2,
                3,
                Some(pk(1)),
                PartitionTransition::ReceivingSplit { source: pk(4) },
            )
            .expect("valid ReceivingSplit Header"),
        )),
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(
                1,
                2,
                3,
                Some(pk(1)),
                PartitionTransition::DrainingSplit {
                    left: pk(5),
                    right: pk(6),
                },
            )
            .expect("valid DrainingSplit Header"),
        )),
        PersistentValue::LeafCounter(LeafCounter::new(0, 0)),
        PersistentValue::PartitionCentroid(PartitionCentroid::new(&[0.0_f32]).unwrap()),
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.0_f32])),
        PersistentValue::LeafEntry(LeafEntry::new(
            Vec::<Value>::new(),
            Bytes::from_static(&ZERO_CODE),
        )),
    ];
    for value in &values {
        assert_malformed_framing(codec, id(1), value);
    }
    let rich = rich_manifest();
    assert_malformed_framing(
        index_codec(&rich),
        id(7),
        &PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&rich)),
    );
}

#[test]
fn unsupported_manifest_formats_fail_closed() {
    let bootstrap = ValueCodec::bootstrap();
    let value = PersistentValue::IndexManifest(Box::new(minimal_manifest()));
    let key = key_for_value(id(1), &value);
    for format in [0_u16, 2, 3, 4, u16::MAX] {
        let mut bytes = bootstrap.encode(&value).expect("encode Manifest");
        bytes[1..3].copy_from_slice(&format.to_be_bytes());
        assert_eq!(
            decode(bootstrap, &key, &bytes)
                .expect_err("unsupported persistent format")
                .kind(),
            ErrorKind::UnsupportedFormat
        );
    }
}

#[test]
fn key_identity_and_parent_hint_invariants_fail_closed() {
    let manifest = minimal_manifest();
    let bootstrap = ValueCodec::bootstrap();
    let manifest_value = PersistentValue::IndexManifest(Box::new(manifest.clone()));
    let bytes = bootstrap.encode(&manifest_value).expect("encode Manifest");
    assert_corrupt(decode(bootstrap, &LogicalKey::Manifest(id(2)), &bytes));

    let codec = index_codec(&manifest);
    let tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");

    // Root header must have parent_hint == None; non-root header must have parent_hint == Some(p != self).
    let non_root_header = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, Some(pk(1)), PartitionTransition::Ready)
            .expect("valid Header"),
    ));
    let non_root_bytes = codec.encode(&non_root_header).expect("encode header");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
        },
        &non_root_bytes,
    ));

    let root_header = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
    ));
    let root_bytes = codec.encode(&root_header).expect("encode root header");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(2),
        },
        &root_bytes,
    ));

    let self_parent = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, Some(pk(2)), PartitionTransition::Ready)
            .expect("valid Header"),
    ));
    let self_parent_bytes = codec.encode(&self_parent).expect("encode self parent");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(2),
        },
        &self_parent_bytes,
    ));

    // Root cannot be Merging or ReceivingSplit, and no transition may reference itself.
    for (partition, parent_hint, transition) in [
        (pk(1), None, PartitionTransition::Merging),
        (
            pk(1),
            None,
            PartitionTransition::ReceivingSplit { source: pk(2) },
        ),
        (
            pk(2),
            Some(pk(1)),
            PartitionTransition::ReceivingSplit { source: pk(2) },
        ),
        (
            pk(2),
            Some(pk(1)),
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        ),
        (
            pk(2),
            Some(pk(1)),
            PartitionTransition::DrainingSplit {
                left: pk(3),
                right: pk(2),
            },
        ),
    ] {
        let header = PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, parent_hint, transition).expect("valid Header"),
        ));
        let bytes = codec.encode(&header).expect("encode illegal transition");
        assert_corrupt(decode(
            codec,
            &LogicalKey::Header {
                index: id(1),
                tree_key: tree_key.clone(),
                partition,
            },
            &bytes,
        ));
    }
}

#[test]
fn index_codec_rejects_keys_owned_by_another_logical_index() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let value = PersistentValue::TreeManifest(TreeManifest::new(pk(2)));
    let bytes = codec.encode(&value).expect("encode Tree Manifest");
    assert_corrupt(decode(
        codec,
        &LogicalKey::TreeManifest {
            index: id(2),
            tree_key: TreeKey::encode(&[], &[]).expect("empty Tree Key"),
        },
        &bytes,
    ));
}

#[test]
fn manifest_rejects_malformed_identity_configuration_and_discriminants() {
    let codec = ValueCodec::bootstrap();
    let value = PersistentValue::IndexManifest(Box::new(minimal_manifest()));

    let mut bytes = codec.encode(&value).expect("encode");
    bytes[3] = 0xff;
    assert_corrupt(decode_value(codec, id(1), &value, &bytes));

    let mut bytes = codec.encode(&value).expect("encode");
    bytes[4..12].fill(0);
    assert_corrupt(decode_value(codec, id(1), &value, &bytes));

    let mut bytes = codec.encode(&value).expect("encode");
    bytes[12..16].fill(0);
    assert_corrupt(decode_value(codec, id(1), &value, &bytes));

    let mut bytes = codec.encode(&value).expect("encode");
    bytes[16] = 0xff;
    assert_corrupt(decode_value(codec, id(1), &value, &bytes));

    // Derived Bloom parameters are not persisted on wire; tampering
    // with the stored SynopsisConfig discriminant or FPR still fails closed.
    let rich = PersistentValue::IndexManifest(Box::new(rich_manifest()));
    let bytes = codec.encode(&rich).expect("encode rich Manifest");
    let fpr_bytes = 0.5_f64.to_bits().to_be_bytes();
    let fpr_offset = bytes
        .windows(fpr_bytes.len())
        .position(|window| window == fpr_bytes)
        .expect("stored SynopsisConfig false_positive_rate");
    let mut bad_fpr = bytes.clone();
    bad_fpr[fpr_offset..fpr_offset + 8].copy_from_slice(&f64::NAN.to_bits().to_be_bytes());
    assert_corrupt(decode_value(codec, id(7), &rich, &bad_fpr));

    let mut bad_synopsis_tag = bytes;
    // The synopsis tag (0 = MinMax, 1 = MinMaxBloom, 2 = None) precedes
    // expected_distinct (4B) + fpr (8B).
    bad_synopsis_tag[fpr_offset - 5] = 3;
    assert_corrupt(decode_value(codec, id(7), &rich, &bad_synopsis_tag));
}

#[test]
fn dimensional_count_identity_and_size_invariants_fail_closed() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);

    let name = PersistentValue::IndexNameEntry(IndexNameEntry::new(id(1)));
    let mut bytes = ValueCodec::bootstrap().encode(&name).expect("encode");
    bytes[1..9].fill(0);
    assert_corrupt(decode_value(ValueCodec::bootstrap(), id(1), &name, &bytes));

    // TreeManifest is 9 bytes (1B tag + 8B nonzero high-water mark).
    let tree = PersistentValue::TreeManifest(TreeManifest::new(pk(2)));
    let bytes = codec.encode(&tree).expect("encode");
    assert_eq!(bytes.len(), 9);
    let mut zero_hw = bytes.clone();
    zero_hw[1..9].fill(0);
    assert_corrupt(decode_value(codec, id(1), &tree, &zero_hw));
    // Oversized 17-byte payload must fail closed.
    let mut oversized_tree = bytes;
    oversized_tree.extend_from_slice(&2_u64.to_be_bytes());
    assert_corrupt(decode_value(codec, id(1), &tree, &oversized_tree));

    // VectorRecord: no embedded Record ID, no u32 dimension prefix, no u16 field count;
    // LE f32 component starts directly at byte 1..5.
    let vector =
        PersistentValue::VectorRecord(VectorRecord::new(vec![0.0_f32], Vec::<Value>::new()));
    let mut extra_component = codec.encode(&vector).expect("encode");
    extra_component.splice(1..1, 0.0_f32.to_le_bytes());
    assert_corrupt(decode_value(codec, id(1), &vector, &extra_component));
    for invalid in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0] {
        let mut bytes = codec.encode(&vector).expect("encode");
        bytes[1..5].copy_from_slice(&invalid.to_bits().to_le_bytes());
        assert_corrupt(decode_value(codec, id(1), &vector, &bytes));
    }

    let payload =
        PersistentValue::OpaquePayload(OpaquePayload::new(Bytes::new()).expect("valid payload"));
    let mut bytes = codec.encode(&payload).expect("encode");
    bytes[1..5].copy_from_slice(&((64 * 1_024 + 1) as u32).to_be_bytes());
    assert_corrupt(decode_value(codec, id(1), &payload, &bytes));

    let location = PersistentValue::RecordLocation(RecordLocation::new(
        TreeKey::encode(&[], &[]).expect("empty Tree Key"),
        pk(1),
    ));
    let mut bytes = codec.encode(&location).expect("encode");
    let length = bytes.len();
    bytes[length - 8..].fill(0);
    assert_corrupt(decode_value(codec, id(1), &location, &bytes));

    let header = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
    ));
    let mut bytes = codec.encode(&header).expect("encode");
    bytes[1..5].fill(0);
    assert_corrupt(decode_value(codec, id(1), &header, &bytes));
    // Unknown state tag (4) in PartitionHeader must fail closed.
    let mut bad_state = codec.encode(&header).expect("encode");
    bad_state[13] = 4;
    assert_corrupt(decode_value(codec, id(1), &header, &bad_state));

    // DrainingSplit with left == right must fail closed.
    let draining = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(
            1,
            0,
            0,
            Some(pk(1)),
            PartitionTransition::DrainingSplit {
                left: pk(3),
                right: pk(4),
            },
        )
        .expect("valid DrainingSplit"),
    ));
    let mut same_targets = codec.encode(&draining).expect("encode");
    let left = same_targets[14..22].to_vec();
    same_targets[22..30].copy_from_slice(&left);
    assert_corrupt(decode_value(codec, id(1), &draining, &same_targets));

    // PartitionCentroid / ChildEntry: no dimension prefix; the code's LE `f32`
    // scale is at bytes 1..5 and must be finite and non-negative.
    let centroid = PersistentValue::PartitionCentroid(PartitionCentroid::new(&[0.0_f32]).unwrap());
    let mut bytes = codec.encode(&centroid).expect("encode");
    bytes[1..5].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
    assert_corrupt(decode_value(codec, id(1), &centroid, &bytes));

    let child = PersistentValue::ChildEntry(ChildEntry::new(vec![0.0_f32]));
    let mut bytes = codec.encode(&child).expect("encode");
    bytes[1..5].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_corrupt(decode_value(codec, id(1), &child, &bytes));

    let leaf = PersistentValue::LeafEntry(LeafEntry::new(
        Vec::<Value>::new(),
        Bytes::from_static(&ZERO_CODE),
    ));
    let mut bytes = codec.encode(&leaf).expect("encode");
    bytes.pop();
    assert_corrupt(decode_value(codec, id(1), &leaf, &bytes));
}

#[test]
fn centroid_codes_round_trip_and_reject_noncanonical_bytes() {
    let finite = [
        0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        1.5,
        -0.25,
    ];
    for dimension in [1, 3, 4, 5, 7, 8, 9, 17, 768, 16_384] {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            id(1),
            IndexConfig::new(dimension, Metric::L2).expect("valid dimension"),
            [0; 32],
        )
        .expect("valid manifest");
        let codec = index_codec(&manifest);
        let components: Vec<_> = (0..dimension)
            .map(|index| finite[(index * 7 + dimension) % finite.len()])
            .collect();
        let centroid = PartitionCentroid::new(&components).expect("finite components");
        let value = PersistentValue::PartitionCentroid(centroid.clone());
        let bytes = codec.encode(&value).expect("encode");
        // Tag, `8 + dimension` code bytes, and the `f64` dispersion.
        assert_eq!(bytes.len(), 1 + 8 + dimension + 8);
        let PersistentValue::PartitionCentroid(decoded) =
            decode_value(codec, id(1), &value, &bytes).expect("decode canonical code")
        else {
            panic!("expected centroid");
        };
        assert!(decoded == centroid);

        // Negative zero scale, a forbidden `-128` code, and a code that no
        // longer matches the stored squared norm all fail closed.
        let mut negative_scale = bytes.clone();
        negative_scale[1..5].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        assert_corrupt(decode_value(codec, id(1), &value, &negative_scale));
        for component in [0, dimension / 2, dimension - 1] {
            let offset = 1 + 8 + component;
            let mut forbidden = bytes.clone();
            forbidden[offset] = 0x80;
            assert_corrupt(decode_value(codec, id(1), &value, &forbidden));
            let mut wrong_norm = bytes.clone();
            wrong_norm[offset] = if wrong_norm[offset] == 1 { 2 } else { 1 };
            assert_corrupt(decode_value(codec, id(1), &value, &wrong_norm));
        }
    }
}

#[test]
fn schema_and_synopsis_invariants_fail_closed() {
    let manifest = rich_manifest();
    let codec = index_codec(&manifest);

    let record = PersistentValue::VectorRecord(VectorRecord::new(
        vec![1.0_f32, 2.0],
        vec![
            Value::string("tenant-a").expect("valid String"),
            Value::f64(1.0).expect("finite"),
        ],
    ));
    let mut bytes = codec.encode(&record).expect("encode");
    // Layout: tag (1B) + two LE f32 components (8B) = 9 bytes before first typed field tag.
    bytes[9] = 0xff;
    assert_corrupt(decode_value(codec, id(7), &record, &bytes));

    let synopsis = PersistentValue::PartitionSynopsis(rich_synopsis(&manifest));
    let mut bytes = codec.encode(&synopsis).expect("encode");
    // Unknown flag bit fails closed.
    bytes[3] = 0x80;
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bytes));

    // A non-nullable non-Tree-Key field must reject has_null = 1.
    let non_null_manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(8),
        IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("required", DataType::I64).expect("field"),
            ])
            .expect("fields"),
        [0; 32],
    )
    .expect("manifest");
    let mut nn_syn = PartitionSynopsis::empty(&non_null_manifest);
    nn_syn.expand(&non_null_manifest, &[Value::I64(1)]).unwrap();
    let nn_val = PersistentValue::PartitionSynopsis(nn_syn);
    let mut nn_bytes = index_codec(&non_null_manifest).encode(&nn_val).unwrap();
    nn_bytes[3] |= 0b01;
    assert_corrupt(decode_value(
        index_codec(&non_null_manifest),
        id(8),
        &nn_val,
        &nn_bytes,
    ));

    // Read-path decode validates Bloom framing (exact byte length and zeroed
    // trailing padding bits) without re-hashing extrema; semantic Bloom-vs-extrema
    // consistency is audited offline by `Index::verify` (ADR 0019).
    let bloom_params = manifest.bloom_parameters()[1].expect("score Bloom");
    let bloom_bytes = usize::try_from(bloom_params.bit_count())
        .expect("u32 fits usize")
        .div_ceil(8);
    let mut bad_len = codec.encode(&synopsis).expect("encode");
    bad_len.pop();
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bad_len));

    let remainder = bloom_params.bit_count() % 8;
    if remainder != 0 {
        let mut bad_padding = codec.encode(&synopsis).expect("encode");
        let last = bad_padding.last_mut().expect("non-empty bloom");
        *last |= 1_u8 << remainder;
        assert_corrupt(decode_value(codec, id(7), &synopsis, &bad_padding));
    }

    let mut zeroed_bloom = codec.encode(&synopsis).expect("encode");
    let bloom_start = zeroed_bloom.len() - bloom_bytes;
    zeroed_bloom[bloom_start..].fill(0);
    assert!(
        decode_value(codec, id(7), &synopsis, &zeroed_bloom).is_ok(),
        "wire-valid Bloom bitset defers extrema consistency checks to Index::verify"
    );

    // An index where every non-Tree-Key field opts out via `SynopsisConfig::None`
    // has no synopsis rows and fails closed if any Synopsis value is decoded.
    let none_manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(9),
        IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("tag", DataType::String)
                    .expect("field")
                    .with_synopsis(SynopsisConfig::None)
                    .expect("none synopsis"),
            ])
            .expect("fields"),
        [0; 32],
    )
    .expect("manifest");
    assert!(!none_manifest.has_synopsis());
    round_trip(
        ValueCodec::bootstrap(),
        id(9),
        &PersistentValue::IndexManifest(Box::new(none_manifest.clone())),
    );
    assert_corrupt(decode(
        index_codec(&none_manifest),
        &LogicalKey::Synopsis {
            index: id(9),
            tree_key: TreeKey::encode(&[], &[]).expect("empty Tree Key"),
            partition: pk(1),
        },
        b"\x0b\x00\x00",
    ));
}

#[test]
fn every_transition_variant_round_trips() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let transitions = [
        PartitionTransition::Ready,
        PartitionTransition::ReceivingSplit { source: pk(4) },
        PartitionTransition::DrainingSplit {
            left: pk(5),
            right: pk(6),
        },
        PartitionTransition::Merging,
    ];
    for transition in transitions {
        let header = PartitionHeader::new(1, 3, 7, Some(pk(1)), transition).expect("valid Header");
        round_trip(
            codec,
            id(1),
            &PersistentValue::PartitionHeader(StoredHeader::from(header)),
        );
    }
}

#[test]
fn reopened_manifest_reproduces_identical_index_value_bytes() {
    let manifest = rich_manifest();
    let bootstrap = ValueCodec::bootstrap();
    let manifest_bytes = bootstrap
        .encode(&PersistentValue::IndexManifest(Box::new(manifest.clone())))
        .expect("encode Manifest");
    let manifest_key = LogicalKey::Manifest(manifest.logical_index_id());
    let PersistentValue::IndexManifest(reopened) =
        decode(bootstrap, &manifest_key, &manifest_bytes).expect("decode Manifest")
    else {
        panic!("expected Index Manifest")
    };
    assert_eq!(reopened.bloom_parameters(), manifest.bloom_parameters());
    let value = PersistentValue::LeafEntry(LeafEntry::new(
        vec![Value::f64(2.5).expect("finite")],
        Bytes::from_static(&ZERO_CODE),
    ));
    assert_eq!(
        ValueCodec::for_index(&manifest)
            .encode(&value)
            .expect("encode in first process"),
        ValueCodec::for_index(&reopened)
            .encode(&value)
            .expect("encode after reopen")
    );
}

#[test]
fn building_manifest_and_reserved_build_state_have_canonical_bytes() {
    use crate::api::BulkBuildOptions;
    use crate::bulk::InputManifest;
    use crate::storage::values::{BuildDescriptor, BuildState};
    let codec = ValueCodec::bootstrap();
    let building = minimal_manifest().with_lifecycle(IndexLifecycle::Building);
    let bytes = codec
        .encode(&PersistentValue::IndexManifest(Box::new(building.clone())))
        .unwrap();
    assert_eq!(&bytes[..4], &[2, 0, 1, 2]);
    assert_eq!(
        decode(codec, &LogicalKey::Manifest(id(1)), &bytes).unwrap(),
        PersistentValue::IndexManifest(Box::new(building))
    );

    let mut input_bytes = [0; 90];
    input_bytes[..9].copy_from_slice(b"KTANNBF\x00\x01");
    input_bytes[50..58].copy_from_slice(&46_u64.to_be_bytes());
    let input = InputManifest::decode(&input_bytes).unwrap();
    let options = BulkBuildOptions::new().with_sample_items(8).unwrap();
    let descriptor = BuildDescriptor::new("/source".into(), input.clone(), options).unwrap();
    let value = PersistentValue::BuildState(Box::new(BuildState::reserved(descriptor)));
    let key = LogicalKey::BuildState(id(1));
    let bytes = codec.encode(&value).unwrap();
    let mut expected = vec![0x0d];
    expected.extend_from_slice(&7_u32.to_be_bytes());
    expected.extend_from_slice(b"/source");
    expected.extend_from_slice(&90_u32.to_be_bytes());
    expected.extend_from_slice(&input_bytes);
    expected.extend_from_slice(&8_u64.to_be_bytes());
    expected.push(4); // default refinement_rounds = 4
    expected.push(0); // phase = Preparing
    expected.extend_from_slice(&0_u64.to_be_bytes()); // epoch = 0 (reserved)
    expected.extend_from_slice(&[0_u8; 32]); // writer_token = zero
    expected.push(0); // failure = None
    for n in [0_u64, 0, 0, 0] {
        expected.extend_from_slice(&n.to_be_bytes());
    }
    expected.push(0); // expected_kv_lthash = None
    expected.extend_from_slice(&0_u16.to_be_bytes()); // 0 split keys
    assert_eq!(bytes.as_slice(), expected.as_slice());
    assert_eq!(decode(codec, &key, &bytes).unwrap(), value);
    for end in 0..bytes.len() {
        assert!(decode(codec, &key, &bytes[..end]).is_err());
    }
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert_corrupt(decode(codec, &key, &trailing));
    let mut invalid = bytes.to_vec();
    invalid[5] = b'x'; // relative path must fail closed
    assert_corrupt(decode(codec, &key, &invalid));
    // Reserved state (epoch = 0) with Some(expected_kv_lthash) must fail closed.
    let mut reserved_with_lthash = expected[..expected.len() - 3].to_vec();
    reserved_with_lthash.push(1);
    reserved_with_lthash.extend_from_slice(&[0_u8; 64]);
    reserved_with_lthash.extend_from_slice(&0_u16.to_be_bytes());
    assert_corrupt(decode(codec, &key, &reserved_with_lthash));
    // All valid refinement_rounds (0..=5) round-trip canonically; >= 6 fails closed as Corruption.
    for rounds in 0..=5_u8 {
        let opts = BulkBuildOptions::new()
            .with_sample_items(8)
            .unwrap()
            .with_refinement_rounds(rounds)
            .unwrap();
        let desc = BuildDescriptor::new("/source".into(), input.clone(), opts).unwrap();
        let state_val = PersistentValue::BuildState(Box::new(BuildState::reserved(desc)));
        let enc = codec.encode(&state_val).unwrap();
        assert_eq!(enc[1 + 4 + 7 + 4 + 90 + 8], rounds);
        assert_eq!(decode(codec, &key, &enc).unwrap(), state_val);
    }
    for invalid_rounds in [6_u8, 7, 255] {
        let mut bad_rounds = bytes.to_vec();
        bad_rounds[1 + 4 + 7 + 4 + 90 + 8] = invalid_rounds;
        assert_corrupt(decode(codec, &key, &bad_rounds));
    }
    for kind in [1, 2, 3] {
        input_bytes[9] = kind;
        assert!(InputManifest::decode(&input_bytes).is_err());
    }
}

#[test]
fn bulk_workspace_golden_and_malformed_ownership() {
    let codec = ValueCodec::bootstrap();
    let key = LogicalKey::BuildWorkspace(id(1));
    let mut golden = vec![0x0f, 0, 0, 0, 5];
    golden.extend_from_slice(b"/bulk");
    let token_offset = golden.len();
    golden.extend_from_slice(&[1; 32]);
    let collab_offset = golden.len();
    golden.push(1); // collaborative = true
    let value = codec.decode(&key, Bytes::from(golden.clone())).unwrap();
    assert_eq!(codec.encode(&value).unwrap(), golden);
    for length in 0..golden.len() {
        assert!(
            codec
                .decode(&key, Bytes::copy_from_slice(&golden[..length]))
                .is_err()
        );
    }
    let mut bad_root = golden.clone();
    bad_root[5] = b'x'; // relative path must fail closed
    assert!(codec.decode(&key, Bytes::from(bad_root)).is_err());
    let mut zero_token = golden.clone();
    zero_token[token_offset..token_offset + 32].fill(0);
    assert!(codec.decode(&key, Bytes::from(zero_token)).is_err());
    let mut bad_collab = golden.clone();
    bad_collab[collab_offset] = 2; // noncanonical bool tag
    assert!(codec.decode(&key, Bytes::from(bad_collab)).is_err());
    let mut trailing = golden;
    trailing.push(0);
    assert!(codec.decode(&key, Bytes::from(trailing)).is_err());
}

#[test]
fn bulk_state_and_compact_unit_golden_and_malformed_values() {
    let codec = ValueCodec::bootstrap();
    let skey = LogicalKey::BuildState(id(1));
    let mut input_bytes = [0; 90];
    input_bytes[..9].copy_from_slice(b"KTANNBF\x00\x01");
    input_bytes[50..58].copy_from_slice(&46_u64.to_be_bytes());
    let mut s_golden = vec![0x0d];
    s_golden.extend_from_slice(&7_u32.to_be_bytes());
    s_golden.extend_from_slice(b"/source");
    s_golden.extend_from_slice(&90_u32.to_be_bytes());
    s_golden.extend_from_slice(&input_bytes);
    s_golden.extend_from_slice(&8_u64.to_be_bytes());
    s_golden.push(0); // refinement_rounds = 0 (disabled)
    let phase_offset = s_golden.len();
    s_golden.push(2); // Loaded
    let epoch_offset = s_golden.len();
    s_golden.extend_from_slice(&1_u64.to_be_bytes()); // epoch
    let writer_token_offset = s_golden.len();
    s_golden.extend_from_slice(&[2_u8; 32]); // writer_token
    let failure_offset = s_golden.len();
    s_golden.push(0); // failure = None
    for n in [19_u64, 42, 1, 3] {
        s_golden.extend_from_slice(&n.to_be_bytes());
    }
    let lthash_tag_offset = s_golden.len();
    s_golden.push(1); // expected_kv_lthash = Some(...)
    s_golden.extend_from_slice(&[7_u8; 64]); // expected_kv_lthash
    s_golden.extend_from_slice(&1_u16.to_be_bytes());
    s_golden.extend_from_slice(&3_u32.to_be_bytes());
    s_golden.extend_from_slice(b"\x01\x00\x01");
    let svalue = codec.decode(&skey, Bytes::from(s_golden.clone())).unwrap();
    assert_eq!(codec.encode(&svalue).unwrap(), s_golden);
    for length in 0..s_golden.len() {
        assert!(
            codec
                .decode(&skey, Bytes::copy_from_slice(&s_golden[..length]))
                .is_err()
        );
    }
    // Loaded BuildState with expected_kv_lthash = None (tag 0) round-trips canonically.
    let mut loaded_without_lthash = s_golden[..lthash_tag_offset].to_vec();
    loaded_without_lthash.push(0);
    loaded_without_lthash.extend_from_slice(&0_u16.to_be_bytes());
    let loaded_none = codec
        .decode(&skey, Bytes::from(loaded_without_lthash.clone()))
        .unwrap();
    assert_eq!(codec.encode(&loaded_none).unwrap(), loaded_without_lthash);
    // Validating BuildState with zero writer_token but missing expected_kv_lthash must fail closed.
    let mut validating_without_lthash = loaded_without_lthash;
    validating_without_lthash[phase_offset] = 3;
    validating_without_lthash[writer_token_offset..writer_token_offset + 32].fill(0);
    assert!(
        codec
            .decode(&skey, Bytes::from(validating_without_lthash))
            .is_err()
    );
    // Noncanonical expected_kv_lthash tag (>= 2) must fail closed.
    let mut bad_lthash_tag = s_golden.clone();
    bad_lthash_tag[lthash_tag_offset] = 2;
    assert!(codec.decode(&skey, Bytes::from(bad_lthash_tag)).is_err());
    let mut bad_phase = s_golden.clone();
    bad_phase[phase_offset] = 4; // Unknown phase discriminator must fail closed
    assert!(codec.decode(&skey, Bytes::from(bad_phase)).is_err());
    let mut zero_epoch_loaded = s_golden.clone();
    zero_epoch_loaded[epoch_offset..epoch_offset + 8].fill(0);
    assert!(codec.decode(&skey, Bytes::from(zero_epoch_loaded)).is_err());
    let mut zero_writer_when_loaded = s_golden.clone();
    zero_writer_when_loaded[writer_token_offset..writer_token_offset + 32].fill(0);
    assert!(
        codec
            .decode(&skey, Bytes::from(zero_writer_when_loaded))
            .is_err()
    );
    let mut nonzero_writer_when_validating = s_golden.clone();
    nonzero_writer_when_validating[phase_offset] = 3; // Validating must have zero writer_token
    assert!(
        codec
            .decode(&skey, Bytes::from(nonzero_writer_when_validating))
            .is_err()
    );
    let mut bad_failure = s_golden.clone();
    bad_failure[failure_offset] = 255;
    assert!(codec.decode(&skey, Bytes::from(bad_failure)).is_err());
    s_golden.push(0);
    assert!(codec.decode(&skey, Bytes::from(s_golden)).is_err());

    let ukey = LogicalKey::BuildUnit {
        index: id(1),
        stage: 40,
        unit: 0,
    };
    // Compact tagged BuildUnit::Leased (tag 0): 1 + 1 + 8 + 32 + 8 = 50 bytes.
    let mut leased_golden = vec![0x10, 0x00];
    leased_golden.extend_from_slice(&1_u64.to_be_bytes());
    leased_golden.extend_from_slice(&[2_u8; 32]);
    leased_golden.extend_from_slice(&100_u64.to_be_bytes());
    assert_eq!(leased_golden.len(), 50);
    let leased_val = codec
        .decode(&ukey, Bytes::from(leased_golden.clone()))
        .unwrap();
    assert_eq!(codec.encode(&leased_val).unwrap(), leased_golden);
    for length in 0..leased_golden.len() {
        assert!(
            codec
                .decode(&ukey, Bytes::copy_from_slice(&leased_golden[..length]))
                .is_err()
        );
    }
    let mut zero_owner = leased_golden.clone();
    zero_owner[10..42].fill(0);
    assert!(codec.decode(&ukey, Bytes::from(zero_owner)).is_err());
    let mut zero_expires = leased_golden.clone();
    zero_expires[42..50].fill(0);
    assert!(codec.decode(&ukey, Bytes::from(zero_expires)).is_err());
    let mut zero_epoch = leased_golden.clone();
    zero_epoch[2..10].fill(0);
    assert!(codec.decode(&ukey, Bytes::from(zero_epoch)).is_err());
    let mut bad_tag = leased_golden.clone();
    bad_tag[1] = 2;
    assert!(codec.decode(&ukey, Bytes::from(bad_tag)).is_err());
    leased_golden.push(0);
    assert!(codec.decode(&ukey, Bytes::from(leased_golden)).is_err());

    // Compact tagged BuildUnit::Complete (tag 1): 266 bytes.
    let mut u_golden = vec![0x10, 0x01];
    u_golden.extend_from_slice(&1_u64.to_be_bytes());
    u_golden.extend_from_slice(&[2_u8; 32]);
    u_golden.extend_from_slice(&100_u64.to_be_bytes());
    for n in [5_u64, 12, 1] {
        u_golden.extend_from_slice(&n.to_be_bytes());
    }
    u_golden.extend_from_slice(&[3_u8; 64]);
    u_golden.extend_from_slice(&[4_u8; 64]);
    u_golden.extend_from_slice(&[5_u8; 64]);
    assert_eq!(u_golden.len(), 266);
    let uvalue = codec.decode(&ukey, Bytes::from(u_golden.clone())).unwrap();
    assert_eq!(codec.encode(&uvalue).unwrap(), u_golden);
    for length in 0..u_golden.len() {
        assert!(
            codec
                .decode(&ukey, Bytes::copy_from_slice(&u_golden[..length]))
                .is_err()
        );
    }
    u_golden.push(0);
    assert!(codec.decode(&ukey, Bytes::from(u_golden)).is_err());
}

#[test]
fn graph_envelope_golden_bounds_and_malformed_values() {
    use crate::storage::values::{
        GRAPH_CHUNK_BYTES, GRAPH_MIN_NODES, GraphChunk, MAX_GRAPH_NODES, MAX_GRAPH_VALUE_BYTES,
    };
    let codec = ValueCodec::bootstrap();
    let tree_key = TreeKey::encode(&[], &[]).unwrap();
    let descriptor_key = LogicalKey::GraphDescriptor {
        index: id(1),
        tree_key: tree_key.clone(),
        partition: pk(2),
    };
    let chunk_key = LogicalKey::GraphChunk {
        index: id(1),
        tree_key,
        partition: pk(2),
        chunk: 0,
    };
    // Canonical GraphDescriptor: 1B tag (0x12) + 4B nodes + 8B bytes +
    // 16B XXH3-128 binding + 16B XXH3-128 checksum (45 bytes total).
    let min_bytes = 16_u64 + u64::from(GRAPH_MIN_NODES) * 8;
    let mut golden = vec![0x12];
    golden.extend_from_slice(&GRAPH_MIN_NODES.to_be_bytes());
    golden.extend_from_slice(&min_bytes.to_be_bytes());
    golden.extend_from_slice(&[7; 16]);
    golden.extend_from_slice(&[8; 16]);
    assert_eq!(golden.len(), 45);
    let descriptor = codec
        .decode(&descriptor_key, Bytes::from(golden.clone()))
        .unwrap();
    assert_eq!(codec.encode(&descriptor).unwrap(), golden);
    for length in 0..golden.len() {
        assert_corrupt(codec.decode(&descriptor_key, Bytes::copy_from_slice(&golden[..length])));
    }
    // Reject nodes < GRAPH_MIN_NODES (0 and GRAPH_MIN_NODES - 1).
    for nodes in [0, GRAPH_MIN_NODES - 1] {
        let mut bad = golden.clone();
        bad[1..5].copy_from_slice(&nodes.to_be_bytes());
        assert_corrupt(codec.decode(&descriptor_key, bad.into()));
    }
    // Reject wrong value tag, nodes > MAX_GRAPH_NODES, and
    // bytes < COMPACT_HEADER_BYTES + nodes * 8 or > encoded_bound.
    for (offset, value) in [
        (0, 0x13),
        (12, (min_bytes as u8).wrapping_sub(1)),
        (1, 255),
        (5, 255),
    ] {
        let mut bad = golden.clone();
        bad[offset] = value;
        assert_corrupt(codec.decode(&descriptor_key, bad.into()));
    }
    let mut above_max = golden.clone();
    above_max[1..5].copy_from_slice(&(MAX_GRAPH_NODES + 1).to_be_bytes());
    assert_corrupt(codec.decode(&descriptor_key, above_max.into()));
    let mut trailing = golden.clone();
    trailing.push(0);
    assert_corrupt(codec.decode(&descriptor_key, trailing.into()));
    assert_corrupt(codec.decode(&chunk_key, golden.into()));
    let chunk = PersistentValue::GraphChunk(GraphChunk::new(Bytes::from_static(&[0; 9])).unwrap());
    let mut expected = vec![0x13, 0, 0, 0, 9];
    expected.extend_from_slice(&[0; 9]);
    assert_eq!(codec.encode(&chunk).unwrap(), expected);
    assert_eq!(codec.decode(&chunk_key, expected.into()).unwrap(), chunk);
    assert!(GraphChunk::new(Bytes::new()).is_err());
    assert!(GraphChunk::new(Bytes::from(vec![0; GRAPH_CHUNK_BYTES + 1])).is_err());
    let full = codec
        .encode(&PersistentValue::GraphChunk(
            GraphChunk::new(Bytes::from(vec![1; GRAPH_CHUNK_BYTES])).unwrap(),
        ))
        .unwrap();
    assert_eq!(full.len(), MAX_GRAPH_VALUE_BYTES);

    // Internal PartitionHeader invariants:
    // - graph_epoch > 0 requires graph_edits > 0
    // - graph_epoch > 0 && graph_epoch == cache_epoch requires graph_edits == child_edits
    // - graph_epoch == 0 at cache_epoch == 0 allows child_edits >= entry_count and graph_edits == 0
    let valid_zero_graph = PartitionHeader::new_internal(
        2,
        2,
        0,
        Some(pk(1)),
        PartitionTransition::Ready,
        2,
        0,
        0,
        [1; 16],
    )
    .expect("zero graph_epoch at epoch 0 is valid");
    let valid_synced_graph = PartitionHeader::new_internal(
        2,
        64,
        5,
        Some(pk(1)),
        PartitionTransition::Ready,
        70,
        5,
        70,
        [2; 16],
    )
    .expect("synced graph_epoch == cache_epoch with graph_edits == child_edits is valid");
    assert_eq!(valid_zero_graph.graph_epoch(), 0);
    assert_eq!(valid_synced_graph.graph_edits(), 70);
    assert!(
        PartitionHeader::new_internal(
            2,
            64,
            5,
            Some(pk(1)),
            PartitionTransition::Ready,
            70,
            5,
            0,
            [2; 16]
        )
        .is_err()
    );
    assert!(
        PartitionHeader::new_internal(
            2,
            64,
            5,
            Some(pk(1)),
            PartitionTransition::Ready,
            70,
            5,
            69,
            [2; 16]
        )
        .is_err()
    );
    // Tampering encoded internal header bytes on disk fails closed as Corruption.
    let index_manifest = minimal_manifest();
    let index_codec = ValueCodec::for_index(&index_manifest);
    let header_key = LogicalKey::Header {
        index: index_manifest.logical_index_id(),
        tree_key: TreeKey::encode(&[], &[]).unwrap(),
        partition: pk(2),
    };
    let encoded_hdr = index_codec
        .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
            valid_synced_graph,
        )))
        .unwrap();
    // Layout: [0x07][level:4][parent_hint:8][state:1][count:4][cache_epoch:8][child_edits:8][graph_epoch:8][graph_edits:8][digest:16]
    let mut bad_zero_edits = encoded_hdr.clone();
    bad_zero_edits[42..50].copy_from_slice(&0_u64.to_be_bytes());
    assert_corrupt(index_codec.decode(&header_key, Bytes::from(bad_zero_edits.clone())));
    assert_corrupt(
        StoredHeader::decode_raw(Bytes::from(bad_zero_edits)).map(PersistentValue::PartitionHeader),
    );
    let mut bad_mismatched_edits = encoded_hdr;
    bad_mismatched_edits[42..50].copy_from_slice(&69_u64.to_be_bytes());
    assert_corrupt(index_codec.decode(&header_key, Bytes::from(bad_mismatched_edits.clone())));
    assert_corrupt(
        StoredHeader::decode_raw(Bytes::from(bad_mismatched_edits))
            .map(PersistentValue::PartitionHeader),
    );
    assert_corrupt(codec.decode(&chunk_key, Bytes::from_static(&[0x13, 0, 0, 0, 0])));
    let mut oversize = vec![0x13];
    oversize.extend_from_slice(&((GRAPH_CHUNK_BYTES + 1) as u32).to_be_bytes());
    oversize.resize(MAX_GRAPH_VALUE_BYTES + 1, 0);
    assert_corrupt(codec.decode(&chunk_key, oversize.into()));
}

#[test]
fn graph_configuration_round_trip_and_malformed_parameters() {
    use crate::api::LocalGraphConfig;
    for (m, ef) in [(1, 8), (32_769, 32_769), (8, 7)] {
        assert!(LocalGraphConfig::new(m, ef, [3; 32]).is_err());
    }
    let graph = LocalGraphConfig::new(4, 16, [3; 32]).unwrap();
    let base = minimal_manifest();
    let manifest = IndexManifest::new(
        IndexLifecycle::Building,
        id(1),
        base.config().clone().with_local_graph(graph),
        [0; 32],
    )
    .unwrap();
    let codec = ValueCodec::bootstrap();
    let value = PersistentValue::IndexManifest(Box::new(manifest.clone()));
    let bytes = codec.encode(&value).unwrap();
    let key = LogicalKey::Manifest(id(1));
    assert_eq!(decode(codec, &key, &bytes).unwrap(), value);
    let mode = bytes.len() - 73;
    let mut expected = vec![1];
    expected.extend_from_slice(&4_u32.to_be_bytes());
    expected.extend_from_slice(&16_u32.to_be_bytes());
    expected.extend_from_slice(&[3; 32]);
    expected.extend_from_slice(&[0; 32]);
    assert_eq!(&bytes[mode..], expected);
    for (offset, value) in [(mode, 2), (mode + 4, 1), (mode + 8, 3)] {
        let mut malformed = bytes.clone();
        malformed[offset] = value;
        assert_corrupt(decode(codec, &key, &malformed));
    }
    assert_ne!(manifest.config(), base.config());
    assert_eq!(manifest.config().local_graph(), Some(graph));
}

#[test]
fn routing_dispersion_roundtrips_and_rejects_noncanonical_values() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    for sigma in [0.0, 0.5, 1.0] {
        let model = PartitionCentroid::with_dispersion(&[0.0], sigma).unwrap();
        for value in [
            PersistentValue::PartitionCentroid(model.clone()),
            PersistentValue::ChildEntry(ChildEntry::from_centroid(model.clone())),
        ] {
            let encoded = codec.encode(&value).unwrap();
            assert_eq!(
                &encoded[encoded.len() - 8..],
                &sigma.to_bits().to_be_bytes()
            );
            assert_eq!(decode_value(codec, id(1), &value, &encoded).unwrap(), value);
            for bits in [
                (-0.0_f64).to_bits(),
                (-0.1_f64).to_bits(),
                1.1_f64.to_bits(),
                f64::NAN.to_bits(),
                f64::INFINITY.to_bits(),
            ] {
                let mut bad = encoded.to_vec();
                let start = bad.len() - 8;
                bad[start..].copy_from_slice(&bits.to_be_bytes());
                assert_corrupt(decode_value(codec, id(1), &value, &bad));
            }
            assert_corrupt(decode_value(
                codec,
                id(1),
                &value,
                &encoded[..encoded.len() - 1],
            ));
        }
    }
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(PartitionCentroid::with_dispersion(&[0.0], bad).is_err());
    }
}

#[test]
fn leaf_counter_golden_bytes_malformed_framing_and_commutative_deltas() {
    let manifest = rich_manifest();
    let codec = index_codec(&manifest);
    let counter = PersistentValue::LeafCounter(LeafCounter::new(42, 0x0102_0304_0506_0708));
    let bytes = codec.encode(&counter).expect("encode leaf counter");
    assert_eq!(
        bytes,
        b"\x16\x2a\x00\x00\x00\x00\x00\x00\x00\x08\x07\x06\x05\x04\x03\x02\x01"
    );
    round_trip(codec, id(7), &counter);
    assert_malformed_framing(codec, id(7), &counter);

    // A delta's add operand applied to the encoded counter equals the
    // checked counter arithmetic, including a decrement that borrows nothing
    // from the epoch.
    for (start, delta) in [
        (
            LeafCounter::new(5, 9),
            LeafCounterDelta::membership(3, 0, 0),
        ),
        (
            LeafCounter::new(5, 9),
            LeafCounterDelta::membership(0, 5, 0),
        ),
        (
            LeafCounter::new(5, 9),
            LeafCounterDelta::membership(2, 4, 1),
        ),
        (
            LeafCounter::new(0, 0),
            LeafCounterDelta::membership(0, 0, 1),
        ),
    ] {
        let encoded = codec
            .encode(&PersistentValue::LeafCounter(start))
            .expect("encode");
        let summed = crate::storage::backend::add_le(Some(&encoded), &delta.operand());
        assert_eq!(
            LeafCounter::decode_raw(summed).expect("canonical sum"),
            start.apply(delta).expect("checked delta")
        );
    }
}

#[test]
fn maintenance_hint_value_is_empty_and_rejects_non_empty_bytes() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");
    let key = LogicalKey::MaintenanceHint {
        index: id(1),
        tree_key: tree_key.clone(),
        partition: pk(1),
    };

    let encoded = codec
        .encode(&PersistentValue::MaintenanceHint)
        .expect("encode maintenance hint");
    assert!(encoded.is_empty(), "MaintenanceHint must encode as 0 bytes");
    assert_eq!(
        decode(codec, &key, &encoded).expect("decode empty hint"),
        PersistentValue::MaintenanceHint
    );

    // Bootstrap codec rejects index-scoped MaintenanceHint on encode and decode.
    let bootstrap = ValueCodec::bootstrap();
    assert_eq!(
        bootstrap
            .encode(&PersistentValue::MaintenanceHint)
            .expect_err("bootstrap encode must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        decode(bootstrap, &key, b"")
            .expect_err("bootstrap decode must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );

    // Any non-empty payload fails closed as Corruption.
    for malformed in [b"\x00".as_slice(), b"\x01", b"\x15", b"hint"] {
        assert_corrupt(decode(codec, &key, malformed));
    }

    // Wrong LogicalIndexId fails closed as Corruption.
    let wrong_index = LogicalKey::MaintenanceHint {
        index: id(2),
        tree_key,
        partition: pk(1),
    };
    assert_corrupt(decode(codec, &wrong_index, b""));
}
