//! Canonical persistent-value codec contract tests.

use std::num::NonZeroU32;

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric,
    PartitionKey, SynopsisConfig, Value,
};
use ktann::storage::keys::{LogicalKey, TreeKey};
use ktann::storage::values::{
    BloomParameters, ChildEntry, DrainHeader, IndexIdAllocator, IndexLifecycle, IndexManifest,
    IndexNameEntry, LeafEntry, OpaquePayload, PartitionCentroid, PartitionHeader, PartitionState,
    PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation, TreeManifest,
    ValueCodec, VectorRecord,
};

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
        vec![],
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
    let score_bloom =
        BloomParameters::derive(config.fields()[1].synopsis()).expect("derive Bloom parameters");
    IndexManifest::new(
        IndexLifecycle::Dropping,
        id(7),
        config,
        seed,
        vec![None, score_bloom],
    )
    .expect("valid manifest")
}

fn index_codec(manifest: &IndexManifest) -> ValueCodec<'_> {
    ValueCodec::for_index(manifest)
}

fn rich_synopsis(manifest: &IndexManifest) -> PartitionSynopsis {
    let mut synopsis = PartitionSynopsis::empty(manifest);
    for fields in [
        vec![Value::string("a").expect("valid String"), Value::Null],
        vec![
            Value::string("z").expect("valid String"),
            Value::f64(1.0).expect("finite"),
        ],
        vec![
            Value::string("m").expect("valid String"),
            Value::f64(2.0).expect("finite"),
        ],
    ] {
        synopsis.expand(manifest, &fields).expect("expand synopsis");
    }
    synopsis
}

fn decode(
    codec: ValueCodec<'_>,
    key: &LogicalKey,
    bytes: &[u8],
) -> ktann::api::Result<PersistentValue> {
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
        PersistentValue::VectorRecord(value) => LogicalKey::Record {
            index,
            id: value.record_id().clone(),
        },
        PersistentValue::OpaquePayload(_) => LogicalKey::Payload {
            index,
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::RecordLocation(_) => LogicalKey::Location {
            index,
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::PartitionHeader(_) => LogicalKey::Header {
            index,
            tree_key,
            partition: pk(1),
        },
        PersistentValue::DrainHeader(_) => LogicalKey::DrainHeader {
            index,
            tree_key,
            partition: pk(1),
        },
        PersistentValue::PartitionCentroid(_) => LogicalKey::Centroid {
            index,
            tree_key,
            partition: pk(1),
        },
        PersistentValue::ChildEntry(value) => LogicalKey::ChildEntry {
            index,
            tree_key,
            partition: pk(1),
            child: value.child(),
        },
        PersistentValue::LeafEntry(value) => LogicalKey::LeafEntry {
            index,
            tree_key,
            partition: pk(1),
            id: value.record_id().clone(),
        },
        PersistentValue::PartitionSynopsis(_) => LogicalKey::Synopsis {
            index,
            tree_key,
            partition: pk(1),
        },
        PersistentValue::PartitionState(_) => LogicalKey::State {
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
) -> ktann::api::Result<PersistentValue> {
    decode(codec, &key_for_value(index, value), bytes)
}

fn round_trip(codec: ValueCodec<'_>, index: LogicalIndexId, value: &PersistentValue) {
    let bytes = codec.encode(value).expect("encode");
    let key = key_for_value(index, value);
    assert_eq!(decode(codec, &key, &bytes).expect("decode"), *value);
}

fn assert_corrupt(result: ktann::api::Result<PersistentValue>) {
    assert_eq!(
        result.expect_err("must fail closed").kind(),
        ErrorKind::Corruption
    );
}

#[test]
fn leaf_entry_codec_rejects_noncanonical_nested_rabitq7() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let mut negative_zero = [0_u8; 14];
    negative_zero[12] = 1;
    let malformed = PersistentValue::LeafEntry(LeafEntry::new(
        Bytes::from_static(b"r"),
        Vec::<Value>::new(),
        Bytes::copy_from_slice(&negative_zero),
    ));
    assert_eq!(
        codec
            .encode(&malformed)
            .expect_err("encode must reject")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let valid = PersistentValue::LeafEntry(LeafEntry::new(
        Bytes::from_static(b"r"),
        Vec::<Value>::new(),
        Bytes::from_static(&[0; 14]),
    ));
    let mut bytes = codec.encode(&valid).expect("encode valid Leaf Entry");
    let payload_start = bytes.len() - 14;
    bytes[payload_start + 12] = 1;
    assert_corrupt(decode_value(codec, id(1), &valid, &bytes));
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

    let mut expected = vec![0x02, 0x00, 0x02, 0x00];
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
    let graph_free = PersistentValue::IndexManifest(minimal_manifest());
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

    assert_eq!(
        codec
            .encode(&PersistentValue::TreeManifest(
                TreeManifest::new(pk(1), pk(1_024)).expect("valid Tree Manifest")
            ))
            .expect("encode"),
        b"\x03\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x04\x00"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                Bytes::from_static(b"r"),
                vec![1.5_f32],
                Vec::<Value>::new()
            )))
            .expect("encode"),
        b"\x04\x00\x01r\x00\x00\x00\x01\x3f\xc0\x00\x00\x00\x00"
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
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 3, 4, PartitionState::Ready,).expect("valid Header")
            ))
            .expect("encode"),
        b"\x07\x00\x00\x00\x01\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionCentroid(PartitionCentroid::new(
                vec![2.0_f32]
            )))
            .expect("encode"),
        b"\x08\x00\x00\x00\x01\x40\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::new(
                pk(2),
                vec![2.0_f32]
            )))
            .expect("encode"),
        b"\x09\x00\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x01\x40\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );

    let mut leaf = vec![0x0a, 0x00, 0x01, b'r', 0x00, 0x00];
    leaf.extend_from_slice(&14_u32.to_be_bytes());
    leaf.extend_from_slice(&[0; 14]);
    assert_eq!(
        codec
            .encode(&PersistentValue::LeafEntry(LeafEntry::new(
                Bytes::from_static(b"r"),
                Vec::<Value>::new(),
                Bytes::from_static(&[0; 14]),
            )))
            .expect("encode"),
        leaf
    );
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionSynopsis(
                PartitionSynopsis::empty(&manifest,)
            ))
            .expect("encode"),
        b"\x0b\x00\x00"
    );

    let mut state = vec![0x0c, 0x01];
    state.extend_from_slice(&5_u64.to_be_bytes());
    state.extend_from_slice(&2_u64.to_be_bytes());
    state.extend_from_slice(&3_u64.to_be_bytes());
    assert_eq!(
        codec
            .encode(&PersistentValue::PartitionState(
                PartitionTransition::Splitting {
                    left: pk(2),
                    right: pk(3),
                    started_at_unix_millis: 5,
                }
            ))
            .expect("encode"),
        state
    );
}

#[test]
fn incrementally_constructed_synopsis_has_golden_bytes_and_round_trips() {
    let manifest = rich_manifest();
    let value = PersistentValue::PartitionSynopsis(rich_synopsis(&manifest));
    let bytes = index_codec(&manifest).encode(&value).expect("encode");
    assert_eq!(
        bytes,
        b"\x0b\x00\x02\x02\x04\x00\x00\x00\x01a\x04\x00\x00\x00\x01z\x03\x03\x3f\xf0\x00\x00\x00\x00\x00\x00\x03\x40\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x03\x80\x01\x00"
    );
    assert_eq!(
        decode_value(index_codec(&manifest), id(7), &value, &bytes).expect("decode"),
        value
    );
}

#[test]
fn derived_bloom_shape_meets_the_configured_false_positive_bound() {
    let manifest = rich_manifest();
    let parameters = manifest.bloom_parameters()[1].expect("score Bloom");
    assert_eq!((parameters.bit_count(), parameters.hash_count()), (20, 1));

    let occupied_bit_bound = 10.0 / f64::from(parameters.bit_count());
    assert!(occupied_bit_bound <= 0.5);

    let strict = SynopsisConfig::MinMaxBloom {
        expected_distinct: NonZeroU32::new(1).expect("nonzero"),
        false_positive_rate: 0.01,
    };
    let strict = BloomParameters::derive(&strict)
        .expect("derive strict Bloom")
        .expect("Bloom parameters");
    assert_eq!((strict.bit_count(), strict.hash_count()), (100, 1));
}

#[test]
fn synopsis_size_limit_includes_the_type_tag() {
    // Tag, field count, flags, two Bool extrema, and Bloom length use 12 bytes.
    for bloom_bytes in [65_524_u32, 65_525] {
        let field = FieldSchema::new("flag", DataType::Bool)
            .expect("valid field")
            .with_synopsis(SynopsisConfig::MinMaxBloom {
                expected_distinct: NonZeroU32::new(bloom_bytes * 4).expect("nonzero"),
                false_positive_rate: 0.5,
            })
            .expect("valid synopsis");
        let bloom = BloomParameters::derive(field.synopsis()).expect("derive Bloom");
        let config = IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(vec![field])
            .expect("valid schema");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, id(1), config, [0; 32], vec![bloom]);
        if bloom_bytes == 65_525 {
            assert_eq!(
                manifest.expect_err("one byte over limit").kind(),
                ErrorKind::InvalidArgument
            );
            continue;
        }
        let manifest = manifest.expect("exactly at limit");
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
        &PersistentValue::IndexManifest(manifest.clone()),
    );

    let codec = index_codec(&manifest);
    let tree_key = TreeKey::encode(
        &[DataType::String],
        &[Value::string("tenant-a").expect("valid String")],
    )
    .expect("valid Tree Key");
    let synopsis = rich_synopsis(&manifest);
    let values = [
        PersistentValue::TreeManifest(
            TreeManifest::new(pk(1), pk(1_024)).expect("valid Tree Manifest"),
        ),
        PersistentValue::VectorRecord(VectorRecord::new(
            Bytes::from_static(b"r"),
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
        PersistentValue::PartitionHeader(
            PartitionHeader::new(2, u32::MAX, u64::MAX, PartitionState::DrainingSplit)
                .expect("valid Header"),
        ),
        PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![0.5_f32, -0.5])),
        PersistentValue::ChildEntry(ChildEntry::new(pk(10), vec![0.25_f32, -0.25])),
        PersistentValue::LeafEntry(LeafEntry::new(
            Bytes::from_static(b"record"),
            vec![
                Value::string("tenant-a").expect("valid String"),
                Value::Null,
            ],
            Bytes::from_static(&[0; 15]),
        )),
        PersistentValue::PartitionSynopsis(synopsis),
        PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
            source: pk(2),
            started_at_unix_millis: 123,
        }),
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
        PersistentValue::IndexManifest(manifest.clone()),
    ] {
        assert_malformed_framing(bootstrap, id(1), &value);
    }

    let codec = index_codec(&manifest);
    let values = [
        PersistentValue::TreeManifest(
            TreeManifest::new(pk(1), pk(2)).expect("valid Tree Manifest"),
        ),
        PersistentValue::VectorRecord(VectorRecord::new(
            Bytes::from_static(b"r"),
            vec![1.0_f32],
            Vec::<Value>::new(),
        )),
        PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"x")).expect("valid payload"),
        ),
        PersistentValue::RecordLocation(RecordLocation::new(
            TreeKey::encode(&[], &[]).expect("empty Tree Key"),
            pk(1),
        )),
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 0, 0, PartitionState::Ready).expect("valid Header"),
        ),
        PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![0.0_f32])),
        PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0_f32])),
        PersistentValue::LeafEntry(LeafEntry::new(
            Bytes::from_static(b"r"),
            Vec::<Value>::new(),
            Bytes::from_static(&[0; 14]),
        )),
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
        PersistentValue::PartitionState(PartitionTransition::Merging {
            started_at_unix_millis: 0,
        }),
    ];
    for value in &values {
        assert_malformed_framing(codec, id(1), value);
    }
}

#[test]
fn unsupported_manifest_formats_fail_closed() {
    let bootstrap = ValueCodec::bootstrap();
    let value = PersistentValue::IndexManifest(minimal_manifest());
    let key = key_for_value(id(1), &value);
    for format in [0_u16, 1, 3, 4, u16::MAX] {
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
fn repeated_identities_must_match_the_logical_key() {
    let manifest = minimal_manifest();
    let bootstrap = ValueCodec::bootstrap();
    let manifest_value = PersistentValue::IndexManifest(manifest.clone());
    let bytes = bootstrap.encode(&manifest_value).expect("encode Manifest");
    assert_corrupt(decode(bootstrap, &LogicalKey::Manifest(id(2)), &bytes));

    let codec = index_codec(&manifest);
    let tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");

    let record = PersistentValue::VectorRecord(VectorRecord::new(
        Bytes::from_static(b"record"),
        vec![0.0_f32],
        Vec::<Value>::new(),
    ));
    let bytes = codec.encode(&record).expect("encode Vector Record");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Record {
            index: id(1),
            id: Bytes::from_static(b"other"),
        },
        &bytes,
    ));

    let leaf = PersistentValue::LeafEntry(LeafEntry::new(
        Bytes::from_static(b"record"),
        Vec::<Value>::new(),
        Bytes::from_static(&[0; 14]),
    ));
    let bytes = codec.encode(&leaf).expect("encode Leaf Entry");
    assert_corrupt(decode(
        codec,
        &LogicalKey::LeafEntry {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
            id: Bytes::from_static(b"other"),
        },
        &bytes,
    ));

    let child = PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0_f32]));
    let bytes = codec.encode(&child).expect("encode Child Entry");
    assert_corrupt(decode(
        codec,
        &LogicalKey::ChildEntry {
            index: id(1),
            tree_key,
            partition: pk(1),
            child: pk(3),
        },
        &bytes,
    ));
}

#[test]
fn index_codec_rejects_keys_owned_by_another_logical_index() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let value = PersistentValue::TreeManifest(
        TreeManifest::new(pk(1), pk(2)).expect("valid Tree Manifest"),
    );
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
    let value = PersistentValue::IndexManifest(minimal_manifest());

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

    let rich = PersistentValue::IndexManifest(rich_manifest());
    let mut bytes = codec.encode(&rich).expect("encode rich Manifest");
    let parameters = [0, 0, 0, 20, 1];
    let offset = bytes
        .windows(parameters.len())
        .position(|window| window == parameters)
        .expect("derived Bloom parameters");
    bytes[offset + 3] -= 1;
    assert_corrupt(decode_value(codec, id(7), &rich, &bytes));
}

#[test]
fn dimensional_count_identity_and_size_invariants_fail_closed() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);

    let name = PersistentValue::IndexNameEntry(IndexNameEntry::new(id(1)));
    let mut bytes = ValueCodec::bootstrap().encode(&name).expect("encode");
    bytes[1..9].fill(0);
    assert_corrupt(decode_value(ValueCodec::bootstrap(), id(1), &name, &bytes));

    let tree = PersistentValue::TreeManifest(
        TreeManifest::new(pk(1), pk(2)).expect("valid Tree Manifest"),
    );
    let mut bytes = codec.encode(&tree).expect("encode");
    bytes[1..9].copy_from_slice(&2_u64.to_be_bytes());
    assert_corrupt(decode_value(codec, id(1), &tree, &bytes));

    let vector = PersistentValue::VectorRecord(VectorRecord::new(
        Bytes::from_static(b"r"),
        vec![0.0_f32],
        Vec::<Value>::new(),
    ));
    let mut bytes = codec.encode(&vector).expect("encode");
    bytes[4..8].copy_from_slice(&2_u32.to_be_bytes());
    assert_corrupt(decode_value(codec, id(1), &vector, &bytes));
    for invalid in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0] {
        let mut bytes = codec.encode(&vector).expect("encode");
        bytes[8..12].copy_from_slice(&invalid.to_bits().to_be_bytes());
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

    let header = PersistentValue::PartitionHeader(
        PartitionHeader::new(1, 0, 0, PartitionState::Ready).expect("valid Header"),
    );
    let mut bytes = codec.encode(&header).expect("encode");
    bytes[1..5].fill(0);
    assert_corrupt(decode_value(codec, id(1), &header, &bytes));

    let centroid = PersistentValue::PartitionCentroid(PartitionCentroid::new(vec![0.0_f32]));
    let mut bytes = codec.encode(&centroid).expect("encode");
    bytes[5..9].copy_from_slice(&f32::INFINITY.to_bits().to_be_bytes());
    assert_corrupt(decode_value(codec, id(1), &centroid, &bytes));

    let child = PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0_f32]));
    let mut bytes = codec.encode(&child).expect("encode");
    bytes[1..9].fill(0);
    assert_corrupt(decode_value(codec, id(1), &child, &bytes));

    let leaf = PersistentValue::LeafEntry(LeafEntry::new(
        Bytes::from_static(b"r"),
        Vec::<Value>::new(),
        Bytes::from_static(&[0; 14]),
    ));
    let mut bytes = codec.encode(&leaf).expect("encode");
    bytes[1..3].fill(0);
    assert_corrupt(decode_value(codec, id(1), &leaf, &bytes));
    let mut bytes = codec.encode(&leaf).expect("encode");
    bytes[6..10].copy_from_slice(&13_u32.to_be_bytes());
    bytes.pop();
    assert_corrupt(decode_value(codec, id(1), &leaf, &bytes));

    let state = PersistentValue::PartitionState(PartitionTransition::Splitting {
        left: pk(2),
        right: pk(3),
        started_at_unix_millis: 0,
    });
    let mut bytes = codec.encode(&state).expect("encode");
    let left = bytes[10..18].to_vec();
    bytes[18..26].copy_from_slice(&left);
    assert_corrupt(decode_value(codec, id(1), &state, &bytes));
}

#[test]
fn vector_components_preserve_bits_and_reject_noncanonical_lanes() {
    let finite = [
        0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
    ];
    for dimension in [1, 3, 4, 5, 7, 8, 9, 17, 768, 16_384] {
        let manifest = IndexManifest::new(
            IndexLifecycle::Active,
            id(1),
            IndexConfig::new(dimension, Metric::L2).expect("valid dimension"),
            [0; 32],
            vec![],
        )
        .expect("valid manifest");
        let codec = index_codec(&manifest);
        let components: Vec<_> = (0..dimension)
            .map(|index| finite[index % finite.len()])
            .collect();
        let value = PersistentValue::PartitionCentroid(PartitionCentroid::new(components.clone()));
        let bytes = codec.encode(&value).expect("encode finite components");
        let PersistentValue::PartitionCentroid(decoded) =
            decode_value(codec, id(1), &value, &bytes).expect("decode canonical vector")
        else {
            panic!("expected centroid");
        };
        assert_eq!(
            decoded
                .components()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            components
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        for component in [0, dimension / 2, dimension - 1] {
            for invalid in [
                0x8000_0000_u32,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0001,
                0x7f80_0001,
            ] {
                let mut malformed = bytes.clone();
                // One kind byte and one u32 dimension precede the components.
                let offset = 5 + 4 * component;
                malformed[offset..offset + 4].copy_from_slice(&invalid.to_be_bytes());
                assert_corrupt(decode_value(codec, id(1), &value, &malformed));
            }
        }
    }
}

#[test]
fn schema_and_synopsis_invariants_fail_closed() {
    let manifest = rich_manifest();
    let codec = index_codec(&manifest);

    let record = PersistentValue::VectorRecord(VectorRecord::new(
        Bytes::from_static(b"r"),
        vec![1.0_f32, 2.0],
        vec![
            Value::string("tenant-a").expect("valid String"),
            Value::f64(1.0).expect("finite"),
        ],
    ));
    let mut bytes = codec.encode(&record).expect("encode");
    // Record ID framing, dimension, and two f32 components occupy bytes 1..16.
    bytes[16..18].copy_from_slice(&1_u16.to_be_bytes());
    assert_corrupt(decode_value(codec, id(7), &record, &bytes));

    let synopsis = PersistentValue::PartitionSynopsis(rich_synopsis(&manifest));
    let mut bytes = codec.encode(&synopsis).expect("encode");
    bytes[3] = 0x80;
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bytes));

    let mut bytes = codec.encode(&synopsis).expect("encode");
    bytes[3] |= 0b01;
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bytes));

    let mut bytes = codec.encode(&synopsis).expect("encode");
    let bloom_bytes = usize::try_from(
        manifest.bloom_parameters()[1]
            .expect("score Bloom")
            .bit_count(),
    )
    .expect("u32 fits usize")
    .div_ceil(8);
    let bloom_start = bytes.len() - bloom_bytes;
    bytes[bloom_start..].fill(0);
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bytes));

    let mut bytes = codec.encode(&synopsis).expect("encode");
    let bloom_start = bytes.len() - bloom_bytes;
    let unrelated_bit = (0..manifest.bloom_parameters()[1]
        .expect("score Bloom")
        .bit_count())
        .map(|bit| usize::try_from(bit).expect("u32 fits usize"))
        .find(|bit| bytes[bloom_start + bit / 8] & (1 << (bit % 8)) == 0)
        .expect("Bloom has an unset bit");
    bytes[bloom_start..].fill(0);
    bytes[bloom_start + unrelated_bit / 8] = 1 << (unrelated_bit % 8);
    assert_corrupt(decode_value(codec, id(7), &synopsis, &bytes));
}

#[test]
fn every_transition_variant_round_trips() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let transitions = [
        PartitionTransition::Ready {
            started_at_unix_millis: 42,
        },
        PartitionTransition::Splitting {
            left: pk(2),
            right: pk(3),
            started_at_unix_millis: 42,
        },
        PartitionTransition::ReceivingSplit {
            source: pk(4),
            started_at_unix_millis: 42,
        },
        PartitionTransition::DrainingSplit {
            left: pk(5),
            right: pk(6),
            started_at_unix_millis: 42,
        },
        PartitionTransition::Merging {
            started_at_unix_millis: 42,
        },
    ];
    for transition in transitions {
        round_trip(codec, id(1), &PersistentValue::PartitionState(transition));
    }
}

#[test]
fn reopened_manifest_reproduces_identical_index_value_bytes() {
    let manifest = rich_manifest();
    let bootstrap = ValueCodec::bootstrap();
    let manifest_bytes = bootstrap
        .encode(&PersistentValue::IndexManifest(manifest.clone()))
        .expect("encode Manifest");
    let manifest_key = LogicalKey::Manifest(manifest.logical_index_id());
    let PersistentValue::IndexManifest(reopened) =
        decode(bootstrap, &manifest_key, &manifest_bytes).expect("decode Manifest")
    else {
        panic!("expected Index Manifest")
    };
    let value = PersistentValue::LeafEntry(LeafEntry::new(
        Bytes::from_static(b"record"),
        vec![
            Value::string("tenant-a").expect("valid String"),
            Value::f64(2.5).expect("finite"),
        ],
        Bytes::from_static(&[0; 15]),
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
    use ktann::api::BulkBuildOptions;
    use ktann::bulk::InputManifest;
    use ktann::storage::values::{BuildDescriptor, BuildState};
    let codec = ValueCodec::bootstrap();
    let building = minimal_manifest().with_lifecycle(IndexLifecycle::Building);
    let bytes = codec
        .encode(&PersistentValue::IndexManifest(building.clone()))
        .unwrap();
    assert_eq!(&bytes[..4], &[2, 0, 2, 2]);
    assert_eq!(
        decode(codec, &LogicalKey::Manifest(id(1)), &bytes).unwrap(),
        PersistentValue::IndexManifest(building)
    );

    let mut input_bytes = [0; 90];
    input_bytes[..9].copy_from_slice(b"KTANNBF\x00\x02");
    input_bytes[50..58].copy_from_slice(&46_u64.to_be_bytes());
    let input = InputManifest::decode(&input_bytes).unwrap();
    let options = BulkBuildOptions::new().with_sample_items(8).unwrap();
    let descriptor = BuildDescriptor::new("/source".into(), input.clone(), options).unwrap();
    let value = PersistentValue::BuildState(BuildState::reserved(descriptor));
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
        let state_val = PersistentValue::BuildState(BuildState::reserved(desc));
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
    input_bytes[..9].copy_from_slice(b"KTANNBF\x00\x02");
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
    use ktann::storage::values::{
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
    // Format v2 compact LE encoding tag = 3, XXH3-128 binding & checksum (16 bytes each).
    let mut golden = vec![0x12, 3];
    golden.extend_from_slice(&GRAPH_MIN_NODES.to_be_bytes());
    golden.extend_from_slice(&42_u64.to_be_bytes());
    golden.extend_from_slice(&128_u64.to_be_bytes());
    golden.extend_from_slice(&[7; 16]);
    golden.extend_from_slice(&[8; 16]);
    let descriptor = codec
        .decode(&descriptor_key, Bytes::from(golden.clone()))
        .unwrap();
    assert_eq!(codec.encode(&descriptor).unwrap(), golden);
    for length in 0..golden.len() {
        assert_corrupt(codec.decode(&descriptor_key, Bytes::copy_from_slice(&golden[..length])));
    }
    // Reject wrong value tag, legacy/unknown encoding tags (0, 1, 2, 4),
    // nodes < GRAPH_MIN_NODES (0, 63), nodes > MAX_GRAPH_NODES, and bytes < 12 or > bound.
    for (offset, value) in [
        (0, 0x13),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 4),
        (5, 0),
        (5, (GRAPH_MIN_NODES - 1) as u8),
        (21, 11),
        (2, 255),
        (14, 255),
    ] {
        let mut bad = golden.clone();
        bad[offset] = value;
        assert_corrupt(codec.decode(&descriptor_key, bad.into()));
    }
    let mut above_max = golden.clone();
    above_max[2..6].copy_from_slice(&(MAX_GRAPH_NODES + 1).to_be_bytes());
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
    assert_corrupt(codec.decode(&chunk_key, Bytes::from_static(&[0x13, 0, 0, 0, 0])));
    let mut oversize = vec![0x13];
    oversize.extend_from_slice(&((GRAPH_CHUNK_BYTES + 1) as u32).to_be_bytes());
    oversize.resize(MAX_GRAPH_VALUE_BYTES + 1, 0);
    assert_corrupt(codec.decode(&chunk_key, oversize.into()));
}

#[test]
fn graph_configuration_round_trip_and_malformed_parameters() {
    use ktann::api::LocalGraphConfig;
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
        vec![],
    )
    .unwrap();
    let codec = ValueCodec::bootstrap();
    let value = PersistentValue::IndexManifest(manifest.clone());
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
        let model = PartitionCentroid::with_dispersion(vec![0.0], sigma).unwrap();
        for value in [
            PersistentValue::PartitionCentroid(model.clone()),
            PersistentValue::ChildEntry(ChildEntry::from_centroid(pk(2), model.clone())),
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
        assert!(PartitionCentroid::with_dispersion(vec![0.0], bad).is_err());
    }
}

#[test]
fn drain_header_and_drain_synopsis_golden_bytes_and_malformed_framing() {
    let manifest = rich_manifest();
    let codec = index_codec(&manifest);
    let drain_header = PersistentValue::DrainHeader(DrainHeader::new(42, 0x0102_0304_0506_0708));
    let bytes = codec.encode(&drain_header).expect("encode drain header");
    assert_eq!(
        bytes,
        b"\x14\x00\x00\x00\x2a\x01\x02\x03\x04\x05\x06\x07\x08"
    );
    round_trip(codec, id(7), &drain_header);
    assert_malformed_framing(codec, id(7), &drain_header);

    // DrainSynopsis reuses the PartitionSynopsis value codec under LogicalKey::DrainSynopsis.
    let tree_key = TreeKey::encode(
        &[DataType::String],
        &[Value::string("tenant-a").expect("valid String")],
    )
    .expect("valid Tree Key");
    let synopsis = PersistentValue::PartitionSynopsis(rich_synopsis(&manifest));
    let synopsis_bytes = codec.encode(&synopsis).expect("encode drain synopsis");
    let drain_synopsis_key = LogicalKey::DrainSynopsis {
        index: id(7),
        tree_key,
        partition: pk(2),
    };
    assert_eq!(
        decode(codec, &drain_synopsis_key, &synopsis_bytes).expect("decode drain synopsis"),
        synopsis
    );
}
