//! Canonical persistent-value codec contract tests.

use crate::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric,
    PartitionKey, TreeId, Value,
};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    CHILD_DELTA_INLINE_MAX_BYTES, ChildDelta, ChildEntry, EMPTY_CHILD_DELTA_ENCODED_LEN,
    IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, KeyAllocator, LeafCounter,
    LeafCounterDelta, LeafEntry, MAX_VALUE_BYTES, OpaquePayload, PartitionCentroid,
    PartitionHeader, PartitionTransition, PersistentValue, RecordLocation, StoredHeader,
    TreeManifest, TreeReverse, ValueCodec, VectorRecord,
};
use bytes::Bytes;

/// A canonical all-zero 2-bit RaBitQ code for the 1-dimensional test manifest
/// (20 factor bytes plus two bit-plane words).
const ZERO_CODE: [u8; 36] = [0; 36];

fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("test Logical Index ID is nonzero")
}

fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

fn tid(value: u64) -> TreeId {
    TreeId::new(value).expect("test Tree ID is nonzero")
}

// Golden codec fixtures use fixed configuration independent of tuning defaults.
fn minimal_manifest() -> IndexManifest {
    IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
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
        .nullable();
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
    IndexManifest::new(IndexLifecycle::Building, id(7), config, seed).expect("valid manifest")
}

fn index_codec(manifest: &IndexManifest) -> ValueCodec<'_> {
    ValueCodec::for_index(manifest)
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
    let tree_id = TreeId::INITIAL;
    match value {
        PersistentValue::IndexIdAllocator(_) => LogicalKey::IndexIdAllocator,
        PersistentValue::IndexNameEntry(_) => {
            LogicalKey::IndexNameDirectory(IndexName::new("index").expect("valid Index Name"))
        }
        PersistentValue::IndexManifest(value) => LogicalKey::Manifest(value.logical_index_id()),
        PersistentValue::TreeManifest(_) => LogicalKey::TreeManifest { index, tree_key },
        PersistentValue::TreeReverse(_) => LogicalKey::TreeReverse { index, tree_id },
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
            tree_id,
            partition: if header.parent_hint().is_none() {
                pk(1)
            } else {
                pk(2)
            },
        },
        PersistentValue::LeafCounter(_) => LogicalKey::LeafCounter {
            index,
            tree_id,
            partition: pk(2),
        },
        PersistentValue::KeyAllocator(_) => LogicalKey::KeyAllocator(index),
        PersistentValue::ChildEntry(_) => LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(1),
            child: pk(2),
        },
        PersistentValue::LeafEntry(_) => LogicalKey::LeafEntry {
            index,
            tree_id,
            partition: pk(1),
            id: Bytes::from_static(b"r"),
        },
        PersistentValue::MaintenanceHint => LogicalKey::MaintenanceHint {
            index,
            tree_id,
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
    let mut padding_bit_p0 = ZERO_CODE;
    padding_bit_p0[27] = 0x80;
    let mut padding_bit_p1 = ZERO_CODE;
    padding_bit_p1[35] = 0x80;
    let valid = PersistentValue::LeafEntry(LeafEntry::new(
        Vec::<Value>::new(),
        Bytes::from_static(&ZERO_CODE),
    ));
    for malformed_code in [nan_factor, padding_bit_p0, padding_bit_p1] {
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
    expected.extend_from_slice(&[0; 32]);
    let manifest_value = PersistentValue::IndexManifest(Box::new(minimal_manifest()));
    assert_eq!(codec.encode(&manifest_value).expect("encode"), expected);
    assert_eq!(
        decode_value(codec, id(1), &manifest_value, &expected).expect("decode manifest"),
        manifest_value,
    );
}

#[test]
fn index_value_family_golden_bytes() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    let empty_tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");

    // TreeManifest: 1B tag + 8B Tree ID + 8B authoritative root Partition Key.
    assert_eq!(
        codec
            .encode(&PersistentValue::TreeManifest(TreeManifest::new(
                TreeId::INITIAL,
                pk(1_024)
            )))
            .expect("encode"),
        b"\x03\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x04\x00"
    );
    // TreeReverse: 1B tag (0x0f) + 4B length + canonical Tree Key bytes.
    assert_eq!(
        codec
            .encode(&PersistentValue::TreeReverse(TreeReverse::new(
                empty_tree_key
            )))
            .expect("encode"),
        b"\x0f\x00\x00\x00\x00"
    );
    // KeyAllocator: 1B tag (0x0e) + 8B index-wide high-water mark.
    assert_eq!(
        codec
            .encode(&PersistentValue::KeyAllocator(
                KeyAllocator::new(65_537).expect("nonzero")
            ))
            .expect("encode"),
        b"\x0e\x00\x00\x00\x00\x00\x01\x00\x01"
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
    // RecordLocation: 1B tag (0x06) + 8B Tree ID + 8B Leaf Partition Key.
    assert_eq!(
        codec
            .encode(&PersistentValue::RecordLocation(RecordLocation::new(
                TreeId::INITIAL,
                pk(2)
            )))
            .expect("encode"),
        b"\x06\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x02"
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
    // LeafCounter: tag 0x0d + little-endian count + little-endian epoch.
    assert_eq!(
        codec
            .encode(&PersistentValue::LeafCounter(LeafCounter::new(3, 4)))
            .expect("encode"),
        b"\x0d\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00"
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
    // ChildEntry: `i8` centroid code (LE `f32` scale, LE `u32` exact squared
    // code norm, codes) + BE f64 dispersion; no child PK, no dimension prefix.
    assert_eq!(
        codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::new([2.0_f32])))
            .expect("encode"),
        b"\x08\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    // Unassigned value tag 0x11 is rejected fail-closed.
    assert_corrupt(codec.decode(
        &LogicalKey::ChildEntry {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: pk(1),
            child: pk(2),
        },
        Bytes::from_static(
            b"\x11\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00",
        ),
    ));

    // LeafEntry: no embedded Record ID, 0 field bytes on pure-vector indexes, 28B RaBitQ sign code at dim=1.
    let mut leaf = vec![0x09];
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
    // Tree-Key-only index emits 0 field bytes on LeafEntry.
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
    let tk_codec = index_codec(&tk_only);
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
    let values = [
        PersistentValue::TreeManifest(TreeManifest::new(tid(42), pk(1_024))),
        PersistentValue::TreeReverse(TreeReverse::new(tree_key)),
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
        PersistentValue::RecordLocation(RecordLocation::new(tid(42), pk(9))),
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
        PersistentValue::KeyAllocator(KeyAllocator::new(65_537).expect("nonzero")),
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.25_f32, -0.25])),
        PersistentValue::LeafEntry(LeafEntry::new(
            vec![Value::Null],
            Bytes::from_static(&ZERO_CODE),
        )),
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
        PersistentValue::KeyAllocator(KeyAllocator::INITIAL),
    ] {
        assert_malformed_framing(bootstrap, id(1), &value);
    }

    let codec = index_codec(&manifest);
    let values = [
        PersistentValue::TreeManifest(TreeManifest::new(TreeId::INITIAL, pk(2))),
        PersistentValue::TreeReverse(TreeReverse::new(
            TreeKey::encode(&[], &[]).expect("empty Tree Key"),
        )),
        PersistentValue::VectorRecord(VectorRecord::new(vec![1.0_f32], Vec::<Value>::new())),
        PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"x")).expect("valid payload"),
        ),
        PersistentValue::RecordLocation(RecordLocation::new(TreeId::INITIAL, pk(1))),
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
        PersistentValue::KeyAllocator(KeyAllocator::new(2).expect("nonzero")),
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.0_f32])),
        PersistentValue::LeafEntry(LeafEntry::new(
            Vec::<Value>::new(),
            Bytes::from_static(&ZERO_CODE),
        )),
    ];
    for value in &values {
        assert_malformed_framing(codec, id(1), value);
    }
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
    let tree_id = TreeId::INITIAL;

    // Any PartitionKey may be a Ready root (parent_hint == None); non-root headers must not
    // reference themselves, and roots (parent_hint == None) must always be Ready.
    let non_root_at_pk1 = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, Some(pk(1)), PartitionTransition::Ready)
            .expect("valid Header"),
    ));
    let non_root_bytes = codec.encode(&non_root_at_pk1).expect("encode header");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_id,
            partition: pk(1),
        },
        &non_root_bytes,
    ));

    let root_header = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
    ));
    let root_bytes = codec.encode(&root_header).expect("encode root header");
    assert_eq!(
        decode(
            codec,
            &LogicalKey::Header {
                index: id(1),
                tree_id,
                partition: pk(2),
            },
            &root_bytes,
        )
        .expect("any PartitionKey may be a Ready root"),
        root_header
    );

    // Zero-Tree-Key indexes reject any non-INITIAL TreeId fail-closed.
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_id: tid(2),
            partition: pk(2),
        },
        &root_bytes,
    ));
    let non_initial_tm = codec
        .encode(&PersistentValue::TreeManifest(TreeManifest::new(
            tid(2),
            pk(1),
        )))
        .expect("encode");
    assert_corrupt(decode(
        codec,
        &LogicalKey::TreeManifest {
            index: id(1),
            tree_key: TreeKey::encode(&[], &[]).expect("empty Tree Key"),
        },
        &non_initial_tm,
    ));
    let non_initial_loc = codec
        .encode(&PersistentValue::RecordLocation(RecordLocation::new(
            tid(2),
            pk(1),
        )))
        .expect("encode");
    assert_corrupt(decode(
        codec,
        &LogicalKey::Location {
            index: id(1),
            id: Bytes::from_static(b"r"),
        },
        &non_initial_loc,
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
            tree_id,
            partition: pk(2),
        },
        &self_parent_bytes,
    ));

    // Root (parent_hint == None) cannot be DrainingSplit or ReceivingSplit,
    // and no transition may reference itself.
    for (partition, parent_hint, transition) in [
        (
            pk(1),
            None,
            PartitionTransition::ReceivingSplit { source: pk(2) },
        ),
        (
            pk(1),
            None,
            PartitionTransition::DrainingSplit {
                left: pk(2),
                right: pk(3),
            },
        ),
        (
            pk(2),
            None,
            PartitionTransition::DrainingSplit {
                left: pk(3),
                right: pk(4),
            },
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
                tree_id,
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
    let value = PersistentValue::TreeManifest(TreeManifest::new(TreeId::INITIAL, pk(2)));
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

    // Tampering with the stored nullable discriminant (0 = false, 1 = true)
    // fails closed.
    let rich = PersistentValue::IndexManifest(Box::new(rich_manifest()));
    let bytes = codec.encode(&rich).expect("encode rich Manifest");
    let score_offset = bytes
        .windows(b"score".len())
        .position(|window| window == b"score")
        .expect("stored score field name");
    let mut bad_nullable = bytes;
    // After "score" (5B): data_type (1B), nullable (1B).
    bad_nullable[score_offset + 5 + 1] = 2;
    assert_corrupt(decode_value(codec, id(7), &rich, &bad_nullable));
}

#[test]
fn dimensional_count_identity_and_size_invariants_fail_closed() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);

    let name = PersistentValue::IndexNameEntry(IndexNameEntry::new(id(1)));
    let mut bytes = ValueCodec::bootstrap().encode(&name).expect("encode");
    bytes[1..9].fill(0);
    assert_corrupt(decode_value(ValueCodec::bootstrap(), id(1), &name, &bytes));

    // TreeManifest is 17 bytes (1B tag + 8B nonzero Tree ID + 8B nonzero root Partition Key).
    let tree = PersistentValue::TreeManifest(TreeManifest::new(TreeId::INITIAL, pk(2)));
    let bytes = codec.encode(&tree).expect("encode");
    assert_eq!(bytes.len(), 17);
    let mut zero_tid = bytes.clone();
    zero_tid[1..9].fill(0);
    assert_corrupt(decode_value(codec, id(1), &tree, &zero_tid));
    let mut zero_root = bytes.clone();
    zero_root[9..17].fill(0);
    assert_corrupt(decode_value(codec, id(1), &tree, &zero_root));
    // Oversized payload must fail closed.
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

    let location = PersistentValue::RecordLocation(RecordLocation::new(TreeId::INITIAL, pk(1)));
    let bytes = codec.encode(&location).expect("encode");
    assert_eq!(bytes.len(), 17);
    let mut zero_loc_tid = bytes.clone();
    zero_loc_tid[1..9].fill(0);
    assert_corrupt(decode_value(codec, id(1), &location, &zero_loc_tid));
    let mut zero_loc_pk = bytes;
    zero_loc_pk[9..17].fill(0);
    assert_corrupt(decode_value(codec, id(1), &location, &zero_loc_pk));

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

    // ChildEntry: no dimension prefix; the code's LE `f32` scale is at bytes
    // 1..5 and must be finite and non-negative.
    let child = PersistentValue::ChildEntry(ChildEntry::new(vec![0.0_f32]));
    let mut bytes = codec.encode(&child).expect("encode");
    bytes[1..5].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
    assert_corrupt(decode_value(codec, id(1), &child, &bytes));
    bytes[1..5].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_corrupt(decode_value(codec, id(1), &child, &bytes));
    // KeyAllocator rejects zero high-water mark fail-closed.
    assert_corrupt(codec.decode(
        &LogicalKey::KeyAllocator(id(1)),
        Bytes::from_static(b"\x17\x00\x00\x00\x00\x00\x00\x00\x00"),
    ));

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
        let value = PersistentValue::ChildEntry(ChildEntry::from_centroid(centroid.clone()));
        let bytes = codec.encode(&value).expect("encode");
        // Tag, `8 + dimension` code bytes, and the `f64` dispersion.
        assert_eq!(bytes.len(), 1 + 8 + dimension + 8);
        let PersistentValue::ChildEntry(decoded) =
            decode_value(codec, id(1), &value, &bytes).expect("decode canonical code")
        else {
            panic!("expected child entry");
        };
        assert!(*decoded.model() == centroid);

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
fn schema_invariants_fail_closed() {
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
    ];
    for transition in transitions {
        let header = PartitionHeader::new(1, 3, 7, Some(pk(1)), transition).expect("valid Header");
        round_trip(
            codec,
            id(1),
            &PersistentValue::PartitionHeader(StoredHeader::from(header)),
        );
    }
    // Removed PartitionState::Merging wire tag (3) must fail closed as Corruption.
    let mut removed_merging_bytes = codec
        .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, Some(pk(1)), PartitionTransition::Ready)
                .expect("valid Header"),
        )))
        .expect("encode Ready Header");
    // Layout: [tag 1B][level 4B][parent_hint 8B][state 1B].
    assert_eq!(removed_merging_bytes[13], 0);
    removed_merging_bytes[13] = 3;
    assert_corrupt(decode(
        codec,
        &LogicalKey::Header {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: pk(2),
        },
        &removed_merging_bytes,
    ));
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
    assert_eq!(*reopened, manifest);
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
    use crate::storage::values::BuildState;
    let codec = ValueCodec::bootstrap();
    let building = minimal_manifest().with_lifecycle(IndexLifecycle::Building);
    let bytes = codec
        .encode(&PersistentValue::IndexManifest(Box::new(building.clone())))
        .unwrap();
    assert_eq!(&bytes[..4], &[2, 0, 1, 1]);
    assert_eq!(
        decode(codec, &LogicalKey::Manifest(id(1)), &bytes).unwrap(),
        PersistentValue::IndexManifest(Box::new(building))
    );

    let value = PersistentValue::BuildState(Box::new(BuildState::reserved()));
    let key = LogicalKey::BuildState(id(1));
    let bytes = codec.encode(&value).unwrap();
    let mut expected = vec![0x0b];
    expected.extend_from_slice(&0_u64.to_be_bytes()); // epoch = 0 (reserved)
    expected.extend_from_slice(&0_u64.to_be_bytes()); // map_epoch = 0 (reserved)
    expected.extend_from_slice(&[0_u8; 32]); // shard_map = zero
    expected.extend_from_slice(&0_u32.to_be_bytes()); // units = 0
    expected.extend_from_slice(&0_u64.to_be_bytes()); // total_items = 0
    assert_eq!(bytes.as_slice(), expected.as_slice());
    assert_eq!(decode(codec, &key, &bytes).unwrap(), value);
    for end in 0..bytes.len() {
        assert!(decode(codec, &key, &bytes[..end]).is_err());
    }
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert_corrupt(decode(codec, &key, &trailing));
    // Reserved state (epoch = 0) keeps zero map_epoch, Shard Map digest, unit count, and total_items.
    let map_epoch_offset = 1 + 8;
    let plan_offset = map_epoch_offset + 8;
    let units_offset = plan_offset + 32;
    let total_items_offset = units_offset + 4;
    for offset in [
        map_epoch_offset + 7,
        plan_offset,
        units_offset + 3,
        total_items_offset + 7,
    ] {
        let mut reserved_claimed = bytes.to_vec();
        reserved_claimed[offset] = 1;
        assert_corrupt(decode(codec, &key, &reserved_claimed));
    }
}

#[test]
fn claimed_build_state_and_unit_attempt_golden_and_malformed_values() {
    use crate::storage::values::UnitAttempt;

    let codec = ValueCodec::bootstrap();
    let skey = LogicalKey::BuildState(id(1));
    let mut s_golden = vec![0x0b];
    let epoch_offset = s_golden.len();
    s_golden.extend_from_slice(&3_u64.to_be_bytes()); // epoch
    let map_epoch_offset = s_golden.len();
    s_golden.extend_from_slice(&2_u64.to_be_bytes()); // map_epoch (1 <= map_epoch <= epoch)
    let plan_offset = s_golden.len();
    s_golden.extend_from_slice(&[3_u8; 32]); // shard_map
    let units_offset = s_golden.len();
    s_golden.extend_from_slice(&19_u32.to_be_bytes()); // units
    let total_items_offset = s_golden.len();
    s_golden.extend_from_slice(&1_000_u64.to_be_bytes()); // total_items
    let svalue = codec.decode(&skey, Bytes::from(s_golden.clone())).unwrap();
    assert_eq!(codec.encode(&svalue).unwrap(), s_golden);
    // Claimed empty build (`units == 0 && total_items == 0`) is valid.
    let mut empty_claimed = s_golden.clone();
    empty_claimed[units_offset..units_offset + 4].fill(0);
    empty_claimed[total_items_offset..total_items_offset + 8].fill(0);
    let empty_val = codec
        .decode(&skey, Bytes::from(empty_claimed.clone()))
        .unwrap();
    assert_eq!(codec.encode(&empty_val).unwrap(), empty_claimed);
    for length in 0..s_golden.len() {
        assert!(
            codec
                .decode(&skey, Bytes::copy_from_slice(&s_golden[..length]))
                .is_err()
        );
    }
    let mut zero_epoch_claimed = s_golden.clone();
    zero_epoch_claimed[epoch_offset..epoch_offset + 8].fill(0);
    assert_corrupt(codec.decode(&skey, Bytes::from(zero_epoch_claimed)));
    let mut zero_map_epoch = s_golden.clone();
    zero_map_epoch[map_epoch_offset..map_epoch_offset + 8].fill(0);
    assert_corrupt(codec.decode(&skey, Bytes::from(zero_map_epoch)));
    let mut inverted_map_epoch = s_golden.clone();
    inverted_map_epoch[map_epoch_offset..map_epoch_offset + 8]
        .copy_from_slice(&4_u64.to_be_bytes());
    assert_corrupt(codec.decode(&skey, Bytes::from(inverted_map_epoch)));
    let mut zero_plan_claimed = s_golden.clone();
    zero_plan_claimed[plan_offset..plan_offset + 32].fill(0);
    assert_corrupt(codec.decode(&skey, Bytes::from(zero_plan_claimed)));
    // Non-empty build with fewer than 2 units (`0` or `1`) or empty build with nonzero units fails closed.
    for bad_units in [0_u32, 1_u32] {
        let mut bad = s_golden.clone();
        bad[units_offset..units_offset + 4].copy_from_slice(&bad_units.to_be_bytes());
        assert_corrupt(codec.decode(&skey, Bytes::from(bad)));
    }
    let mut empty_with_units = s_golden.clone();
    empty_with_units[total_items_offset..total_items_offset + 8].fill(0);
    assert_corrupt(codec.decode(&skey, Bytes::from(empty_with_units)));
    s_golden.push(0);
    assert_corrupt(codec.decode(&skey, Bytes::from(s_golden)));

    // UnitAttempt: tag 0x10 + 8B nonzero attempt counter.
    let ukey = LogicalKey::UnitAttempt {
        index: id(1),
        unit: 5,
    };
    let uval = PersistentValue::UnitAttempt(UnitAttempt::new(7).unwrap());
    let u_golden = b"\x10\x00\x00\x00\x00\x00\x00\x00\x07";
    assert_eq!(codec.encode(&uval).unwrap(), u_golden);
    assert_eq!(
        codec.decode(&ukey, Bytes::from_static(u_golden)).unwrap(),
        uval
    );
    assert_eq!(
        UnitAttempt::new(0).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_corrupt(codec.decode(
        &ukey,
        Bytes::from_static(b"\x10\x00\x00\x00\x00\x00\x00\x00\x00"),
    ));
    for cut in 0..u_golden.len() {
        assert_corrupt(codec.decode(&ukey, Bytes::copy_from_slice(&u_golden[..cut])));
    }
    let mut trailing = u_golden.to_vec();
    trailing.push(0);
    assert_corrupt(codec.decode(&ukey, Bytes::from(trailing)));
}

#[test]
fn internal_header_golden_bounds_and_unassigned_tags_fail_closed() {
    let valid_internal =
        PartitionHeader::new_internal(2, 64, 5, Some(pk(1)), PartitionTransition::Ready, [2; 16])
            .expect("valid internal header");
    // Empty internal partition must carry zeroed child_digest.
    assert!(
        PartitionHeader::new_internal(2, 0, 5, Some(pk(1)), PartitionTransition::Ready, [1; 16],)
            .is_err()
    );
    let index_manifest = minimal_manifest();
    let index_codec = ValueCodec::for_index(&index_manifest);
    let header_key = LogicalKey::Header {
        index: index_manifest.logical_index_id(),
        tree_id: TreeId::INITIAL,
        partition: pk(2),
    };
    let encoded_hdr = index_codec
        .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
            valid_internal,
        )))
        .unwrap();
    // Layout: [0x07][level:4][parent_hint:8][state:1][count:4][cache_epoch:8][digest:16] = 42 bytes
    assert_eq!(encoded_hdr.len(), 42);
    assert_eq!(
        index_codec
            .decode(&header_key, Bytes::from(encoded_hdr.clone()))
            .unwrap(),
        PersistentValue::PartitionHeader(StoredHeader::Internal(valid_internal))
    );
    // Tampering entry_count to 0 with non-zero digest fails closed.
    let mut bad_empty = encoded_hdr;
    bad_empty[14..18].copy_from_slice(&0_u32.to_be_bytes());
    assert_corrupt(index_codec.decode(&header_key, Bytes::from(bad_empty.clone())));
    assert_corrupt(
        StoredHeader::decode_raw(Bytes::from(bad_empty)).map(PersistentValue::PartitionHeader),
    );
    // Unassigned value tags (0x12, 0x13) fail closed on decode.
    for unassigned_tag in [0x12_u8, 0x13_u8] {
        assert_corrupt(
            index_codec.decode(&header_key, Bytes::from(vec![unassigned_tag, 0, 0, 0, 0])),
        );
    }
}

#[test]
fn routing_dispersion_roundtrips_and_rejects_noncanonical_values() {
    let manifest = minimal_manifest();
    let codec = index_codec(&manifest);
    for sigma in [0.0, 0.5, 1.0] {
        let model = PartitionCentroid::with_dispersion(&[0.0], sigma).unwrap();
        let value = PersistentValue::ChildEntry(ChildEntry::from_centroid(model));
        {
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
        b"\x0d\x2a\x00\x00\x00\x00\x00\x00\x00\x08\x07\x06\x05\x04\x03\x02\x01"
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
    let tree_id = TreeId::INITIAL;
    let key = LogicalKey::MaintenanceHint {
        index: id(1),
        tree_id,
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
        tree_id,
        partition: pk(1),
    };
    assert_corrupt(decode(codec, &wrong_index, b""));
}

/// Pins the persisted `PartitionHeader::child_digest` element hash, and checks that the
/// raw-payload path (used by verify and cache replay) agrees with the model path.
#[test]
fn child_entry_digest_golden_and_raw_payload_path_agree() {
    let golden = crate::storage::values::child_entry_digest(
        pk(2),
        &PartitionCentroid::new(&[1.0, 2.0]).expect("valid centroid"),
    );
    assert_eq!(golden.to_be_bytes(), CHILD_ENTRY_DIGEST_GOLDEN);

    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        IndexConfig::new(2, Metric::L2).expect("valid config"),
        [0; 32],
    )
    .expect("valid manifest");
    let codec = index_codec(&manifest);
    for dispersion in [0.0, 0.25] {
        let model =
            PartitionCentroid::with_dispersion(&[1.0, 2.0], dispersion).expect("valid centroid");
        let raw = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                model.clone(),
            )))
            .expect("encodes");
        assert_eq!(
            crate::storage::values::child_entry_digest_from_raw(pk(2), &raw),
            crate::storage::values::child_entry_digest(pk(2), &model)
        );
    }
}

/// `child_entry_digest(pk(2), PartitionCentroid::new(&[1.0, 2.0]))` in big-endian bytes.
const CHILD_ENTRY_DIGEST_GOLDEN: [u8; 16] = [
    0x14, 0x10, 0x43, 0xc6, 0xd7, 0x0d, 0x43, 0x41, 0x71, 0xa7, 0xa8, 0xd6, 0x5b, 0x9f, 0x50, 0x62,
];

#[test]
fn child_delta_key_only_and_inline_goldens_roundtrip_and_reject_malformed() {
    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(1),
        IndexConfig::new(2, Metric::L2).expect("valid config"),
        [0; 32],
    )
    .expect("valid manifest");
    let codec = index_codec(&manifest);
    let key = LogicalKey::ChildDelta {
        index: id(1),
        tree_id: TreeId::INITIAL,
        partition: pk(1),
        epoch: 5,
    };

    // Key-only ChildDelta golden: tag 0x0c, mode 0x00, added=[pk(10)], removed=[pk(2)].
    let key_only = ChildDelta::new(vec![pk(10)], vec![pk(2)]).expect("key-only delta");
    assert!(!key_only.is_inline());
    assert!(key_only.added_centroids().is_none());
    let encoded_key_only = codec
        .encode(&PersistentValue::ChildDelta(key_only.clone()))
        .expect("encode key-only delta");
    let expected_key_only: [u8; 26] = [
        0x0c, // TAG_CHILD_DELTA
        0x00, // mode = KeyOnly
        0, 0, 0, 1, // added_len = 1
        0, 0, 0, 0, 0, 0, 0, 10, // pk(10)
        0, 0, 0, 1, // removed_len = 1
        0, 0, 0, 0, 0, 0, 0, 2, // pk(2)
    ];
    assert_eq!(encoded_key_only, expected_key_only);
    assert_eq!(
        decode(codec, &key, &encoded_key_only).expect("decode key-only"),
        PersistentValue::ChildDelta(key_only.clone())
    );
    assert_eq!(
        ChildDelta::decode_raw(&encoded_key_only, &manifest).expect("decode_raw key-only"),
        key_only
    );

    // Inline-added ChildDelta golden: tag 0x0c, mode 0x01, added=[(pk(10), c1), (pk(11), c2)], removed=[pk(2)].
    let c1 = PartitionCentroid::with_dispersion(&[1.0_f32, 2.0], 0.25).expect("c1");
    let c2 = PartitionCentroid::with_dispersion(&[-3.0_f32, 0.5], 0.0).expect("c2");
    let inline = ChildDelta::new_inline(
        vec![(pk(10), c1.clone()), (pk(11), c2.clone())],
        vec![pk(2)],
    )
    .expect("inline delta");
    assert!(inline.is_inline());
    assert_eq!(inline.added(), &[pk(10), pk(11)]);
    assert_eq!(inline.removed(), &[pk(2)]);
    assert_eq!(
        inline.added_centroids().expect("inline centroids"),
        &[c1.clone(), c2.clone()]
    );
    // Debug formatting must never expose centroid values.
    let debug = format!("{inline:?}");
    assert!(debug.contains("inline: true"), "got {debug}");
    assert!(!debug.contains("0.25"), "centroid leaked in debug: {debug}");

    let encoded_inline = codec
        .encode(&PersistentValue::ChildDelta(inline.clone()))
        .expect("encode inline delta");
    assert_eq!(
        Some(encoded_inline.len()),
        ChildDelta::inline_encoded_len(2, 1, 2, crate::search::rabitq::CentroidFormat::I8)
    );
    assert_eq!(encoded_inline[0], 0x0c);
    assert_eq!(encoded_inline[1], 0x01);
    // Inline centroid bytes match standalone ChildEntry body bytes (after 0x08 tag).
    let raw_c1 = codec
        .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
            c1.clone(),
        )))
        .expect("c1 entry");
    let raw_c2 = codec
        .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
            c2.clone(),
        )))
        .expect("c2 entry");
    let mut expected_inline = Vec::new();
    expected_inline.extend_from_slice(&[0x0c, 0x01, 0, 0, 0, 2]);
    expected_inline.extend_from_slice(&10_u64.to_be_bytes());
    expected_inline.extend_from_slice(&raw_c1[1..]);
    expected_inline.extend_from_slice(&11_u64.to_be_bytes());
    expected_inline.extend_from_slice(&raw_c2[1..]);
    expected_inline.extend_from_slice(&1_u32.to_be_bytes());
    expected_inline.extend_from_slice(&2_u64.to_be_bytes());
    assert_eq!(encoded_inline, expected_inline);
    assert_eq!(
        decode(codec, &key, &encoded_inline).expect("decode inline"),
        PersistentValue::ChildDelta(inline.clone())
    );
    assert_eq!(
        ChildDelta::decode_raw(&encoded_inline, &manifest).expect("decode_raw inline"),
        inline
    );

    // Constructor validation: empty inline, mixed dimensions, unsorted/overlapping keys.
    assert_eq!(
        ChildDelta::new_inline(Vec::new(), vec![pk(2)])
            .expect_err("empty inline rejected")
            .kind(),
        ErrorKind::InvalidArgument
    );
    let c_1d = PartitionCentroid::new(&[1.0_f32]).expect("1d");
    assert_eq!(
        ChildDelta::new_inline(
            vec![(pk(10), c1.clone()), (pk(11), c_1d.clone())],
            Vec::new()
        )
        .expect_err("mixed dimensions rejected")
        .kind(),
        ErrorKind::InvalidArgument
    );
    // Encoding a 1D inline delta under a 2D manifest rejects with InvalidArgument.
    let delta_1d = ChildDelta::new_inline(vec![(pk(10), c_1d)], Vec::new()).expect("1d delta");
    assert_eq!(
        codec
            .encode(&PersistentValue::ChildDelta(delta_1d))
            .expect_err("dimension mismatch on encode")
            .kind(),
        ErrorKind::InvalidArgument
    );

    // Malformed wire inputs fail closed as Corruption (both U4 mode at D <= 256
    // and unknown modes).
    for mode in [0x02, 0x03] {
        let mut bad_mode = encoded_key_only.clone();
        bad_mode[1] = mode;
        assert_corrupt(decode(codec, &key, &bad_mode));
    }

    // Noncanonical mode 0x01 with added_len == 0 fails closed.
    let empty_inline_wire: [u8; 18] = [0x0c, 0x01, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2];
    assert_corrupt(decode(codec, &key, &empty_inline_wire));
    assert_eq!(
        ChildDelta::decode_raw(&empty_inline_wire, &manifest)
            .expect_err("empty inline raw decode fails closed")
            .kind(),
        ErrorKind::Corruption
    );

    // Forged huge added_len fails closed without attempting huge allocation.
    let forged_count: [u8; 10] = [0x0c, 0x01, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
    assert_corrupt(decode(codec, &key, &forged_count));

    // Truncated inline payload and trailing byte fail closed.
    assert_corrupt(decode(
        codec,
        &key,
        &encoded_inline[..encoded_inline.len() - 1],
    ));
    let mut trailing = encoded_inline.clone();
    trailing.push(0);
    assert_corrupt(decode(codec, &key, &trailing));

    // Noncanonical -0.0 dispersion inside inline centroid fails closed.
    let mut neg_zero = encoded_inline.clone();
    let disp_offset = 6 + 8 + (raw_c1.len() - 1) - 8;
    neg_zero[disp_offset..disp_offset + 8].copy_from_slice(&(-0.0_f64).to_bits().to_be_bytes());
    assert_corrupt(decode(codec, &key, &neg_zero));

    // Unsorted added keys in inline payload fail closed.
    let mut swapped_keys = encoded_inline.clone();
    swapped_keys[6..14].copy_from_slice(&11_u64.to_be_bytes());
    let second_key_offset = 6 + 8 + (raw_c1.len() - 1);
    swapped_keys[second_key_offset..second_key_offset + 8].copy_from_slice(&10_u64.to_be_bytes());
    assert_corrupt(decode(codec, &key, &swapped_keys));
}

#[test]
fn child_delta_inline_cap_boundary_falls_back_to_key_only() {
    // Choose dimension so `inline_encoded_len` lands cleanly on the cap boundary.
    let dim = 768;
    let centroid = PartitionCentroid::new(&vec![0.5_f32; dim]).expect("768d centroid");
    // Normal leaf split (+2/-1) at 768D fits well under the inline cap.
    let split_entries = [(pk(11), &centroid), (pk(10), &centroid)];
    let split_delta = ChildDelta::from_entries_with_cap(
        &split_entries,
        vec![pk(2)],
        dim,
        CHILD_DELTA_INLINE_MAX_BYTES,
    )
    .expect("split delta");
    assert!(split_delta.is_inline());
    assert_eq!(split_delta.added(), &[pk(10), pk(11)]);

    // Find the exact count where inline bytes cross CHILD_DELTA_INLINE_MAX_BYTES.
    let fmt = crate::search::rabitq::CentroidFormat::I8;
    let entry_len = ChildDelta::inline_encoded_len(1, 0, dim, fmt).expect("1-entry len")
        - EMPTY_CHILD_DELTA_ENCODED_LEN;
    let max_children_inline =
        (CHILD_DELTA_INLINE_MAX_BYTES - EMPTY_CHILD_DELTA_ENCODED_LEN) / entry_len;
    let exact_len = ChildDelta::inline_encoded_len(max_children_inline, 0, dim, fmt).expect("len");
    assert!(exact_len <= CHILD_DELTA_INLINE_MAX_BYTES);
    let over_len =
        ChildDelta::inline_encoded_len(max_children_inline + 1, 0, dim, fmt).expect("len");
    assert!(over_len > CHILD_DELTA_INLINE_MAX_BYTES);

    // Exact boundary (cap == exact_len) inlines; cap == exact_len - 1 falls back to key-only.
    let at_cap_entries: Vec<_> = (1..=max_children_inline as u64)
        .map(|k| (pk(k), &centroid))
        .collect();
    let inline_at_cap =
        ChildDelta::from_entries_with_cap(&at_cap_entries, Vec::new(), dim, exact_len)
            .expect("at exact cap");
    assert!(inline_at_cap.is_inline());

    let fallback_below_cap =
        ChildDelta::from_entries_with_cap(&at_cap_entries, Vec::new(), dim, exact_len - 1)
            .expect("below cap falls back");
    assert!(!fallback_below_cap.is_inline());
    assert_eq!(fallback_below_cap.added().len(), max_children_inline);

    // One more entry exceeds CHILD_DELTA_INLINE_MAX_BYTES and falls back to key-only.
    let over_entries: Vec<_> = (1..=(max_children_inline as u64 + 1))
        .map(|k| (pk(k), &centroid))
        .collect();
    let fallback_over = ChildDelta::from_entries_with_cap(
        &over_entries,
        Vec::new(),
        dim,
        CHILD_DELTA_INLINE_MAX_BYTES,
    )
    .expect("over cap falls back");
    assert!(!fallback_over.is_inline());
    assert_eq!(fallback_over.added().len(), max_children_inline + 1);

    // Passing a cap larger than MAX_VALUE_BYTES still clamps to MAX_VALUE_BYTES
    // and falls back to key-only cleanly when inline bytes exceed wire limits.
    let max_wire_children = (MAX_VALUE_BYTES - EMPTY_CHILD_DELTA_ENCODED_LEN) / entry_len;
    let over_wire_entries: Vec<_> = (1..=(max_wire_children as u64 + 1))
        .map(|k| (pk(k), &centroid))
        .collect();
    let fallback_over_wire =
        ChildDelta::from_entries_with_cap(&over_wire_entries, Vec::new(), dim, usize::MAX)
            .expect("cap above MAX_VALUE_BYTES clamps and falls back to key-only");
    assert!(!fallback_over_wire.is_inline());
    assert_eq!(fallback_over_wire.added().len(), max_wire_children + 1);
}

#[test]
fn child_delta_new_inline_guards_untrusted_size_hint_and_unbounded_iterators() {
    struct BogusHintIter {
        next: u64,
        centroid: PartitionCentroid,
    }

    impl Iterator for BogusHintIter {
        type Item = (PartitionKey, PartitionCentroid);

        fn next(&mut self) -> Option<Self::Item> {
            self.next += 1;
            Some((pk(self.next), self.centroid.clone()))
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, None)
        }
    }

    let centroid = PartitionCentroid::new(&vec![1.0_f32; 512]).expect("512d centroid");
    // Unbounded iterator with bogus `size_hint().0 == usize::MAX` must neither
    // panic on capacity overflow nor OOM before rejecting with InvalidArgument.
    let err = ChildDelta::new_inline(
        BogusHintIter {
            next: 0,
            centroid: centroid.clone(),
        },
        Vec::new(),
    )
    .expect_err("unbounded iterator must reject before OOM");
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);

    // A short finite iterator that lies about `size_hint().0 == usize::MAX`
    // must still succeed without capacity overflow.
    struct ShortBogusHintIter {
        done: bool,
        centroid: PartitionCentroid,
    }

    impl Iterator for ShortBogusHintIter {
        type Item = (PartitionKey, PartitionCentroid);

        fn next(&mut self) -> Option<Self::Item> {
            if self.done {
                return None;
            }
            self.done = true;
            Some((pk(1), self.centroid.clone()))
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, Some(usize::MAX))
        }
    }

    let delta = ChildDelta::new_inline(
        ShortBogusHintIter {
            done: false,
            centroid,
        },
        Vec::new(),
    )
    .expect("short iterator with bogus size_hint must succeed");
    assert!(delta.is_inline());
    assert_eq!(delta.added(), &[pk(1)]);
}

#[test]
fn child_entry_and_child_delta_u4_roundtrip_and_fail_closed() {
    use crate::search::rabitq::CentroidFormat;
    use crate::storage::test_support::test_manifest;

    for dim in [257_usize, 768] {
        let manifest = test_manifest(1, IndexConfig::new(dim, Metric::Cosine).unwrap(), [1; 32]);
        let codec = ValueCodec::for_index(&manifest);
        let vec_a: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) / 20.0).collect();
        let vec_b: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) / 15.0).collect();

        let u4_a = PartitionCentroid::with_dispersion_for_level(&vec_a, 0.25, 2).expect("u4 a");
        let u4_b = PartitionCentroid::with_dispersion_for_level(&vec_b, 0.0, 2).expect("u4 b");
        let i8_a = PartitionCentroid::with_dispersion_for_level(&vec_a, 0.0, 3).expect("i8 a");
        assert_eq!(u4_a.format(), CentroidFormat::U4);
        assert_eq!(i8_a.format(), CentroidFormat::I8);

        // ChildEntry roundtrips unambiguously by length for both U4 and I8.
        let child_key = LogicalKey::ChildEntry {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: pk(1),
            child: pk(2),
        };
        let raw_u4 = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                u4_a.clone(),
            )))
            .expect("encode u4 child");
        let raw_i8 = codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
                i8_a.clone(),
            )))
            .expect("encode i8 child");
        assert_eq!(raw_u4.len(), 1 + 8 + dim.div_ceil(2) + 8);
        assert_eq!(raw_i8.len(), 1 + 8 + dim + 8);
        assert_eq!(
            decode(codec, &child_key, &raw_u4).expect("decode u4 child"),
            PersistentValue::ChildEntry(ChildEntry::from_centroid(u4_a.clone()))
        );
        assert_eq!(
            decode(codec, &child_key, &raw_i8).expect("decode i8 child"),
            PersistentValue::ChildEntry(ChildEntry::from_centroid(i8_a.clone()))
        );

        // ChildDelta inline mode 0x02 roundtrips U4 and rejects mixed I8/U4 formats.
        let delta_key = LogicalKey::ChildDelta {
            index: id(1),
            tree_id: TreeId::INITIAL,
            partition: pk(1),
            epoch: 2,
        };
        let u4_delta = ChildDelta::new_inline(
            vec![(pk(10), u4_a.clone()), (pk(11), u4_b.clone())],
            vec![pk(2)],
        )
        .expect("u4 delta");
        assert_eq!(u4_delta.added_format(), Some(CentroidFormat::U4));
        let encoded = codec
            .encode(&PersistentValue::ChildDelta(u4_delta.clone()))
            .expect("encode u4 delta");
        assert_eq!(encoded[0], 0x0c);
        assert_eq!(encoded[1], 0x02);
        assert_eq!(
            Some(encoded.len()),
            ChildDelta::inline_encoded_len(2, 1, dim, CentroidFormat::U4)
        );
        assert_eq!(
            decode(codec, &delta_key, &encoded).expect("decode u4 delta"),
            PersistentValue::ChildDelta(u4_delta.clone())
        );
        assert_eq!(
            ChildDelta::decode_raw(&encoded, &manifest).expect("decode_raw u4 delta"),
            u4_delta
        );

        // Mixed I8 + U4 in one ChildDelta fails closed as InvalidArgument.
        assert_eq!(
            ChildDelta::new_inline(vec![(pk(10), u4_a.clone()), (pk(11), i8_a)], Vec::new())
                .expect_err("mixed format rejected")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    // At D = 256 (threshold boundary), U4 ChildDelta mode 0x02 fails closed as Corruption.
    let manifest_256 = test_manifest(1, IndexConfig::new(256, Metric::L2).unwrap(), [1; 32]);
    let codec_256 = ValueCodec::for_index(&manifest_256);
    let delta_key_256 = LogicalKey::ChildDelta {
        index: id(1),
        tree_id: TreeId::INITIAL,
        partition: pk(1),
        epoch: 2,
    };
    let wire_u4_256: [u8; 18] = [0x0c, 0x02, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2];
    assert_corrupt(decode(codec_256, &delta_key_256, &wire_u4_256));

    // At 768D, U4 inline ChildDelta fits roughly 2x more children under CHILD_DELTA_INLINE_MAX_BYTES.
    let i8_entry = ChildDelta::inline_encoded_len(1, 0, 768, CentroidFormat::I8).unwrap()
        - EMPTY_CHILD_DELTA_ENCODED_LEN;
    let u4_entry = ChildDelta::inline_encoded_len(1, 0, 768, CentroidFormat::U4).unwrap()
        - EMPTY_CHILD_DELTA_ENCODED_LEN;
    assert_eq!(i8_entry, 8 + 8 + 768 + 8);
    assert_eq!(u4_entry, 8 + 8 + 384 + 8);
    assert!(u4_entry * 2 < i8_entry + 64);
}
