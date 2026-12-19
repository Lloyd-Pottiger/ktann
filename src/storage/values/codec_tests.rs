//! Canonical persistent-value codec contract tests.

use crate::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, PartitionKey, TreeId, Value,
    VectorPrecision,
};
use crate::storage::keys::TreeKey;
use crate::storage::test_support::{id, pk, tid};
use crate::storage::values::{
    BuildState, CHILD_DELTA_INLINE_MAX_BYTES, ChildDelta, ChildEntry,
    EMPTY_CHILD_DELTA_ENCODED_LEN, IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry,
    KeyAllocator, LeafCenterValue, LeafCounter, LeafCounterDelta, LeafEntry,
    MAINTENANCE_HINT_VALUE, MAX_VALUE_BYTES, OpaquePayload, PartitionCentroid, PartitionHeader,
    PartitionTransition, RecordLocation, StoredHeader, TreeManifest, TreeReverse, UnitAttempt,
    VectorRecord, validate_maintenance_hint,
};
use bytes::Bytes;

/// A canonical all-zero 2-bit RaBitQ code for the 1-dimensional test manifest
/// (20 factor bytes plus two bit-plane words).
const ZERO_CODE: [u8; 36] = [0; 36];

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

fn assert_corrupt<T: std::fmt::Debug>(result: crate::api::Result<T>) {
    assert_eq!(
        result.expect_err("must fail closed").kind(),
        ErrorKind::Corruption
    );
}

fn assert_malformed_framing<T: std::fmt::Debug>(
    bytes: Vec<u8>,
    decode: impl Fn(&[u8]) -> crate::api::Result<T>,
) {
    for cut in 0..bytes.len() {
        assert_corrupt(decode(&bytes[..cut]));
    }
    for tag in 0..=u8::MAX {
        if tag != bytes[0] {
            let mut wrong_tag = bytes.clone();
            wrong_tag[0] = tag;
            assert_corrupt(decode(&wrong_tag));
        }
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert_corrupt(decode(&trailing));
}

#[test]
fn leaf_entry_codec_rejects_noncanonical_nested_rabitq() {
    let manifest = minimal_manifest();

    // A NaN factor and a set padding bit are noncanonical sign codes, rejected
    // on encode as InvalidArgument and on decode as Corruption.
    let mut nan_factor = ZERO_CODE;
    nan_factor[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut padding_bit_p0 = ZERO_CODE;
    padding_bit_p0[27] = 0x80;
    let mut padding_bit_p1 = ZERO_CODE;
    padding_bit_p1[35] = 0x80;
    let valid = LeafEntry::new(Vec::<Value>::new(), Bytes::from_static(&ZERO_CODE));
    for malformed_code in [nan_factor, padding_bit_p0, padding_bit_p1] {
        let malformed =
            LeafEntry::new(Vec::<Value>::new(), Bytes::copy_from_slice(&malformed_code));
        assert_eq!(
            malformed
                .encode(&manifest)
                .expect_err("encode must reject a noncanonical code")
                .kind(),
            ErrorKind::InvalidArgument
        );
        let mut bytes = valid.encode(&manifest).expect("encode valid Leaf Entry");
        let payload_start = bytes.len() - ZERO_CODE.len();
        bytes[payload_start..].copy_from_slice(&malformed_code);
        assert_corrupt(LeafEntry::decode(&manifest, &bytes));
    }
}

#[test]
fn namespace_and_manifest_golden_bytes() {
    assert_eq!(
        IndexIdAllocator::new(0).encode(),
        b"\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        IndexNameEntry::new(id(1)).encode(),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01"
    );

    let mut expected = vec![0x02, 0x00, 0x01, 0x00];
    expected.extend_from_slice(&1_u64.to_be_bytes());
    expected.extend_from_slice(&1_u32.to_be_bytes());
    expected.push(0x00); // metric = L2
    expected.push(0x00); // vector_precision = F32
    expected.extend_from_slice(&0_u16.to_be_bytes());
    expected.extend_from_slice(&0_u16.to_be_bytes());
    expected.extend_from_slice(&16_u32.to_be_bytes());
    expected.extend_from_slice(&512_u32.to_be_bytes());
    expected.extend_from_slice(&8_u32.to_be_bytes());
    expected.extend_from_slice(&128_u32.to_be_bytes());
    expected.extend_from_slice(&[0; 32]);
    let manifest_value = minimal_manifest();
    assert_eq!(manifest_value.encode().unwrap(), expected);
    assert_eq!(
        IndexManifest::decode_for_id(id(1), &expected).expect("decode manifest"),
        manifest_value,
    );
}

#[test]
fn index_value_family_golden_bytes() {
    let manifest = minimal_manifest();
    let empty_tree_key = TreeKey::encode(&[], &[]).expect("empty Tree Key");

    // TreeManifest: 1B tag + 8B Tree ID + 8B authoritative root Partition Key.
    assert_eq!(
        TreeManifest::new(TreeId::INITIAL, pk(1_024)).encode(),
        b"\x03\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x04\x00"
    );
    // TreeReverse: 1B tag (0x0f) + 4B length + canonical Tree Key bytes.
    assert_eq!(
        TreeReverse::new(empty_tree_key)
            .encode(&manifest)
            .expect("encode"),
        b"\x0f\x00\x00\x00\x00"
    );
    // KeyAllocator: 1B tag (0x0e) + 8B index-wide high-water mark.
    assert_eq!(
        KeyAllocator::new(65_537).expect("nonzero").encode(),
        b"\x0e\x00\x00\x00\x00\x00\x01\x00\x01"
    );
    // VectorRecord: no embedded Record ID, no u32 dimension prefix, no u16 field count.
    assert_eq!(
        VectorRecord::new(vec![1.5_f32], Vec::<Value>::new())
            .encode(&manifest)
            .expect("encode"),
        b"\x04\x00\x00\xc0\x3f"
    );
    let f16_manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(2),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_vector_precision(VectorPrecision::F16),
        [0; 32],
    )
    .expect("valid f16 manifest");
    assert_eq!(
        VectorRecord::new(vec![1.5_f32], Vec::<Value>::new())
            .encode(&f16_manifest)
            .expect("encode f16"),
        b"\x04\x00\x3e"
    );
    assert_eq!(
        VectorRecord::decode(&f16_manifest, b"\x04\x00\x3e")
            .expect("decode f16")
            .vector(),
        &[1.5_f32]
    );
    assert_eq!(
        OpaquePayload::new(Bytes::from_static(b"abc"))
            .expect("valid payload")
            .encode()
            .expect("encode"),
        b"\x05\x00\x00\x00\x03abc"
    );
    // RecordLocation: 1B tag (0x06) + 8B Tree ID + 8B Leaf Partition Key.
    assert_eq!(
        RecordLocation::new(TreeId::INITIAL, pk(2)).encode(),
        b"\x06\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x02"
    );
    // Leaf PartitionHeader: tag 0x07 + level + parent_hint(0=root) + state(0=Ready);
    // its count and epoch persist in its Leaf Counter.
    assert_eq!(
        StoredHeader::from(
            PartitionHeader::new(1, 3, 4, None, PartitionTransition::Ready).expect("valid Header")
        )
        .encode()
        .unwrap(),
        b"\x07\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    // LeafCounter: tag 0x0d + little-endian count + little-endian epoch.
    assert_eq!(
        LeafCounter::new(3, 4).encode(),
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
        StoredHeader::from(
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
        )
        .encode()
        .unwrap(),
        draining
    );
    // ChildEntry: `i8` centroid code (LE `f32` scale, LE `u32` exact squared
    // code norm, codes) + BE f64 dispersion; no child PK, no dimension prefix.
    assert_eq!(
        ChildEntry::new([2.0_f32])
            .encode(&manifest)
            .expect("encode"),
        b"\x08\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    // Unassigned value tag 0x11 is rejected fail-closed.
    assert_corrupt(ChildEntry::decode(
        &manifest,
        b"\x11\x04\x02\x81\x3c\x01\x3f\x00\x00\x7f\x00\x00\x00\x00\x00\x00\x00\x00",
    ));

    // LeafEntry: no embedded Record ID, 0 field bytes on pure-vector indexes, 36B RaBitQ sign code at dim=1.
    let mut leaf = vec![0x09];
    leaf.extend_from_slice(&ZERO_CODE);
    assert_eq!(
        LeafEntry::new(Vec::<Value>::new(), Bytes::from_static(&ZERO_CODE))
            .encode(&manifest)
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
    let tk_leaf = LeafEntry::new(Vec::<Value>::new(), Bytes::from_static(&ZERO_CODE));
    let tk_bytes = tk_leaf.encode(&tk_only).expect("encode tk-only leaf");
    assert_eq!(tk_bytes, leaf);
    assert_eq!(LeafEntry::decode(&tk_only, &tk_bytes).unwrap(), tk_leaf);
}

#[test]
fn every_value_family_round_trips() {
    let manifest = rich_manifest();
    let alloc = IndexIdAllocator::new(u64::MAX);
    assert_eq!(IndexIdAllocator::decode(alloc.encode()).unwrap(), alloc);

    let name = IndexNameEntry::new(id(u64::MAX));
    assert_eq!(IndexNameEntry::decode(name.encode()).unwrap(), name);

    assert_eq!(
        IndexManifest::decode_for_id(manifest.logical_index_id(), manifest.encode().unwrap())
            .unwrap(),
        manifest
    );

    let tree_key = TreeKey::encode(
        &[DataType::String],
        &[Value::string("tenant-a").expect("valid String")],
    )
    .expect("valid Tree Key");

    let tm = TreeManifest::new(tid(42), pk(1_024));
    assert_eq!(TreeManifest::decode(&manifest, tm.encode()).unwrap(), tm);

    let tr = TreeReverse::new(tree_key);
    assert_eq!(
        TreeReverse::decode(&manifest, tr.encode(&manifest).unwrap()).unwrap(),
        tr
    );

    let rec = VectorRecord::new(
        vec![1.0_f32, -2.0],
        vec![
            Value::string("tenant-a").expect("valid String"),
            Value::f64(1.5).expect("finite"),
        ],
    );
    assert_eq!(
        VectorRecord::decode(&manifest, rec.encode(&manifest).unwrap()).unwrap(),
        rec
    );

    let payload = OpaquePayload::new(Bytes::new()).expect("valid empty payload");
    assert_eq!(
        OpaquePayload::decode(payload.encode().unwrap()).unwrap(),
        payload
    );

    let loc = RecordLocation::new(tid(42), pk(9));
    assert_eq!(
        RecordLocation::decode(&manifest, loc.encode()).unwrap(),
        loc
    );

    let hdr = StoredHeader::from(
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
    );
    assert_eq!(
        StoredHeader::decode_for_partition(pk(2), hdr.encode().unwrap()).unwrap(),
        hdr
    );

    let ctr = LeafCounter::new(7, 11);
    assert_eq!(LeafCounter::decode(ctr.encode()).unwrap(), ctr);

    let ka = KeyAllocator::new(65_537).expect("nonzero");
    assert_eq!(KeyAllocator::decode(ka.encode()).unwrap(), ka);

    let ce = ChildEntry::new(vec![0.25_f32, -0.25]);
    assert_eq!(
        ChildEntry::decode(&manifest, ce.encode(&manifest).unwrap()).unwrap(),
        ce
    );

    let le = LeafEntry::new(vec![Value::Null], Bytes::from_static(&ZERO_CODE));
    assert_eq!(
        LeafEntry::decode(&manifest, le.encode(&manifest).unwrap()).unwrap(),
        le
    );
}

#[test]
fn every_value_family_rejects_malformed_framing() {
    let manifest = minimal_manifest();
    assert_malformed_framing(IndexIdAllocator::new(1).encode(), |b| {
        IndexIdAllocator::decode(b)
    });
    assert_malformed_framing(IndexNameEntry::new(id(1)).encode(), |b| {
        IndexNameEntry::decode(b)
    });
    assert_malformed_framing(manifest.encode().unwrap(), |b| {
        IndexManifest::decode_for_id(id(1), b)
    });
    assert_malformed_framing(BuildState::reserved().encode().unwrap(), |b| {
        BuildState::decode(b)
    });
    assert_malformed_framing(KeyAllocator::INITIAL.encode(), |b| KeyAllocator::decode(b));
    assert_malformed_framing(UnitAttempt::FIRST.encode(), |b| UnitAttempt::decode(b));

    assert_malformed_framing(TreeManifest::new(TreeId::INITIAL, pk(2)).encode(), |b| {
        TreeManifest::decode(&manifest, b)
    });
    assert_malformed_framing(
        TreeReverse::new(TreeKey::encode(&[], &[]).expect("empty Tree Key"))
            .encode(&manifest)
            .unwrap(),
        |b| TreeReverse::decode(&manifest, b),
    );
    assert_malformed_framing(
        VectorRecord::new(vec![1.0_f32], Vec::<Value>::new())
            .encode(&manifest)
            .unwrap(),
        |b| VectorRecord::decode(&manifest, b),
    );
    assert_malformed_framing(
        OpaquePayload::new(Bytes::from_static(b"x"))
            .expect("valid payload")
            .encode()
            .unwrap(),
        |b| OpaquePayload::decode(b),
    );
    assert_malformed_framing(RecordLocation::new(TreeId::INITIAL, pk(1)).encode(), |b| {
        RecordLocation::decode(&manifest, b)
    });
    assert_malformed_framing(
        StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
        )
        .encode()
        .unwrap(),
        |b| StoredHeader::decode_for_partition(pk(1), b),
    );
    assert_malformed_framing(
        StoredHeader::from(
            PartitionHeader::new(
                1,
                2,
                3,
                Some(pk(1)),
                PartitionTransition::ReceivingSplit { source: pk(4) },
            )
            .expect("valid ReceivingSplit Header"),
        )
        .encode()
        .unwrap(),
        |b| StoredHeader::decode_for_partition(pk(2), b),
    );
    assert_malformed_framing(
        StoredHeader::from(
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
        )
        .encode()
        .unwrap(),
        |b| StoredHeader::decode_for_partition(pk(2), b),
    );
    assert_malformed_framing(LeafCounter::new(0, 0).encode(), |b| LeafCounter::decode(b));
    assert_malformed_framing(KeyAllocator::new(2).expect("nonzero").encode(), |b| {
        KeyAllocator::decode(b)
    });
    assert_malformed_framing(
        ChildEntry::new(vec![0.0_f32]).encode(&manifest).unwrap(),
        |b| ChildEntry::decode(&manifest, b),
    );
    assert_malformed_framing(
        ChildDelta::new(vec![pk(2)], Vec::new())
            .expect("delta")
            .encode(&manifest)
            .unwrap(),
        |b| ChildDelta::decode(&manifest, b),
    );
    assert_malformed_framing(
        LeafCenterValue::new(
            crate::search::rabitq::LeafCenter::quantize(&[0.0_f32]).expect("center"),
        )
        .encode(&manifest)
        .unwrap(),
        |b| LeafCenterValue::decode(&manifest, b),
    );
    assert_malformed_framing(
        LeafEntry::new(Vec::<Value>::new(), Bytes::from_static(&ZERO_CODE))
            .encode(&manifest)
            .unwrap(),
        |b| LeafEntry::decode(&manifest, b),
    );
}

#[test]
fn unsupported_manifest_formats_fail_closed() {
    let manifest = minimal_manifest();
    for format in [0_u16, 2, 3, 4, u16::MAX] {
        let mut bytes = manifest.encode().unwrap();
        bytes[1..3].copy_from_slice(&format.to_be_bytes());
        assert_eq!(
            IndexManifest::decode_for_id(id(1), &bytes)
                .expect_err("unsupported persistent format")
                .kind(),
            ErrorKind::UnsupportedFormat
        );
    }
}

#[test]
fn key_identity_and_parent_hint_invariants_fail_closed() {
    let manifest = minimal_manifest();
    let bytes = manifest.encode().unwrap();
    assert_corrupt(IndexManifest::decode_for_id(id(2), &bytes));

    // Any PartitionKey may be a Ready root (parent_hint == None); non-root headers must not
    // reference themselves, and roots (parent_hint == None) must always be Ready.
    let non_root_at_pk1 = StoredHeader::from(
        PartitionHeader::new(1, 0, 0, Some(pk(1)), PartitionTransition::Ready)
            .expect("valid Header"),
    );
    let non_root_bytes = non_root_at_pk1.encode().unwrap();
    assert_corrupt(StoredHeader::decode_for_partition(pk(1), &non_root_bytes));

    let root_header = StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
    );
    let root_bytes = root_header.encode().unwrap();
    assert_eq!(
        StoredHeader::decode_for_partition(pk(2), &root_bytes)
            .expect("any PartitionKey may be a Ready root"),
        root_header
    );

    // Zero-Tree-Key indexes reject any non-INITIAL TreeId fail-closed.
    assert!(!manifest.allows_tree_id(tid(2)));
    let non_initial_tm = TreeManifest::new(tid(2), pk(1)).encode();
    assert_corrupt(TreeManifest::decode(&manifest, &non_initial_tm));
    let non_initial_loc = RecordLocation::new(tid(2), pk(1)).encode();
    assert_corrupt(RecordLocation::decode(&manifest, &non_initial_loc));

    let self_parent = StoredHeader::from(
        PartitionHeader::new(1, 0, 0, Some(pk(2)), PartitionTransition::Ready)
            .expect("valid Header"),
    );
    let self_parent_bytes = self_parent.encode().unwrap();
    assert_corrupt(StoredHeader::decode_for_partition(
        pk(2),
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
        let header = StoredHeader::from(
            PartitionHeader::new(1, 0, 0, parent_hint, transition).expect("valid Header"),
        );
        let bytes = header.encode().unwrap();
        assert_corrupt(StoredHeader::decode_for_partition(partition, &bytes));
    }
}

#[test]
fn manifest_rejects_malformed_identity_configuration_and_discriminants() {
    let manifest = minimal_manifest();

    let mut bytes = manifest.encode().unwrap();
    bytes[3] = 0xff;
    assert_corrupt(IndexManifest::decode_for_id(id(1), &bytes));

    let mut bytes = manifest.encode().unwrap();
    bytes[4..12].fill(0);
    assert_corrupt(IndexManifest::decode_for_id(id(1), &bytes));

    let mut bytes = manifest.encode().unwrap();
    bytes[12..16].fill(0);
    assert_corrupt(IndexManifest::decode_for_id(id(1), &bytes));

    let mut bytes = manifest.encode().unwrap();
    bytes[16] = 0xff;
    assert_corrupt(IndexManifest::decode_for_id(id(1), &bytes));

    // Tampering with the stored nullable discriminant (0 = false, 1 = true)
    // fails closed.
    let rich = rich_manifest();
    let bytes = rich.encode().unwrap();
    let score_offset = bytes
        .windows(b"score".len())
        .position(|window| window == b"score")
        .expect("stored score field name");
    let mut bad_nullable = bytes;
    // After "score" (5B): data_type (1B), nullable (1B).
    bad_nullable[score_offset + 5 + 1] = 2;
    assert_corrupt(IndexManifest::decode_for_id(id(7), &bad_nullable));
}

#[test]
fn dimensional_count_identity_and_size_invariants_fail_closed() {
    let manifest = minimal_manifest();

    let mut bytes = IndexNameEntry::new(id(1)).encode();
    bytes[1..9].fill(0);
    assert_corrupt(IndexNameEntry::decode(&bytes));

    // TreeManifest is 17 bytes (1B tag + 8B nonzero Tree ID + 8B nonzero root Partition Key).
    let bytes = TreeManifest::new(TreeId::INITIAL, pk(2)).encode();
    assert_eq!(bytes.len(), 17);
    let mut zero_tid = bytes.clone();
    zero_tid[1..9].fill(0);
    assert_corrupt(TreeManifest::decode(&manifest, &zero_tid));
    let mut zero_root = bytes.clone();
    zero_root[9..17].fill(0);
    assert_corrupt(TreeManifest::decode(&manifest, &zero_root));
    // Oversized payload must fail closed.
    let mut oversized_tree = bytes;
    oversized_tree.extend_from_slice(&2_u64.to_be_bytes());
    assert_corrupt(TreeManifest::decode(&manifest, &oversized_tree));

    // VectorRecord: no embedded Record ID, no u32 dimension prefix, no u16 field count;
    // LE f32 component starts directly at byte 1..5.
    let vector = VectorRecord::new(vec![0.0_f32], Vec::<Value>::new());
    let mut extra_component = vector.encode(&manifest).expect("encode");
    extra_component.splice(1..1, 0.0_f32.to_le_bytes());
    assert_corrupt(VectorRecord::decode(&manifest, &extra_component));
    for invalid in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0] {
        let mut bytes = vector.encode(&manifest).expect("encode");
        bytes[1..5].copy_from_slice(&invalid.to_bits().to_le_bytes());
        assert_corrupt(VectorRecord::decode(&manifest, &bytes));
    }
    let f16_manifest = IndexManifest::new(
        IndexLifecycle::Active,
        id(2),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_vector_precision(VectorPrecision::F16),
        [0; 32],
    )
    .expect("valid f16 manifest");
    let mut bad_precision = f16_manifest.encode().expect("encode f16 manifest");
    // `[tag 0x02][version u16][lifecycle u8][id u64][dim u32][metric u8][precision u8]`.
    assert_eq!(bad_precision[17], 0x01);
    bad_precision[17] = 0x02;
    assert_corrupt(IndexManifest::decode(&bad_precision));
    assert_eq!(
        VectorRecord::new(vec![65_520.0_f32], Vec::<Value>::new())
            .encode(&f16_manifest)
            .expect_err("f16 overflow must fail closed")
            .kind(),
        ErrorKind::InvalidArgument
    );
    for invalid_f16 in [0x8000_u16, 0x7c00, 0xfc00, 0x7c01, 0xffff] {
        let mut bytes = vec![0x04];
        bytes.extend_from_slice(&invalid_f16.to_le_bytes());
        assert_corrupt(VectorRecord::decode(&f16_manifest, &bytes));
    }
    assert_corrupt(VectorRecord::decode(&f16_manifest, b"\x04\x00"));
    assert_corrupt(VectorRecord::decode(&f16_manifest, b"\x04\x00\x00\x00"));

    let payload = OpaquePayload::new(Bytes::new()).expect("valid payload");
    let mut bytes = payload.encode().expect("encode");
    bytes[1..5].copy_from_slice(&((64 * 1_024 + 1) as u32).to_be_bytes());
    assert_corrupt(OpaquePayload::decode(&bytes));

    let bytes = RecordLocation::new(TreeId::INITIAL, pk(1)).encode();
    assert_eq!(bytes.len(), 17);
    let mut zero_loc_tid = bytes.clone();
    zero_loc_tid[1..9].fill(0);
    assert_corrupt(RecordLocation::decode(&manifest, &zero_loc_tid));
    let mut zero_loc_pk = bytes;
    zero_loc_pk[9..17].fill(0);
    assert_corrupt(RecordLocation::decode(&manifest, &zero_loc_pk));

    let header = StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("valid Header"),
    );
    let mut bytes = header.encode().unwrap();
    bytes[1..5].fill(0);
    assert_corrupt(StoredHeader::decode_for_partition(pk(1), &bytes));
    // Unknown/removed PartitionHeader state tags (3=removed Merging, 4=unknown) fail closed.
    for tag in [3_u8, 4] {
        let mut bad_state = header.encode().unwrap();
        bad_state[13] = tag;
        assert_corrupt(StoredHeader::decode_for_partition(pk(1), &bad_state));
    }

    // DrainingSplit with left == right must fail closed.
    let draining = StoredHeader::from(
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
    );
    let mut same_targets = draining.encode().unwrap();
    let left = same_targets[14..22].to_vec();
    same_targets[22..30].copy_from_slice(&left);
    assert_corrupt(StoredHeader::decode_for_partition(pk(2), &same_targets));

    // ChildEntry: no dimension prefix; the code's LE `f32` scale is at bytes
    // 1..5 and must be finite and non-negative.
    let child = ChildEntry::new(vec![0.0_f32]);
    let mut bytes = child.encode(&manifest).expect("encode");
    bytes[1..5].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
    assert_corrupt(ChildEntry::decode(&manifest, &bytes));
    bytes[1..5].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_corrupt(ChildEntry::decode(&manifest, &bytes));
    // KeyAllocator (tag 0x0e) rejects zero high-water mark fail-closed.
    assert_corrupt(KeyAllocator::decode(
        b"\x0e\x00\x00\x00\x00\x00\x00\x00\x00",
    ));

    let leaf = LeafEntry::new(Vec::<Value>::new(), Bytes::from_static(&ZERO_CODE));
    let mut bytes = leaf.encode(&manifest).expect("encode");
    bytes.pop();
    assert_corrupt(LeafEntry::decode(&manifest, &bytes));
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
        let components: Vec<_> = (0..dimension)
            .map(|index| finite[(index * 7 + dimension) % finite.len()])
            .collect();
        let centroid = PartitionCentroid::new(&components).expect("finite components");
        let value = ChildEntry::from_centroid(centroid.clone());
        let bytes = value.encode(&manifest).expect("encode");
        // Tag, `8 + dimension` code bytes, and the `f64` dispersion.
        assert_eq!(bytes.len(), 1 + 8 + dimension + 8);
        let decoded = ChildEntry::decode(&manifest, &bytes).expect("decode canonical code");
        assert!(*decoded.model() == centroid);

        // Negative zero scale, a forbidden `-128` code, and a code that no
        // longer matches the stored squared norm all fail closed.
        let mut negative_scale = bytes.clone();
        negative_scale[1..5].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        assert_corrupt(ChildEntry::decode(&manifest, &negative_scale));
        for component in [0, dimension / 2, dimension - 1] {
            let offset = 1 + 8 + component;
            let mut forbidden = bytes.clone();
            forbidden[offset] = 0x80;
            assert_corrupt(ChildEntry::decode(&manifest, &forbidden));
            let mut wrong_norm = bytes.clone();
            wrong_norm[offset] = if wrong_norm[offset] == 1 { 2 } else { 1 };
            assert_corrupt(ChildEntry::decode(&manifest, &wrong_norm));
        }
    }
}

#[test]
fn schema_invariants_fail_closed() {
    let manifest = rich_manifest();

    let record = VectorRecord::new(
        vec![1.0_f32, 2.0],
        vec![
            Value::string("tenant-a").expect("valid String"),
            Value::f64(1.0).expect("finite"),
        ],
    );
    let mut bytes = record.encode(&manifest).expect("encode");
    // Layout: tag (1B) + two LE f32 components (8B) = 9 bytes before first typed field tag.
    bytes[9] = 0xff;
    assert_corrupt(VectorRecord::decode(&manifest, &bytes));
}

#[test]
fn reopened_manifest_reproduces_identical_index_value_bytes() {
    let manifest = rich_manifest();
    let manifest_bytes = manifest.encode().unwrap();
    let reopened = IndexManifest::decode_for_id(manifest.logical_index_id(), &manifest_bytes)
        .expect("decode Manifest");
    assert_eq!(reopened, manifest);
    let value = LeafEntry::new(
        vec![Value::f64(2.5).expect("finite")],
        Bytes::from_static(&ZERO_CODE),
    );
    assert_eq!(
        value.encode(&manifest).expect("encode in first process"),
        value.encode(&reopened).expect("encode after reopen")
    );
}

#[test]
fn building_manifest_and_reserved_build_state_have_canonical_bytes() {
    let building = minimal_manifest().with_lifecycle(IndexLifecycle::Building);
    let bytes = building.encode().unwrap();
    assert_eq!(&bytes[..4], &[2, 0, 1, 1]);
    assert_eq!(
        IndexManifest::decode_for_id(id(1), &bytes).unwrap(),
        building
    );

    let value = BuildState::reserved();
    let bytes = value.encode().unwrap();
    let mut expected = vec![0x0b];
    expected.extend_from_slice(&0_u64.to_be_bytes()); // epoch = 0 (reserved)
    expected.extend_from_slice(&0_u64.to_be_bytes()); // map_epoch = 0 (reserved)
    expected.extend_from_slice(&[0_u8; 32]); // shard_map = zero
    expected.extend_from_slice(&0_u32.to_be_bytes()); // units = 0
    expected.extend_from_slice(&0_u64.to_be_bytes()); // total_items = 0
    assert_eq!(bytes.as_slice(), expected.as_slice());
    assert_eq!(BuildState::decode(&bytes).unwrap(), value);
    // Reserved state (epoch = 0) keeps zero map_epoch, Shard Map digest, unit count, and total_items.
    for offset in [1 + 8 + 7, 1 + 16, 1 + 48 + 3, 1 + 52 + 7] {
        let mut reserved_claimed = bytes.to_vec();
        reserved_claimed[offset] = 1;
        assert_corrupt(BuildState::decode(&reserved_claimed));
    }
}

#[test]
fn claimed_build_state_and_unit_attempt_golden_and_malformed_values() {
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
    let svalue = BuildState::decode(&s_golden).unwrap();
    assert_eq!(svalue.encode().unwrap(), s_golden);
    // Claimed empty build (`units == 0 && total_items == 0`) is valid.
    let mut empty_claimed = s_golden.clone();
    empty_claimed[units_offset..units_offset + 4].fill(0);
    empty_claimed[total_items_offset..total_items_offset + 8].fill(0);
    let empty_val = BuildState::decode(&empty_claimed).unwrap();
    assert_eq!(empty_val.encode().unwrap(), empty_claimed);
    let mut zero_epoch_claimed = s_golden.clone();
    zero_epoch_claimed[epoch_offset..epoch_offset + 8].fill(0);
    assert_corrupt(BuildState::decode(&zero_epoch_claimed));
    let mut zero_map_epoch = s_golden.clone();
    zero_map_epoch[map_epoch_offset..map_epoch_offset + 8].fill(0);
    assert_corrupt(BuildState::decode(&zero_map_epoch));
    let mut inverted_map_epoch = s_golden.clone();
    inverted_map_epoch[map_epoch_offset..map_epoch_offset + 8]
        .copy_from_slice(&4_u64.to_be_bytes());
    assert_corrupt(BuildState::decode(&inverted_map_epoch));
    let mut zero_plan_claimed = s_golden.clone();
    zero_plan_claimed[plan_offset..plan_offset + 32].fill(0);
    assert_corrupt(BuildState::decode(&zero_plan_claimed));
    // Non-empty build with fewer than 2 units (`0` or `1`) or empty build with nonzero units fails closed.
    for bad_units in [0_u32, 1_u32] {
        let mut bad = s_golden.clone();
        bad[units_offset..units_offset + 4].copy_from_slice(&bad_units.to_be_bytes());
        assert_corrupt(BuildState::decode(&bad));
    }
    let mut empty_with_units = s_golden;
    empty_with_units[total_items_offset..total_items_offset + 8].fill(0);
    assert_corrupt(BuildState::decode(&empty_with_units));

    // UnitAttempt: tag 0x10 + 8B nonzero attempt counter.
    let uval = UnitAttempt::new(7).unwrap();
    let u_golden = b"\x10\x00\x00\x00\x00\x00\x00\x00\x07";
    assert_eq!(uval.encode(), u_golden);
    assert_eq!(UnitAttempt::decode(u_golden).unwrap(), uval);
    assert_eq!(
        UnitAttempt::new(0).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_corrupt(UnitAttempt::decode(b"\x10\x00\x00\x00\x00\x00\x00\x00\x00"));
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
    let encoded_hdr = StoredHeader::from(valid_internal).encode().unwrap();
    // Layout: [0x07][level:4][parent_hint:8][state:1][count:4][cache_epoch:8][digest:16] = 42 bytes
    assert_eq!(encoded_hdr.len(), 42);
    assert_eq!(
        StoredHeader::decode_for_partition(pk(2), &encoded_hdr).unwrap(),
        StoredHeader::Internal(valid_internal)
    );
    // Tampering entry_count to 0 with non-zero digest fails closed.
    let mut bad_empty = encoded_hdr;
    bad_empty[14..18].copy_from_slice(&0_u32.to_be_bytes());
    assert_corrupt(StoredHeader::decode_for_partition(pk(2), &bad_empty));
    assert_corrupt(StoredHeader::decode(&bad_empty));
    // Unassigned value tags (0x12, 0x13) fail closed on decode.
    for unassigned_tag in [0x12_u8, 0x13_u8] {
        assert_corrupt(StoredHeader::decode_for_partition(
            pk(2),
            [unassigned_tag, 0, 0, 0, 0],
        ));
    }
}

#[test]
fn routing_dispersion_roundtrips_and_rejects_noncanonical_values() {
    let manifest = minimal_manifest();
    for sigma in [0.0, 0.5, 1.0] {
        let model = PartitionCentroid::with_dispersion(&[0.0], sigma).unwrap();
        let value = ChildEntry::from_centroid(model);
        let encoded = value.encode(&manifest).unwrap();
        assert_eq!(
            &encoded[encoded.len() - 8..],
            &sigma.to_bits().to_be_bytes()
        );
        assert_eq!(ChildEntry::decode(&manifest, &encoded).unwrap(), value);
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
            assert_corrupt(ChildEntry::decode(&manifest, &bad));
        }
        assert_corrupt(ChildEntry::decode(&manifest, &encoded[..encoded.len() - 1]));
    }
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(PartitionCentroid::with_dispersion(&[0.0], bad).is_err());
    }
}

#[test]
fn leaf_counter_commutative_deltas_match_checked_arithmetic() {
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
        let encoded = start.encode();
        let summed = crate::storage::backend::add_le(Some(&encoded), &delta.operand());
        assert_eq!(
            LeafCounter::decode(summed).expect("canonical sum"),
            start.apply(delta).expect("checked delta")
        );
    }
}

#[test]
fn maintenance_hint_value_is_empty_and_rejects_non_empty_bytes() {
    assert!(
        MAINTENANCE_HINT_VALUE.is_empty(),
        "MaintenanceHint must encode as 0 bytes"
    );
    validate_maintenance_hint(MAINTENANCE_HINT_VALUE).expect("decode empty hint");

    // Any non-empty payload fails closed as Corruption.
    for malformed in [b"\x00".as_slice(), b"\x01", b"\x15", b"hint"] {
        assert_corrupt(validate_maintenance_hint(malformed));
    }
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
    for dispersion in [0.0, 0.25] {
        let model =
            PartitionCentroid::with_dispersion(&[1.0, 2.0], dispersion).expect("valid centroid");
        let raw = ChildEntry::from_centroid(model.clone())
            .encode(&manifest)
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

    // Key-only ChildDelta golden: tag 0x0c, mode 0x00, added=[pk(10)], removed=[pk(2)].
    let key_only = ChildDelta::new(vec![pk(10)], vec![pk(2)]).expect("key-only delta");
    assert!(!key_only.is_inline());
    assert!(key_only.added_centroids().is_none());
    let encoded_key_only = key_only.encode(&manifest).expect("encode key-only delta");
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
        ChildDelta::decode(&manifest, &encoded_key_only).expect("decode key-only"),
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

    let encoded_inline = inline.encode(&manifest).expect("encode inline delta");
    assert_eq!(
        Some(encoded_inline.len()),
        ChildDelta::inline_encoded_len(2, 1, 2, crate::search::rabitq::CentroidFormat::I8)
    );
    assert_eq!(encoded_inline[0], 0x0c);
    assert_eq!(encoded_inline[1], 0x01);
    // Inline centroid bytes match standalone ChildEntry body bytes (after 0x08 tag).
    let raw_c1 = ChildEntry::from_centroid(c1.clone())
        .encode(&manifest)
        .expect("c1 entry");
    let raw_c2 = ChildEntry::from_centroid(c2.clone())
        .encode(&manifest)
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
        ChildDelta::decode(&manifest, &encoded_inline).expect("decode inline"),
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
        delta_1d
            .encode(&manifest)
            .expect_err("dimension mismatch on encode")
            .kind(),
        ErrorKind::InvalidArgument
    );

    // Malformed wire inputs fail closed as Corruption (both U4 mode at D <= 256
    // and unknown modes).
    for mode in [0x02, 0x03] {
        let mut bad_mode = encoded_key_only.clone();
        bad_mode[1] = mode;
        assert_corrupt(ChildDelta::decode(&manifest, &bad_mode));
    }

    // Noncanonical mode 0x01 with added_len == 0 fails closed.
    let empty_inline_wire: [u8; 18] = [0x0c, 0x01, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2];
    assert_corrupt(ChildDelta::decode(&manifest, empty_inline_wire));

    // Forged huge added_len fails closed without attempting huge allocation.
    let forged_count: [u8; 10] = [0x0c, 0x01, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
    assert_corrupt(ChildDelta::decode(&manifest, forged_count));

    // Truncated inline payload and trailing byte fail closed.
    assert_corrupt(ChildDelta::decode(
        &manifest,
        &encoded_inline[..encoded_inline.len() - 1],
    ));
    let mut trailing = encoded_inline.clone();
    trailing.push(0);
    assert_corrupt(ChildDelta::decode(&manifest, &trailing));

    // Noncanonical -0.0 dispersion inside inline centroid fails closed.
    let mut neg_zero = encoded_inline.clone();
    let disp_offset = 6 + 8 + (raw_c1.len() - 1) - 8;
    neg_zero[disp_offset..disp_offset + 8].copy_from_slice(&(-0.0_f64).to_bits().to_be_bytes());
    assert_corrupt(ChildDelta::decode(&manifest, &neg_zero));

    // Unsorted added keys in inline payload fail closed.
    let mut swapped_keys = encoded_inline.clone();
    swapped_keys[6..14].copy_from_slice(&11_u64.to_be_bytes());
    let second_key_offset = 6 + 8 + (raw_c1.len() - 1);
    swapped_keys[second_key_offset..second_key_offset + 8].copy_from_slice(&10_u64.to_be_bytes());
    assert_corrupt(ChildDelta::decode(&manifest, &swapped_keys));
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
        limit: Option<u64>,
        centroid: PartitionCentroid,
    }

    impl Iterator for BogusHintIter {
        type Item = (PartitionKey, PartitionCentroid);

        fn next(&mut self) -> Option<Self::Item> {
            if self.limit.is_some_and(|max| self.next >= max) {
                return None;
            }
            self.next += 1;
            Some((pk(self.next), self.centroid.clone()))
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, self.limit.map(|_| usize::MAX))
        }
    }

    let centroid = PartitionCentroid::new(&vec![1.0_f32; 512]).expect("512d centroid");
    let err = ChildDelta::new_inline(
        BogusHintIter {
            next: 0,
            limit: None,
            centroid: centroid.clone(),
        },
        Vec::new(),
    )
    .expect_err("unbounded iterator must reject before OOM");
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);

    let delta = ChildDelta::new_inline(
        BogusHintIter {
            next: 0,
            limit: Some(1),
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
        let vec_a: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) / 20.0).collect();
        let vec_b: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) / 15.0).collect();

        let u4_a = PartitionCentroid::with_dispersion_for_level(&vec_a, 0.25, 2).expect("u4 a");
        let u4_b = PartitionCentroid::with_dispersion_for_level(&vec_b, 0.0, 2).expect("u4 b");
        let i8_a = PartitionCentroid::with_dispersion_for_level(&vec_a, 0.0, 3).expect("i8 a");
        assert_eq!(u4_a.format(), CentroidFormat::U4);
        assert_eq!(i8_a.format(), CentroidFormat::I8);

        // ChildEntry roundtrips unambiguously by length for both U4 and I8.
        let raw_u4 = ChildEntry::from_centroid(u4_a.clone())
            .encode(&manifest)
            .expect("encode u4 child");
        let raw_i8 = ChildEntry::from_centroid(i8_a.clone())
            .encode(&manifest)
            .expect("encode i8 child");
        assert_eq!(raw_u4.len(), 1 + 8 + dim.div_ceil(2) + 8);
        assert_eq!(raw_i8.len(), 1 + 8 + dim + 8);
        assert_eq!(
            ChildEntry::decode(&manifest, &raw_u4).expect("decode u4 child"),
            ChildEntry::from_centroid(u4_a.clone())
        );
        assert_eq!(
            ChildEntry::decode(&manifest, &raw_i8).expect("decode i8 child"),
            ChildEntry::from_centroid(i8_a.clone())
        );

        // ChildDelta inline mode 0x02 roundtrips U4 and rejects mixed I8/U4 formats.
        let u4_delta = ChildDelta::new_inline(
            vec![(pk(10), u4_a.clone()), (pk(11), u4_b.clone())],
            vec![pk(2)],
        )
        .expect("u4 delta");
        assert_eq!(u4_delta.added_format(), Some(CentroidFormat::U4));
        let encoded = u4_delta.encode(&manifest).expect("encode u4 delta");
        assert_eq!(encoded[0], 0x0c);
        assert_eq!(encoded[1], 0x02);
        assert_eq!(
            Some(encoded.len()),
            ChildDelta::inline_encoded_len(2, 1, dim, CentroidFormat::U4)
        );
        assert_eq!(
            ChildDelta::decode(&manifest, &encoded).expect("decode u4 delta"),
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
    let wire_u4_256: [u8; 18] = [0x0c, 0x02, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2];
    assert_corrupt(ChildDelta::decode(&manifest_256, wire_u4_256));

    // At 768D, U4 inline ChildDelta fits roughly 2x more children under CHILD_DELTA_INLINE_MAX_BYTES.
    let i8_entry = ChildDelta::inline_encoded_len(1, 0, 768, CentroidFormat::I8).unwrap()
        - EMPTY_CHILD_DELTA_ENCODED_LEN;
    let u4_entry = ChildDelta::inline_encoded_len(1, 0, 768, CentroidFormat::U4).unwrap()
        - EMPTY_CHILD_DELTA_ENCODED_LEN;
    assert_eq!(i8_entry, 8 + 8 + 768 + 8);
    assert_eq!(u4_entry, 8 + 8 + 384 + 8);
    assert!(u4_entry * 2 < i8_entry + 64);
}
