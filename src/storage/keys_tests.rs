//! Canonical logical-key codec contract tests.
//!
//! Golden vectors pin the canonical byte layout for every key family and edge
//! value; property tests cover ordering, round trips, and fail-closed decoding.

use std::cmp::Ordering;

use crate::api::{DataType, ErrorKind, IndexName, Value};
use crate::storage::keys::{
    MAX_RECORD_ID_BYTES, MAX_STRING_BYTES, MAX_TREE_KEY_BYTES, TreeKey, VerifyKey, build_state_key,
    child_delta_key, child_entry_key, decode_for_verify, header_key, index_id_allocator_key,
    index_range, key_allocator_key, leaf_center_key, leaf_counter_key, leaf_counter_precedes,
    leaf_counter_range, leaf_entry_key, location_key, maintenance_hint_bucket,
    maintenance_hint_bucket_range, maintenance_hint_key, maintenance_hint_range, manifest_key,
    name_directory_key, partition_range, payload_key, record_key, tree_manifest_key,
    tree_partition_range, tree_reverse_key, unit_attempt_key,
};
use crate::storage::test_support::{id, pk, tid};
use bytes::Bytes;

fn tk(types: &[DataType], values: &[Value]) -> Vec<u8> {
    TreeKey::encode(types, values)
        .expect("test tree key is canonical")
        .as_bytes()
        .to_vec()
}

fn is_corrupt(types: &[DataType], bytes: &[u8]) -> bool {
    matches!(decode_for_verify(types, &Bytes::copy_from_slice(bytes)), Err(error) if error.kind() == ErrorKind::Corruption)
}

// ---------------------------------------------------------------------------
// Golden vectors: namespace-level and index-level families.
// ---------------------------------------------------------------------------

#[test]
fn allocator_and_name_directory_golden_bytes() {
    assert_eq!(index_id_allocator_key(), b"\x00\x00");
    let name = IndexName::new("a").expect("valid name");
    assert_eq!(name_directory_key(&name), b"\x00\x01a");
    let nested = IndexName::new("x\x00y").expect("embedded NUL is valid UTF-8");
    assert_eq!(name_directory_key(&nested), b"\x00\x01x\x00y");
}

#[test]
fn index_level_family_golden_bytes() {
    assert_eq!(
        manifest_key(id(1)),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x00"
    );
    assert_eq!(
        record_key(id(1), &Bytes::from_static(b"r")).expect("valid id"),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x01r\x00\x00\x00"
    );
    assert_eq!(
        location_key(id(1), &Bytes::from_static(b"r")).expect("valid id"),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x01r\x00\x00\x01"
    );
    assert_eq!(
        payload_key(id(1), &Bytes::from_static(b"r")).expect("valid id"),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x01r\x00\x00\x02"
    );

    let empty = TreeKey::encode(&[], &[]).expect("empty tree key");
    assert_eq!(
        tree_manifest_key(id(1), &empty),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03"
    );
}

#[test]
fn record_group_golden_bytes_escape_embedded_nul() {
    let record_id = Bytes::from_static(b"a\0b");
    assert_eq!(
        record_key(id(1), &record_id).expect("valid id"),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x01a\x00\xffb\x00\x00\x00"
    );
    assert_eq!(
        decode_for_verify(
            &[],
            &Bytes::from(record_key(id(1), &record_id).expect("valid id"))
        )
        .expect("decode"),
        VerifyKey::Record {
            index: id(1),
            id: record_id,
        }
    );
}

#[test]
fn record_values_are_adjacent_and_ordered_by_record_id() {
    let index = id(1);
    let record_ids = [
        Bytes::from_static(b"a"),
        Bytes::from_static(b"a\0"),
        Bytes::from_static(b"b"),
    ];
    let keys: Vec<Vec<u8>> = record_ids
        .iter()
        .flat_map(|record_id| {
            [
                record_key(index, record_id).expect("valid id"),
                location_key(index, record_id).expect("valid id"),
                payload_key(index, record_id).expect("valid id"),
            ]
        })
        .collect();

    assert!(keys.is_sorted());

    for (record_id, group) in record_ids.iter().zip(keys.as_chunks::<3>().0.iter()) {
        assert!(matches!(
            decode_for_verify(&[], &Bytes::copy_from_slice(&group[0])).expect("decode Record"),
            VerifyKey::Record { id, .. } if id == *record_id
        ));
        assert!(matches!(
            decode_for_verify(&[], &Bytes::copy_from_slice(&group[1])).expect("decode Location"),
            VerifyKey::Location { id, .. } if id == *record_id
        ));
        assert!(matches!(
            decode_for_verify(&[], &Bytes::copy_from_slice(&group[2])).expect("decode Payload"),
            VerifyKey::Payload { id, .. } if id == *record_id
        ));
    }
}

#[test]
fn partition_family_golden_bytes() {
    let types = [DataType::String];
    let tree_key = TreeKey::encode(&types, &[Value::string("a").expect("short string")])
        .expect("canonical tree key");
    let tree_id = tid(0x0102);
    let tree_id_bytes = b"\x00\x00\x00\x00\x00\x00\x01\x02";
    let partition = b"\x00\x00\x00\x00\x00\x00\x00\x01";
    let expected = |suffix: &[u8]| {
        let mut key = b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x05".to_vec();
        key.extend_from_slice(tree_id_bytes);
        key.extend_from_slice(partition);
        key.extend_from_slice(suffix);
        key
    };

    // TreeReverse occupies its own family `0x04 / [tree_id]` (18 bytes),
    // sorting strictly after TreeManifest (`0x03`) and before Partition (`0x05`).
    let mut expected_reverse = b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x04".to_vec();
    expected_reverse.extend_from_slice(tree_id_bytes);
    let reverse = tree_reverse_key(id(1), tree_id);
    assert_eq!(reverse, expected_reverse);
    assert_eq!(
        decode_for_verify(&types, &Bytes::from(reverse.clone())).expect("decode tree reverse"),
        VerifyKey::TreeReverse {
            index: id(1),
            tree_id,
        }
    );
    assert!(is_corrupt(&types, &[reverse.as_slice(), &[0x00]].concat()));
    assert!(tree_manifest_key(id(1), &tree_key) < reverse);
    assert!(reverse < header_key(id(1), tree_id, pk(1)));
    let tree_range = tree_partition_range(id(1), tree_id);
    assert!(reverse.as_slice() < tree_range.start());
    assert!(
        tree_range.start() <= header_key(id(1), tree_id, pk(1)).as_slice()
            && header_key(id(1), tree_id, pk(1)).as_slice() < tree_range.end()
    );

    assert_eq!(header_key(id(1), tree_id, pk(1)), expected(&[0x00]));
    // Leaf Counters form their own dense family `0x02` outside partition bodies.
    let mut counter = b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02".to_vec();
    counter.extend_from_slice(tree_id_bytes);
    counter.extend_from_slice(partition);
    assert_eq!(leaf_counter_key(id(1), tree_id, pk(1)), counter);
    assert_eq!(
        decode_for_verify(
            &types,
            &Bytes::from(leaf_counter_key(id(1), tree_id, pk(1)))
        )
        .expect("decode leaf counter"),
        VerifyKey::LeafCounter {
            index: id(1),
            tree_id,
            partition: pk(1),
        }
    );
    assert!(is_corrupt(&types, &[counter.as_slice(), &[0x00]].concat()));
    assert_eq!(leaf_center_key(id(1), tree_id, pk(1)), expected(&[0x01]));
    // A trailing byte after a fixed subkind is not a key.
    assert!(is_corrupt(&types, &expected(&[0x01, 0x00])));
    assert_eq!(
        leaf_entry_key(id(1), tree_id, pk(1), &Bytes::from_static(b"x")).expect("valid id"),
        expected(&[0x02, b'x'])
    );
    assert_eq!(
        child_entry_key(id(1), tree_id, pk(1), pk(2)),
        expected(&[0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02])
    );
    // Unassigned partition subkinds >= 0x05 fail closed.
    assert!(is_corrupt(&types, &expected(&[0x05])));
    assert!(is_corrupt(&types, &expected(&[0x08])));
    assert!(is_corrupt(&types, &expected(&[0x09])));
    let range = partition_range(id(1), tree_id, pk(1));
    assert!(reverse.as_slice() < range.start());
    assert!(range.start() <= header_key(id(1), tree_id, pk(1)).as_slice());
    assert!(counter.as_slice() < range.start());
    let counters = leaf_counter_range(id(1));
    assert!(counters.start() <= counter.as_slice() && counter.as_slice() < counters.end());

    // A counter merges into the partition walk at or before its own partition.
    let header = |partition| header_key(id(1), tree_id, pk(partition));
    let leaf_counter = |partition| leaf_counter_key(id(1), tree_id, pk(partition));
    assert!(!leaf_counter_precedes(&leaf_counter(1), &reverse));
    assert!(leaf_counter_precedes(&leaf_counter(1), &header(1)));
    assert!(leaf_counter_precedes(&leaf_counter(1), &header(2)));
    assert!(!leaf_counter_precedes(&leaf_counter(2), &header(1)));
    assert!(!leaf_counter_precedes(
        &leaf_counter(1),
        &tree_manifest_key(id(1), &tree_key)
    ));
    assert!(leaf_counter_precedes(
        &leaf_counter(1),
        &maintenance_hint_key(id(1), tree_id, pk(1))
    ));
}

// ---------------------------------------------------------------------------
// Golden vectors: Tree Key scalar encodings and edge values.
// ---------------------------------------------------------------------------

#[test]
fn tree_key_bool_golden_bytes() {
    assert_eq!(tk(&[DataType::Bool], &[Value::Bool(false)]), b"\x00");
    assert_eq!(tk(&[DataType::Bool], &[Value::Bool(true)]), b"\x01");
}

#[test]
fn tree_key_i64_golden_bytes() {
    assert_eq!(
        tk(&[DataType::I64], &[Value::I64(i64::MIN)]),
        b"\x00\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::I64], &[Value::I64(-1)]),
        b"\x7f\xff\xff\xff\xff\xff\xff\xff"
    );
    assert_eq!(
        tk(&[DataType::I64], &[Value::I64(0)]),
        b"\x80\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::I64], &[Value::I64(1)]),
        b"\x80\x00\x00\x00\x00\x00\x00\x01"
    );
    assert_eq!(
        tk(&[DataType::I64], &[Value::I64(i64::MAX)]),
        b"\xff\xff\xff\xff\xff\xff\xff\xff"
    );
}

#[test]
fn tree_key_f64_golden_bytes() {
    assert_eq!(
        tk(&[DataType::F64], &[Value::F64(f64::MIN)]),
        b"\x00\x10\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::F64], &[Value::F64(-1.0)]),
        b"\x40\x0f\xff\xff\xff\xff\xff\xff"
    );
    assert_eq!(
        tk(&[DataType::F64], &[Value::F64(0.0)]),
        b"\x80\x00\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::F64], &[Value::F64(1.0)]),
        b"\xbf\xf0\x00\x00\x00\x00\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::F64], &[Value::F64(f64::MAX)]),
        b"\xff\xef\xff\xff\xff\xff\xff\xff"
    );
}

#[test]
fn tree_key_string_golden_bytes() {
    assert_eq!(
        tk(&[DataType::String], &[Value::string("").expect("empty")]),
        b"\x00\x00"
    );
    assert_eq!(
        tk(&[DataType::String], &[Value::string("a").expect("short")]),
        b"\x61\x00\x00"
    );
    assert_eq!(
        tk(
            &[DataType::String],
            &[Value::string("a\0b").expect("embedded NUL")]
        ),
        b"\x61\x00\xff\x62\x00\x00"
    );
    assert_eq!(
        tk(
            &[DataType::String],
            &[Value::string("\u{4f60}\u{597d}").expect("multibyte")]
        ),
        ["\u{4f60}\u{597d}".as_bytes(), &[0x00, 0x00]].concat()
    );
}

#[test]
fn tree_key_tuple_golden_bytes() {
    let types = [DataType::String, DataType::I64];
    let values = [Value::string("a").expect("short"), Value::I64(1)];
    assert_eq!(
        tk(&types, &values),
        b"\x61\x00\x00\x80\x00\x00\x00\x00\x00\x00\x01"
    );
}

// ---------------------------------------------------------------------------
// Ordering properties.
// ---------------------------------------------------------------------------

fn cmp_value(ty: DataType, a: &Value, b: &Value) -> Ordering {
    match (ty, a, b) {
        (DataType::Bool, Value::Bool(a), Value::Bool(b)) => a.cmp(b),
        (DataType::I64, Value::I64(a), Value::I64(b)) => a.cmp(b),
        (DataType::F64, Value::F64(a), Value::F64(b)) => a.total_cmp(b),
        (DataType::String, Value::String(a), Value::String(b)) => a.as_bytes().cmp(b.as_bytes()),
        _ => panic!("typed value mismatch"),
    }
}

fn typed_cmp(types: &[DataType], a: &[Value], b: &[Value]) -> Ordering {
    for (ty, (a, b)) in types.iter().zip(a.iter().zip(b)) {
        let order = cmp_value(*ty, a, b);
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

#[test]
fn tree_key_byte_order_matches_typed_order() {
    let cases: &[(&[DataType], Vec<Vec<Value>>)] = &[
        (
            &[DataType::Bool],
            vec![vec![Value::Bool(false)], vec![Value::Bool(true)]],
        ),
        (
            &[DataType::I64],
            vec![
                vec![Value::I64(i64::MIN)],
                vec![Value::I64(-1)],
                vec![Value::I64(0)],
                vec![Value::I64(1)],
                vec![Value::I64(i64::MAX)],
            ],
        ),
        (
            &[DataType::F64],
            vec![
                vec![Value::F64(f64::MIN)],
                vec![Value::F64(-1.5)],
                vec![Value::F64(-0.5)],
                vec![Value::F64(0.0)],
                vec![Value::F64(0.5)],
                vec![Value::F64(f64::MAX)],
            ],
        ),
        (
            &[DataType::String],
            vec![
                vec![Value::string("").expect("empty")],
                vec![Value::string("a").expect("short")],
                vec![Value::string("a\0").expect("nul")],
                vec![Value::string("a\0b").expect("nul")],
                vec![Value::string("ab").expect("short")],
                vec![Value::string("b").expect("short")],
            ],
        ),
        (
            &[DataType::String, DataType::I64],
            vec![
                vec![Value::string("a").expect("short"), Value::I64(-1)],
                vec![Value::string("a").expect("short"), Value::I64(0)],
                vec![Value::string("a").expect("short"), Value::I64(1)],
                vec![Value::string("b").expect("short"), Value::I64(i64::MIN)],
                vec![Value::string("b").expect("short"), Value::I64(0)],
            ],
        ),
    ];

    for (types, tuples) in cases {
        let mut by_typed = tuples.clone();
        by_typed.sort_by(|a, b| typed_cmp(types, a, b));
        let mut by_bytes = tuples.clone();
        by_bytes.sort_by_key(|a| tk(types, a));
        assert_eq!(by_typed, by_bytes, "types {types:?}");
    }
}

// ---------------------------------------------------------------------------
// Round trips.
// ---------------------------------------------------------------------------

#[test]
fn every_index_key_family_round_trips() {
    let types = [DataType::String, DataType::I64];
    let tree_key = TreeKey::encode(
        &types,
        &[Value::string("a\0b").expect("nul"), Value::I64(-3)],
    )
    .expect("canonical tree key");
    let index = id(7);
    let tree_id = tid(42);
    let partition = pk(9);

    let pairs = [
        (manifest_key(index), VerifyKey::Manifest(index)),
        (build_state_key(index), VerifyKey::BuildState(index)),
        (key_allocator_key(index), VerifyKey::KeyAllocator(index)),
        (
            record_key(index, &Bytes::from_static(b"rec")).expect("valid id"),
            VerifyKey::Record {
                index,
                id: Bytes::from_static(b"rec"),
            },
        ),
        (
            location_key(index, &Bytes::from_static(b"rec")).expect("valid id"),
            VerifyKey::Location {
                index,
                id: Bytes::from_static(b"rec"),
            },
        ),
        (
            payload_key(index, &Bytes::from_static(b"rec")).expect("valid id"),
            VerifyKey::Payload {
                index,
                id: Bytes::from_static(b"rec"),
            },
        ),
        (
            tree_manifest_key(index, &tree_key),
            VerifyKey::TreeManifest { index, tree_key },
        ),
        (
            tree_reverse_key(index, tree_id),
            VerifyKey::TreeReverse { index, tree_id },
        ),
        (
            leaf_counter_key(index, tree_id, partition),
            VerifyKey::LeafCounter {
                index,
                tree_id,
                partition,
            },
        ),
        (
            header_key(index, tree_id, partition),
            VerifyKey::Header {
                index,
                tree_id,
                partition,
            },
        ),
        (
            leaf_center_key(index, tree_id, partition),
            VerifyKey::LeafCenter {
                index,
                tree_id,
                partition,
            },
        ),
        (
            leaf_entry_key(index, tree_id, partition, &Bytes::from_static(b"leaf"))
                .expect("valid id"),
            VerifyKey::LeafEntry {
                index,
                tree_id,
                partition,
                id: Bytes::from_static(b"leaf"),
            },
        ),
        (
            child_entry_key(index, tree_id, partition, pk(10)),
            VerifyKey::ChildEntry {
                index,
                tree_id,
                partition,
                child: pk(10),
            },
        ),
        (
            child_delta_key(index, tree_id, partition, 3),
            VerifyKey::ChildDelta {
                index,
                tree_id,
                partition,
                epoch: 3,
            },
        ),
        (
            maintenance_hint_key(index, tree_id, partition),
            VerifyKey::MaintenanceHint {
                index,
                tree_id,
                partition,
            },
        ),
        (
            unit_attempt_key(index, 5),
            VerifyKey::UnitAttempt { index, unit: 5 },
        ),
    ];

    for (encoded, expected) in &pairs {
        let decoded = decode_for_verify(&types, &Bytes::from(encoded.clone())).expect("decodes");
        assert_eq!(&decoded, expected, "round trip of {expected:?}");
    }
}

#[test]
fn tree_key_values_round_trip() {
    let types = [
        DataType::Bool,
        DataType::I64,
        DataType::F64,
        DataType::String,
    ];
    let values = [
        Value::Bool(true),
        Value::I64(-42),
        Value::F64(2.5),
        Value::string("h\u{e9}llo\0world").expect("utf-8 with NUL"),
    ];
    let tree_key = TreeKey::encode(&types, &values).expect("canonical");
    assert_eq!(tree_key.values(&types).expect("decodes"), values);
}

/// Builds a Tree Key of exactly `len` encoded bytes from eight String fields
/// (each contributing its raw length plus two terminator bytes).
fn tree_key_of_len(len: usize) -> ([DataType; 8], TreeKey) {
    let types = [DataType::String; 8];
    let mut values = Vec::with_capacity(types.len());
    let mut remaining = len;
    for field in 0..types.len() {
        let raw = (remaining - 2 * (types.len() - field)).min(MAX_STRING_BYTES);
        values.push(Value::string("x".repeat(raw)).expect("within limit"));
        remaining -= raw + 2;
    }
    assert_eq!(remaining, 0, "len {len} is representable");
    let tree_key = TreeKey::encode(&types, &values).expect("canonical");
    assert_eq!(tree_key.as_bytes().len(), len);
    (types, tree_key)
}

#[test]
fn tree_manifest_and_partition_keys_round_trip_at_ceiling() {
    // Every Tree Key legal per `TreeKey::encode` round-trips through
    // `TreeManifest`, while partition-scoped keys stay fixed-size (independent
    // of Tree Key length) even with maximum-length Record IDs.
    let index = id(1);
    let tree_id = tid(7);
    let partition = pk(1);
    let short_id = Bytes::from_static(b"x");
    let long_id = Bytes::from(vec![b'y'; MAX_RECORD_ID_BYTES]);
    for len in [7927, 7928, 8175, 8176, 8183, 8184, MAX_TREE_KEY_BYTES] {
        let (types, tree_key) = tree_key_of_len(len);
        let encoded = tree_manifest_key(index, &tree_key);
        let decoded = decode_for_verify(&types, &Bytes::from(encoded))
            .unwrap_or_else(|error| panic!("tree key length {len} decodes: {error:?}"));
        assert_eq!(
            decoded,
            VerifyKey::TreeManifest { index, tree_key },
            "round trip at tree key length {len}"
        );
    }
    let partition_keys = [
        (
            tree_reverse_key(index, tree_id),
            VerifyKey::TreeReverse { index, tree_id },
        ),
        (
            leaf_counter_key(index, tree_id, partition),
            VerifyKey::LeafCounter {
                index,
                tree_id,
                partition,
            },
        ),
        (
            header_key(index, tree_id, partition),
            VerifyKey::Header {
                index,
                tree_id,
                partition,
            },
        ),
        (
            leaf_center_key(index, tree_id, partition),
            VerifyKey::LeafCenter {
                index,
                tree_id,
                partition,
            },
        ),
        (
            leaf_entry_key(index, tree_id, partition, &short_id).expect("valid id"),
            VerifyKey::LeafEntry {
                index,
                tree_id,
                partition,
                id: short_id,
            },
        ),
        (
            leaf_entry_key(index, tree_id, partition, &long_id).expect("valid id"),
            VerifyKey::LeafEntry {
                index,
                tree_id,
                partition,
                id: long_id,
            },
        ),
        (
            child_entry_key(index, tree_id, partition, pk(2)),
            VerifyKey::ChildEntry {
                index,
                tree_id,
                partition,
                child: pk(2),
            },
        ),
        (
            maintenance_hint_key(index, tree_id, partition),
            VerifyKey::MaintenanceHint {
                index,
                tree_id,
                partition,
            },
        ),
    ];
    for (encoded, expected) in &partition_keys {
        assert!(encoded.len() <= 27 + MAX_RECORD_ID_BYTES);
        let decoded = decode_for_verify(&[DataType::String; 8], &Bytes::from(encoded.clone()))
            .expect("decode");
        assert_eq!(&decoded, expected);
    }
}

// ---------------------------------------------------------------------------
// Prefix and range construction.
// ---------------------------------------------------------------------------

#[test]
fn index_and_partition_ranges_are_contiguous() {
    let one = id(1);
    let two = id(2);
    assert_eq!(index_range(one).end(), index_range(two).start());

    let tree_id = tid(5);
    let range = partition_range(id(1), tree_id, pk(1));
    assert!(range.start() < range.end());
    let contains = |key: &[u8]| key >= range.start() && key < range.end();
    let header = header_key(id(1), tree_id, pk(1));
    let leaf = leaf_entry_key(id(1), tree_id, pk(1), &Bytes::from_static(b"z")).expect("valid id");
    assert!(contains(&header));
    assert!(contains(&leaf));
}

// ---------------------------------------------------------------------------
// Fail-closed decoding.
// ---------------------------------------------------------------------------

#[test]
fn decode_rejects_every_truncation_of_every_valid_key() {
    let types = [DataType::String];
    let tree_key =
        TreeKey::encode(&types, &[Value::string("a").expect("short")]).expect("canonical");
    let index = id(1);
    let tree_id = tid(1);
    let partition = pk(1);

    let valid = [
        manifest_key(index),
        key_allocator_key(index),
        record_key(index, &Bytes::from_static(b"r")).expect("valid id"),
        location_key(index, &Bytes::from_static(b"r")).expect("valid id"),
        payload_key(index, &Bytes::from_static(b"r")).expect("valid id"),
        tree_manifest_key(index, &tree_key),
        tree_reverse_key(index, tree_id),
        leaf_counter_key(index, tree_id, partition),
        header_key(index, tree_id, partition),
        leaf_entry_key(index, tree_id, partition, &Bytes::from_static(b"x")).expect("valid id"),
        child_entry_key(index, tree_id, partition, pk(2)),
        maintenance_hint_key(index, tree_id, partition),
    ];

    for key in &valid {
        for cut in 0..key.len() {
            assert!(
                is_corrupt(&types, &key[..cut]),
                "truncation of {key:?} at {cut} must fail"
            );
        }
    }
}

#[test]
fn decode_rejects_trailing_bytes_on_fixed_terminal_keys() {
    let types = [DataType::String];
    let tree_key =
        TreeKey::encode(&types, &[Value::string("a").expect("short")]).expect("canonical");
    let index = id(1);
    let tree_id = tid(1);
    let partition = pk(1);

    let fixed = [
        manifest_key(index),
        build_state_key(index),
        key_allocator_key(index),
        tree_manifest_key(index, &tree_key),
        tree_reverse_key(index, tree_id),
        leaf_counter_key(index, tree_id, partition),
        header_key(index, tree_id, partition),
        leaf_center_key(index, tree_id, partition),
        child_entry_key(index, tree_id, partition, pk(2)),
        child_delta_key(index, tree_id, partition, 1),
        maintenance_hint_key(index, tree_id, partition),
        unit_attempt_key(index, 7),
    ];
    for key in &fixed {
        for cut in 0..key.len() {
            assert!(is_corrupt(&types, &key[..cut]));
        }
        let mut trailing = key.clone();
        trailing.push(0x00);
        assert!(
            is_corrupt(&types, &trailing),
            "trailing byte on {key:?} must fail"
        );
    }
}

#[test]
fn decode_rejects_unknown_discriminators() {
    let types: [DataType; 0] = [];
    // Unknown scope.
    assert!(is_corrupt(&types, b"\xff\x00"));
    // Unknown namespace kind.
    assert!(is_corrupt(&types, b"\x00\xff"));
    // Unknown index kind (id 1, kind 0x0a).
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x0a"
    ));
    // Unknown partition subkind (tree_id 1, pk 1, subkind 0xff).
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x05\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x01\xff"
    ));
}

#[test]
fn decode_rejects_zero_identities() {
    let types: [DataType; 0] = [];
    // Zero Logical Index ID in a manifest key.
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    ));
    // Zero Tree ID in a TreeReverse, Header, and LeafCounter key.
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x04\x00\x00\x00\x00\x00\x00\x00\x00"
    ));
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x05\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00"
    ));
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01"
    ));
    // Zero Partition Key in Partition (`0x05`) and LeafCounter (`0x02`) fails closed.
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x05\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00"
    ));
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x05\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    ));
    assert!(is_corrupt(
        &types,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00"
    ));
}

#[test]
fn decode_rejects_noncanonical_tree_key_scalars() {
    let types_f64 = [DataType::F64];
    // -0.0 encodes to 0x7f ff ff ff ff ff ff ff ff and is noncanonical.
    let neg_zero =
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03\x7f\xff\xff\xff\xff\xff\xff\xff".to_vec();
    assert!(is_corrupt(&types_f64, &neg_zero));

    // Non-finite F64 (infinity sign bit 0 -> encoded 0xff f0 00 ...).
    let infinity =
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03\xff\xf0\x00\x00\x00\x00\x00\x00".to_vec();
    assert!(is_corrupt(&types_f64, &infinity));

    // Noncanonical Bool (0x02).
    let types_bool = [DataType::Bool];
    assert!(is_corrupt(
        &types_bool,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03\x02"
    ));

    // Unterminated String field.
    let types_string = [DataType::String];
    assert!(is_corrupt(
        &types_string,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03\x61"
    ));

    // Invalid UTF-8 String field (0xff followed by terminator).
    assert!(is_corrupt(
        &types_string,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03\xff\x00\x00"
    ));
}

#[test]
fn decode_rejects_invalid_utf8_name() {
    let types: [DataType; 0] = [];
    assert!(is_corrupt(&types, b"\x00\x01\xff"));
}

#[test]
fn decode_rejects_overlong_record_id_and_name() {
    let types: [DataType; 0] = [];

    // 257-byte record id after a Record kind.
    let mut key = vec![0x01, 0x01];
    key.extend_from_slice(&1_u64.to_be_bytes());
    key.push(0x01);
    key.extend(std::iter::repeat_n(b'x', 257));
    assert!(is_corrupt(&types, &key));

    // 256-byte Index Name after the directory kind.
    let mut key = vec![0x01, 0x00, 0x01];
    key.extend(std::iter::repeat_n(b'y', 256));
    assert!(is_corrupt(&types, &key));
}

#[test]
fn decode_rejects_overlong_tree_key_in_tree_manifest() {
    // Eight maximum-length String fields encode to 8 * (MAX_STRING_BYTES + 2)
    // = 8208 bytes, exceeding the 8 KiB ceiling, so `TreeManifest` fails closed.
    let types = [DataType::String; 8];
    let mut tree_key = Vec::new();
    for _ in 0..types.len() {
        tree_key.extend(std::iter::repeat_n(b'x', MAX_STRING_BYTES));
        tree_key.extend_from_slice(&[0x00, 0x00]);
    }
    assert_eq!(tree_key.len(), MAX_TREE_KEY_BYTES + 16);

    let mut key = b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x03".to_vec();
    key.extend_from_slice(&tree_key);
    assert!(is_corrupt(&types, &key));
}

#[test]
fn encode_rejects_invalid_input() {
    let types_string = [DataType::String];
    let types_f64 = [DataType::F64];

    // Type mismatch, NULL, and length mismatch.
    assert_eq!(
        TreeKey::encode(&types_string, &[Value::I64(0)])
            .expect_err("type mismatch")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        TreeKey::encode(&types_string, &[Value::Null])
            .expect_err("null field")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        TreeKey::encode(&types_string, &[])
            .expect_err("length mismatch")
            .kind(),
        ErrorKind::InvalidArgument
    );

    // Non-finite and noncanonical F64.
    for bad in [f64::NAN, f64::INFINITY, -0.0] {
        assert_eq!(
            TreeKey::encode(&types_f64, &[Value::F64(bad)])
                .expect_err("noncanonical f64")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    // Overlong string.
    let overlong = Value::String("x".repeat(1_025));
    assert_eq!(
        TreeKey::encode(&types_string, &[overlong])
            .expect_err("overlong string")
            .kind(),
        ErrorKind::InvalidArgument
    );

    // Empty and overlong record id.
    assert_eq!(
        record_key(id(1), &Bytes::new())
            .expect_err("empty id")
            .kind(),
        ErrorKind::InvalidArgument
    );
    let overlong_id = Bytes::from(vec![0u8; 257]);
    assert_eq!(
        record_key(id(1), &overlong_id)
            .expect_err("overlong id")
            .kind(),
        ErrorKind::InvalidArgument
    );
}

#[test]
fn unassigned_partition_subkinds_and_namespace_kinds_fail_closed() {
    assert!(is_corrupt(&[], b"\x00\x02\x00\x00\x00\x00\x00\x00\x00\x07"));
    let mut prefix = header_key(id(1), tid(1), pk(2));
    prefix.pop();
    for suffix in [
        &[6_u8][..],
        &[6, 0],
        &[7],
        &[7, 0, 0, 0, 0],
        &[7, 0, 0, 0, 1],
        &[8],
    ] {
        let mut unassigned = prefix.clone();
        unassigned.extend_from_slice(suffix);
        assert!(is_corrupt(&[], &unassigned));
    }
}

#[test]
fn compound_string_numeric_boundaries_round_trip_and_order() {
    for (numeric_type, numbers) in [
        (
            DataType::I64,
            [i64::MIN, -1, 0, 1, i64::MAX].map(Value::I64),
        ),
        (
            DataType::F64,
            [-f64::MAX, -1.0, 0.0, 1.0, f64::MAX].map(Value::F64),
        ),
    ] {
        let types = [DataType::String, numeric_type];
        let mut previous = None;
        for string in ["", "\0", "\0a", "a", "a\0", "a\0b", "é"] {
            for number in &numbers {
                let values = [Value::String(string.into()), number.clone()];
                let tree = TreeKey::encode(&types, &values).unwrap();
                assert_eq!(tree.values(&types).unwrap(), values);
                if let Some(previous) = previous.replace(tree.as_bytes().to_vec()) {
                    assert!(previous.as_slice() < tree.as_bytes());
                }
                let encoded = Bytes::from(tree_manifest_key(id(1), &tree));
                assert_eq!(
                    decode_for_verify(&types, &encoded).unwrap(),
                    VerifyKey::TreeManifest {
                        index: id(1),
                        tree_key: tree,
                    }
                );
            }
        }
    }
}

#[test]
fn string_terminator_delimits_exact_field_prefix() {
    let types = [DataType::String];
    for string in ["", "\0", "a", "a\0b"] {
        let value = Value::String(string.into());
        let tree = TreeKey::encode(&types, std::slice::from_ref(&value)).unwrap();
        let key = Bytes::from(tree_manifest_key(id(1), &tree));
        assert_eq!(
            decode_for_verify(&types, &key).unwrap(),
            VerifyKey::TreeManifest {
                index: id(1),
                tree_key: tree.clone(),
            }
        );
        let exact_prefix = tree_manifest_key(id(1), &tree);
        for (suffix, included) in [("", true), ("\0", false), ("b", false)] {
            let other =
                TreeKey::encode(&types, &[Value::String(format!("{string}{suffix}"))]).unwrap();
            let key = tree_manifest_key(id(1), &other);
            assert_eq!(key.starts_with(&exact_prefix), included);
        }
    }
}

#[test]
fn build_metadata_and_allocator_golden_keys() {
    let idx = id(7);
    assert_eq!(
        build_state_key(idx),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x07\x06"
    );
    assert_eq!(
        key_allocator_key(idx),
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x07\x07"
    );
    let attempt = unit_attempt_key(idx, 0x0102_0304);
    assert_eq!(
        attempt,
        b"\x01\x00\x00\x00\x00\x00\x00\x00\x07\x09\x01\x02\x03\x04"
    );
    assert!(unit_attempt_key(idx, 0) < unit_attempt_key(idx, 1));
    assert!(unit_attempt_key(idx, 1) < unit_attempt_key(idx, u32::MAX));
    let idx_range = index_range(idx);
    assert!(attempt.as_slice() >= idx_range.start() && attempt.as_slice() < idx_range.end());
    assert!(maintenance_hint_key(idx, tid(1), pk(1)) < attempt);
    // Zero LogicalIndexId fails closed.
    assert!(is_corrupt(&[], b"\x01\x00\x00\x00\x00\x00\x00\x00\x00\x06"));
}

#[test]
fn maintenance_hint_golden_bytes_ordering_and_fail_closed_decode() {
    let types = [DataType::String];
    let t1 = tid(1);
    let t2 = tid(2);

    // [scope=0x01][index_id=1 BE][kind=0x08][bucket: u16 BE][tree_id=1 BE][partition=2 BE]
    let bucket = maintenance_hint_bucket(t1, pk(2));
    let mut expected = b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x08".to_vec();
    expected.extend_from_slice(&bucket.to_be_bytes());
    expected.extend_from_slice(&1_u64.to_be_bytes());
    expected.extend_from_slice(&2_u64.to_be_bytes());
    let encoded = maintenance_hint_key(id(1), t1, pk(2));
    assert_eq!(encoded, expected);

    // Every hint for index 1 falls inside maintenance_hint_range(1), index_range(1),
    // and into exactly one half of any wraparound bucket ring split.
    let hints = [
        maintenance_hint_key(id(1), t1, pk(1)),
        maintenance_hint_key(id(1), t1, pk(2)),
        maintenance_hint_key(id(1), t2, pk(1)),
    ];
    let other_index = maintenance_hint_key(id(2), t1, pk(1));
    let hint_range = maintenance_hint_range(id(1));
    let idx_range = index_range(id(1));
    for key in &hints {
        assert!(key.as_slice() >= hint_range.start() && key.as_slice() < hint_range.end());
        assert!(key.as_slice() >= idx_range.start() && key.as_slice() < idx_range.end());
    }
    assert!(other_index.as_slice() >= hint_range.end());

    for split in [0_u16, 1, bucket, bucket.wrapping_add(1), u16::MAX] {
        let tail = maintenance_hint_bucket_range(id(1), split, None);
        let head = (split > 0).then(|| maintenance_hint_bucket_range(id(1), 0, Some(split)));
        for key in &hints {
            let in_tail = key.as_slice() >= tail.start() && key.as_slice() < tail.end();
            let in_head = head
                .as_ref()
                .is_some_and(|h| key.as_slice() >= h.start() && key.as_slice() < h.end());
            assert_ne!(
                in_tail, in_head,
                "split {split} must partition hints cleanly without overlap or gap"
            );
        }
        assert!(other_index.as_slice() >= tail.end());
    }

    // Mismatched hash bucket or zero IDs fail closed as Corruption.
    let mut wrong_bucket = encoded.clone();
    wrong_bucket[10..12].copy_from_slice(&bucket.wrapping_add(1).to_be_bytes());
    assert!(is_corrupt(&types, &wrong_bucket));
    for range in [1..9, 12..20, 20..28] {
        let mut zeroed = encoded.clone();
        zeroed[range].fill(0);
        assert!(is_corrupt(&types, &zeroed));
    }
}
