//! Typed atomic record-membership contract tests.

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, Value};
use ktann::storage::backend::Backend;
use ktann::storage::keys::{LogicalKey, TreeKey};
use ktann::storage::membership::{self, DeleteOutcome};
use ktann::storage::values::{
    ChildEntry, IndexLifecycle, IndexManifest, LeafEntry, OpaquePayload, PartitionHeader,
    PartitionState, PartitionSynopsis, PersistentValue, RecordLocation, VectorRecord,
};
use ktann::storage::{RecordGroupRead, WriteLogicalTxn};

use crate::support::MemoryBackend;
use crate::support::builders::{create_committed_tree, id, pk, read_txn, tree_key, write_txn};
use crate::support::topology_probe::{header_of, leaf_entry_of, synopsis_of};

/// A one-dimensional L2 index with one Tree Key field (`k`) and one non-Tree-Key
/// field (`a`) so Partition Synopsis monotonicity and expansion are exercised.
fn manifest() -> IndexManifest {
    let config = IndexConfig::new(1, Metric::L2)
        .expect("valid config")
        .without_local_graph()
        .with_fields(vec![
            FieldSchema::new("k", DataType::I64).expect("field"),
            FieldSchema::new("a", DataType::I64).expect("field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    IndexManifest::new(IndexLifecycle::Active, id(7), config, [7; 32]).expect("valid manifest")
}

fn rid(value: u8) -> Bytes {
    Bytes::copy_from_slice(&[b'r', value])
}

fn record(rid: &[u8], field: i64) -> VectorRecord {
    VectorRecord::new(
        Bytes::copy_from_slice(rid),
        vec![1.0_f32],
        vec![Value::I64(1), Value::I64(field)],
    )
}

/// A legal dimension-1 Leaf Entry; the all-zero code is the canonical
/// encoding of the zero vector (`8 + 1 = 9` bytes). Leaf Entries omit
/// Tree Key fields (`k`) and store only non-Tree-Key fields (`a`).
fn entry(rid: &[u8], field: i64) -> LeafEntry {
    LeafEntry::new(
        Bytes::copy_from_slice(rid),
        vec![Value::I64(field)],
        Bytes::from_static(&[0; 9]),
    )
}

fn location(tree_key: &TreeKey, leaf: u64) -> RecordLocation {
    RecordLocation::new(tree_key.clone(), pk(leaf))
}

fn payload(tag: &'static [u8]) -> OpaquePayload {
    OpaquePayload::new(Bytes::from_static(tag)).expect("bounded payload")
}

/// Seeds the grown root shape: internal root PK 1 at level 2 with leaf
/// children PK 2 (centroid 0.0) and PK 3 (centroid 10.0), each with its Header
/// and empty Synopsis installed.
async fn seed_grown_root(backend: &MemoryBackend, manifest: &IndexManifest, key: &TreeKey) {
    create_committed_tree(backend, manifest, key).await;
    let mut txn = write_txn(backend, manifest).await;
    let header_key = |partition| LogicalKey::Header {
        index: id(7),
        tree_key: key.clone(),
        partition,
    };
    let header = |level| {
        PersistentValue::PartitionHeader(
            PartitionHeader::new(level, 0, 0, PartitionState::Ready).expect("header"),
        )
    };
    txn.put(header_key(pk(1)), header(2))
        .await
        .expect("root header");
    txn.put(header_key(pk(2)), header(1))
        .await
        .expect("left header");
    txn.put(header_key(pk(3)), header(1))
        .await
        .expect("right header");
    for (partition, centroid) in [(pk(2), 0.0_f32), (pk(3), 10.0_f32)] {
        txn.put(
            LogicalKey::ChildEntry {
                index: id(7),
                tree_key: key.clone(),
                partition: pk(1),
                child: partition,
            },
            PersistentValue::ChildEntry(ChildEntry::new(partition, vec![centroid])),
        )
        .await
        .expect("child edge");
        txn.put(
            LogicalKey::Synopsis {
                index: id(7),
                tree_key: key.clone(),
                partition,
            },
            PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
        )
        .await
        .expect("leaf synopsis");
    }
    txn.commit().await.expect("commit grown root");
}

async fn insert_committed(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    target: &RecordLocation,
    entry: &LeafEntry,
) {
    let mut txn = write_txn(backend, manifest).await;
    let mut deferred = txn.mutations();
    membership::insert_record(&mut txn, &mut deferred, record, payload, target, entry)
        .await
        .expect("insert");
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit insert");
}

/// Reads the entry identified by a stored Record Location.
async fn read_entry_at(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    location: &RecordLocation,
    record_id: &Bytes,
) -> Option<LeafEntry> {
    leaf_entry_of(
        backend,
        manifest,
        location.tree_key(),
        location.leaf(),
        record_id,
    )
    .await
}

async fn read_group(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    record_id: Bytes,
    include_payload: bool,
) -> Option<RecordGroupRead> {
    read_txn(backend, manifest)
        .await
        .read_record_group(record_id, include_payload)
        .await
        .expect("read group")
}

#[tokio::test]
async fn same_leaf_replace_rewrites_entry_payload_and_epoch() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;
    let target = location(&key, 1);
    insert_committed(
        &backend,
        &manifest,
        &record(&rid(1), 5),
        Some(&payload(b"p1")),
        &target,
        &entry(&rid(1), 5),
    )
    .await;

    // A payload-carrying replacement updates the entry and swaps the payload.
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        membership::replace_record(
            &mut txn,
            &mut deferred,
            &record(&rid(1), 7),
            Some(&payload(b"p2")),
            &target,
            &target,
            &entry(&rid(1), 7),
        )
        .await
        .expect("replace");
        txn.apply(deferred).await.expect("apply deferred");
        txn.commit().await.expect("commit replace");
    }

    let group = read_group(&backend, &manifest, rid(1), true)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(&rid(1), 7));
    assert_eq!(group.location(), &target);
    assert_eq!(group.payload(), Some(&payload(b"p2")));
    assert_eq!(
        read_entry_at(&backend, &manifest, &target, &rid(1)).await,
        Some(entry(&rid(1), 7))
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 2, PartitionState::Ready).expect("header")
    );

    // A payload-less replacement deletes the old payload.
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        membership::replace_record(
            &mut txn,
            &mut deferred,
            &record(&rid(1), 9),
            None,
            &target,
            &target,
            &entry(&rid(1), 9),
        )
        .await
        .expect("replace");
        txn.apply(deferred).await.expect("apply deferred");
        txn.commit().await.expect("commit replace");
    }

    let group = read_group(&backend, &manifest, rid(1), true)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(&rid(1), 9));
    assert_eq!(group.payload(), None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 3, PartitionState::Ready).expect("header")
    );
}

#[tokio::test]
async fn cross_leaf_and_cross_tree_moves_retarget_membership_and_counts() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_grown_root(&backend, &manifest, &key).await;
    let source = location(&key, 2);
    let target = location(&key, 3);
    insert_committed(
        &backend,
        &manifest,
        &record(&rid(1), 5),
        None,
        &source,
        &entry(&rid(1), 5),
    )
    .await;
    let source_synopsis_before = synopsis_of(&backend, &manifest, &key, pk(2)).await.unwrap();

    // A same-tree cross-leaf move from PK 2 to PK 3.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    membership::replace_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 5),
        None,
        &source,
        &target,
        &entry(&rid(1), 5),
    )
    .await
    .expect("move");
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit move");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 2, PartitionState::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(3)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, PartitionState::Ready).expect("header")
    );
    // The internal root is not part of the membership mutation.
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(2, 0, 0, PartitionState::Ready).expect("header")
    );

    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("record exists");
    assert_eq!(group.location(), &target);
    assert_eq!(
        read_entry_at(&backend, &manifest, &source, &rid(1)).await,
        None
    );
    assert_eq!(
        read_entry_at(&backend, &manifest, &target, &rid(1)).await,
        Some(entry(&rid(1), 5))
    );

    // Synopses are monotone: the source keeps its historical state
    // byte-identical while the target expands with the moved projection.
    assert_eq!(
        synopsis_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        source_synopsis_before
    );
    let target_synopsis = synopsis_of(&backend, &manifest, &key, pk(3)).await.unwrap();
    assert_eq!(target_synopsis.fields()[0].minimum(), Some(Value::I64(5)));
    assert_eq!(target_synopsis.fields()[0].maximum(), Some(Value::I64(5)));

    // A cross-tree move carries a second record from the first tree's PK 2
    // leaf (now empty) into the second tree's root.
    let other = tree_key(2);
    create_committed_tree(&backend, &manifest, &other).await;
    let other_target = location(&other, 1);
    insert_committed(
        &backend,
        &manifest,
        &record(&rid(2), 3),
        None,
        &source,
        &entry(&rid(2), 3),
    )
    .await;
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 1, 3, PartitionState::Ready).expect("header")
    );

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    membership::replace_record(
        &mut txn,
        &mut deferred,
        &record(&rid(2), 3),
        None,
        &source,
        &other_target,
        &entry(&rid(2), 3),
    )
    .await
    .expect("cross-tree move");
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit move");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 4, PartitionState::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &other, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, PartitionState::Ready).expect("header")
    );
    let group = read_group(&backend, &manifest, rid(2), false)
        .await
        .expect("record exists");
    assert_eq!(group.location(), &other_target);
    assert_eq!(
        read_entry_at(&backend, &manifest, &source, &rid(2)).await,
        None
    );
    assert_eq!(
        read_entry_at(&backend, &manifest, &other_target, &rid(2)).await,
        Some(entry(&rid(2), 3))
    );
    assert_eq!(
        synopsis_of(&backend, &manifest, &other, pk(1))
            .await
            .unwrap()
            .fields()[0]
            .minimum(),
        Some(Value::I64(3))
    );

    // The first move's membership is undisturbed by the cross-tree move.
    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("record exists");
    assert_eq!(group.location(), &target);
    assert_eq!(
        read_entry_at(&backend, &manifest, &target, &rid(1)).await,
        Some(entry(&rid(1), 5))
    );
}

#[tokio::test]
async fn delete_uses_the_stored_location_not_routing() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_grown_root(&backend, &manifest, &key).await;
    let stored = location(&key, 2);
    insert_committed(
        &backend,
        &manifest,
        &record(&rid(1), 5),
        None,
        &stored,
        &entry(&rid(1), 5),
    )
    .await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    assert_eq!(
        membership::delete_record(&mut txn, &mut deferred, &rid(1))
            .await
            .expect("delete"),
        DeleteOutcome::Deleted {
            location: stored.clone()
        }
    );
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit delete");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 2, PartitionState::Ready).expect("header")
    );
    // No other partition is touched.
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(3)).await.unwrap(),
        PartitionHeader::new(1, 0, 0, PartitionState::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(2, 0, 0, PartitionState::Ready).expect("header")
    );
}

#[tokio::test]
async fn rollback_discards_the_whole_mutation() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    membership::insert_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 5),
        Some(&payload(b"p1")),
        &location(&key, 1),
        &entry(&rid(1), 5),
    )
    .await
    .expect("insert");
    txn.rollback().await;

    assert_eq!(read_group(&backend, &manifest, rid(1), true).await, None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 0, 0, PartitionState::Ready).expect("header")
    );
}

#[tokio::test]
async fn concurrent_leaf_mutations_conflict_and_retry_cleanly() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;
    let target = location(&key, 1);

    // Both transactions update-protect the same leaf Header.
    let mut first = write_txn(&backend, &manifest).await;
    let mut first_deferred = first.mutations();
    membership::insert_record(
        &mut first,
        &mut first_deferred,
        &record(&rid(1), 1),
        None,
        &target,
        &entry(&rid(1), 1),
    )
    .await
    .expect("first insert");
    let mut second = write_txn(&backend, &manifest).await;
    let mut second_deferred = second.mutations();
    membership::insert_record(
        &mut second,
        &mut second_deferred,
        &record(&rid(2), 2),
        None,
        &target,
        &entry(&rid(2), 2),
    )
    .await
    .expect("second insert");

    first.apply(first_deferred).await.expect("apply deferred");
    first.commit().await.expect("first commit wins");
    second.apply(second_deferred).await.expect("apply deferred");
    let error = second.commit().await.expect_err("header conflict");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // Exactly the winner's membership is committed, with the exact count.
    assert!(
        read_group(&backend, &manifest, rid(1), false)
            .await
            .is_some()
    );
    assert_eq!(read_group(&backend, &manifest, rid(2), false).await, None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, PartitionState::Ready).expect("header")
    );

    // The retried attempt observes the winner and commits cleanly.
    let mut retry = write_txn(&backend, &manifest).await;
    let mut deferred = retry.mutations();
    membership::insert_record(
        &mut retry,
        &mut deferred,
        &record(&rid(2), 2),
        None,
        &target,
        &entry(&rid(2), 2),
    )
    .await
    .expect("retried insert");
    retry.apply(deferred).await.expect("apply deferred");
    retry.commit().await.expect("retry commits");
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 2, 2, PartitionState::Ready).expect("header")
    );
}

#[tokio::test]
async fn invalid_caller_input_is_rejected_before_any_write() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;
    let target = location(&key, 1);

    // Record and Leaf Entry identities must agree.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = membership::insert_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 5),
        None,
        &target,
        &entry(&rid(9), 5),
    )
    .await
    .expect_err("mismatched identity");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(deferred.size().mutations(), 0);
    assert_eq!(txn.size().mutations(), 0);
    txn.rollback().await;

    // An unbound transaction has no Logical Index to mutate.
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn =
        WriteLogicalTxn::bootstrap(raw, backend.hard_limits(), backend.admission_budget());
    let mut deferred = txn.mutations();
    let error = membership::insert_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 5),
        None,
        &target,
        &entry(&rid(1), 5),
    )
    .await
    .expect_err("unbound transaction");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = membership::delete_record(&mut txn, &mut deferred, &rid(1))
        .await
        .expect_err("unbound transaction");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    txn.rollback().await;
}

#[tokio::test]
async fn replace_fails_closed_on_absent_or_stale_membership() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_grown_root(&backend, &manifest, &key).await;
    let source = location(&key, 2);
    insert_committed(
        &backend,
        &manifest,
        &record(&rid(1), 5),
        None,
        &source,
        &entry(&rid(1), 5),
    )
    .await;

    // Replacing a record that does not exist is corruption, not an insert.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = membership::replace_record(
        &mut txn,
        &mut deferred,
        &record(&rid(9), 5),
        None,
        &source,
        &source,
        &entry(&rid(9), 5),
    )
    .await
    .expect_err("absent record");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    // A stale expected location mismatches the authoritative stored location.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = membership::replace_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 6),
        None,
        &location(&key, 3),
        &location(&key, 3),
        &entry(&rid(1), 6),
    )
    .await
    .expect_err("stale location");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(&rid(1), 5));
    assert_eq!(group.location(), &source);
}

#[tokio::test]
async fn a_target_that_no_longer_accepts_writes_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    create_committed_tree(&backend, &manifest, &key).await;

    // A Merging leaf is stale topology for a foreground write target.
    let mut txn = write_txn(&backend, &manifest).await;
    txn.put(
        LogicalKey::Header {
            index: id(7),
            tree_key: key.clone(),
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 0, 0, PartitionState::Merging).expect("header"),
        ),
    )
    .await
    .expect("put merging header");
    txn.commit().await.expect("commit header");

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = membership::insert_record(
        &mut txn,
        &mut deferred,
        &record(&rid(1), 5),
        None,
        &location(&key, 1),
        &entry(&rid(1), 5),
    )
    .await
    .expect_err("merging target");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    assert_eq!(read_group(&backend, &manifest, rid(1), false).await, None);
}
