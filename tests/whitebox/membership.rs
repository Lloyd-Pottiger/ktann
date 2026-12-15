//! Typed atomic record-membership contract tests.

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, TreeId, Value};
use ktann::storage::backend::{Backend, WriteTxn as _};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::membership::{self, LeafAccumulator, PreparedWrite, WriteSinks};
use ktann::storage::values::{
    ChildEntry, IndexLifecycle, IndexManifest, LeafEntry, OpaquePayload, PartitionHeader,
    PartitionTransition, PersistentValue, RecordLocation, ValueCodec, VectorRecord,
};
use ktann::storage::{MutationBuilder, RecordGroupRead, WriteLogicalTxn};

use crate::support::MemoryBackend;
use crate::support::builders::{create_committed_tree, id, pk, read_txn, tree_key, write_txn};
use crate::support::topology_probe::header_of;

/// A one-dimensional L2 index with one Tree Key field (`k`) and one non-Tree-Key
/// field (`a`) so Leaf Entry filter-field storage and exact membership are exercised.
fn manifest() -> IndexManifest {
    let config = IndexConfig::new(1, Metric::L2)
        .expect("valid config")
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

fn record(field: i64) -> VectorRecord {
    VectorRecord::new(vec![1.0_f32], vec![Value::I64(1), Value::I64(field)])
}

/// A legal dimension-1 Leaf Entry; the all-zero code is the canonical
/// encoding of the zero vector (`8 + 1 = 9` bytes). Leaf Entries omit
/// Tree Key fields (`k`) and store only non-Tree-Key fields (`a`).
fn entry(field: i64) -> LeafEntry {
    LeafEntry::new(vec![Value::I64(field)], Bytes::from_static(&[0; 36]))
}

fn location(tree_id: TreeId, leaf: u64) -> RecordLocation {
    RecordLocation::new(tree_id, pk(leaf))
}

fn payload(tag: &'static [u8]) -> OpaquePayload {
    OpaquePayload::new(Bytes::from_static(tag)).expect("bounded payload")
}

/// Seeds the grown root shape: internal root PK 1 at level 2 with leaf
/// children PK 2 (centroid 0.0) and PK 3 (centroid 10.0), each with its Header
/// installed.
async fn seed_grown_root(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    let tree_id = create_committed_tree(backend, manifest, key).await;
    let mut txn = write_txn(backend, manifest).await;
    for (partition, level) in [(pk(1), 2), (pk(2), 1), (pk(3), 1)] {
        let parent_hint = (partition != pk(1)).then_some(pk(1));
        let header = PartitionHeader::new(level, 0, 0, parent_hint, PartitionTransition::Ready)
            .expect("header");
        for (entry_key, value) in
            crate::support::builders::header_entries(id(7), tree_id, partition, header)
        {
            crate::support::builders::put_seed(&mut txn, entry_key, value).await;
        }
    }
    for (partition, centroid) in [(pk(2), 0.0_f32), (pk(3), 10.0_f32)] {
        txn.put(
            LogicalKey::ChildEntry {
                index: id(7),
                tree_id,
                partition: pk(1),
                child: partition,
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![centroid])),
        )
        .await
        .expect("child edge");
    }
    txn.commit().await.expect("commit grown root");
    tree_id
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper encoding one insert over the unified prepared membership API"
)]
async fn insert_one<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> ktann::api::Result<()> {
    let (encoded_record, encoded_payload, encoded_entry) =
        encode_write(manifest, record, payload, entry);
    let mut leaves = LeafAccumulator::new();
    membership::insert_prepared_record(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        PreparedWrite {
            id,
            encoded_record: &encoded_record,
            encoded_payload: encoded_payload.as_ref(),
            encoded_entry: &encoded_entry,
        },
        *target,
    )
    .await?;
    leaves.flush_actionable(txn, deferred).map(|_| ())
}

/// Encodes one record's canonical write bytes for the prepared membership API.
fn encode_write(
    manifest: &IndexManifest,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    entry: &LeafEntry,
) -> (Bytes, Option<Bytes>, Bytes) {
    let codec = ValueCodec::for_index(manifest);
    let encode = |value: PersistentValue| Bytes::from(codec.encode(&value).expect("encode"));
    (
        encode(PersistentValue::VectorRecord(record.clone())),
        payload.map(|p| encode(PersistentValue::OpaquePayload(p.clone()))),
        encode(PersistentValue::LeafEntry(entry.clone())),
    )
}

/// Upserts one record into `target`, returning whether it replaced one.
async fn upsert_one<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
    record: &VectorRecord,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> ktann::api::Result<bool> {
    upsert_with_payload(txn, manifest, deferred, id, record, None, target, entry).await
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper encoding one upsert over the unified prepared membership API"
)]
async fn upsert_with_payload<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> ktann::api::Result<bool> {
    let (encoded_record, encoded_payload, encoded_entry) =
        encode_write(manifest, record, payload, entry);
    let mut leaves = LeafAccumulator::new();
    let replaced = membership::upsert_prepared_record(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        PreparedWrite {
            id,
            encoded_record: &encoded_record,
            encoded_payload: encoded_payload.as_ref(),
            encoded_entry: &encoded_entry,
        },
        *target,
    )
    .await?;
    leaves.flush_actionable(txn, deferred)?;
    Ok(replaced)
}

/// Replaces the existing record stored at `expected` with one in `target`.
#[expect(
    clippy::too_many_arguments,
    reason = "test helper encoding one replacement over the unified prepared membership API"
)]
async fn replace_one<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    expected: &RecordLocation,
    target: &RecordLocation,
    entry: &LeafEntry,
) -> ktann::api::Result<()> {
    let stored = txn
        .get(LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: id.clone(),
        })
        .await?;
    assert_eq!(stored, Some(PersistentValue::RecordLocation(*expected)));
    let replaced =
        upsert_with_payload(txn, manifest, deferred, id, record, payload, target, entry).await?;
    assert!(replaced, "an existing record is replaced");
    Ok(())
}

async fn delete_one<T: ktann::storage::backend::WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    deferred: &mut MutationBuilder<'_>,
    id: &Bytes,
) -> ktann::api::Result<Option<RecordLocation>> {
    let mut leaves = LeafAccumulator::new();
    let deleted = membership::delete_record(
        txn,
        &mut WriteSinks {
            deferred: &mut *deferred,
            leaves: &mut leaves,
        },
        id,
    )
    .await?;
    leaves.flush_actionable(txn, deferred)?;
    Ok(deleted)
}

async fn insert_committed(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: &Bytes,
    record: &VectorRecord,
    payload: Option<&OpaquePayload>,
    target: &RecordLocation,
    entry: &LeafEntry,
) {
    let mut txn = write_txn(backend, manifest).await;
    let mut deferred = txn.mutations();
    insert_one(
        &mut txn,
        manifest,
        &mut deferred,
        id,
        record,
        payload,
        target,
        entry,
    )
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
    match read_txn(backend, manifest)
        .await
        .get(LogicalKey::LeafEntry {
            index: manifest.logical_index_id(),
            tree_id: location.tree_id(),
            partition: location.leaf(),
            id: record_id.clone(),
        })
        .await
        .expect("read entry")
    {
        Some(PersistentValue::LeafEntry(entry)) => Some(entry),
        None => None,
        other => panic!("wrong entry kind: {other:?}"),
    }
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

/// An in-place replacement changes the leaf's epoch but not its count, so it
/// cannot cross a threshold and leaves no Maintenance Hint mark.
#[tokio::test]
async fn same_leaf_replace_rewrites_entry_payload_and_epoch_without_a_hint_mark() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let target = location(tid, 1);
    insert_committed(
        &backend,
        &manifest,
        &rid(1),
        &record(5),
        Some(&payload(b"p1")),
        &target,
        &entry(5),
    )
    .await;
    let hint = LogicalKey::MaintenanceHint {
        index: manifest.logical_index_id(),
        tree_id: tid,
        partition: pk(1),
    };
    let mut clear = write_txn(&backend, &manifest).await;
    clear.delete(hint.clone()).await.expect("clear hint");
    clear.commit().await.expect("commit clear");

    // A payload-carrying replacement updates the entry and swaps the payload.
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        replace_one(
            &mut txn,
            &manifest,
            &mut deferred,
            &rid(1),
            &record(7),
            Some(&payload(b"p2")),
            &target,
            &target,
            &entry(7),
        )
        .await
        .expect("replace");
        txn.apply(deferred).await.expect("apply deferred");
        txn.commit().await.expect("commit replace");
    }

    let group = read_group(&backend, &manifest, rid(1), true)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(7));
    assert_eq!(group.location(), &target);
    assert_eq!(group.payload(), Some(&payload(b"p2")));
    assert_eq!(
        read_entry_at(&backend, &manifest, &target, &rid(1)).await,
        Some(entry(7))
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 2, None, PartitionTransition::Ready).expect("header")
    );

    // A payload-less replacement deletes the old payload.
    {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        replace_one(
            &mut txn,
            &manifest,
            &mut deferred,
            &rid(1),
            &record(9),
            None,
            &target,
            &target,
            &entry(9),
        )
        .await
        .expect("replace");
        txn.apply(deferred).await.expect("apply deferred");
        txn.commit().await.expect("commit replace");
    }

    let group = read_group(&backend, &manifest, rid(1), true)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(9));
    assert_eq!(group.payload(), None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 3, None, PartitionTransition::Ready).expect("header")
    );
    let mut read = read_txn(&backend, &manifest).await;
    assert_eq!(read.get(hint).await.expect("read hint"), None);
}

#[tokio::test]
async fn cross_leaf_and_cross_tree_moves_retarget_membership_and_counts() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;
    let source = location(tid, 2);
    let target = location(tid, 3);
    insert_committed(
        &backend,
        &manifest,
        &rid(1),
        &record(5),
        None,
        &source,
        &entry(5),
    )
    .await;

    // A same-tree cross-leaf move from PK 2 to PK 3.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    replace_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(5),
        None,
        &source,
        &target,
        &entry(5),
    )
    .await
    .expect("move");
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit move");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 2, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(3)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    // The internal root is not part of the membership mutation.
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(2, 0, 0, None, PartitionTransition::Ready).expect("header")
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
        Some(entry(5))
    );

    // A cross-tree move carries a second record from the first tree's PK 2
    // leaf (now empty) into the second tree's root.
    let other = tree_key(2);
    let other_tid = create_committed_tree(&backend, &manifest, &other).await;
    let other_target = location(other_tid, 1);
    insert_committed(
        &backend,
        &manifest,
        &rid(2),
        &record(3),
        None,
        &source,
        &entry(3),
    )
    .await;
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 1, 3, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    replace_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(2),
        &record(3),
        None,
        &source,
        &other_target,
        &entry(3),
    )
    .await
    .expect("cross-tree move");
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit move");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 4, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &other, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, None, PartitionTransition::Ready).expect("header")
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
        Some(entry(3))
    );

    // The first move's membership is undisturbed by the cross-tree move.
    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("record exists");
    assert_eq!(group.location(), &target);
    assert_eq!(
        read_entry_at(&backend, &manifest, &target, &rid(1)).await,
        Some(entry(5))
    );
}

#[tokio::test]
async fn delete_uses_the_stored_location_not_routing() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;
    let stored = location(tid, 2);
    insert_committed(
        &backend,
        &manifest,
        &rid(1),
        &record(5),
        None,
        &stored,
        &entry(5),
    )
    .await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    assert_eq!(
        delete_one(&mut txn, &mut deferred, &rid(1))
            .await
            .expect("delete"),
        Some(stored)
    );
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit delete");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 2, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    // No other partition is touched.
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(3)).await.unwrap(),
        PartitionHeader::new(1, 0, 0, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(2, 0, 0, None, PartitionTransition::Ready).expect("header")
    );
}

#[tokio::test]
async fn rollback_discards_the_whole_mutation() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    insert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(5),
        Some(&payload(b"p1")),
        &location(tid, 1),
        &entry(5),
    )
    .await
    .expect("insert");
    txn.rollback().await;

    assert_eq!(read_group(&backend, &manifest, rid(1), true).await, None);
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
    );
}

/// Concurrent foreground inserts with strictly increasing monotonic
/// non-Tree-Key fields into the same leaf commit with zero conflicts
/// because Leaf Counter updates commute via atomic adds.
#[tokio::test]
async fn concurrent_monotonic_field_inserts_into_same_leaf_commit_without_conflict() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let target = location(tid, 1);

    let mut txns = Vec::new();
    for seq in 1_u8..=4 {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        insert_one(
            &mut txn,
            &manifest,
            &mut deferred,
            &rid(seq),
            &record(i64::from(seq) * 1_000),
            None,
            &target,
            &entry(i64::from(seq) * 1_000),
        )
        .await
        .expect("stage monotonic insert");
        txns.push((txn, deferred));
    }

    for (mut txn, deferred) in txns {
        txn.apply(deferred).await.expect("apply deferred");
        txn.commit()
            .await
            .expect("monotonic insert into same leaf must not conflict");
    }

    for seq in 1_u8..=4 {
        assert!(
            read_group(&backend, &manifest, rid(seq), false)
                .await
                .is_some(),
            "record {seq} must be committed"
        );
    }
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 4, 4, None, PartitionTransition::Ready).expect("header")
    );
}

#[tokio::test]
async fn concurrent_same_record_id_inserts_conflict_and_retry_cleanly() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let target = location(tid, 1);

    // Both transactions write the same RecordId, conflicting on its Location.
    let mut first = write_txn(&backend, &manifest).await;
    let mut first_deferred = first.mutations();
    insert_one(
        &mut first,
        &manifest,
        &mut first_deferred,
        &rid(1),
        &record(1),
        None,
        &target,
        &entry(1),
    )
    .await
    .expect("first insert");
    let mut second = write_txn(&backend, &manifest).await;
    let mut second_deferred = second.mutations();
    insert_one(
        &mut second,
        &manifest,
        &mut second_deferred,
        &rid(1),
        &record(2),
        None,
        &target,
        &entry(2),
    )
    .await
    .expect("second insert");

    first.apply(first_deferred).await.expect("apply deferred");
    first.commit().await.expect("first commit wins");
    second.apply(second_deferred).await.expect("apply deferred");
    let error = second
        .commit()
        .await
        .expect_err("same record id location conflict");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    // Exactly the winner's membership is committed, with the exact count.
    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("winner committed");
    assert_eq!(group.record(), &record(1));
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 1, 1, None, PartitionTransition::Ready).expect("header")
    );
}

/// Concurrent inserts into one leaf commit without conflict, and the leaf they
/// jointly push past its Split Threshold carries a Maintenance Hint although
/// neither snapshot observed the crossing.
#[tokio::test]
async fn concurrent_inserts_commute_and_mark_an_unobserved_crossing() {
    let backend = MemoryBackend::new();
    let config = manifest()
        .config()
        .clone()
        .with_leaf_partition_entries(1, 2)
        .expect("leaf bounds");
    let manifest =
        IndexManifest::new(IndexLifecycle::Active, id(7), config, [7; 32]).expect("manifest");
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let target = location(tid, 1);
    insert_committed(
        &backend,
        &manifest,
        &rid(1),
        &record(1),
        None,
        &target,
        &entry(1),
    )
    .await;
    let hint = LogicalKey::MaintenanceHint {
        index: manifest.logical_index_id(),
        tree_id: tid,
        partition: pk(1),
    };
    let mut clear = write_txn(&backend, &manifest).await;
    clear.delete(hint.clone()).await.expect("clear hint");
    clear.commit().await.expect("commit clear");

    // Each snapshot sees one entry, so each sees two after its own insert:
    // within the Split Threshold of 2.
    let mut first = write_txn(&backend, &manifest).await;
    let mut second = write_txn(&backend, &manifest).await;
    let mut first_deferred = first.mutations();
    let mut second_deferred = second.mutations();
    for (txn, deferred, id) in [
        (&mut first, &mut first_deferred, rid(2)),
        (&mut second, &mut second_deferred, rid(3)),
    ] {
        insert_one(
            txn,
            &manifest,
            deferred,
            &id,
            &record(1),
            None,
            &target,
            &entry(1),
        )
        .await
        .expect("insert");
    }
    first.apply(first_deferred).await.expect("apply");
    second.apply(second_deferred).await.expect("apply");
    first.commit().await.expect("first commits");
    second
        .commit()
        .await
        .expect("second commits without conflict");

    assert_eq!(
        header_of(&backend, &manifest, &key, pk(1)).await.unwrap(),
        PartitionHeader::new(1, 3, 3, None, PartitionTransition::Ready).expect("header")
    );
    let mut read = read_txn(&backend, &manifest).await;
    assert_eq!(
        read.get(hint).await.expect("read hint"),
        Some(PersistentValue::MaintenanceHint)
    );
}

#[tokio::test]
async fn invalid_caller_input_is_rejected_before_any_write() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;
    let target = location(tid, 1);

    // Empty Record ID is rejected before any write.
    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = insert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &Bytes::new(),
        &record(5),
        None,
        &target,
        &entry(5),
    )
    .await
    .expect_err("empty record id");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(deferred.size().mutations(), 0);
    assert_eq!(txn.size().mutations(), 0);
    txn.rollback().await;

    // An unbound transaction has no Logical Index to mutate.
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn =
        WriteLogicalTxn::bootstrap(raw, backend.hard_limits(), backend.admission_budget());
    let mut deferred = txn.mutations();
    let error = insert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(5),
        None,
        &target,
        &entry(5),
    )
    .await
    .expect_err("unbound transaction");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = delete_one(&mut txn, &mut deferred, &rid(1))
        .await
        .expect_err("unbound transaction");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    txn.rollback().await;
}

/// Writes `bytes` raw under one encoded key, bypassing the codec.
async fn corrupt_raw(backend: &MemoryBackend, encoded: Vec<u8>, bytes: &'static [u8]) {
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(Bytes::from(encoded), Bytes::from_static(bytes))
        .await
        .expect("put raw");
    raw.commit().await.expect("commit raw");
}

/// Membership reads only the update-protected Record Location: a malformed
/// Vector Record is never decoded (an insert still reports the existing ID and
/// an upsert overwrites it blind), while a malformed Record Location fails
/// every operation closed.
#[tokio::test]
async fn membership_reads_only_the_record_location() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let index = manifest.logical_index_id();
    let key = tree_key(1);
    let tid = seed_grown_root(&backend, &manifest, &key).await;
    let (source, target) = (location(tid, 2), location(tid, 3));
    insert_committed(
        &backend,
        &manifest,
        &rid(1),
        &record(5),
        None,
        &source,
        &entry(5),
    )
    .await;
    corrupt_raw(
        &backend,
        keys::record_key(index, &rid(1)).expect("key"),
        b"malformed",
    )
    .await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = insert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(6),
        None,
        &target,
        &entry(6),
    )
    .await
    .expect_err("existing id");
    assert_eq!(error.kind(), ErrorKind::RecordAlreadyExists);
    txn.rollback().await;

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let replaced = upsert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(6),
        &target,
        &entry(6),
    )
    .await
    .expect("blind upsert");
    assert!(replaced);
    // An absent Record ID upserts as an insert.
    let replaced = upsert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(9),
        &record(9),
        &target,
        &entry(9),
    )
    .await
    .expect("upsert absent");
    assert!(!replaced);
    txn.apply(deferred).await.expect("apply deferred");
    txn.commit().await.expect("commit upserts");
    let group = read_group(&backend, &manifest, rid(1), false)
        .await
        .expect("record exists");
    assert_eq!(group.record(), &record(6));
    assert_eq!(group.location(), &target);
    assert_eq!(
        read_entry_at(&backend, &manifest, &source, &rid(1)).await,
        None
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(2)).await.unwrap(),
        PartitionHeader::new(1, 0, 2, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );
    assert_eq!(
        header_of(&backend, &manifest, &key, pk(3)).await.unwrap(),
        PartitionHeader::new(1, 2, 2, Some(pk(1)), PartitionTransition::Ready).expect("header")
    );

    corrupt_raw(
        &backend,
        keys::location_key(index, &rid(1)).expect("key"),
        b"malformed",
    )
    .await;
    for op in 0..3 {
        let mut txn = write_txn(&backend, &manifest).await;
        let mut deferred = txn.mutations();
        let error = match op {
            0 => insert_one(
                &mut txn,
                &manifest,
                &mut deferred,
                &rid(1),
                &record(7),
                None,
                &target,
                &entry(7),
            )
            .await
            .map(drop),
            1 => upsert_one(
                &mut txn,
                &manifest,
                &mut deferred,
                &rid(1),
                &record(7),
                &target,
                &entry(7),
            )
            .await
            .map(drop),
            _ => delete_one(&mut txn, &mut deferred, &rid(1)).await.map(drop),
        }
        .expect_err("malformed location");
        assert_eq!(error.kind(), ErrorKind::Corruption, "operation {op}");
        txn.rollback().await;
    }
}

/// One foreground operation on a record, staged against a grown root whose
/// leaf PK 2 holds `rid(1)`.
#[derive(Clone, Copy, Debug)]
enum RecordOp {
    Insert,
    SameLeafUpsert,
    CrossLeafUpsert,
    Delete,
}

impl RecordOp {
    async fn stage<T: ktann::storage::backend::WriteTxn>(
        self,
        txn: &mut WriteLogicalTxn<'_, T>,
        manifest: &IndexManifest,
        deferred: &mut MutationBuilder<'_>,
        tid: TreeId,
    ) -> ktann::api::Result<()> {
        let (leaf, field) = match self {
            Self::Insert | Self::SameLeafUpsert => (2, 6),
            Self::CrossLeafUpsert => (3, 7),
            Self::Delete => return delete_one(txn, deferred, &rid(1)).await.map(drop),
        };
        let target = location(tid, leaf);
        if matches!(self, Self::Insert) {
            let id = rid(2);
            return insert_one(
                txn,
                manifest,
                deferred,
                &id,
                &record(field),
                None,
                &target,
                &entry(field),
            )
            .await;
        }
        upsert_one(
            txn,
            manifest,
            deferred,
            &rid(1),
            &record(field),
            &target,
            &entry(field),
        )
        .await
        .map(drop)
    }
}

/// Any two operations that change one record conflict on its Record Location,
/// the only per-record key they read, so the second committer retries.
#[tokio::test]
async fn operations_on_one_record_conflict_on_its_location() {
    use RecordOp::{CrossLeafUpsert, Delete, Insert, SameLeafUpsert};

    let existing = [SameLeafUpsert, CrossLeafUpsert, Delete];
    let pairs = existing
        .iter()
        .flat_map(|&first| existing.iter().map(move |&second| (first, second)))
        .chain([(Insert, Insert)]);
    for (first, second) in pairs {
        let backend = MemoryBackend::new();
        let manifest = manifest();
        let tid = seed_grown_root(&backend, &manifest, &tree_key(1)).await;
        insert_committed(
            &backend,
            &manifest,
            &rid(1),
            &record(5),
            None,
            &location(tid, 2),
            &entry(5),
        )
        .await;

        let mut a = write_txn(&backend, &manifest).await;
        let mut a_deferred = a.mutations();
        first
            .stage(&mut a, &manifest, &mut a_deferred, tid)
            .await
            .expect("stage first");
        let mut b = write_txn(&backend, &manifest).await;
        let mut b_deferred = b.mutations();
        second
            .stage(&mut b, &manifest, &mut b_deferred, tid)
            .await
            .expect("stage second");
        a.apply(a_deferred).await.expect("apply first");
        a.commit().await.expect("first commits");
        b.apply(b_deferred).await.expect("apply second");
        let error = b
            .commit()
            .await
            .expect_err(&format!("{first:?} then {second:?} conflict"));
        assert_eq!(
            error.kind(),
            ErrorKind::RetryableAbort,
            "{first:?} {second:?}"
        );
    }
}

#[tokio::test]
async fn a_target_that_no_longer_accepts_writes_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tid = create_committed_tree(&backend, &manifest, &key).await;

    // A DrainingSplit non-root leaf is stale topology for a foreground write target.
    let mut txn = write_txn(&backend, &manifest).await;
    for (entry_key, value) in crate::support::builders::header_entries(
        id(7),
        tid,
        pk(2),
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
        .expect("header"),
    ) {
        txn.put(entry_key, value)
            .await
            .expect("put draining header");
    }
    txn.commit().await.expect("commit header");

    let mut txn = write_txn(&backend, &manifest).await;
    let mut deferred = txn.mutations();
    let error = insert_one(
        &mut txn,
        &manifest,
        &mut deferred,
        &rid(1),
        &record(5),
        None,
        &location(tid, 2),
        &entry(5),
    )
    .await
    .expect_err("draining target");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    txn.rollback().await;

    assert_eq!(read_group(&backend, &manifest, rid(1), false).await, None);
}
