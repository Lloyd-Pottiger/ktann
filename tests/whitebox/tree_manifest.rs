//! Tree Manifest directory and Partition Key allocation contract tests.

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric};
use ktann::storage::LogicalRange;
use ktann::storage::backend::{Backend, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::tree_manifest::{self, KeyReservation, TreeCreation};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, KeyAllocator, PartitionHeader, PartitionTransition,
    PersistentValue, StoredHeader, TreeManifest, TreeReverse,
};

use crate::support::MemoryBackend;
use crate::support::builders::{
    id, manifest, pk, read_txn, seed_key_allocator, tid, tree_key, write_txn,
};

async fn create_tree_on(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeCreation {
    let mut txn = write_txn(backend, manifest).await;
    let outcome = tree_manifest::create_tree(&mut txn, key, &[0.0])
        .await
        .expect("create");
    txn.commit().await.expect("commit");
    outcome
}

async fn reserve_on(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    _key: &TreeKey,
    count: u32,
) -> KeyReservation {
    let mut txn = write_txn(backend, manifest).await;
    let reservation = tree_manifest::reserve_keys(&mut txn, count)
        .await
        .expect("reserve");
    txn.commit().await.expect("commit");
    reservation
}

async fn read_allocator(backend: &MemoryBackend, manifest: &IndexManifest) -> KeyAllocator {
    match read_value(
        backend,
        manifest,
        LogicalKey::KeyAllocator(manifest.logical_index_id()),
    )
    .await
    .expect("allocator exists")
    {
        PersistentValue::KeyAllocator(allocator) => allocator,
        other => panic!("expected KeyAllocator, got {other:?}"),
    }
}

async fn read_value(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: LogicalKey,
) -> Option<PersistentValue> {
    let mut txn = read_txn(backend, manifest).await;
    txn.get(key).await.expect("typed read")
}

#[tokio::test]
async fn creation_installs_the_manifest_and_the_initial_leaf_root() {
    // Tree-Key-only schema: root partition persists Header and LeafCenter (2 keys).
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let mut txn = write_txn(&backend, &manifest).await;
    let created = tree_manifest::create_tree(&mut txn, &key, &[0.0])
        .await
        .expect("create");
    let TreeCreation::Created(tree_id) = created else {
        panic!("expected Created, got {created:?}");
    };
    assert_eq!(tree_id, tid(2));
    txn.commit().await.expect("commit");

    assert_eq!(
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read manifest"),
        Some(TreeManifest::new(tree_id, pk(1)))
    );
    assert_eq!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::TreeReverse {
                index: id(7),
                tree_id,
            },
        )
        .await,
        Some(PersistentValue::TreeReverse(TreeReverse::new(key.clone())))
    );

    let header = read_value(
        &backend,
        &manifest,
        LogicalKey::Header {
            index: id(7),
            tree_id,
            partition: pk(1),
        },
    )
    .await
    .expect("root header");
    assert_eq!(
        header,
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
        ))
    );

    // The directory holds exactly one entry, the root prefix holds only the
    // Header and LeafCenter, and the Leaf Counter lives in its own family.
    let mut txn = read_txn(&backend, &manifest).await;
    let directory = txn
        .scan(
            &LogicalRange::tree_manifests(&manifest),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan directory");
    assert_eq!(directory.items().len(), 1);
    let root = txn
        .scan(
            &LogicalRange::partition(&manifest, tree_id, pk(1)).expect("partition range"),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan root");
    assert_eq!(root.items().len(), 2);
    assert!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::LeafCounter {
                index: manifest.logical_index_id(),
                tree_id,
                partition: pk(1),
            },
        )
        .await
        .is_some()
    );

    // Schema with a non-Tree-Key field also persists only Header and LeafCenter (2 prefix keys).
    let with_non_tk = IndexManifest::new(
        IndexLifecycle::Active,
        id(8),
        IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(vec![
                FieldSchema::new("a", DataType::I64).expect("field"),
                FieldSchema::new("tag", DataType::I64).expect("field"),
            ])
            .expect("valid fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("valid tree key fields"),
        [8; 32],
    )
    .expect("valid manifest");
    seed_key_allocator(&backend, &with_non_tk).await;
    let mut txn = write_txn(&backend, &with_non_tk).await;
    let TreeCreation::Created(non_tk_tid) = tree_manifest::create_tree(&mut txn, &key, &[0.0])
        .await
        .expect("create")
    else {
        panic!("expected Created");
    };
    txn.commit().await.expect("commit");
    let mut txn = read_txn(&backend, &with_non_tk).await;
    let root = txn
        .scan(
            &LogicalRange::partition(&with_non_tk, non_tk_tid, pk(1)).expect("partition range"),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan root");
    assert_eq!(root.items().len(), 2);
}

#[tokio::test]
async fn duplicate_creation_is_idempotent_and_changes_nothing() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let TreeCreation::Created(tree_id) = create_tree_on(&backend, &manifest, &key).await else {
        panic!("expected Created");
    };
    assert_eq!(
        create_tree_on(&backend, &manifest, &key).await,
        TreeCreation::AlreadyExists(TreeManifest::new(tree_id, pk(1)))
    );

    assert_eq!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::Header {
                index: id(7),
                tree_id,
                partition: pk(1),
            },
        )
        .await
        .expect("root header"),
        PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
        ))
    );
}

#[tokio::test]
async fn reservations_are_monotonic_disjoint_and_persistent() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    // Creating a keyed tree reserves TreeId 2 from KeyAllocator.
    create_tree_on(&backend, &manifest, &key).await;

    let first = reserve_on(&backend, &manifest, &key, 2).await;
    assert_eq!(first.next_partition(), pk(3));
    assert_eq!(first.last_partition(), pk(4));
    assert_eq!(first.count(), 2);
    let second = reserve_on(&backend, &manifest, &key, 3).await;
    assert_eq!(second.next_partition(), pk(5));
    assert_eq!(second.last_partition(), pk(7));
    assert_eq!(second.count(), 3);

    assert_eq!(read_allocator(&backend, &manifest).await.high_water(), 7);
}

#[tokio::test]
async fn near_exhaustion_reserves_the_final_suffix_then_reports_exhaustion() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.put(
            LogicalKey::KeyAllocator(id(7)),
            PersistentValue::KeyAllocator(KeyAllocator::new(u64::MAX - 5).expect("allocator")),
        )
        .await
        .expect("raise high water");
        txn.commit().await.expect("commit");
    }

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_keys(&mut txn, 6)
        .await
        .expect_err("only five IDs remain");
    assert_eq!(error.kind(), ErrorKind::IdExhausted);
    txn.rollback().await;

    let mut txn = write_txn(&backend, &manifest).await;
    let final_range = tree_manifest::reserve_keys(&mut txn, 5)
        .await
        .expect("exact final range");
    assert_eq!(final_range.next_partition(), pk(u64::MAX - 4));
    assert_eq!(final_range.count(), 5);
    txn.commit().await.expect("commit");

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_keys(&mut txn, 1)
        .await
        .expect_err("space exhausted");
    assert_eq!(error.kind(), ErrorKind::IdExhausted);
    txn.rollback().await;
}

#[tokio::test]
async fn reservation_rejects_zero_counts_and_reads_absent_trees_as_none() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_keys(&mut txn, 0)
        .await
        .expect_err("zero count");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    txn.rollback().await;

    assert_eq!(
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &tree_key(2),)
            .await
            .expect("absent read"),
        None
    );
}

#[tokio::test]
async fn concurrent_creation_installs_exactly_one_tree() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let tasks = (0..8)
        .map(|_| {
            let backend = backend.clone();
            let manifest = manifest.clone();
            let key = key.clone();
            tokio::spawn(async move {
                loop {
                    let mut txn = write_txn(&backend, &manifest).await;
                    let outcome = tree_manifest::create_tree(&mut txn, &key, &[0.0])
                        .await
                        .expect("create");
                    match txn.commit().await {
                        Ok(()) => return outcome,
                        Err(error) if error.kind() == ErrorKind::RetryableAbort => continue,
                        Err(error) => panic!("unexpected commit error: {error}"),
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    let mut created = 0;
    let mut existing = 0;
    for task in tasks {
        match task.await.expect("task join") {
            TreeCreation::Created(_) => created += 1,
            TreeCreation::AlreadyExists(_) => existing += 1,
            _ => panic!("unexpected creation outcome"),
        }
    }
    assert_eq!((created, existing), (1, 7));

    let manifest_after =
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read")
            .expect("manifest exists");
    assert_eq!(manifest_after.root(), pk(1));
}

#[tokio::test]
async fn concurrent_reservations_partition_the_keyspace() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    const TASKS: u64 = 8;
    const PER_TASK: u32 = 16;
    let tasks = (0..TASKS)
        .map(|_| {
            let backend = backend.clone();
            let manifest = manifest.clone();
            tokio::spawn(async move {
                loop {
                    let mut txn = write_txn(&backend, &manifest).await;
                    let reservation = match tree_manifest::reserve_keys(&mut txn, PER_TASK).await {
                        Ok(reservation) => reservation,
                        Err(error) => panic!("unexpected reserve error: {error}"),
                    };
                    match txn.commit().await {
                        Ok(()) => return reservation,
                        Err(error) if error.kind() == ErrorKind::RetryableAbort => continue,
                        Err(error) => panic!("unexpected commit error: {error}"),
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    let mut reservations: Vec<KeyReservation> = Vec::new();
    for task in tasks {
        reservations.push(task.await.expect("task join"));
    }
    reservations.sort_by_key(|reservation| reservation.next_raw());

    let mut expected_next = 3_u64;
    let mut total = 0_u64;
    for reservation in &reservations {
        assert_eq!(reservation.next_raw(), expected_next);
        assert_eq!(reservation.count(), u64::from(PER_TASK));
        total += reservation.count();
        expected_next += reservation.count();
    }
    assert_eq!(total, TASKS * u64::from(PER_TASK));

    assert_eq!(
        read_allocator(&backend, &manifest).await.high_water(),
        2 + total
    );
}

#[tokio::test]
async fn corruption_fails_closed_on_directory_reads() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    // Overwrite the Tree Manifest with garbage bytes through the raw seam.
    {
        let mut raw = backend.begin_write().await.expect("begin write");
        raw.put(
            Bytes::from(keys::tree_manifest_key(id(7), &key)),
            Bytes::from(vec![0xde, 0xad, 0xbe, 0xef]),
        )
        .await
        .expect("raw put");
        raw.commit().await.expect("commit");
    }

    let mut txn = read_txn(&backend, &manifest).await;
    let error = tree_manifest::read_tree_manifest(&mut txn, &key)
        .await
        .expect_err("garbage manifest");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn a_wrong_value_kind_at_the_directory_key_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);

    let mut txn = write_txn(&backend, &manifest).await;
    tree_manifest::create_tree(&mut txn, &key, &[0.0])
        .await
        .expect("create");
    txn.commit().await.expect("commit");

    // The typed layer rejects a wrong-kind value on the encode path, so the
    // test injects one through the raw backend seam with a canonical encoding.
    let encoded = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header"),
        )))
        .expect("encode header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::tree_manifest_key(id(7), &key)),
        Bytes::from(encoded),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let mut txn = read_txn(&backend, &manifest).await;
    let error = tree_manifest::read_tree_manifest(&mut txn, &key)
        .await
        .expect_err("wrong value kind");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_tree_creation_and_faults_do_not_poison_caches() {
    use std::sync::Arc;

    use ktann::api::{
        CompareOp, GetOptions, Predicate, Record, RuntimeConfig, SearchRequest, Value,
        VerifyOptions,
    };
    use ktann::runtime::Runtime;

    use crate::support::{CommitFault, read_manifest};

    let backend = MemoryBackend::new();
    let runtime = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("runtime");
    let cfg = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let index = runtime
        .create_index("tree-create-races", cfg)
        .await
        .expect("create");
    let manifest = read_manifest(&backend, index.logical_index_id()).await;

    // 1. Concurrent inserts racing to create the same new tree converge onto
    //    one TreeId and one TreeManifest <-> TreeReverse pair.
    let racers: Vec<_> = (0..4_u8)
        .map(|i| {
            let idx = index.clone();
            tokio::spawn(async move {
                idx.insert(
                    Record::new(
                        Bytes::from(format!("race-{i}")),
                        Arc::from([f32::from(i), 1.0]),
                        vec![Value::I64(10)],
                    )
                    .expect("record"),
                )
                .await
            })
        })
        .collect();
    for handle in racers {
        handle
            .await
            .expect("join racer")
            .expect("racer insert commits");
    }
    let tk10 = tree_key(10);
    let tm10 = tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &tk10)
        .await
        .expect("read manifest")
        .expect("tree 10 created");
    assert_eq!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::TreeReverse {
                index: manifest.logical_index_id(),
                tree_id: tm10.tree_id(),
            },
        )
        .await,
        Some(PersistentValue::TreeReverse(TreeReverse::new(tk10)))
    );

    // 2. Definite abort on cold tree creation retries cleanly without leaking
    //    or poisoning root hint cache / KeyPool.
    backend
        .push_fault(CommitFault::Abort)
        .expect("push abort fault");
    index
        .insert(
            Record::new(
                Bytes::from_static(b"abort-ok"),
                Arc::from([1.0_f32, 2.0]),
                vec![Value::I64(20)],
            )
            .expect("record"),
        )
        .await
        .expect("abort retries and succeeds");

    // 3. UnknownNotApplied during tree creation must NOT poison root hint cache
    //    with an uncommitted TreeId: subsequent searches see an absent tree
    //    (0 hits, no Corruption), and a fresh insert creates it with a fresh TreeId.
    backend
        .push_fault(CommitFault::UnknownNotApplied)
        .expect("push unknown-not-applied fault");
    let err = index
        .insert(
            Record::new(
                Bytes::from_static(b"ghost-30"),
                Arc::from([3.0_f32, 0.0]),
                vec![Value::I64(30)],
            )
            .expect("record"),
        )
        .await
        .expect_err("unknown not applied");
    assert_eq!(err.kind(), ErrorKind::CommitOutcomeUnknown);
    let empty_hits = index
        .search(
            SearchRequest::new([3.0_f32, 0.0], 4)
                .expect("req")
                .with_predicate(Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(30),
                }),
        )
        .await
        .expect("absent tree search must not observe phantom hint");
    assert!(empty_hits.hits.is_empty());
    index
        .insert(
            Record::new(
                Bytes::from_static(b"real-30"),
                Arc::from([3.0_f32, 0.0]),
                vec![Value::I64(30)],
            )
            .expect("record"),
        )
        .await
        .expect("subsequent insert creates tree 30 cleanly");

    // 4. UnknownApplied during tree creation commits the tree once; read-back
    //    and follow-up inserts reuse that TreeId without creating duplicates.
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("push unknown-applied fault");
    let err = index
        .insert(
            Record::new(
                Bytes::from_static(b"applied-40"),
                Arc::from([4.0_f32, 0.0]),
                vec![Value::I64(40)],
            )
            .expect("record"),
        )
        .await
        .expect_err("unknown applied");
    assert_eq!(err.kind(), ErrorKind::CommitOutcomeUnknown);
    assert!(
        index
            .get(Bytes::from_static(b"applied-40"), GetOptions::default())
            .await
            .expect("read-back")
            .is_some()
    );
    index
        .insert(
            Record::new(
                Bytes::from_static(b"followup-40"),
                Arc::from([4.5_f32, 0.0]),
                vec![Value::I64(40)],
            )
            .expect("record"),
        )
        .await
        .expect("follow-up insert reuses committed tree 40");

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.topology.trees, 4);
    assert_eq!(report.objects.vector_records, 8);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn missing_key_allocator_fails_closed_as_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let mut txn = write_txn(&backend, &manifest).await;
    let err = tree_manifest::reserve_keys(&mut txn, 1)
        .await
        .expect_err("missing KeyAllocator must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);
    txn.rollback().await;
}
