//! Tree Manifest directory and Partition Key allocation contract tests.

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric};
use ktann::storage::backend::{Backend, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, TreeKey};
use ktann::storage::tree_manifest::{self, KeyReservation, TreeCreation};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, KeyAllocator, PartitionHeader, PartitionTransition,
    StoredHeader, TreeManifest, TreeReverse,
};

use crate::support::builders::{
    id, manifest, pk, read_txn, seed_key_allocator, tid, tree_key, write_txn,
};
use crate::support::{MemoryBackend, assert_clean, verify};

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
    let raw = read_raw(
        backend,
        manifest,
        keys::key_allocator_key(manifest.logical_index_id()),
    )
    .await
    .expect("allocator exists");
    KeyAllocator::decode(&raw).expect("valid KeyAllocator")
}

async fn read_raw(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: Vec<u8>,
) -> Option<Bytes> {
    let mut txn = read_txn(backend, manifest).await;
    txn.get_raw(Bytes::from(key)).await.expect("raw read")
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
        read_raw(&backend, &manifest, keys::tree_reverse_key(id(7), tree_id))
            .await
            .map(|raw| TreeReverse::decode(&manifest, &raw).expect("decode reverse")),
        Some(TreeReverse::new(key.clone()))
    );

    let header_raw = read_raw(&backend, &manifest, keys::header_key(id(7), tree_id, pk(1)))
        .await
        .expect("root header");
    let header = StoredHeader::decode_for_partition(pk(1), &header_raw).expect("decode header");
    assert_eq!(
        header,
        StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
        )
    );

    // The directory holds exactly one entry, the root prefix holds only the
    // Header and LeafCenter, and the Leaf Counter lives in its own family.
    let mut txn = read_txn(&backend, &manifest).await;
    let (directory, _) = txn
        .scan_raw(
            &keys::tree_manifest_range(manifest.logical_index_id()),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan directory");
    assert_eq!(directory.len(), 1);
    let (root, _) = txn
        .scan_raw(
            &keys::partition_range(manifest.logical_index_id(), tree_id, pk(1)),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan root");
    assert_eq!(root.len(), 2);
    assert!(
        read_raw(
            &backend,
            &manifest,
            keys::leaf_counter_key(manifest.logical_index_id(), tree_id, pk(1)),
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
    let (root, _) = txn
        .scan_raw(
            &keys::partition_range(with_non_tk.logical_index_id(), non_tk_tid, pk(1)),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan root");
    assert_eq!(root.len(), 2);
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

    let header_raw = read_raw(&backend, &manifest, keys::header_key(id(7), tree_id, pk(1)))
        .await
        .expect("root header");
    assert_eq!(
        StoredHeader::decode_for_partition(pk(1), &header_raw).expect("decode header"),
        StoredHeader::from(
            PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header")
        )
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
    assert_eq!((first.next_raw(), first.last_raw()), (3, 4));
    let second = reserve_on(&backend, &manifest, &key, 3).await;
    assert_eq!((second.next_raw(), second.last_raw()), (5, 7));

    assert_eq!(read_allocator(&backend, &manifest).await.high_water(), 7);
    let mut txn = write_txn(&backend, &manifest).await;
    assert_eq!(
        tree_manifest::reserve_keys(&mut txn, 0)
            .await
            .expect_err("zero count")
            .kind(),
        ErrorKind::InvalidArgument
    );
    txn.rollback().await;
    assert_eq!(
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &tree_key(2))
            .await
            .expect("absent read"),
        None
    );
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
        txn.put_bytes(
            Bytes::from(keys::key_allocator_key(id(7))),
            Bytes::from(KeyAllocator::new(u64::MAX - 5).expect("allocator").encode()),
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
    assert_eq!(
        (final_range.next_raw(), final_range.last_raw()),
        (u64::MAX - 4, u64::MAX)
    );
    txn.commit().await.expect("commit");

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_keys(&mut txn, 1)
        .await
        .expect_err("space exhausted");
    assert_eq!(error.kind(), ErrorKind::IdExhausted);
    txn.rollback().await;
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
        let count = reservation.last_raw() - reservation.next_raw() + 1;
        assert_eq!(reservation.next_raw(), expected_next);
        assert_eq!(count, u64::from(PER_TASK));
        total += count;
        expected_next += count;
    }
    assert_eq!(total, TASKS * u64::from(PER_TASK));

    assert_eq!(
        read_allocator(&backend, &manifest).await.high_water(),
        2 + total
    );
}

#[tokio::test]
async fn corruption_and_wrong_value_kind_fail_closed_on_directory_reads() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_key_allocator(&backend, &manifest).await;
    let key = tree_key(1);
    create_tree_on(&backend, &manifest, &key).await;

    let wrong_kind = StoredHeader::from(
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready).expect("header"),
    )
    .encode()
    .expect("encode header");
    for bad in [vec![0xde, 0xad, 0xbe, 0xef], wrong_kind] {
        let mut raw = backend.begin_write().await.expect("begin write");
        raw.put(
            Bytes::from(keys::tree_manifest_key(id(7), &key)),
            Bytes::from(bad),
        )
        .await
        .expect("raw put");
        raw.commit().await.expect("commit");
        let mut txn = read_txn(&backend, &manifest).await;
        assert_eq!(
            tree_manifest::read_tree_manifest(&mut txn, &key)
                .await
                .expect_err("corrupt directory entry")
                .kind(),
            ErrorKind::Corruption
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_tree_creation_and_faults_do_not_poison_caches() {
    use std::sync::Arc;

    use ktann::api::{
        CompareOp, GetOptions, Predicate, Record, RuntimeConfig, SearchRequest, Value,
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
        read_raw(
            &backend,
            &manifest,
            keys::tree_reverse_key(manifest.logical_index_id(), tm10.tree_id()),
        )
        .await
        .map(|raw| TreeReverse::decode(&manifest, &raw).expect("decode reverse")),
        Some(TreeReverse::new(tk10))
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

    let report = verify(&index).await;
    assert_clean(&report);
    assert_eq!(report.topology.trees, 4);
    assert_eq!(report.objects.vector_records, 8);
    runtime.shutdown().await.expect("shutdown");
}

/// A `KeyAllocator` commit of unknown outcome is resolved by reserving again
/// from a fresh snapshot: the insert that needed the `TreeId` commits, and no
/// ID is issued twice whether or not the uncertain reservation applied.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_tree_id_reservations_leave_the_insert_certain() {
    use std::time::Duration;

    use ktann::api::{GetOptions, Record, RuntimeConfig, Value};
    use ktann::runtime::Runtime;

    use crate::support::{CommitFault, read_manifest};

    const CHUNK: u64 = 65_536;
    let config = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let runtime_on = |backend: &MemoryBackend| {
        let config = RuntimeConfig::read_only()
            .with_attempts(3, 3)
            .and_then(|c| c.with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1)))
            .expect("runtime config");
        Runtime::new(backend.clone(), config).expect("runtime")
    };
    let record = |bucket: i64| {
        Record::new(
            Bytes::from(format!("r{bucket}")),
            vec![1.0, 2.0],
            vec![Value::I64(bucket)],
        )
        .expect("record")
    };

    for (fault, first_id) in [
        (CommitFault::UnknownApplied, 2 + CHUNK),
        (CommitFault::UnknownNotApplied, 2),
    ] {
        let backend = MemoryBackend::new();
        let runtime = runtime_on(&backend);
        let index = runtime
            .create_index("unknown-reservation", config.clone())
            .await
            .expect("create");
        let manifest = read_manifest(&backend, index.logical_index_id()).await;

        backend
            .set_fault_plan(vec![CommitFault::Abort, fault])
            .expect("fault plan");
        index.insert(record(1)).await.expect("insert is certain");

        // A second Runtime reserves its own range, and the first one keeps
        // issuing from the range it committed.
        let other = runtime_on(&backend);
        let other_index = other.open_index("unknown-reservation").await.expect("open");
        other_index.insert(record(2)).await.expect("insert");
        index.insert(record(3)).await.expect("insert");
        for (bucket, expected) in [(1, first_id), (2, first_id + CHUNK), (3, first_id + 1)] {
            let tree = tree_manifest::read_tree_manifest(
                &mut read_txn(&backend, &manifest).await,
                &tree_key(bucket),
            )
            .await
            .expect("read")
            .expect("tree exists");
            assert_eq!(tree.tree_id().get(), expected, "{fault:?}, bucket {bucket}");
        }
        assert_clean(&verify(&index).await);

        // Aborted and unknown reservations share one bounded budget, and
        // exhausting it reports that the insert did not apply.
        let fresh = runtime_on(&backend);
        let fresh_index = fresh.open_index("unknown-reservation").await.expect("open");
        backend
            .set_fault_plan(vec![CommitFault::Abort, fault, fault])
            .expect("fault plan");
        let commits = backend.history().len();
        let error = fresh_index
            .insert(record(4))
            .await
            .expect_err("reservation exhausts");
        assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
        assert_eq!(backend.history().len(), commits + 3);
        assert!(
            fresh_index
                .get(Bytes::from_static(b"r4"), GetOptions::default())
                .await
                .expect("get")
                .is_none()
        );
        for runtime in [runtime, other, fresh] {
            runtime.shutdown().await.expect("shutdown");
        }
    }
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
