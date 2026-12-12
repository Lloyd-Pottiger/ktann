//! Tree Manifest directory and Partition Key allocation contract tests.

use bytes::Bytes;
use ktann::api::{DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric};
use ktann::storage::LogicalRange;
use ktann::storage::backend::{Backend, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::tree_manifest::{self, PartitionKeyReservation, TreeCreation};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, PartitionHeader, PartitionSynopsis, PartitionTransition,
    PersistentValue, StoredHeader, TreeManifest,
};

use crate::support::MemoryBackend;
use crate::support::builders::{id, manifest, pk, read_txn, tree_key, write_txn};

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
    key: &TreeKey,
    count: u32,
) -> PartitionKeyReservation {
    let mut txn = write_txn(backend, manifest).await;
    let reservation = tree_manifest::reserve_partition_keys(&mut txn, key, count)
        .await
        .expect("reserve");
    txn.commit().await.expect("commit");
    reservation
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
    // Tree-Key-only schema: zero non-Tree-Key fields -> no Synopsis row persisted.
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    let mut txn = write_txn(&backend, &manifest).await;
    assert_eq!(
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create"),
        TreeCreation::Created
    );
    txn.commit().await.expect("commit");

    assert_eq!(
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read manifest"),
        Some(TreeManifest::new(pk(1)))
    );

    let header = read_value(
        &backend,
        &manifest,
        LogicalKey::Header {
            index: id(7),
            tree_key: key.clone(),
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
    assert_eq!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::Synopsis {
                index: id(7),
                tree_key: key.clone(),
                partition: pk(1),
            },
        )
        .await,
        None,
        "Tree-Key-only schema must not persist a Synopsis row"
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
            &LogicalRange::partition(&manifest, &key, pk(1)).expect("partition range"),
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
                tree_key: key.clone(),
                partition: pk(1),
            },
        )
        .await
        .is_some()
    );

    // Schema with a non-Tree-Key field also persists a Synopsis (3 prefix keys).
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
    let mut txn = write_txn(&backend, &with_non_tk).await;
    assert_eq!(
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create"),
        TreeCreation::Created
    );
    txn.commit().await.expect("commit");
    assert_eq!(
        read_value(
            &backend,
            &with_non_tk,
            LogicalKey::Synopsis {
                index: id(8),
                tree_key: key.clone(),
                partition: pk(1),
            },
        )
        .await
        .expect("root synopsis"),
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&with_non_tk))
    );
    let mut txn = read_txn(&backend, &with_non_tk).await;
    let root = txn
        .scan(
            &LogicalRange::partition(&with_non_tk, &key, pk(1)).expect("partition range"),
            None,
            ScanLimits {
                item_limit: 16,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("scan root");
    assert_eq!(root.items().len(), 3);
}

#[tokio::test]
async fn duplicate_creation_is_idempotent_and_changes_nothing() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    assert_eq!(
        create_tree_on(&backend, &manifest, &key).await,
        TreeCreation::Created
    );
    assert_eq!(
        create_tree_on(&backend, &manifest, &key).await,
        TreeCreation::AlreadyExists
    );

    assert_eq!(
        read_value(
            &backend,
            &manifest,
            LogicalKey::Header {
                index: id(7),
                tree_key: key,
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
    let key = tree_key(1);

    create_tree_on(&backend, &manifest, &key).await;

    let first = reserve_on(&backend, &manifest, &key, 2).await;
    assert_eq!(first.next(), pk(2));
    assert_eq!(first.last(), pk(3));
    assert_eq!(first.count(), 2);
    let second = reserve_on(&backend, &manifest, &key, 3).await;
    assert_eq!(second.next(), pk(4));
    assert_eq!(second.last(), pk(6));
    assert_eq!(second.count(), 3);

    let manifest_after =
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read")
            .expect("manifest exists");
    assert_eq!(manifest_after.partition_key_high_water(), pk(6));
}

#[tokio::test]
async fn near_exhaustion_reserves_the_final_suffix_then_reports_exhaustion() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.put(
            LogicalKey::TreeManifest {
                index: id(7),
                tree_key: key.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(pk(u64::MAX - 5))),
        )
        .await
        .expect("raise high water");
        txn.commit().await.expect("commit");
    }

    let mut txn = write_txn(&backend, &manifest).await;
    let final_suffix = tree_manifest::reserve_partition_keys(&mut txn, &key, 10)
        .await
        .expect("final suffix");
    assert_eq!(final_suffix.next(), pk(u64::MAX - 4));
    assert_eq!(final_suffix.last(), pk(u64::MAX));
    assert_eq!(final_suffix.count(), 5);
    txn.commit().await.expect("commit");

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_partition_keys(&mut txn, &key, 1)
        .await
        .expect_err("space exhausted");
    assert_eq!(error.kind(), ErrorKind::IdExhausted);
    txn.rollback().await;
}

#[tokio::test]
async fn reservation_rejects_missing_trees_and_zero_counts() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_partition_keys(&mut txn, &key, 1)
        .await
        .expect_err("absent tree");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    txn.rollback().await;

    {
        let mut txn = write_txn(&backend, &manifest).await;
        tree_manifest::create_tree(&mut txn, &key, &[0.0])
            .await
            .expect("create");
        txn.commit().await.expect("commit");
    }

    let mut txn = write_txn(&backend, &manifest).await;
    let error = tree_manifest::reserve_partition_keys(&mut txn, &key, 0)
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
            TreeCreation::Created => created += 1,
            TreeCreation::AlreadyExists => existing += 1,
            _ => panic!("unexpected creation outcome"),
        }
    }
    assert_eq!((created, existing), (1, 7));

    let manifest_after =
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read")
            .expect("manifest exists");
    assert_eq!(manifest_after.partition_key_high_water(), pk(1));
}

#[tokio::test]
async fn concurrent_reservations_partition_the_keyspace() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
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
            let key = key.clone();
            tokio::spawn(async move {
                loop {
                    let mut txn = write_txn(&backend, &manifest).await;
                    let reservation =
                        match tree_manifest::reserve_partition_keys(&mut txn, &key, PER_TASK).await
                        {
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
    let mut reservations: Vec<PartitionKeyReservation> = Vec::new();
    for task in tasks {
        reservations.push(task.await.expect("task join"));
    }
    reservations.sort_by_key(|reservation| reservation.next());

    let mut expected_next = 2_u64;
    let mut total = 0_u64;
    for reservation in &reservations {
        assert_eq!(reservation.next().get(), expected_next);
        assert_eq!(reservation.count(), u64::from(PER_TASK));
        total += reservation.count();
        expected_next += reservation.count();
    }
    assert_eq!(total, TASKS * u64::from(PER_TASK));

    let manifest_after =
        tree_manifest::read_tree_manifest(&mut read_txn(&backend, &manifest).await, &key)
            .await
            .expect("read")
            .expect("manifest exists");
    assert_eq!(manifest_after.partition_key_high_water().get(), 1 + total);
}

#[tokio::test]
async fn corruption_fails_closed_on_directory_reads() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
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
