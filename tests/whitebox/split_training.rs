//! Deterministic binary K-means split training contract tests.

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, Metric, PartitionKey, TreeId, Value,
};
use ktann::maintenance::training::{SplitCentroids, train_split_centroids};
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys::{self, TreeKey};
use ktann::storage::values::{
    ChildEntry, IndexLifecycle, IndexManifest, LeafCounter, LeafEntry, PartitionCentroid,
    PartitionHeader, PartitionTransition, StoredHeader, VectorRecord,
};

use crate::support::MemoryBackend;
use crate::support::builders::{
    create_committed_tree, id, manifest, pk, read_txn, tid, tree_id_of, tree_key, try_tree_id_of,
    write_txn,
};
use crate::support::topology_probe::populate_internal_digests;

fn config(metric: Metric) -> IndexConfig {
    IndexConfig::new(1, metric)
        .expect("valid config")
        .with_fields(vec![FieldSchema::new("a", DataType::I64).expect("field")])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
}

/// A one-dimensional Cosine index: preprocessing normalizes each record to
/// `[-1.0]` or `[1.0]` and the dimension-1 rotation is the identity, so the
/// trained centroids reveal whether normalization ran.
fn cosine_manifest() -> IndexManifest {
    IndexManifest::new(
        IndexLifecycle::Active,
        id(7),
        config(Metric::Cosine),
        [7; 32],
    )
    .expect("valid manifest")
}

fn rid(value: u8) -> Bytes {
    Bytes::copy_from_slice(&[b'r', value])
}

async fn train(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    source: PartitionKey,
) -> ktann::api::Result<SplitCentroids> {
    let tree_id = try_tree_id_of(backend, manifest, key)
        .await
        .unwrap_or_else(|| tid(2));
    train_split_centroids(read_txn(backend, manifest).await, tree_id, source).await
}

/// A dimension-1 Vector Record holding `vector`.
fn record(manifest: &IndexManifest, record_id: &Bytes, vector: f32) -> (Bytes, Bytes) {
    let key = Bytes::from(keys::record_key(id(7), record_id).expect("record key"));
    let value = Bytes::from(
        VectorRecord::new(vec![vector], vec![Value::I64(0)])
            .encode(manifest)
            .expect("encode record"),
    );
    (key, value)
}

/// A dimension-1 Leaf Entry in `partition`; the all-zero code is the canonical
/// encoding of the zero vector, matching the established membership fixture.
/// Training reads only the Record ID from the key, not the code.
fn leaf_entry(
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    record_id: &Bytes,
) -> (Bytes, Bytes) {
    let key = Bytes::from(
        keys::leaf_entry_key(id(7), tree_id, partition, record_id).expect("leaf entry key"),
    );
    let value = Bytes::from(
        LeafEntry::new(Vec::new(), Bytes::from_static(&[0; 36]))
            .encode(manifest)
            .expect("encode leaf entry"),
    );
    (key, value)
}

/// Commits raw encoded values in chunks that stay inside the test backend's
/// admission budget.
async fn write_values(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    values: Vec<(Bytes, Bytes)>,
) {
    for chunk in values.chunks(800) {
        let mut txn = write_txn(backend, manifest).await;
        for (key, value) in chunk {
            crate::support::builders::put_seed(&mut txn, key.clone(), value.clone()).await;
        }
        txn.commit().await.expect("commit");
    }
}

/// Seeds a leaf source on Partition Key 1: one Vector Record and one Leaf
/// Entry per `(Record ID, vector)` pair.
async fn seed_leaf_source(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
    records: &[(Bytes, f32)],
) -> TreeId {
    let tree_id = create_committed_tree(backend, manifest, key).await;
    let mut values = Vec::new();
    for (record_id, vector) in records {
        values.push(record(manifest, record_id, *vector));
        values.push(leaf_entry(manifest, tree_id, pk(1), record_id));
    }
    values.push(leaf_counter(tree_id, records.len()));
    write_values(backend, manifest, values).await;
    tree_id
}

/// The exact `LeafCounter` of the seeded leaf source on Partition Key 1.
fn leaf_counter(tree_id: TreeId, count: usize) -> (Bytes, Bytes) {
    (
        Bytes::from(keys::leaf_counter_key(id(7), tree_id, pk(1))),
        Bytes::from(LeafCounter::new(count as u64, 0).encode()),
    )
}

#[tokio::test]
async fn leaf_training_trains_from_the_original_vector_records() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_leaf_source(
        &backend,
        &manifest,
        &key,
        &[(rid(0), 0.0), (rid(1), 1.0), (rid(2), 2.0), (rid(3), 10.0)],
    )
    .await;

    // Source mean 3.25 seeds 10.0; its farthest partner is 0.0. The balanced
    // assignment {10, 2}|{0, 1} is immediately stable with means 6.0 and 0.5.
    let trained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("trained");
    assert_eq!(trained.left(), &PartitionCentroid::new(&[6.0]).unwrap());
    assert_eq!(trained.right(), &PartitionCentroid::new(&[0.5]).unwrap());

    // Re-reading the same committed state reproduces the identical pair.
    let retrained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("retrained");
    assert_eq!(trained, retrained);
}

#[tokio::test]
async fn cosine_leaf_training_applies_metric_preprocessing() {
    let backend = MemoryBackend::new();
    let manifest = cosine_manifest();
    let key = tree_key(1);
    seed_leaf_source(
        &backend,
        &manifest,
        &key,
        &[(rid(0), 2.0), (rid(1), 4.0), (rid(2), -3.0)],
    )
    .await;

    // Normalization maps 2.0 and 4.0 to 1.0 and -3.0 to -1.0; unnormalized
    // training would instead produce -3.0 and 3.0.
    let trained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("trained");
    assert_eq!(trained.left(), &PartitionCentroid::new(&[-1.0]).unwrap());
    assert_eq!(trained.right(), &PartitionCentroid::new(&[1.0]).unwrap());
}

#[tokio::test]
async fn internal_training_reads_child_centroids_without_vector_records() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let mut values = vec![(
        Bytes::from(keys::header_key(id(7), tree_id, pk(1))),
        Bytes::from(
            StoredHeader::from(
                PartitionHeader::new(2, 3, 0, None, PartitionTransition::Ready).expect("header"),
            )
            .encode()
            .expect("encode header"),
        ),
    )];
    // No Vector Records exist at all: internal training must read only the
    // Child Entry centroids.
    for (child, centroid) in [(pk(2), 0.0), (pk(3), 2.0), (pk(4), 10.0)] {
        values.push((
            Bytes::from(keys::child_entry_key(id(7), tree_id, pk(1), child)),
            Bytes::from(
                ChildEntry::new(vec![centroid])
                    .encode(&manifest)
                    .expect("encode child"),
            ),
        ));
    }
    populate_internal_digests(&manifest, &mut values);
    write_values(&backend, &manifest, values).await;

    // Source mean 4.0 seeds 10.0, whose farthest partner is 0.0; the balanced
    // assignment {10}|{0, 2} is immediately stable with means 10.0 and 1.0.
    let trained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("trained");
    assert_eq!(trained.left(), &PartitionCentroid::new(&[10.0]).unwrap());
    assert_eq!(trained.right(), &PartitionCentroid::new(&[1.0]).unwrap());
}

#[tokio::test]
async fn an_absent_source_vector_record_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    let mut values = Vec::new();
    for (record_id, vector) in [(rid(0), 0.0), (rid(1), 1.0), (rid(2), 2.0)] {
        if record_id != rid(1) {
            values.push(record(&manifest, &record_id, vector));
        }
        values.push(leaf_entry(&manifest, tree_id, pk(1), &record_id));
    }
    values.push(leaf_counter(tree_id, 3));
    write_values(&backend, &manifest, values).await;

    let error = train(&backend, &manifest, &key, pk(1))
        .await
        .expect_err("absent Vector Record");
    assert_eq!(error.kind(), ErrorKind::Corruption);

    // Training holds no locks and changes nothing: adding the missing record
    // makes the same source trainable without any repair.
    write_values(&backend, &manifest, vec![record(&manifest, &rid(1), 1.0)]).await;
    let trained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("trained after the record appears");
    assert!(trained.left().components().iter().all(|c| c.is_finite()));
}

#[tokio::test]
async fn a_missing_source_header_is_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    let error = train(&backend, &manifest, &key, pk(1))
        .await
        .expect_err("missing source Header");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn undersized_leaf_or_internal_source_fails_closed_as_corruption() {
    // Under atomic 2-state splits (`Ready -> DrainingSplit`), training only
    // runs on an actionable `Ready` partition with `entry_count > max >= 2`.
    // Fewer than 2 entries is impossible and fails closed as Corruption.
    let manifest = manifest();
    let key = tree_key(1);

    // 0-entry leaf.
    let backend = MemoryBackend::new();
    create_committed_tree(&backend, &manifest, &key).await;
    assert_eq!(
        train(&backend, &manifest, &key, pk(1))
            .await
            .expect_err("empty leaf source must fail closed")
            .kind(),
        ErrorKind::Corruption
    );

    // 1-entry leaf.
    let backend = MemoryBackend::new();
    seed_leaf_source(&backend, &manifest, &key, &[(rid(0), 3.0)]).await;
    assert_eq!(
        train(&backend, &manifest, &key, pk(1))
            .await
            .expect_err("single-entry leaf source must fail closed")
            .kind(),
        ErrorKind::Corruption
    );

    // 1-child internal.
    let backend = MemoryBackend::new();
    let tree_id = create_committed_tree(&backend, &manifest, &key).await;
    write_values(
        &backend,
        &manifest,
        vec![
            (
                Bytes::from(keys::header_key(id(7), tree_id, pk(1))),
                Bytes::from(
                    StoredHeader::from(
                        PartitionHeader::new(2, 1, 0, None, PartitionTransition::Ready)
                            .expect("header"),
                    )
                    .encode()
                    .expect("encode header"),
                ),
            ),
            (
                Bytes::from(keys::child_entry_key(id(7), tree_id, pk(1), pk(2))),
                Bytes::from(
                    ChildEntry::new(vec![7.0])
                        .encode(&manifest)
                        .expect("encode child"),
                ),
            ),
        ],
    )
    .await;
    assert_eq!(
        train(&backend, &manifest, &key, pk(1))
            .await
            .expect_err("single-child internal source must fail closed")
            .kind(),
        ErrorKind::Corruption
    );
}

#[tokio::test]
async fn malformed_leaf_entry_bytes_are_corruption() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);
    seed_leaf_source(
        &backend,
        &manifest,
        &key,
        &[(rid(0), 0.0), (rid(1), 1.0), (rid(2), 2.0)],
    )
    .await;

    let tree_id = tree_id_of(&backend, &manifest, &key).await;
    // Overwrite one Leaf Entry with garbage bytes through the raw seam.
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::leaf_entry_key(id(7), tree_id, pk(1), &rid(1)).expect("key")),
        Bytes::from(vec![0xde, 0xad, 0xbe, 0xef]),
    )
    .await
    .expect("raw put");
    raw.commit().await.expect("commit");

    let error = train(&backend, &manifest, &key, pk(1))
        .await
        .expect_err("garbage Leaf Entry");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn training_loads_the_complete_source_across_pages_and_batches() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let key = tree_key(1);

    // 1,100 entries exceed one 1,024-item scan page and one 128-record load
    // batch. IDs sort canonically in vector order; exact halves keep every
    // expected mean exactly representable.
    let records: Vec<(Bytes, f32)> = (0..1_100_u32)
        .map(|index| {
            (
                Bytes::from(format!("r{index:04}").into_bytes()),
                index as f32,
            )
        })
        .collect();
    seed_leaf_source(&backend, &manifest, &key, &records).await;

    // The source mean 549.5 ties between entries 0 and 1099; the smaller ID
    // seeds left, so the stable balanced split is the lower half against the
    // upper half.
    let trained = train(&backend, &manifest, &key, pk(1))
        .await
        .expect("trained");
    assert_eq!(trained.left(), &PartitionCentroid::new(&[274.5]).unwrap());
    assert_eq!(trained.right(), &PartitionCentroid::new(&[824.5]).unwrap());
}

#[tokio::test]
async fn an_unbound_transaction_is_rejected() {
    let backend = MemoryBackend::new();

    let raw = backend.begin_read().await.expect("begin read");
    let txn = ReadLogicalTxn::bootstrap(raw);
    let error = train_split_centroids(txn, tid(2), pk(1))
        .await
        .expect_err("unbound transaction");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
}

#[tokio::test]
async fn cosine_split_persists_dispersion_of_the_balanced_training_members() {
    let backend = MemoryBackend::new();
    let manifest = cosine_manifest();
    let key = tree_key(1);
    seed_leaf_source(
        &backend,
        &manifest,
        &key,
        &[
            (rid(0), -1.0),
            (rid(1), 1.0),
            (rid(2), 1.0),
            (rid(3), 1.0),
            (rid(4), 1.0),
            (rid(5), 1.0),
        ],
    )
    .await;
    let trained = train(&backend, &manifest, &key, pk(1)).await.unwrap();
    let mut sigma = [trained.left().dispersion(), trained.right().dispersion()];
    sigma.sort_by(f64::total_cmp);
    assert_eq!(sigma[0], 0.0);
    assert!((sigma[1] - (8.0_f64 / 9.0).sqrt()).abs() < 1e-7);
}
