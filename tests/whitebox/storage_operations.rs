//! Typed logical-storage operation contract tests.

use bytes::Bytes;
use ktann::api::{
    DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric,
    Value,
};
use ktann::storage::backend::{AdmissionBudget, Backend, HardLimits, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, TreeKey, VerifyKey};
use ktann::storage::values::{
    IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, LeafEntry, PartitionHeader,
    PartitionTransition, TreeManifest, VectorRecord,
};
use ktann::storage::{MutationBuilder, ReadLogicalTxn, TransactionSize, WriteLogicalTxn};

use ktann_memory::{MemoryBackend, MemoryWriteTxn, test_support::TestConfig};

use crate::support::builders::{id, pk, tid};

fn manifest() -> IndexManifest {
    IndexManifest::new(
        IndexLifecycle::Active,
        id(7),
        IndexConfig::new(1, Metric::L2).expect("valid config"),
        [7; 32],
    )
    .expect("valid manifest")
}

fn manifest_with_filter_field() -> IndexManifest {
    let config = IndexConfig::new(1, Metric::L2)
        .expect("valid config")
        .with_fields(vec![
            FieldSchema::new("tag", DataType::I64).expect("valid field"),
        ])
        .expect("valid fields");
    IndexManifest::new(IndexLifecycle::Active, id(7), config, [7; 32]).expect("valid manifest")
}

fn tree_key() -> TreeKey {
    TreeKey::encode(&[], &[]).expect("empty Tree Key is canonical")
}

fn record_key(record_id: &'static [u8]) -> Bytes {
    Bytes::from(keys::record_key(id(7), &Bytes::from_static(record_id)).expect("record key"))
}

fn record(manifest: &IndexManifest) -> Bytes {
    Bytes::from(
        VectorRecord::new(vec![1.0_f32], Vec::<Value>::new())
            .encode(manifest)
            .expect("encode record"),
    )
}

#[tokio::test]
async fn absent_point_and_batch_reads_preserve_shape() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);

    assert_eq!(
        txn.get_raw(record_key(b"missing")).await.expect("get"),
        None
    );

    let keys = vec![record_key(b"a"), record_key(b"b"), record_key(b"a")];
    assert_eq!(
        txn.batch_get_raw(keys).await.expect("batch get"),
        vec![None, None, None]
    );
    assert!(
        txn.batch_get_raw(Vec::new())
            .await
            .expect("empty batch")
            .is_empty()
    );
}

#[tokio::test]
async fn namespace_manifest_and_name_directory_operations_are_typed() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let name = IndexName::new("documents").expect("valid name");
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn =
        WriteLogicalTxn::bootstrap(raw, backend.hard_limits(), backend.admission_budget());

    assert_eq!(
        txn.get_raw_for_update(Bytes::from(keys::name_directory_key(&name)))
            .await
            .expect("check name"),
        None
    );

    let mut mutations = txn.mutations();
    mutations
        .put_bytes(
            keys::name_directory_key(&name),
            IndexNameEntry::new(id(7)).encode(),
        )
        .expect("queue name");
    mutations
        .put_bytes(
            keys::manifest_key(id(7)),
            manifest.encode().expect("encode manifest"),
        )
        .expect("queue manifest");
    mutations
        .put_bytes(
            keys::index_id_allocator_key(),
            IndexIdAllocator::new(7).encode(),
        )
        .expect("queue allocator");
    txn.apply_final(mutations).await.expect("apply mutations");
    txn.commit().await.expect("commit");

    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    assert_eq!(
        IndexIdAllocator::decode(
            txn.get_raw(Bytes::from(keys::index_id_allocator_key()))
                .await
                .expect("allocator")
                .expect("present")
        )
        .expect("decode allocator"),
        IndexIdAllocator::new(7)
    );
    assert_eq!(
        IndexNameEntry::decode(
            txn.get_raw(Bytes::from(keys::name_directory_key(&name)))
                .await
                .expect("name entry")
                .expect("present")
        )
        .expect("decode name entry"),
        IndexNameEntry::new(id(7))
    );
    assert_eq!(
        IndexManifest::decode_for_id(
            id(7),
            txn.get_raw(Bytes::from(keys::manifest_key(id(7))))
                .await
                .expect("manifest")
                .expect("present")
        )
        .expect("decode manifest"),
        manifest
    );
}

#[tokio::test]
async fn partition_scans_decode_mixed_families_and_page_without_read_ahead() {
    let backend = MemoryBackend::new();
    let manifest = manifest_with_filter_field();
    let tree_key = tree_key();
    let partition = pk(1);
    let mut txn = index_write_txn(&backend, &manifest).await;
    let mut mutations = txn.mutations();

    for record_id in [b"b".as_slice(), b"a"] {
        mutations
            .put_bytes(
                record_key(record_id),
                VectorRecord::new(vec![1.0_f32], vec![Value::I64(1)])
                    .encode(&manifest)
                    .expect("encode record"),
            )
            .expect("queue record");
        mutations
            .put_bytes(
                keys::leaf_entry_key(id(7), tid(1), partition, &Bytes::copy_from_slice(record_id))
                    .expect("leaf entry key"),
                LeafEntry::new(vec![Value::I64(1)], Bytes::from_static(&[0; 36]))
                    .encode(&manifest)
                    .expect("encode leaf entry"),
            )
            .expect("queue Leaf Entry");
    }
    for (entry_key, value) in crate::support::builders::header_entries(
        id(7),
        tid(1),
        partition,
        PartitionHeader::new(1, 2, 9, None, PartitionTransition::Ready).expect("valid header"),
    ) {
        mutations.put_bytes(entry_key, value).expect("queue header");
    }
    mutations
        .put_bytes(
            keys::tree_manifest_key(id(7), &tree_key),
            TreeManifest::new(tid(1), pk(1)).encode(),
        )
        .expect("queue Tree Manifest");

    txn.apply_final(mutations).await.expect("apply mutations");
    txn.commit().await.expect("commit");

    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let range = keys::partition_range(id(7), tid(1), partition);
    let mut cursor = None;
    let mut kinds = Vec::new();
    loop {
        let (items, next) = txn
            .scan_raw(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 2,
                    byte_limit: usize::MAX,
                },
            )
            .await
            .expect("partition scan");
        for (raw_key, _) in items {
            let kind = match keys::decode_for_verify(&[], &raw_key).expect("decode key") {
                VerifyKey::Header { .. } => "header",
                VerifyKey::LeafEntry { .. } => "leaf_entry",
                other => panic!("unexpected key {other:?}"),
            };
            kinds.push(kind);
        }
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(kinds, vec!["header", "leaf_entry", "leaf_entry"]);

    let leaf_range = keys::leaf_entry_range(id(7), tid(1), partition);
    let (items, next) = txn
        .scan_raw(
            &leaf_range,
            None,
            ScanLimits {
                item_limit: 10,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("Leaf Entry scan");
    assert_eq!(items.len(), 2);
    for (raw_key, raw_value) in items {
        let _ = keys::parse_raw_leaf_entry_id(leaf_range.start(), &raw_key).expect("leaf id");
        let _ = LeafEntry::decode(&manifest, &raw_value).expect("decode leaf entry");
    }
    assert!(next.is_none());
}

/// Seeds a committed Vector Record with trailing noncanonical bytes under
/// key "requested", for fail-closed decode tests.
async fn seed_corrupt_record(backend: &MemoryBackend, manifest: &IndexManifest) {
    let mut corrupt = VectorRecord::new(vec![1.0_f32], Vec::<Value>::new())
        .encode(manifest)
        .expect("encode record");
    corrupt.push(0xFF);
    let raw_key =
        keys::record_key(id(7), &Bytes::from_static(b"requested")).expect("encode record key");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(Bytes::from(raw_key), Bytes::from(corrupt))
        .await
        .expect("seed corruption");
    raw.commit().await.expect("commit corruption");
}

#[tokio::test]
async fn reads_and_scans_fail_closed_on_corrupt_record_bytes() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_corrupt_record(&backend, &manifest).await;

    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let raw_val = txn
        .get_raw(record_key(b"requested"))
        .await
        .expect("raw read")
        .expect("seeded record");
    assert_eq!(
        VectorRecord::decode(&manifest, &raw_val)
            .expect_err("corrupt record bytes must fail closed")
            .kind(),
        ErrorKind::Corruption
    );

    let range = keys::index_range(id(7));
    let (items, _) = txn
        .scan_raw(
            &range,
            None,
            ScanLimits {
                item_limit: 10,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("raw scan");
    assert_eq!(items.len(), 1);
    assert_eq!(
        VectorRecord::decode(&manifest, &items[0].1)
            .expect_err("scanned corrupt record bytes must fail closed")
            .kind(),
        ErrorKind::Corruption
    );

    let mut wtxn = index_write_txn(&backend, &manifest).await;
    let raw_val = wtxn
        .get_raw_for_update(record_key(b"requested"))
        .await
        .expect("raw read for update")
        .expect("seeded record");
    assert_eq!(
        VectorRecord::decode(&manifest, &raw_val)
            .expect_err("corrupt existing value must fail closed")
            .kind(),
        ErrorKind::Corruption
    );
    wtxn.rollback().await;
}

#[test]
fn mutation_builder_enforces_count_and_byte_limits_without_partial_change() {
    let manifest = manifest();
    let hard_limits = HardLimits {
        max_key_bytes: 1_024,
        max_value_bytes: 4_096,
    };
    let count_budget = AdmissionBudget {
        max_mutations: 2,
        max_mutation_bytes: usize::MAX,
        mutation_key_overhead_bytes: 0,
    };
    let mut builder = MutationBuilder::for_index(&manifest, hard_limits, count_budget);
    builder
        .delete_bytes(record_key(b"a"))
        .expect("first delete");
    builder
        .delete_bytes(record_key(b"b"))
        .expect("second delete");
    let full_size = builder.size();
    let error = builder
        .delete_bytes(record_key(b"c"))
        .expect_err("third mutation exceeds count");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(builder.size(), full_size);

    let generous_budget = AdmissionBudget {
        max_mutations: 1,
        max_mutation_bytes: usize::MAX,
        mutation_key_overhead_bytes: 0,
    };
    let mut sizing = MutationBuilder::for_index(&manifest, hard_limits, generous_budget);
    sizing
        .put_bytes(record_key(b"sized"), record(&manifest))
        .expect("sizing mutation");
    let exact_bytes = sizing.size().bytes();

    let byte_budget = AdmissionBudget {
        max_mutations: 1,
        max_mutation_bytes: exact_bytes - 1,
        mutation_key_overhead_bytes: 0,
    };
    let mut limited = MutationBuilder::for_index(&manifest, hard_limits, byte_budget);
    let error = limited
        .put_bytes(record_key(b"sized"), record(&manifest))
        .expect_err("mutation exceeds byte budget");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(limited.size(), TransactionSize::default());
}

#[test]
fn mutation_builder_enforces_hard_limits_and_scope() {
    let manifest = manifest();
    let hard_limits = HardLimits {
        max_key_bytes: 1,
        max_value_bytes: 4_096,
    };
    let budget = AdmissionBudget {
        max_mutations: 10,
        max_mutation_bytes: usize::MAX,
        mutation_key_overhead_bytes: 0,
    };
    let mut builder = MutationBuilder::for_index(&manifest, hard_limits, budget);
    let error = builder
        .delete_bytes(record_key(b"a"))
        .expect_err("logical key exceeds hard limit");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(builder.size(), TransactionSize::default());

    let mut builder = MutationBuilder::for_index(
        &manifest,
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        },
        budget,
    );
    let foreign_key =
        Bytes::from(keys::record_key(id(99), &Bytes::from_static(b"a")).expect("foreign key"));
    let error = builder
        .delete_bytes(foreign_key)
        .expect_err("foreign index key");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(builder.size(), TransactionSize::default());
}

#[tokio::test]
async fn tree_local_inputs_must_match_the_bound_tree_key_schema() {
    let config = IndexConfig::new(1, Metric::L2)
        .expect("valid base config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).expect("valid field"),
        ])
        .expect("valid schema")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid Tree Key fields");
    let manifest =
        IndexManifest::new(IndexLifecycle::Active, id(7), config, [7; 32]).expect("valid manifest");
    let wrong_tree_key = TreeKey::encode(
        &[DataType::String],
        &[Value::string("wrong schema").expect("valid string")],
    )
    .expect("valid Tree Key under another schema");

    let backend = MemoryBackend::new();
    let zero_manifest = self::manifest();
    let mut zero_txn =
        ReadLogicalTxn::for_index(backend.begin_read().await.expect("read"), &zero_manifest);
    let error = zero_txn
        .scan_raw(
            &keys::partition_range(id(7), tid(2), pk(1)),
            None,
            ScanLimits {
                item_limit: 10,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect_err("zero-Tree-Key range must reject non-initial TreeId");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let mut builder = MutationBuilder::for_index(
        &manifest,
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        },
        AdmissionBudget {
            max_mutations: 1,
            max_mutation_bytes: 1_024,
            mutation_key_overhead_bytes: 0,
        },
    );
    let error = builder
        .delete_bytes(keys::tree_manifest_key(id(7), &wrong_tree_key))
        .expect_err("typed key must reject a foreign Tree Key schema");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(builder.size(), TransactionSize::default());
}

#[tokio::test]
async fn range_clear_is_included_in_transaction_admission() {
    let config = TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 1,
            max_mutation_bytes: 1_024,
            mutation_key_overhead_bytes: 0,
        },
        ..TestConfig::default()
    };
    let backend = MemoryBackend::with_test_config(config);
    let manifest = manifest();
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let range = keys::index_range(id(7));
    let expected_bytes = range.start().len() + range.end().len();

    txn.clear_range(&range).await.expect("clear range");
    assert_eq!(txn.size().mutations(), 1);
    assert_eq!(txn.size().bytes(), expected_bytes);
    let mut mutations = txn.mutations();
    let error = mutations
        .delete_bytes(record_key(b"over-budget"))
        .expect_err("range clear consumes the mutation budget");
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    txn.commit().await.expect("commit clear");

    let history = backend.history();
    let committed = history.last().expect("one commit history entry");
    assert_eq!(committed.mutations, 1);
    assert_eq!(committed.mutation_bytes, expected_bytes);
}

#[tokio::test]
async fn applying_a_builder_charges_its_exact_final_size() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        &manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    let mut mutations = txn.mutations();
    mutations
        .put_bytes(record_key(b"z"), record(&manifest))
        .expect("queue z");
    mutations
        .put_bytes(record_key(b"a"), record(&manifest))
        .expect("queue a");
    mutations
        .delete_bytes(record_key(b"z"))
        .expect("replace z put with delete");
    let expected = mutations.size();

    txn.apply_final(mutations).await.expect("apply");
    assert_eq!(txn.size(), expected);
    txn.commit().await.expect("commit");

    let history = backend.history();
    let committed = history.last().expect("one commit history entry");
    assert_eq!(committed.mutations, expected.mutations());
    assert_eq!(committed.mutation_bytes, expected.bytes());
    assert_eq!(committed.distinct_keys, expected.mutations());
}

#[tokio::test]
async fn get_for_update_at_exhausted_budget_establishes_conflict() {
    let config = TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 1,
            max_mutation_bytes: 1_024,
            mutation_key_overhead_bytes: 0,
        },
        ..TestConfig::default()
    };
    let backend = MemoryBackend::with_test_config(config);
    let name = IndexName::new("documents").expect("valid name");
    let limits = backend.hard_limits();
    let budget = backend.admission_budget();

    // Seed a committed name-directory entry.
    {
        let raw = backend.begin_write().await.expect("begin seed");
        let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
        txn.put_bytes(
            keys::name_directory_key(&name),
            IndexNameEntry::new(id(7)).encode(),
        )
        .await
        .expect("seed put");
        txn.commit().await.expect("commit seed");
    }

    // Fill this transaction's mutation budget; an update-protected read must
    // still succeed and establish a conflict.
    let raw = backend.begin_write().await.expect("begin writer");
    let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
    txn.put_bytes(
        keys::index_id_allocator_key(),
        IndexIdAllocator::new(1).encode(),
    )
    .await
    .expect("fill budget");
    let existing = txn
        .get_raw_for_update(Bytes::from(keys::name_directory_key(&name)))
        .await
        .expect("read existing at full budget")
        .expect("seeded name entry");
    assert_eq!(
        IndexNameEntry::decode(&existing).expect("decode name entry"),
        IndexNameEntry::new(id(7))
    );

    // A concurrent overwrite of the same key must conflict with the
    // update-protected read.
    let raw = backend.begin_write().await.expect("begin concurrent");
    let mut concurrent = WriteLogicalTxn::bootstrap(raw, limits, budget);
    concurrent
        .put_bytes(
            keys::name_directory_key(&name),
            IndexNameEntry::new(id(9)).encode(),
        )
        .await
        .expect("concurrent put");
    concurrent.commit().await.expect("concurrent commit");

    let error = txn.commit().await.expect_err("protected read conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);
}

#[tokio::test]
async fn scan_rejects_foreign_index_range() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let foreign_range = keys::tree_manifest_range(id(99));
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let error = txn
        .scan_raw(
            &foreign_range,
            None,
            ScanLimits {
                item_limit: 10,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect_err("range built for a different Logical Index must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
}

#[tokio::test]
async fn reading_a_manifest_with_different_immutable_config_fails_closed() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    let different = IndexManifest::new(
        IndexLifecycle::Active,
        id(7),
        IndexConfig::new(2, Metric::L2).expect("valid config"),
        [7; 32],
    )
    .expect("valid manifest");

    // Seed a Manifest whose immutable config disagrees with the bound manifest.
    let bytes = different.encode().expect("encode manifest");
    {
        let mut raw = backend.begin_write().await.expect("begin write");
        raw.put(Bytes::from(keys::manifest_key(id(7))), Bytes::from(bytes))
            .await
            .expect("seed manifest");
        raw.commit().await.expect("commit manifest");
    }

    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let raw_manifest = txn
        .get_raw(Bytes::from(keys::manifest_key(id(7))))
        .await
        .expect("raw read")
        .expect("seeded manifest");
    let error = IndexManifest::decode_matching(&manifest, &raw_manifest)
        .expect_err("different immutable config must fail closed");
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

/// Seeds one committed Record value and resets the backend call counters.
async fn seed_record(backend: &MemoryBackend, record_id: &'static [u8]) {
    let manifest = manifest();
    let limits = backend.hard_limits();
    let budget = backend.admission_budget();
    let raw = backend.begin_write().await.expect("begin seed");
    let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
    txn.put_bytes(record_key(record_id), record(&manifest))
        .await
        .expect("seed record");
    txn.commit().await.expect("commit seed");
    backend.reset_operation_counts();
}

async fn index_write_txn<'b, 'm>(
    backend: &'b MemoryBackend,
    manifest: &'m IndexManifest,
) -> WriteLogicalTxn<'m, MemoryWriteTxn<'b>> {
    let raw = backend.begin_write().await.expect("begin write");
    WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    )
}

/// Repeated cold keys must consume only one backend read slot per key,
/// including absent keys and cached snapshot reads upgraded for update.
#[tokio::test]
async fn batch_reads_deduplicate_misses_and_preserve_positions() {
    let backend = MemoryBackend::with_test_config(TestConfig {
        max_batch_size: 2,
        ..TestConfig::default()
    });
    let manifest = manifest();
    seed_record(&backend, b"present").await;
    let mut txn = index_write_txn(&backend, &manifest).await;
    let keys = vec![
        record_key(b"present"),
        record_key(b"absent"),
        record_key(b"present"),
        record_key(b"absent"),
        record_key(b"present"),
    ];
    let rec = record(&manifest);
    let expected = vec![Some(rec.clone()), None, Some(rec.clone()), None, Some(rec)];
    assert_eq!(
        txn.batch_get_raw(keys.clone())
            .await
            .expect("two native keys"),
        expected
    );
    assert_eq!(backend.operation_counts().batch_get, 1);
    // Protecting cached keys reads nothing more and protects them once.
    assert_eq!(
        txn.batch_get_raw_for_update(keys.clone())
            .await
            .expect("two conflict keys"),
        expected,
    );
    assert_eq!(backend.operation_counts().batch_get, 1);
    assert_eq!(backend.operation_counts().protect, 1);
    assert_eq!(
        txn.batch_get_raw_for_update(keys)
            .await
            .expect("cached batch"),
        expected
    );
    assert_eq!(backend.operation_counts().batch_get, 1);
    assert_eq!(backend.operation_counts().protect, 1);
    txn.rollback().await;
}

#[tokio::test]
async fn repeat_reads_reuse_the_transaction_cache() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_record(&backend, b"cached").await;
    let mut txn = index_write_txn(&backend, &manifest).await;

    // A plain read followed by another plain read hits the backend once.
    let first = txn.get_raw(record_key(b"cached")).await.expect("first get");
    let second = txn
        .get_raw(record_key(b"cached"))
        .await
        .expect("second get");
    assert_eq!(first, second);
    assert_eq!(backend.operation_counts().get, 1);

    // An update-protected read of a key cached by a plain read only protects
    // it: the snapshot value is unchanged, and protection needs no read. A
    // later update-protected read is already protected.
    txn.get_raw_for_update(record_key(b"cached"))
        .await
        .expect("update read");
    txn.get_raw_for_update(record_key(b"cached"))
        .await
        .expect("cached update read");
    assert_eq!(backend.operation_counts().get, 1);
    assert_eq!(backend.operation_counts().protect, 1);

    // A batch read merges cached keys with one native call for the rest, in
    // input order and with duplicates preserved.
    let values = txn
        .batch_get_raw(vec![
            record_key(b"cached"),
            record_key(b"other"),
            record_key(b"cached"),
        ])
        .await
        .expect("batch get");
    assert_eq!(values, vec![first.clone(), None, first]);
    assert_eq!(backend.operation_counts().batch_get, 1);
    // The update-protected batch is served from the cache and protects only
    // the not-yet-protected key.
    txn.batch_get_raw_for_update(vec![record_key(b"cached"), record_key(b"other")])
        .await
        .expect("batch update read");
    assert_eq!(backend.operation_counts().batch_get, 1);
    assert_eq!(backend.operation_counts().protect, 2);
    txn.rollback().await;
}

#[tokio::test]
async fn cached_update_protected_reads_still_conflict() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_record(&backend, b"cached").await;

    let mut txn = index_write_txn(&backend, &manifest).await;
    // The second read is served from the cache, so the transaction reads and
    // protects the key exactly once.
    txn.get_raw_for_update(record_key(b"cached"))
        .await
        .expect("update read");
    txn.get_raw_for_update(record_key(b"cached"))
        .await
        .expect("cached update read");
    assert_eq!(backend.operation_counts().get, 1);
    assert_eq!(backend.operation_counts().protect, 1);
    txn.put_bytes(record_key(b"other"), record(&manifest))
        .await
        .expect("write something");

    let mut concurrent = index_write_txn(&backend, &manifest).await;
    concurrent
        .put_bytes(record_key(b"cached"), record(&manifest))
        .await
        .expect("concurrent put");
    concurrent.commit().await.expect("concurrent commit");

    let error = txn.commit().await.expect_err("cached read conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);
}

#[tokio::test]
async fn writes_invalidate_cached_reads_and_fall_through_to_ryw() {
    let backend = MemoryBackend::new();
    let manifest = manifest();
    seed_record(&backend, b"cached").await;
    let mut txn = index_write_txn(&backend, &manifest).await;

    assert!(
        txn.get_raw(record_key(b"cached"))
            .await
            .expect("get")
            .is_some()
    );
    let updated = Bytes::from(
        VectorRecord::new(vec![2.0_f32], Vec::<Value>::new())
            .encode(&manifest)
            .expect("encode updated"),
    );
    txn.put_bytes(record_key(b"cached"), updated.clone())
        .await
        .expect("overwrite");
    let after_write = txn.get_raw(record_key(b"cached")).await.expect("re-read");
    assert_eq!(after_write, Some(updated));

    txn.delete_bytes(record_key(b"cached"))
        .await
        .expect("delete");
    assert_eq!(
        txn.get_raw(record_key(b"cached")).await.expect("re-read"),
        None
    );
    txn.rollback().await;
}

#[tokio::test]
async fn affected_data_includes_conflicts_prefixes_and_actual_value_bytes() {
    let backend = MemoryBackend::default();
    let mut budget = backend.admission_budget();
    budget.mutation_key_overhead_bytes = 17;
    let mut txn = WriteLogicalTxn::bootstrap(
        backend.begin_write().await.unwrap(),
        backend.hard_limits(),
        budget,
    );
    let name = IndexName::new("graph-budget").unwrap();
    let key = Bytes::from(keys::name_directory_key(&name));
    let key_bytes = key.len();
    let conflict = 2 * (key_bytes + 17) + 64;
    let value = Bytes::from(IndexNameEntry::new(LogicalIndexId::new(1).unwrap()).encode());
    assert!(txn.get_raw_for_update(key.clone()).await.unwrap().is_none());
    assert_eq!(txn.affected_bytes(), conflict);
    txn.batch_get_raw_for_update(vec![key.clone(), key.clone()])
        .await
        .unwrap();
    assert_eq!(
        txn.affected_bytes(),
        conflict,
        "cached conflicts add no native work"
    );
    txn.put_bytes(key.clone(), value).await.unwrap();
    let value_bytes = txn.size().bytes() - key_bytes;
    let write = 3 * (key_bytes + 17) + value_bytes + 64;
    assert_eq!(txn.affected_bytes(), conflict + write);
    txn.get_raw_for_update(key.clone()).await.unwrap();
    assert_eq!(txn.affected_bytes(), conflict + write);
    txn.delete_bytes(key).await.unwrap();
    assert_eq!(
        txn.affected_bytes(),
        conflict + write + 3 * (key_bytes + 17) + 64
    );
    txn.rollback().await;
}
