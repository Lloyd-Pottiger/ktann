//! Public bounded read-only verification contract tests.
//!
//! Every test drives the public `Index::verify` API against the deterministic
//! in-memory backend. A healthy index verifies complete and issue-free —
//! including legal in-flight split states and under concurrent foreground
//! commits — and each injected invariant violation surfaces as a structured,
//! redacted issue of its documented kind. Reaching the issue, object, or
//! memory limit stops the audit with `complete: false`; cancellation and
//! deadline surface as errors. Verification never writes persistent data.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, Metric, Mutation,
    OperationOptions, PartitionKey, Predicate, Record, RuntimeConfig, SearchRequest,
    SynopsisConfig, Value, VerifyIssueKind, VerifyOptions, VerifyReport,
};
use ktann::maintenance::merge;
use ktann::maintenance::split::{self, Advance};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, DrainHeader, IndexIdAllocator, IndexManifest, LeafEntry, OpaquePayload,
    PartitionHeader, PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue,
    RecordLocation, ValueCodec,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn};
use tokio_util::sync::CancellationToken;

use crate::support::{MemoryBackend, TestConfig, audit};

fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

fn tree_key(bucket: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("valid tree key")
}

/// A one-dimensional L2 index: `bucket` is the Tree Key field and `score` a
/// nullable non-key field for projection and synopsis coverage.
fn config() -> IndexConfig {
    config_with(1, None)
}

fn config_with(dimension: usize, partition_entries: Option<(u32, u32)>) -> IndexConfig {
    let config = IndexConfig::new(dimension, Metric::L2)
        .expect("valid config")
        .without_local_graph()
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            FieldSchema::new("score", DataType::I64)
                .expect("valid field")
                .nullable(),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    match partition_entries {
        Some((minimum, maximum)) => config
            .with_leaf_partition_entries(minimum, maximum)
            .and_then(|config| config.with_internal_partition_entries(minimum, maximum))
            .expect("valid partition entries"),
        None => config,
    }
}

fn rid(id: u32) -> Bytes {
    Bytes::from(format!("r{id}"))
}

fn record(id: u32, x: f32, bucket: i64) -> Record {
    Record::new(
        rid(id),
        Arc::from([x]),
        vec![Value::I64(bucket), Value::I64(i64::from(id))],
    )
    .expect("valid record")
}

fn record_wide(id: u32, dimension: usize, bucket: i64) -> Record {
    Record::new(
        rid(id),
        Arc::from(vec![id as f32; dimension]),
        vec![Value::I64(bucket), Value::I64(i64::from(id))],
    )
    .expect("valid record")
}

async fn setup(
    config: IndexConfig,
) -> (MemoryBackend, Runtime<MemoryBackend>, Index<MemoryBackend>) {
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime");
    let index = runtime
        .create_index("verify", config)
        .await
        .expect("create index");
    (backend, runtime, index)
}

async fn insert_all(index: &Index<MemoryBackend>, records: Vec<Record>) {
    // The deterministic backend's default admission budget bounds one
    // transaction, so loads commit in bounded batches.
    for chunk in records.chunks(100) {
        index
            .batch_mutate(chunk.iter().cloned().map(Mutation::Insert).collect())
            .await
            .expect("batch insert");
    }
}

/// Two records in one tree's single root leaf: `r0` scores 0, `r1` scores 1.
async fn two_record_setup() -> (
    MemoryBackend,
    Runtime<MemoryBackend>,
    Index<MemoryBackend>,
    IndexManifest,
) {
    let (backend, runtime, index) = setup(config()).await;
    insert_all(&index, vec![record(0, 0.0, 1), record(1, 1.0, 1)]).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    (backend, runtime, index, manifest)
}

/// Writes one typed but semantically inconsistent value, bypassing the
/// mutation protocol's invariants.
async fn typed_put(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: LogicalKey,
    value: PersistentValue,
) {
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    txn.put(key, value).await.expect("typed put");
    txn.commit().await.expect("commit");
}

async fn raw_put(backend: &MemoryBackend, key: Vec<u8>, value: Bytes) {
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.put(Bytes::from(key), value).await.expect("raw put");
    txn.commit().await.expect("commit");
}

async fn raw_delete(backend: &MemoryBackend, key: Vec<u8>) {
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.delete(Bytes::from(key)).await.expect("raw delete");
    txn.commit().await.expect("commit");
}

async fn read_leaf_entry(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    bucket: i64,
    partition: PartitionKey,
    id: Bytes,
) -> LeafEntry {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, manifest);
    match txn
        .get(LogicalKey::LeafEntry {
            index: manifest.logical_index_id(),
            tree_key: tree_key(bucket),
            partition,
            id,
        })
        .await
        .expect("read leaf entry")
    {
        Some(PersistentValue::LeafEntry(entry)) => entry,
        other => panic!("leaf entry must exist, got {other:?}"),
    }
}

fn kinds(report: &VerifyReport) -> Vec<VerifyIssueKind> {
    report.issues.iter().map(|issue| issue.kind).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_index_verifies_complete() {
    let (_backend, runtime, index) = setup(config()).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete);
    assert!(report.issues.is_empty());
    assert_eq!(report.objects.vector_records, 0);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn healthy_index_verifies_complete_and_writes_nothing() {
    let (backend, runtime, index) = setup(config()).await;
    insert_all(
        &index,
        (0..6_u32)
            .map(|id| record(id, id as f32, i64::from(id % 3)))
            .collect(),
    )
    .await;
    // Six records across three trees, each a single Ready root leaf.

    backend.reset_operation_counts();
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete, "issues: {:?}", report.issues);
    assert!(report.issues.is_empty());
    assert_eq!(report.objects.vector_records, 6);
    assert_eq!(report.objects.record_locations, 6);
    assert_eq!(report.objects.entries, 6);
    // Three root leaves, each with a Header, a Synopsis, and a LeafCenter
    // (transition state is inline).
    assert_eq!(report.objects.partitions, 9);
    // The allocator, the Manifest, six Record/Location pairs, three Tree
    // Manifests, nine partition bodies, and six Leaf Entries.
    assert_eq!(report.objects.total, 32);
    assert_eq!(report.topology.trees, 3);
    assert_eq!(report.topology.partitions, 3);
    assert_eq!(report.topology.max_level, Some(1));
    assert_eq!(report.topology.partitions_by_level.get(&1), Some(&3));
    assert_eq!(report.topology.entries_by_level.get(&1), Some(&6));
    assert_eq!(report.topology.max_entries_by_level.get(&1), Some(&2));
    assert_eq!(report.topology.partition_states.ready, 3);
    assert_eq!(report.topology.actionable_partitions, 0);

    // The audit is read-only: no mutation or clear calls reached the backend.
    let counts = backend.operation_counts();
    assert_eq!(counts.put, 0);
    assert_eq!(counts.delete, 0);
    assert_eq!(counts.batch_mutate, 0);
    assert_eq!(counts.clear_range, 0);
    assert!(counts.get > 0 && counts.scan > 0);

    // The report is deterministic across runs of the same snapshot state.
    let again = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(again.complete && again.issues.is_empty());
    assert_eq!(again.objects, report.objects);
    assert_eq!(again.topology, report.topology);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inflight_split_states_verify_clean() {
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());

    // Verify the over-full Ready leaf, then explicitly expose targets so every
    // committed intermediate split state — ReceivingSplit, DrainingSplit — and
    // the converged post-split tree are verified clean.
    let mut observed_actionable = false;
    let mut observed_transition = false;
    let initial = index
        .verify(VerifyOptions::default())
        .await
        .expect("initial verify");
    assert!(initial.complete && initial.issues.is_empty());
    observed_actionable |= initial.topology.actionable_partitions > 0;
    split::expose_targets(&backend, &manifest, &tree_key(1), pk(1), &retry)
        .await
        .expect("expose targets");
    for step in 0..16_u32 {
        let report = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify");
        assert!(
            report.complete && report.issues.is_empty(),
            "step {step} issues: {:?}",
            report.issues
        );
        observed_actionable |= report.topology.actionable_partitions > 0;
        observed_transition |= report.topology.partition_states.receiving_split > 0
            || report.topology.partition_states.draining_split > 0;
        let outcome = split::advance(&backend, &manifest, &tree_key(1), pk(1), &retry)
            .await
            .expect("advance");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }
    // The split must actually have happened: the tree grew beyond its root.
    let partitions = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions");
    assert!(partitions.len() > 1, "the root split never began");
    assert!(observed_actionable);
    assert!(observed_transition);
    assert!(
        partitions
            .iter()
            .all(|(_, _, header)| header.state() == PartitionState::Ready)
    );
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete && report.issues.is_empty());
    assert_eq!(report.topology.actionable_partitions, 0);
    assert_eq!(report.topology.partition_states.receiving_split, 0);
    assert_eq!(report.topology.partition_states.draining_split, 0);

    // Phase two: over-fill one leaf below the internal root and drive its
    // non-root split. Unlike a root split's targets, these carry ordinary
    // incoming Child Entries from their parent.
    insert_all(&index, (10..14_u32).map(|id| record(id, 5.0, 1)).collect()).await;
    let over_full = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions")
        .into_iter()
        .find(|(_, _, header)| header.level() == 1 && header.entry_count() > 2)
        .map(|(_, partition, _)| partition)
        .expect("an over-full leaf exists");
    for step in 0..16_u32 {
        let report = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify");
        assert!(
            report.complete && report.issues.is_empty(),
            "non-root step {step} issues: {:?}",
            report.issues
        );
        let outcome = split::advance(&backend, &manifest, &tree_key(1), over_full, &retry)
            .await
            .expect("advance");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }
    let partitions = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions");
    assert!(
        partitions
            .iter()
            .all(|(_, _, header)| header.state() == PartitionState::Ready)
    );
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete && report.issues.is_empty());
    assert_eq!(report.topology.trees, 1);
    assert_eq!(report.topology.partitions, partitions.len() as u64);
    assert_eq!(report.topology.max_level, Some(2));
    assert_eq!(
        report.topology.partitions,
        report.topology.partitions_by_level.values().sum()
    );
    assert!(report.topology.partitions_by_level.contains_key(&1));
    assert!(report.topology.partitions_by_level.contains_key(&2));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_leaf_entry_is_reported_and_the_audit_continues() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    raw_put(
        &backend,
        keys::leaf_entry_key(index.logical_index_id(), &tree_key(1), pk(1), &rid(0))
            .expect("leaf entry key"),
        Bytes::from_static(b"not-a-canonical-leaf-entry"),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    // Findings do not truncate: the audit covered everything else.
    assert!(report.complete);
    // The malformed entry reports InvalidEncoding; the exact Header count
    // still says two while one entry decoded, and the record with its
    // location never joined and reports Membership at the end of the walk.
    assert_eq!(
        kinds(&report),
        vec![
            VerifyIssueKind::InvalidEncoding,
            VerifyIssueKind::CountMismatch,
            VerifyIssueKind::Membership,
        ]
    );
    let issue = &report.issues[0];
    assert_eq!(issue.partition_key, pk(1));
    assert_eq!(issue.record_id, Some(rid(0)));
    assert_ne!(issue.tree_key_hash, [0; 32]);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_key_is_reported_with_sentinel_context() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    let mut key = keys::manifest_key(index.logical_index_id());
    key.push(0x00); // a Manifest key with trailing bytes never decodes
    raw_put(&backend, key, Bytes::from_static(b"garbage")).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    // An undecodable key carries no Tree Key, partition, or Record ID
    // context: the zero hash and Partition Key 1 sentinels stand in.
    let issue = &report.issues[0];
    assert_eq!(issue.tree_key_hash, [0; 32]);
    assert_eq!(issue.partition_key, pk(1));
    assert_eq!(issue.record_id, None);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dangling_location_and_orphan_entry_are_membership() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    // The Vector Record of r0 disappears; its Location and Leaf Entry remain.
    raw_delete(
        &backend,
        keys::record_key(index.logical_index_id(), &rid(0)).expect("record key"),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete);
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::Membership, VerifyIssueKind::Membership]
    );
    assert!(
        report
            .issues
            .iter()
            .all(|issue| issue.record_id == Some(rid(0)))
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn record_without_location_is_membership() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    raw_delete(
        &backend,
        keys::location_key(index.logical_index_id(), &rid(0)).expect("location key"),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::Membership, VerifyIssueKind::Membership]
    );
    // The record-side finding has no location context; the entry-side one
    // names the Leaf Entry's position.
    assert_eq!(report.issues[0].tree_key_hash, [0; 32]);
    assert_ne!(report.issues[1].tree_key_hash, [0; 32]);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orphan_payload_is_membership() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let payload = ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"blob")).expect("payload"),
        ))
        .expect("encode payload");
    raw_put(
        &backend,
        keys::payload_key(index.logical_index_id(), &rid(99)).expect("payload key"),
        Bytes::from(payload),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    assert_eq!(report.issues[0].record_id, Some(rid(99)));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn divergent_location_is_membership_on_both_sides() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // The Location names a leaf that is not where the Leaf Entry lives.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Location {
            index: index.logical_index_id(),
            id: rid(0),
        },
        PersistentValue::RecordLocation(RecordLocation::new(tree_key(1), pk(99))),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::Membership, VerifyIssueKind::Membership]
    );
    assert_eq!(report.issues[0].partition_key, pk(1));
    assert_eq!(report.issues[1].partition_key, pk(99));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wrong_header_count_is_count_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Header {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 3, 9, None, PartitionTransition::Ready).expect("header"),
        ),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(report.issues[0].partition_key, pk(1));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_parent_hint_and_stray_ready_centroid_are_verified() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // Stray LogicalKey::Centroid on a Ready partition surfaces Reachability.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Centroid {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
        },
        PersistentValue::PartitionCentroid(ktann::storage::values::PartitionCentroid::new(vec![
            0.0,
        ])),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Reachability]);
    assert_eq!(report.issues[0].partition_key, pk(1));
    raw_delete(
        &backend,
        keys::centroid_key(index.logical_index_id(), &tree_key(1), pk(1)),
    )
    .await;

    // Non-zero parent_hint on root fails closed on decode as InvalidEncoding.
    let bad_root = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 2, 1, Some(pk(2)), PartitionTransition::Ready).expect("header"),
        ))
        .expect("encode bad root header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(
            index.logical_index_id(),
            &tree_key(1),
            pk(1),
        )),
        Bytes::from(bad_root),
    )
    .await
    .expect("put bad root header");
    raw.commit().await.expect("commit");
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::InvalidEncoding && issue.partition_key == pk(1)
        }),
        "expected InvalidEncoding on root with non-zero parent_hint, got {:?}",
        report.issues
    );

    // Root in Merging (even with legal parent_hint = None) fails closed as InvalidEncoding.
    let merging_root = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 2, 1, None, PartitionTransition::Merging).expect("header"),
        ))
        .expect("encode merging root header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(
            index.logical_index_id(),
            &tree_key(1),
            pk(1),
        )),
        Bytes::from(merging_root),
    )
    .await
    .expect("put merging root header");
    raw.commit().await.expect("commit");
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        report.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::InvalidEncoding && issue.partition_key == pk(1)
        }),
        "expected InvalidEncoding on ROOT in Merging, got {:?}",
        report.issues
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_incoming_child_reference_is_membership() {
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    for _ in 0..16 {
        let outcome = split::advance(&backend, &manifest, &tree_key(1), pk(1), &retry)
            .await
            .expect("advance root split");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }

    // Build a 3-level tree where two level-2 parents both hold a ChildEntry to
    // the same level-1 leaf (pk(2)), keeping counts exact so only dual parent
    // ownership fires. Offline `Index::verify` must report Membership for the
    // doubly owned child (ADR 0019).
    let id = index.logical_index_id();
    let tk = tree_key(1);
    let hdr = |partition: PartitionKey, level, count, children: &[(PartitionKey, f32)]| {
        let mut digest = 0_u128;
        for &(child, c) in children {
            digest = digest.wrapping_add(ktann::storage::values::child_entry_digest_u128(
                child,
                &[c],
                0.0,
            ));
        }
        let parent_hint = (partition != pk(1)).then_some(pk(1));
        PersistentValue::PartitionHeader(
            PartitionHeader::new_internal(
                level,
                count,
                1,
                parent_hint,
                PartitionTransition::Ready,
                u64::from(count),
                0,
                0,
                digest.to_be_bytes(),
            )
            .expect("header"),
        )
    };
    let edge = |centroid| PersistentValue::ChildEntry(ChildEntry::new(vec![centroid]));
    // Remove root's direct edges to leaves pk(2) and pk(3) and any prior
    // ChildDeltas from the real root split so epoch 1 is clean, then wire:
    // pk(1) (L3) -> pk(4) (L2, owns pk(2)) and pk(5) (L2, owns pk(2) and pk(3)).
    raw_delete(&backend, keys::child_entry_key(id, &tk, pk(1), pk(2))).await;
    raw_delete(&backend, keys::child_entry_key(id, &tk, pk(1), pk(3))).await;
    let index_page = backend
        .begin_read()
        .await
        .expect("read")
        .scan(
            &keys::index_range(id),
            ScanLimits {
                item_limit: 4096,
                byte_limit: 4 << 20,
            },
        )
        .await
        .expect("scan index");
    for item in index_page.items() {
        if matches!(
            keys::decode_key(&[DataType::I64], item.key()),
            Ok(LogicalKey::ChildDelta { partition, .. }) if partition == pk(1)
        ) {
            raw_delete(&backend, item.key().to_vec()).await;
        }
    }
    for (k, v) in [
        (
            LogicalKey::TreeManifest {
                index: id,
                tree_key: tk.clone(),
            },
            PersistentValue::TreeManifest(ktann::storage::values::TreeManifest::new(pk(5))),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_key: tk.clone(),
                partition: pk(1),
            },
            hdr(pk(1), 3, 2, &[(pk(4), 0.0), (pk(5), 10.0)]),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_key: tk.clone(),
                partition: pk(4),
            },
            hdr(pk(4), 2, 1, &[(pk(2), 0.0)]),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_key: tk.clone(),
                partition: pk(5),
            },
            hdr(pk(5), 2, 2, &[(pk(2), 0.0), (pk(3), 10.0)]),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_key: tk.clone(),
                partition: pk(1),
                child: pk(4),
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_key: tk.clone(),
                partition: pk(1),
                child: pk(5),
            },
            edge(10.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_key: tk.clone(),
                partition: pk(4),
                child: pk(2),
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_key: tk.clone(),
                partition: pk(5),
                child: pk(2),
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_key: tk.clone(),
                partition: pk(5),
                child: pk(3),
            },
            edge(10.0),
        ),
    ] {
        typed_put(&backend, &manifest, k, v).await;
    }

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    assert_eq!(report.issues[0].partition_key, pk(2));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_synopsis_is_not_conservative() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // Overwrite the leaf's Synopsis with the canonical empty one: it no
    // longer covers the entries the audit recomputes.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Synopsis {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
        },
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::SynopsisNotConservative]
    );
    assert_eq!(report.issues[0].partition_key, pk(1));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edited_leaf_projection_is_record_projection_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // Rewrite r0's Leaf Entry with a different non-key field. The new value
    // stays inside the stored Synopsis, so only the projection check fires.
    let original = read_leaf_entry(&backend, &manifest, 1, pk(1), rid(0)).await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafEntry {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
            id: rid(0),
        },
        PersistentValue::LeafEntry(LeafEntry::new(
            vec![Value::I64(1)],
            original.rabitq().clone(),
        )),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    assert_eq!(report.issues[0].record_id, Some(rid(0)));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn allocator_below_index_is_count_mismatch() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    let encoded = ValueCodec::bootstrap()
        .encode(&PersistentValue::IndexIdAllocator(IndexIdAllocator::new(0)))
        .expect("encode allocator");
    raw_put(
        &backend,
        keys::index_id_allocator_key(),
        Bytes::from(encoded),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    // The allocator is namespace state: sentinel context.
    assert_eq!(report.issues[0].tree_key_hash, [0; 32]);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn object_and_memory_limits_truncate() {
    // The two-record index owns exactly twelve logical objects: the
    // allocator, the Manifest, two Record/Location pairs, one Tree Manifest,
    // three partition bodies (Header, Synopsis, and LeafCenter), and two Leaf
    // Entries.
    let (_backend, runtime, index, _manifest) = two_record_setup().await;

    // The exact object boundary still completes; one less truncates.
    let exact = index
        .verify(
            VerifyOptions::default()
                .with_object_limit(12)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(exact.complete);
    assert_eq!(exact.objects.total, 12);
    let truncated = index
        .verify(
            VerifyOptions::default()
                .with_object_limit(11)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(!truncated.complete);
    assert_eq!(truncated.objects.total, 11);

    // A tiny memory limit cannot hold the first scan page.
    let truncated = index
        .verify(
            VerifyOptions::default()
                .with_memory_limit_bytes(64)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(!truncated.complete);
    assert_eq!(truncated.objects.total, 1);
    assert!(truncated.issues.is_empty());
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn issue_limit_truncates() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    for suffix in [0x00_u8, 0x01_u8] {
        let mut key = keys::manifest_key(index.logical_index_id());
        key.push(suffix);
        raw_put(&backend, key, Bytes::from_static(b"garbage")).await;
    }
    let report = index
        .verify(
            VerifyOptions::default()
                .with_issue_limit(1)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(!report.complete);
    assert_eq!(report.issues.len(), 1);
    assert_eq!(report.issues[0].kind, VerifyIssueKind::InvalidEncoding);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_or_expired_verify_is_an_error() {
    let (_backend, runtime, index, _manifest) = two_record_setup().await;
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let options = VerifyOptions::default()
        .with_operation_options(OperationOptions::default().with_cancellation(cancellation));
    let error = index.verify(options).await.expect_err("cancelled verify");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let options = VerifyOptions::default()
        .with_operation_options(OperationOptions::default().with_deadline(Instant::now()));
    let error = index.verify(options).await.expect_err("expired verify");
    assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancellation_stops_a_long_audit() {
    let (_backend, runtime, index) = setup(config_with(8, None)).await;
    insert_all(
        &index,
        (0..4_000_u32)
            .map(|id| record_wide(id, 8, i64::from(id % 3)))
            .collect(),
    )
    .await;

    let cancellation = CancellationToken::new();
    let options = VerifyOptions::default().with_operation_options(
        OperationOptions::default().with_cancellation(cancellation.clone()),
    );
    let audit = tokio::spawn({
        let index = index.clone();
        async move { index.verify(options).await }
    });
    // The audit recomputes every record's quantization; four thousand
    // records take far longer than this delay, so the token fires mid-walk.
    tokio::time::sleep(Duration::from_millis(10)).await;
    cancellation.cancel();
    let error = audit
        .await
        .expect("audit task did not panic")
        .expect_err("cancelled audit");
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_foreground_mutations_never_produce_phantom_issues() {
    let (_backend, runtime, index) = setup(config()).await;
    insert_all(
        &index,
        (0..300_u32)
            .map(|id| record(id, id as f32, i64::from(id % 3)))
            .collect(),
    )
    .await;

    let audit = tokio::spawn({
        let index = index.clone();
        async move { index.verify(VerifyOptions::default()).await }
    });
    let mut tasks = Vec::new();
    for worker in 0..4_u32 {
        let index = index.clone();
        tasks.push(tokio::spawn(async move {
            for n in 0..25_u32 {
                let id = 1_000 + worker * 25 + n;
                index
                    .insert(record(id, id as f32, i64::from(id % 3)))
                    .await
                    .expect("insert");
            }
        }));
    }
    // The audit's pinned snapshot is a committed healthy state no matter how
    // the concurrent inserts interleave it.
    let report = audit
        .await
        .expect("audit task did not panic")
        .expect("verify");
    assert!(report.complete, "issues: {:?}", report.issues);
    assert!(report.issues.is_empty());
    for task in tasks {
        task.await.expect("insert task did not panic");
    }
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_index_verify_fails_closed() {
    let (_backend, runtime, index) = setup(config()).await;
    runtime.drop_index("verify").await.expect("drop index");
    let error = index
        .verify(VerifyOptions::default())
        .await
        .expect_err("dropped index");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corruption_in_one_index_does_not_leak_into_another() {
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), crate::support::manual_maintenance_config())
        .expect("runtime");
    let first = runtime
        .create_index("first", config())
        .await
        .expect("create first");
    let second = runtime
        .create_index("second", config())
        .await
        .expect("create second");
    insert_all(&first, vec![record(0, 0.0, 1)]).await;
    insert_all(&second, vec![record(1, 1.0, 1)]).await;

    let mut key = keys::manifest_key(second.logical_index_id());
    key.push(0x00);
    raw_put(&backend, key, Bytes::from_static(b"garbage")).await;

    let clean = first
        .verify(VerifyOptions::default())
        .await
        .expect("verify first");
    assert!(clean.complete && clean.issues.is_empty());
    let dirty = second
        .verify(VerifyOptions::default())
        .await
        .expect("verify second");
    assert_eq!(kinds(&dirty), vec![VerifyIssueKind::InvalidEncoding]);
    assert_eq!(dirty.issues[0].logical_index_id, second.logical_index_id());
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receiving_split_sidecar_invariants_are_verified() {
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());

    // Stray DrainHeader / DrainSynopsis on a Ready leaf fail closed as Reachability.
    let (backend, runtime, index, manifest) = two_record_setup().await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainHeader {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
        },
        PersistentValue::DrainHeader(DrainHeader::empty(pk(99))),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Reachability]);
    raw_delete(
        &backend,
        keys::drain_header_key(index.logical_index_id(), &tree_key(1), pk(1)),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainSynopsis {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: pk(1),
        },
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Reachability]);
    runtime.shutdown().await.expect("shutdown");

    // Expose and drain a root split into ReceivingSplit targets, then inject
    // sidecar defects one at a time.
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    split::expose_targets(&backend, &manifest, &tree_key(1), pk(1), &retry)
        .await
        .expect("expose");
    split::drain_batch(&backend, &manifest, &tree_key(1), pk(1), &retry)
        .await
        .expect("drain");

    // Healthy mid-drain ReceivingSplit verifies clean and reports combined entry totals.
    let clean = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        clean.complete && clean.issues.is_empty(),
        "{:?}",
        clean.issues
    );
    assert_eq!(clean.topology.entries_by_level.get(&1), Some(&4));

    // Combined count mismatch on DrainHeader surfaces CountMismatch.
    let target = pk(2);
    let orig_drain = {
        let raw = backend.begin_read().await.expect("read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        match txn
            .get(LogicalKey::DrainHeader {
                index: index.logical_index_id(),
                tree_key: tree_key(1),
                partition: target,
            })
            .await
            .expect("get drain header")
        {
            Some(PersistentValue::DrainHeader(h)) => h,
            other => panic!("expected drain header, got {other:?}"),
        }
    };
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainHeader {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: target,
        },
        PersistentValue::DrainHeader(DrainHeader::new(
            orig_drain.source(),
            orig_drain.entry_count() + 1,
            orig_drain.cache_epoch(),
        )),
    )
    .await;
    let mismatch = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&mismatch), vec![VerifyIssueKind::CountMismatch]);

    // Mismatched DrainHeader.source surfaces Reachability.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainHeader {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: target,
        },
        PersistentValue::DrainHeader(DrainHeader::new(
            pk(999),
            orig_drain.entry_count(),
            orig_drain.cache_epoch(),
        )),
    )
    .await;
    let bad_source = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&bad_source), vec![VerifyIssueKind::Reachability]);

    // Restore DrainHeader, then delete transient Centroid -> Reachability.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainHeader {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: target,
        },
        PersistentValue::DrainHeader(orig_drain),
    )
    .await;
    let orig_centroid = {
        let raw = backend.begin_read().await.expect("read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        match txn
            .get(LogicalKey::Centroid {
                index: index.logical_index_id(),
                tree_key: tree_key(1),
                partition: target,
            })
            .await
            .expect("get centroid")
        {
            Some(PersistentValue::PartitionCentroid(c)) => c,
            other => panic!("expected transient centroid on ReceivingSplit, got {other:?}"),
        }
    };
    raw_delete(
        &backend,
        keys::centroid_key(index.logical_index_id(), &tree_key(1), target),
    )
    .await;
    let missing_centroid = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&missing_centroid),
        vec![VerifyIssueKind::Reachability]
    );
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Centroid {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: target,
        },
        PersistentValue::PartitionCentroid(orig_centroid),
    )
    .await;

    // Delete DrainSynopsis -> Reachability.
    raw_delete(
        &backend,
        keys::drain_synopsis_key(index.logical_index_id(), &tree_key(1), target),
    )
    .await;
    let missing_syn = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&missing_syn), vec![VerifyIssueKind::Reachability]);

    // Missing DrainHeader -> Reachability.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::DrainSynopsis {
            index: index.logical_index_id(),
            tree_key: tree_key(1),
            partition: target,
        },
        PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(&manifest)),
    )
    .await;
    raw_delete(
        &backend,
        keys::drain_header_key(index.logical_index_id(), &tree_key(1), target),
    )
    .await;
    let missing_hdr = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(kinds(&missing_hdr).contains(&VerifyIssueKind::Reachability));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn empty_and_tree_key_only_schemas_omit_synopses_and_reject_stray_synopsis_keys() {
    use ktann::storage::backend::{ReadOps, ScanLimits};

    for (name, cfg, tk_types, tk, fields, tk_predicate) in [
        (
            "pure-vector",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .without_local_graph()
                .with_leaf_partition_entries(2, 4)
                .and_then(|c| c.with_internal_partition_entries(1, 2))
                .unwrap(),
            Vec::<DataType>::new(),
            TreeKey::encode(&[], &[]).unwrap(),
            Vec::<Value>::new(),
            None,
        ),
        (
            "tree-key-only",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .without_local_graph()
                .with_fields(vec![FieldSchema::new("tenant", DataType::I64).unwrap()])
                .unwrap()
                .with_tree_key_fields(vec![FieldId(0)])
                .unwrap()
                .with_leaf_partition_entries(2, 4)
                .and_then(|c| c.with_internal_partition_entries(1, 2))
                .unwrap(),
            vec![DataType::I64],
            tree_key(1),
            vec![Value::I64(1)],
            Some(Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            }),
        ),
        (
            "all-synopsis-none",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .without_local_graph()
                .with_fields(vec![
                    FieldSchema::new("tenant", DataType::I64).unwrap(),
                    FieldSchema::new("label", DataType::String)
                        .unwrap()
                        .with_synopsis(SynopsisConfig::None)
                        .unwrap(),
                ])
                .unwrap()
                .with_tree_key_fields(vec![FieldId(0)])
                .unwrap()
                .with_leaf_partition_entries(2, 4)
                .and_then(|c| c.with_internal_partition_entries(1, 2))
                .unwrap(),
            vec![DataType::I64],
            tree_key(1),
            vec![Value::I64(1), Value::string("alpha").unwrap()],
            Some(Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(1),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::string("alpha").unwrap(),
                },
            ])),
        ),
    ] {
        let (backend, runtime, index) = setup(cfg).await;
        let records: Vec<Record> = (0..6_u32)
            .map(|i| Record::new(rid(i), Arc::from([i as f32]), fields.clone()).unwrap())
            .collect();
        insert_all(&index, records).await;

        let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
        assert!(!manifest.has_synopsis(), "{name}");
        let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
        for _ in 0..16 {
            let outcome = split::advance(&backend, &manifest, &tk, pk(1), &retry)
                .await
                .expect("advance split");
            if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
                break;
            }
        }

        // Exercise in-place upsert on a post-split leaf.
        index
            .upsert(Record::new(rid(0), Arc::from([0.25_f32]), fields.clone()).unwrap())
            .await
            .expect("upsert");

        // Delete records from pk(2) until it falls below min_leaf (2) while pk(3) stays Ready,
        // then drive merge::advance to completion.
        let mut pk2_ids = Vec::new();
        for i in 0..6_u32 {
            let raw = backend.begin_read().await.expect("read");
            let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
            let Some(PersistentValue::RecordLocation(loc)) = txn
                .get(LogicalKey::Location {
                    index: index.logical_index_id(),
                    id: rid(i),
                })
                .await
                .expect("read location")
            else {
                panic!("missing location for {i}");
            };
            if loc.leaf() == pk(2) {
                pk2_ids.push(rid(i));
            }
        }
        assert!(
            pk2_ids.len() >= 2,
            "{name}: expected split to place at least 2 records in pk(2)"
        );
        for id in &pk2_ids[..pk2_ids.len() - 1] {
            assert!(index.delete(id.clone()).await.expect("delete"));
        }
        let expected_remaining = 6 - (pk2_ids.len() - 1);

        let mut merged = false;
        for _ in 0..16 {
            let outcome = merge::advance(&backend, &manifest, &tk, pk(2), &retry)
                .await
                .expect("advance merge");
            if outcome == merge::Advance::Completed {
                merged = true;
                break;
            }
        }
        assert!(merged, "{name}: expected pk(2) merge to complete");

        // Exercise search (unfiltered on both schemas, plus Tree-Key predicate on Tree-Key-only).
        let unfiltered = index
            .search(SearchRequest::new(vec![2.0_f32], 10).unwrap())
            .await
            .expect("unfiltered search");
        assert_eq!(unfiltered.hits.len(), expected_remaining, "{name}");
        if let Some(predicate) = tk_predicate {
            let filtered = index
                .search(
                    SearchRequest::new(vec![2.0_f32], 10)
                        .unwrap()
                        .with_predicate(predicate),
                )
                .await
                .expect("tree-key filtered search");
            assert_eq!(filtered.hits.len(), expected_remaining, "{name}");
        }

        // Zero Synopsis or DrainSynopsis KV keys exist anywhere in the index after
        // insert, split, drain, upsert, delete, merge, and search.
        let mut raw = backend.begin_read().await.expect("read");
        let page = raw
            .scan(
                &keys::index_range(index.logical_index_id()),
                ScanLimits {
                    item_limit: 10_000,
                    byte_limit: 16 << 20,
                },
            )
            .await
            .expect("scan index");
        for item in page.items() {
            let decoded = keys::decode_key(&tk_types, item.key()).expect("canonical key");
            assert!(
                !matches!(
                    decoded,
                    LogicalKey::Synopsis { .. } | LogicalKey::DrainSynopsis { .. }
                ),
                "{name}: unexpected synopsis key {decoded:?}"
            );
        }
        drop(raw);

        let clean = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify clean");
        assert!(
            clean.complete && clean.issues.is_empty(),
            "{name}: {clean:?}"
        );

        // Injecting a stray Synopsis or DrainSynopsis key on the surviving leaf must fail closed in verify.
        let stray_leaf = pk(3);
        for stray_key in [
            keys::synopsis_key(index.logical_index_id(), &tk, stray_leaf),
            keys::drain_synopsis_key(index.logical_index_id(), &tk, stray_leaf),
        ] {
            raw_put(
                &backend,
                stray_key.clone(),
                Bytes::from_static(b"\x0b\x00\x00"),
            )
            .await;
            let report = index
                .verify(VerifyOptions::default())
                .await
                .expect("verify stray synopsis");
            assert!(
                !report.issues.is_empty(),
                "{name}: stray synopsis key must fail closed in verify"
            );
            assert!(
                kinds(&report).contains(&VerifyIssueKind::InvalidEncoding),
                "{name}: expected InvalidEncoding for stray synopsis, got {:?}",
                report.issues
            );
            raw_delete(&backend, stray_key).await;
        }
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tampered_bloom_bits_detected_by_verify() {
    let cfg = IndexConfig::new(1, Metric::L2)
        .expect("config")
        .without_local_graph()
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
            FieldSchema::new("tag", DataType::I64)
                .expect("field")
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(16).expect("nonzero"),
                    false_positive_rate: 0.1,
                })
                .expect("bloom synopsis"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let (backend, runtime, index) = setup(cfg).await;
    insert_all(&index, vec![record(0, 0.0, 1), record(1, 1.0, 1)]).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;

    let clean = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify clean");
    assert!(clean.complete && clean.issues.is_empty(), "{clean:?}");

    // Zeroing the Bloom bitset stays wire-valid on hot-path decode (ADR 0019),
    // and offline `Index::verify` catches the missing bits as SynopsisNotConservative.
    let syn_key = keys::synopsis_key(index.logical_index_id(), &tree_key(1), pk(1));
    let mut raw_read = backend.begin_read().await.expect("read");
    let raw_bytes =
        ktann::storage::backend::ReadOps::get(&mut raw_read, Bytes::from(syn_key.clone()))
            .await
            .expect("get synopsis")
            .expect("synopsis exists");
    drop(raw_read);

    let bloom_bytes = usize::try_from(
        manifest.bloom_parameters()[1]
            .expect("tag Bloom")
            .bit_count(),
    )
    .expect("u32 fits usize")
    .div_ceil(8);
    let bloom_start = raw_bytes.len() - bloom_bytes;

    let mut zeroed = raw_bytes.to_vec();
    zeroed[bloom_start..].fill(0);
    raw_put(&backend, syn_key.clone(), Bytes::from(zeroed)).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify zeroed bloom");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::SynopsisNotConservative]
    );

    // Setting a single unrelated bit also fails verify with SynopsisNotConservative.
    let mut unrelated = raw_bytes.to_vec();
    let unrelated_bit = (0..manifest.bloom_parameters()[1]
        .expect("tag Bloom")
        .bit_count())
        .map(|bit| usize::try_from(bit).expect("u32 fits usize"))
        .find(|bit| raw_bytes[bloom_start + bit / 8] & (1 << (bit % 8)) == 0)
        .expect("Bloom has an unset bit");
    unrelated[bloom_start..].fill(0);
    unrelated[bloom_start + unrelated_bit / 8] = 1 << (unrelated_bit % 8);
    raw_put(&backend, syn_key, Bytes::from(unrelated)).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify unrelated bloom");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::SynopsisNotConservative]
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mixed_synopsis_none_and_minmax_searches_and_verifies_clean() {
    let cfg = IndexConfig::new(1, Metric::L2)
        .expect("config")
        .without_local_graph()
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
            FieldSchema::new("unindexed", DataType::String)
                .expect("field")
                .nullable()
                .with_synopsis(SynopsisConfig::None)
                .expect("none synopsis"),
            FieldSchema::new("score", DataType::I64).expect("field"),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree key");
    let (_backend, runtime, index) = setup(cfg).await;
    insert_all(
        &index,
        vec![
            Record::new(
                rid(1),
                Arc::from([1.0_f32]),
                vec![
                    Value::I64(1),
                    Value::string("keep").expect("str"),
                    Value::I64(10),
                ],
            )
            .expect("rec"),
            Record::new(
                rid(2),
                Arc::from([2.0_f32]),
                vec![Value::I64(1), Value::Null, Value::I64(20)],
            )
            .expect("rec"),
        ],
    )
    .await;

    let hit_unindexed = index
        .search(
            SearchRequest::new(vec![1.0_f32], 5)
                .expect("req")
                .with_predicate(Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::string("keep").expect("str"),
                }),
        )
        .await
        .expect("search unindexed");
    assert_eq!(hit_unindexed.hits.len(), 1);
    assert_eq!(hit_unindexed.hits[0].id(), &rid(1));

    let hit_null = index
        .search(
            SearchRequest::new(vec![1.0_f32], 5)
                .expect("req")
                .with_predicate(Predicate::IsNull(FieldId(1))),
        )
        .await
        .expect("search null unindexed");
    assert_eq!(hit_null.hits.len(), 1);
    assert_eq!(hit_null.hits[0].id(), &rid(2));

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify mixed");
    assert!(report.complete && report.issues.is_empty(), "{report:?}");
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mismatched_record_tree_key_field_is_record_projection_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // Rewrite r0's VectorRecord with a different Tree Key field (`bucket = 99`)
    // while leaving its non-Tree-Key field (`score = 0`), vector, and LeafEntry
    // (under `bucket = 1`) untouched. Even though LeafEntry omits Tree Key
    // fields, verify must check the TreeKey from LogicalKey::LeafEntry against
    // the VectorRecord and flag RecordProjectionMismatch.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index.logical_index_id(),
            id: rid(0),
        },
        PersistentValue::VectorRecord(ktann::storage::values::VectorRecord::new(
            vec![0.0_f32],
            vec![Value::I64(99), Value::I64(0)],
        )),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    assert_eq!(report.issues[0].record_id, Some(rid(0)));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maintenance_hints_verify_clean_and_reject_corrupt_framing() {
    // Oversized Ready root automatically persists a valid MaintenanceHint.
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        vec![record(0, 0.0, 1), record(1, 1.0, 1), record(2, 2.0, 1)],
    )
    .await;
    let index_id = index.logical_index_id();

    // Valid persisted hint on an actionable partition verifies complete with 0 issues.
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify with active hint");
    assert!(report.complete && report.issues.is_empty(), "{report:?}");
    assert_eq!(report.topology.actionable_partitions, 1);

    // An advisory stale hint (well-formed key + empty value for a non-existent
    // partition) is tolerated cleanly by offline verify.
    let stale_key = keys::maintenance_hint_key(index_id, &tree_key(1), pk(99));
    raw_put(&backend, stale_key.clone(), Bytes::new()).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify with advisory stale hint");
    assert!(report.complete && report.issues.is_empty(), "{report:?}");

    // Non-empty value on a MaintenanceHint key fails closed as InvalidEncoding
    // with redacted (tree_key_hash, partition) context.
    raw_put(&backend, stale_key.clone(), Bytes::from_static(b"\x00")).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify corrupt hint value");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    assert_eq!(report.issues[0].partition_key, pk(99));
    raw_delete(&backend, stale_key).await;

    // Truncated / trailing-byte MaintenanceHint keys fail closed as InvalidEncoding.
    let mut trailing_key = keys::maintenance_hint_key(index_id, &tree_key(1), pk(42));
    trailing_key.push(0x00);
    raw_put(&backend, trailing_key.clone(), Bytes::new()).await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify corrupt hint key");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    raw_delete(&backend, trailing_key).await;

    runtime.shutdown().await.expect("shutdown");
}
