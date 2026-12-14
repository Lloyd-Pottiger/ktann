//! Public bounded read-only verification contract tests.
//!
//! Every test drives the public `Index::verify` API against the deterministic
//! in-memory backend. A healthy index verifies complete and issue-free —
//! including legal in-flight split states and under concurrent foreground
//! commits — and each injected invariant violation surfaces as a structured,
//! redacted issue of its documented kind. Reaching the issue, object, or
//! memory limit stops the audit with `complete: false`; cancellation and
//! deadline surface as errors. Verification never writes persistent data.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, Index, IndexConfig, Metric, Mutation,
    OperationOptions, PartitionKey, Predicate, Record, RuntimeConfig, SearchRequest, Value,
    VerifyIssueKind, VerifyMode, VerifyOptions, VerifyReport,
};
use ktann::maintenance::merge;
use ktann::maintenance::split::{self, Advance};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, IndexIdAllocator, IndexManifest, LeafCounter, LeafEntry, OpaquePayload,
    PartitionHeader, PartitionState, PartitionTransition, PersistentValue, RecordLocation,
    ValueCodec,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn};
use tokio_util::sync::CancellationToken;

use crate::support::builders::{header_entries, tree_id_of};
use crate::support::{MemoryBackend, TestConfig, audit};

fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

fn tree_key(bucket: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("valid tree key")
}

/// A one-dimensional L2 index: `bucket` is the Tree Key field and `score` a
/// nullable non-key field for projection coverage.
fn config() -> IndexConfig {
    config_with(1, None)
}

fn config_with(dimension: usize, partition_entries: Option<(u32, u32)>) -> IndexConfig {
    let config = IndexConfig::new(dimension, Metric::L2)
        .expect("valid config")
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
    let tree_id = tree_id_of(backend, manifest, &tree_key(bucket)).await;
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, manifest);
    match txn
        .get(LogicalKey::LeafEntry {
            index: manifest.logical_index_id(),
            tree_id,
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
    // Three root leaves, each with a Header, a Leaf Counter, and a LeafCenter
    // (transition state is inline).
    assert_eq!(report.objects.partitions, 9);
    // The namespace allocator, index KeyAllocator, Manifest, six Record/Location
    // pairs, three Tree Manifests, three TreeReverse entries, nine partition
    // bodies, six Leaf Entries, and the three Maintenance Hints the inserts
    // marked (not yet confirmed by a sweep).
    assert_eq!(report.objects.total, 39);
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
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    split::expose_targets(&backend, &manifest, tid, pk(1), &retry)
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
        let outcome = split::advance(&backend, &manifest, tid, pk(1), &retry)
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
        let outcome = split::advance(&backend, &manifest, tid, over_full, &retry)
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
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    raw_put(
        &backend,
        keys::leaf_entry_key(index.logical_index_id(), tid, pk(1), &rid(0))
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
    // Group validation pinpoints the dangling Location; cross-range
    // conservation detects the unmatched Leaf Entry with sentinel context.
    assert_eq!(report.issues[0].record_id, Some(rid(0)));
    assert_eq!(report.issues[1].record_id, None);
    // Scoped partition verification pinpoints the orphan Leaf Entry directly.
    let part = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify partition");
    assert!(part.complete);
    assert_eq!(kinds(&part), vec![VerifyIssueKind::Membership]);
    assert_eq!(part.issues[0].record_id, Some(rid(0)));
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
    // Group validation reports the Record without a Location (pinpointing
    // `rid(0)` without partition context); cross-range conservation reports the
    // unmatched Leaf Entry with sentinel context.
    assert_eq!(report.issues[0].tree_key_hash, [0; 32]);
    assert_eq!(report.issues[0].record_id, Some(rid(0)));
    assert_eq!(report.issues[1].tree_key_hash, [0; 32]);
    assert_eq!(report.issues[1].record_id, None);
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
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    // The Location names a leaf that is not where the Leaf Entry lives.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Location {
            index: index.logical_index_id(),
            id: rid(0),
        },
        PersistentValue::RecordLocation(RecordLocation::new(tid, pk(99))),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    // Scoped partition verification pinpoints the divergent Record Location.
    let part = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify partition");
    assert!(part.complete);
    assert_eq!(kinds(&part), vec![VerifyIssueKind::Membership]);
    assert_eq!(part.issues[0].partition_key, pk(1));
    assert_eq!(part.issues[0].record_id, Some(rid(0)));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wrong_header_count_is_count_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    for (entry_key, value) in header_entries(
        index.logical_index_id(),
        tid,
        pk(1),
        PartitionHeader::new(1, 3, 9, None, PartitionTransition::Ready).expect("header"),
    ) {
        typed_put(&backend, &manifest, entry_key, value).await;
    }
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(report.issues[0].partition_key, pk(1));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_parent_hint_and_unknown_subkind_are_verified() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    // Unassigned partition subkind 0x08 fails closed as InvalidEncoding.
    let mut unknown_subkind_key = keys::header_key(index.logical_index_id(), tid, pk(1));
    *unknown_subkind_key.last_mut().unwrap() = 0x08;
    {
        let mut raw = backend.begin_write().await.expect("begin write");
        raw.put(
            Bytes::from(unknown_subkind_key.clone()),
            Bytes::from_static(b"\x08"),
        )
        .await
        .expect("put unknown subkind key");
        raw.commit().await.expect("commit");
    }
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    raw_delete(&backend, unknown_subkind_key).await;

    // Non-zero parent_hint on root reports a Membership issue.
    let bad_root = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::PartitionHeader(
            ktann::storage::values::StoredHeader::from(
                PartitionHeader::new(1, 2, 1, Some(pk(2)), PartitionTransition::Ready)
                    .expect("header"),
            ),
        ))
        .expect("encode bad root header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(index.logical_index_id(), tid, pk(1))),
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
            issue.kind == VerifyIssueKind::Membership && issue.partition_key == pk(1)
        }),
        "expected Membership on root with non-zero parent_hint, got {:?}",
        report.issues
    );

    // Root in Merging (even with legal parent_hint = None) fails closed as InvalidEncoding.
    let merging_root = ktann::storage::values::ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::PartitionHeader(
            ktann::storage::values::StoredHeader::from(
                PartitionHeader::new(1, 2, 1, None, PartitionTransition::Merging).expect("header"),
            ),
        ))
        .expect("encode merging root header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(index.logical_index_id(), tid, pk(1))),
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
    let id = index.logical_index_id();
    let tk = tree_key(1);
    let tid = tree_id_of(&backend, &manifest, &tk).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    for _ in 0..16 {
        let outcome = split::advance(&backend, &manifest, tid, pk(1), &retry)
            .await
            .expect("advance root split");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }

    // Build a 3-level tree where two level-2 parents both hold a ChildEntry to
    // the same level-1 leaf (`leaf_a`), keeping counts exact so only dual parent
    // ownership fires. Offline `Index::verify` must report Membership for the
    // doubly owned child (ADR 0019).
    let listed = audit::list_partitions(&backend, id)
        .await
        .expect("list partitions");
    let root_pk = listed
        .iter()
        .find(|(_, _, h)| h.level() == 2)
        .map(|(_, p, _)| *p)
        .expect("root");
    let leaves: Vec<PartitionKey> = listed
        .iter()
        .filter(|(_, _, h)| h.level() == 1)
        .map(|(_, p, _)| *p)
        .collect();
    assert_eq!(leaves.len(), 2);
    let (leaf_a, leaf_b) = (leaves[0], leaves[1]);
    let max_pk = root_pk.get().max(leaf_a.get()).max(leaf_b.get());
    let (mid_a, mid_b) = (pk(max_pk + 1), pk(max_pk + 2));

    let hdr = |partition: PartitionKey, level, count, children: &[(PartitionKey, f32)]| {
        let mut digest = 0_u128;
        for &(child, c) in children {
            digest = digest.wrapping_add(ktann::storage::values::child_entry_digest_u128(
                child,
                &ktann::storage::values::PartitionCentroid::new(&[c]).unwrap(),
            ));
        }
        let parent_hint = (partition != root_pk).then_some(root_pk);
        PersistentValue::PartitionHeader(ktann::storage::values::StoredHeader::from(
            PartitionHeader::new_internal(
                level,
                count,
                1,
                parent_hint,
                PartitionTransition::Ready,
                digest.to_be_bytes(),
            )
            .expect("header"),
        ))
    };
    let edge = |centroid| PersistentValue::ChildEntry(ChildEntry::new(vec![centroid]));
    // Remove `root_pk`'s direct edges to leaves and any prior ChildDeltas from
    // the real root split so epoch 1 is clean, then wire:
    // `root_pk` (L3) -> `mid_a` (L2, owns `leaf_a`) and `mid_b` (L2, owns `leaf_a` and `leaf_b`).
    raw_delete(&backend, keys::child_entry_key(id, tid, root_pk, leaf_a)).await;
    raw_delete(&backend, keys::child_entry_key(id, tid, root_pk, leaf_b)).await;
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
            Ok(LogicalKey::ChildDelta { partition, .. }) if partition == root_pk
        ) {
            raw_delete(&backend, item.key().to_vec()).await;
        }
    }
    for (k, v) in [
        (
            LogicalKey::KeyAllocator(id),
            PersistentValue::KeyAllocator(
                ktann::storage::values::KeyAllocator::new(mid_b.get()).expect("allocator"),
            ),
        ),
        (
            LogicalKey::TreeManifest {
                index: id,
                tree_key: tk.clone(),
            },
            PersistentValue::TreeManifest(ktann::storage::values::TreeManifest::new(tid, root_pk)),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_id: tid,
                partition: root_pk,
            },
            hdr(root_pk, 3, 2, &[(mid_a, 0.0), (mid_b, 10.0)]),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_id: tid,
                partition: mid_a,
            },
            hdr(mid_a, 2, 1, &[(leaf_a, 0.0)]),
        ),
        (
            LogicalKey::Header {
                index: id,
                tree_id: tid,
                partition: mid_b,
            },
            hdr(mid_b, 2, 2, &[(leaf_a, 0.0), (leaf_b, 10.0)]),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_id: tid,
                partition: root_pk,
                child: mid_a,
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_id: tid,
                partition: root_pk,
                child: mid_b,
            },
            edge(10.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_id: tid,
                partition: mid_a,
                child: leaf_a,
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_id: tid,
                partition: mid_b,
                child: leaf_a,
            },
            edge(0.0),
        ),
        (
            LogicalKey::ChildEntry {
                index: id,
                tree_id: tid,
                partition: mid_b,
                child: leaf_b,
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
    assert_eq!(report.issues[0].partition_key, leaf_a);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edited_leaf_projection_is_record_projection_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    // Rewrite r0's Leaf Entry with a different non-key field so only the
    // projection check fires.
    let original = read_leaf_entry(&backend, &manifest, 1, pk(1), rid(0)).await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafEntry {
            index: index.logical_index_id(),
            tree_id: tid,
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
    assert!(report.complete);
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    // Scoped partition verification pinpoints the exact record whose Leaf Entry
    // fields drifted from its Vector Record.
    let part = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify partition");
    assert!(part.complete);
    assert_eq!(
        kinds(&part),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    assert_eq!(part.issues[0].record_id, Some(rid(0)));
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
    // The two-record index owns exactly fifteen logical objects: the namespace
    // allocator, the KeyAllocator, the Manifest, two Record/Location pairs,
    // one Tree Manifest, one TreeReverse, three partition bodies (Header, Leaf
    // Counter, and LeafCenter), two Leaf Entries, and the root's not-yet-confirmed
    // Maintenance Hint.
    let (_backend, runtime, index, _manifest) = two_record_setup().await;

    // The exact object boundary still completes; one less truncates.
    let exact = index
        .verify(
            VerifyOptions::default()
                .with_object_limit(15)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(exact.complete);
    assert_eq!(exact.objects.total, 15);
    let truncated = index
        .verify(
            VerifyOptions::default()
                .with_object_limit(14)
                .expect("valid limit"),
        )
        .await
        .expect("verify");
    assert!(!truncated.complete);
    assert_eq!(truncated.objects.total, 14);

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
    // The audit traverses many scan pages; cancelling mid-walk stops it cleanly.
    tokio::time::sleep(Duration::from_millis(1)).await;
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
async fn leaf_counter_and_receiving_split_invariants_are_verified() {
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());

    // A leaf without its Leaf Counter, or with a counter that disagrees with
    // its entries, fails closed.
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    let counter_key = LogicalKey::LeafCounter {
        index: index.logical_index_id(),
        tree_id: tid,
        partition: pk(1),
    };
    let orig_counter = {
        let raw = backend.begin_read().await.expect("read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        match txn.get(counter_key.clone()).await.expect("get counter") {
            Some(PersistentValue::LeafCounter(counter)) => counter,
            other => panic!("expected leaf counter, got {other:?}"),
        }
    };
    raw_delete(
        &backend,
        keys::leaf_counter_key(index.logical_index_id(), tid, pk(1)),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Reachability]);
    typed_put(
        &backend,
        &manifest,
        counter_key.clone(),
        PersistentValue::LeafCounter(LeafCounter::new(
            orig_counter.entry_count() + 1,
            orig_counter.cache_epoch(),
        )),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    // A counter without a partition, merged in from the separate counter
    // family, is unowned.
    typed_put(
        &backend,
        &manifest,
        counter_key.clone(),
        PersistentValue::LeafCounter(orig_counter),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafCounter {
            index: index.logical_index_id(),
            tree_id: tid,
            partition: pk(9),
        },
        PersistentValue::LeafCounter(LeafCounter::new(0, 1)),
    )
    .await;
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete && kinds(&report).contains(&VerifyIssueKind::Reachability));
    assert!(
        report
            .issues
            .iter()
            .all(|issue| issue.partition_key == pk(9))
    );
    runtime.shutdown().await.expect("shutdown");

    // Expose and drain a root split into ReceivingSplit targets, then inject
    // defects one at a time.
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    split::expose_targets(&backend, &manifest, tid, pk(1), &retry)
        .await
        .expect("expose");
    split::drain_batch(&backend, &manifest, tid, pk(1), &retry)
        .await
        .expect("drain");

    // Healthy mid-drain ReceivingSplit verifies clean and reports entry totals.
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

    // Deleting a leaf target's immutable LeafCenter surfaces Reachability
    // (and RecordProjectionMismatch for entries whose RaBitQ center vanished).
    let target = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions")
        .into_iter()
        .find(|(_, _, h)| h.state() == PartitionState::ReceivingSplit)
        .map(|(_, p, _)| p)
        .expect("receiving target");
    raw_delete(
        &backend,
        keys::leaf_center_key(index.logical_index_id(), tid, target),
    )
    .await;
    let missing_center = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        missing_center.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::Reachability && issue.partition_key == target
        }),
        "expected Reachability on missing LeafCenter, got {:?}",
        missing_center.issues
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn schemas_preserve_canonical_keys_and_reject_unknown_subkind_keys() {
    use ktann::storage::backend::{ReadOps, ScanLimits};

    for (name, cfg, tk_types, tk, fields, tk_predicate) in [
        (
            "pure-vector",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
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
            "with-leaf-fields",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .with_fields(vec![
                    FieldSchema::new("tenant", DataType::I64).unwrap(),
                    FieldSchema::new("label", DataType::String).unwrap(),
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
        let tid = tree_id_of(&backend, &manifest, &tk).await;
        let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
        for _ in 0..16 {
            let outcome = split::advance(&backend, &manifest, tid, pk(1), &retry)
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

        // Delete records from one post-split leaf until it falls below
        // min_leaf (2) while its sibling stays Ready, then drive
        // merge::advance to completion.
        let leaves: Vec<PartitionKey> = audit::list_partitions(&backend, index.logical_index_id())
            .await
            .expect("list partitions")
            .into_iter()
            .filter(|(_, _, h)| h.level() == 1)
            .map(|(_, p, _)| p)
            .collect();
        assert_eq!(leaves.len(), 2, "{name}: expected 2 post-split leaves");
        let (left_leaf, right_leaf) = (leaves[0], leaves[1]);
        let mut left_ids = Vec::new();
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
            if loc.leaf() == left_leaf {
                left_ids.push(rid(i));
            }
        }
        assert!(
            left_ids.len() >= 2,
            "{name}: expected split to place at least 2 records in left leaf"
        );
        for id in &left_ids[..left_ids.len() - 1] {
            assert!(index.delete(id.clone()).await.expect("delete"));
        }
        let expected_remaining = 6 - (left_ids.len() - 1);

        let mut merged = false;
        for _ in 0..16 {
            let outcome = merge::advance(&backend, &manifest, tid, left_leaf, &retry)
                .await
                .expect("advance merge");
            if outcome == merge::Advance::Completed {
                merged = true;
                break;
            }
        }
        assert!(merged, "{name}: expected left leaf merge to complete");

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

        // Every persisted key decodes cleanly after insert, split, drain,
        // upsert, delete, merge, and search.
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
            let _ = keys::decode_key(&tk_types, item.key()).expect("canonical key");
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

        // Injecting an unassigned partition subkind 0x02 key on the surviving
        // leaf must fail closed as InvalidEncoding in verify.
        let mut stray_key = keys::header_key(index.logical_index_id(), tid, right_leaf);
        *stray_key.last_mut().expect("subkind byte") = 0x02;
        raw_put(
            &backend,
            stray_key.clone(),
            Bytes::from_static(b"\x0b\x00\x00"),
        )
        .await;
        let report = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify unassigned subkind");
        assert!(
            !report.issues.is_empty(),
            "{name}: unassigned partition subkind 0x02 key must fail closed in verify"
        );
        assert!(
            kinds(&report).contains(&VerifyIssueKind::InvalidEncoding),
            "{name}: expected InvalidEncoding for unassigned subkind 0x02, got {:?}",
            report.issues
        );
        raw_delete(&backend, stray_key).await;
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nullable_and_non_nullable_leaf_fields_search_and_verify_clean() {
    let cfg = IndexConfig::new(1, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
            FieldSchema::new("label", DataType::String)
                .expect("field")
                .nullable(),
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
    assert!(report.complete);
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    // Scoped partition verification pinpoints the exact record whose Leaf Entry
    // fields drifted from its Vector Record.
    let part = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify partition");
    assert!(part.complete);
    assert_eq!(
        kinds(&part),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    assert_eq!(part.issues[0].record_id, Some(rid(0)));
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
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;

    // Valid persisted hint on an actionable partition verifies complete with 0 issues.
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify with active hint");
    assert!(report.complete && report.issues.is_empty(), "{report:?}");
    assert_eq!(report.topology.actionable_partitions, 1);

    // An advisory stale hint (well-formed key + empty value for a non-existent
    // partition) is tolerated cleanly by offline verify.
    let stale_key = keys::maintenance_hint_key(index_id, tid, pk(99));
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
    let mut trailing_key = keys::maintenance_hint_key(index_id, tid, pk(42));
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn o1_record_ledger_completes_under_tight_memory_limit() {
    // 2,000 records would require >320 KiB under a per-record `BTreeMap`
    // (~160 B/record); streaming `u128` conservation completes cleanly within
    // a 128 KiB resident-memory budget.
    let (_backend, runtime, index) = setup(config()).await;
    let total = 2_000_u32;
    insert_all(
        &index,
        (0..total)
            .map(|id| record(id, id as f32, i64::from(id % 4)))
            .collect(),
    )
    .await;

    let report = index
        .verify(
            VerifyOptions::default()
                .with_memory_limit_bytes(128 * 1024)
                .expect("valid memory limit"),
        )
        .await
        .expect("verify");
    assert!(report.complete, "truncated with tight memory limit");
    assert!(report.issues.is_empty(), "issues: {:?}", report.issues);
    assert_eq!(report.objects.vector_records, u64::from(total));
    assert_eq!(report.objects.record_locations, u64::from(total));
    assert_eq!(report.objects.entries, u64::from(total));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verify_partition_detects_single_flipped_rabitq_sign_bit_beyond_index_8() {
    let (backend, runtime, index) = setup(config_with(64, None)).await;
    insert_all(&index, vec![record_wide(0, 64, 1), record_wide(1, 64, 1)]).await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;

    // Healthy leaf verifies clean with exact record/location counts.
    let clean = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify clean partition");
    assert!(clean.complete && clean.issues.is_empty(), "{clean:?}");
    assert_eq!(clean.objects.vector_records, 2);
    assert_eq!(clean.objects.record_locations, 2);
    assert_eq!(clean.objects.entries, 2);
    assert_eq!(clean.topology.partitions, 1);

    // Flip a single RaBitQ sign bit at dimension 42. The code stays
    // structurally canonical for `rabitq::validate`, so only full re-encoding
    // catches it.
    let original = read_leaf_entry(&backend, &manifest, 1, pk(1), rid(0)).await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    let mut flipped = original.rabitq().to_vec();
    let sign_byte = 20 + (42 / 8);
    flipped[sign_byte] ^= 1_u8 << (42 % 8);
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafEntry {
            index: index.logical_index_id(),
            tree_id: tid,
            partition: pk(1),
            id: rid(0),
        },
        PersistentValue::LeafEntry(LeafEntry::new(
            original.fields().to_vec(),
            Bytes::from(flipped),
        )),
    )
    .await;

    let report = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify flipped rabitq");
    assert!(report.complete);
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::RecordProjectionMismatch]
    );
    assert_eq!(report.issues[0].partition_key, pk(1));
    assert_eq!(report.issues[0].record_id, Some(rid(0)));

    // Nonexistent partition returns an empty complete report.
    let absent = index
        .verify_partition(&[Value::I64(1)], pk(99), VerifyOptions::default())
        .await
        .expect("verify absent partition");
    assert!(absent.complete && absent.issues.is_empty());
    assert_eq!(absent.topology.partitions, 0);

    // Invalid Tree Key inputs fail closed as InvalidArgument.
    for bad_tk in [
        vec![],
        vec![Value::Null],
        vec![Value::Bool(true)],
        vec![Value::I64(1), Value::I64(2)],
    ] {
        let err = index
            .verify_partition(&bad_tk, pk(1), VerifyOptions::default())
            .await
            .expect_err("invalid tree key");
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verify_tree_audits_single_tree_without_touching_others_or_records() {
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        vec![
            record(0, 0.0, 1),
            record(1, 1.0, 1),
            record(2, 2.0, 1),
            record(3, 3.0, 1),
            record(10, 0.0, 2),
            record(20, 0.0, 3),
        ],
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let tid_1 = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    let tid_2 = tree_id_of(&backend, &manifest, &tree_key(2)).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    for _ in 0..16 {
        let outcome = split::advance(&backend, &manifest, tid_1, pk(1), &retry)
            .await
            .expect("advance split");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }

    // Corrupt tree 2's LeafCounter and inject an orphan Payload in RecordGroup.
    let tree2_leaf = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions")
        .into_iter()
        .find(|(tk, _, _)| *tk == tree_key(2))
        .map(|(_, pk, _)| pk)
        .expect("tree 2 partition");
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafCounter {
            index: index.logical_index_id(),
            tree_id: tid_2,
            partition: tree2_leaf,
        },
        PersistentValue::LeafCounter(LeafCounter::new(99, 1)),
    )
    .await;
    let payload = ValueCodec::for_index(&manifest)
        .encode(&PersistentValue::OpaquePayload(
            OpaquePayload::new(Bytes::from_static(b"orphan")).expect("payload"),
        ))
        .expect("encode payload");
    raw_put(
        &backend,
        keys::payload_key(index.logical_index_id(), &rid(999)).expect("payload key"),
        Bytes::from(payload),
    )
    .await;

    // Tree 1 verifies clean without touching tree 2 or RecordGroup.
    let tree1 = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify tree 1");
    assert!(tree1.complete && tree1.issues.is_empty(), "{tree1:?}");
    assert_eq!(tree1.topology.trees, 1);
    assert_eq!(tree1.topology.max_level, Some(2));
    assert_eq!(tree1.objects.vector_records, 0);

    // Tree 2 surfaces its own CountMismatch.
    let tree2 = index
        .verify_tree(&[Value::I64(2)], VerifyOptions::default())
        .await
        .expect("verify tree 2");
    assert!(tree2.complete);
    assert_eq!(kinds(&tree2), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(tree2.issues[0].partition_key, tree2_leaf);

    // Nonexistent tree returns a clean empty report.
    let absent = index
        .verify_tree(&[Value::I64(999)], VerifyOptions::default())
        .await
        .expect("verify absent tree");
    assert!(absent.complete && absent.issues.is_empty());
    assert_eq!(absent.topology.trees, 0);

    // Invalid Tree Key input fails closed as InvalidArgument.
    let err = index
        .verify_tree(&[], VerifyOptions::default())
        .await
        .expect_err("empty tree key on keyed index");
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quiescent_mode_renews_snapshots_across_pages() {
    // 2,000 records span >16 scan pages (256 items/page across RecordGroup and
    // Partition families), triggering proactive snapshot renewal in Quiescent
    // mode while SingleSnapshot pins exactly one read snapshot.
    let (backend, runtime, index) = setup(config()).await;
    let total = 2_000_u32;
    insert_all(
        &index,
        (0..total).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;

    backend.reset_operation_counts();
    let single = index
        .verify(VerifyOptions::default().with_mode(VerifyMode::SingleSnapshot))
        .await
        .expect("single-snapshot verify");
    assert!(single.complete && single.issues.is_empty());
    let single_gets = backend.operation_counts().get;
    assert_eq!(single_gets, 1, "SingleSnapshot opens exactly one snapshot");

    backend.reset_operation_counts();
    let quiescent = index
        .verify(VerifyOptions::default().with_mode(VerifyMode::Quiescent))
        .await
        .expect("quiescent verify");
    assert!(quiescent.complete && quiescent.issues.is_empty());
    assert_eq!(quiescent.objects, single.objects);
    assert_eq!(quiescent.topology, single.topology);
    let quiescent_gets = backend.operation_counts().get;
    assert!(
        quiescent_gets >= 2,
        "Quiescent mode must renew snapshots and re-validate Manifest across pages, got {quiescent_gets} gets"
    );

    // Verify a single tree in Quiescent mode also completes cleanly.
    let tree_q = index
        .verify_tree(
            &[Value::I64(1)],
            VerifyOptions::default().with_mode(VerifyMode::Quiescent),
        )
        .await
        .expect("quiescent verify_tree");
    assert!(tree_q.complete && tree_q.issues.is_empty());
    assert_eq!(tree_q.objects.entries, u64::from(total));

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_verify_catches_duplicate_leaf_entry_and_leftover_build_state() {
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    for _ in 0..16 {
        let outcome = split::advance(&backend, &manifest, tid, pk(1), &retry)
            .await
            .expect("advance split");
        if matches!(outcome, Advance::Idle | Advance::Completed { .. }) {
            break;
        }
    }

    // Find r0's leaf and a sibling leaf, then clone r0's LeafEntry into the
    // sibling leaf while bumping that sibling's LeafCounter so only duplicate
    // membership (not CountMismatch) fires.
    let leaves: Vec<PartitionKey> = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .expect("list partitions")
        .into_iter()
        .filter(|(_, _, hdr)| hdr.level() == 1)
        .map(|(_, p, _)| p)
        .collect();
    assert_eq!(leaves.len(), 2);
    let r0_loc = {
        let raw = backend.begin_read().await.expect("read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        match txn
            .get(LogicalKey::Location {
                index: index.logical_index_id(),
                id: rid(0),
            })
            .await
            .expect("get loc")
        {
            Some(PersistentValue::RecordLocation(loc)) => loc,
            other => panic!("expected location, got {other:?}"),
        }
    };
    let other_leaf = leaves
        .into_iter()
        .find(|&p| p != r0_loc.leaf())
        .expect("sibling leaf");
    let dup_entry = read_leaf_entry(&backend, &manifest, 1, r0_loc.leaf(), rid(0)).await;
    let other_counter = {
        let raw = backend.begin_read().await.expect("read");
        let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
        match txn
            .get(LogicalKey::LeafCounter {
                index: index.logical_index_id(),
                tree_id: tid,
                partition: other_leaf,
            })
            .await
            .expect("get counter")
        {
            Some(PersistentValue::LeafCounter(counter)) => counter,
            other => panic!("expected counter, got {other:?}"),
        }
    };
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafEntry {
            index: index.logical_index_id(),
            tree_id: tid,
            partition: other_leaf,
            id: rid(0),
        },
        PersistentValue::LeafEntry(dup_entry),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafCounter {
            index: index.logical_index_id(),
            tree_id: tid,
            partition: other_leaf,
        },
        PersistentValue::LeafCounter(LeafCounter::new(
            other_counter.entry_count() + 1,
            other_counter.cache_epoch(),
        )),
    )
    .await;

    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify duplicate leaf entry");
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);

    // Clean up duplicate and inject a leftover BuildState key (0x06).
    raw_delete(
        &backend,
        keys::leaf_entry_key(index.logical_index_id(), tid, other_leaf, &rid(0)).expect("dup key"),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::LeafCounter {
            index: index.logical_index_id(),
            tree_id: tid,
            partition: other_leaf,
        },
        PersistentValue::LeafCounter(other_counter),
    )
    .await;
    raw_put(
        &backend,
        keys::build_state_key(index.logical_index_id()),
        Bytes::from_static(b"leftover"),
    )
    .await;
    let build_state_report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify build state");
    assert!(build_state_report.complete);
    assert_eq!(
        kinds(&build_state_report),
        vec![VerifyIssueKind::InvalidEncoding]
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_id_bijection_and_cross_tree_binding_invariants_are_verified() {
    use ktann::storage::values::{KeyAllocator, TreeManifest, TreeReverse, VectorRecord};

    let (backend, runtime, index) = setup(config()).await;
    insert_all(
        &index,
        vec![
            record(0, 0.0, 1),
            record(1, 1.0, 1),
            record(2, 2.0, 2),
            record(3, 3.0, 2),
        ],
    )
    .await;
    let index_id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let tk1 = tree_key(1);
    let tk2 = tree_key(2);
    let tid1 = tree_id_of(&backend, &manifest, &tk1).await;
    let tid2 = tree_id_of(&backend, &manifest, &tk2).await;
    assert_ne!(tid1, tid2);

    let baseline = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify");
    assert!(
        baseline.complete && baseline.issues.is_empty(),
        "{:?}",
        baseline.issues
    );

    // 1. TreeReverse value mismatch (`TreeReverse(tid1)` points to wrong TreeKey).
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid1,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tree_key(999))),
    )
    .await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify reverse mismatch");
    assert!(rep.complete);
    assert!(
        kinds(&rep).contains(&VerifyIssueKind::Membership),
        "expected Membership on TreeReverse mismatch, got {:?}",
        rep.issues
    );
    let scoped = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify_tree mismatch");
    assert!(scoped.complete);
    assert!(
        kinds(&scoped).contains(&VerifyIssueKind::Membership),
        "expected verify_tree Membership on TreeReverse mismatch, got {:?}",
        scoped.issues
    );
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid1,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tk1.clone())),
    )
    .await;

    // 2. Duplicate TreeId across two TreeManifests.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeManifest {
            index: index_id,
            tree_key: tk2.clone(),
        },
        PersistentValue::TreeManifest(TreeManifest::new(tid1, pk(1))),
    )
    .await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify duplicate tree_id");
    assert!(rep.complete);
    assert!(
        kinds(&rep).contains(&VerifyIssueKind::Membership),
        "expected Membership on duplicate TreeId, got {:?}",
        rep.issues
    );
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeManifest {
            index: index_id,
            tree_key: tk2.clone(),
        },
        PersistentValue::TreeManifest(TreeManifest::new(tid2, pk(1))),
    )
    .await;

    // 3. Orphan TreeReverse with no matching TreeManifest.
    let orphan_tid = crate::support::builders::tid(9_999);
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: orphan_tid,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tree_key(9999))),
    )
    .await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify orphan reverse");
    assert!(rep.complete);
    assert_eq!(kinds(&rep), vec![VerifyIssueKind::Reachability]);
    raw_delete(&backend, keys::tree_reverse_key(index_id, orphan_tid)).await;

    // 4. Orphan TreeManifest (missing TreeReverse).
    raw_delete(&backend, keys::tree_reverse_key(index_id, tid2)).await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify missing reverse");
    assert!(rep.complete);
    assert!(
        kinds(&rep).contains(&VerifyIssueKind::Reachability),
        "expected Reachability on missing TreeReverse, got {:?}",
        rep.issues
    );
    let scoped = index
        .verify_tree(&[Value::I64(2)], VerifyOptions::default())
        .await
        .expect("verify_tree missing reverse");
    assert!(scoped.complete);
    assert!(
        kinds(&scoped).contains(&VerifyIssueKind::Reachability),
        "expected verify_tree Reachability on missing TreeReverse, got {:?}",
        scoped.issues
    );
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid2,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tk2.clone())),
    )
    .await;

    // 5. Cross-tree record swap: swap r0's and r2's VectorRecord tree-key fields
    //    simultaneously so per-tree counts and RecordLocation <-> LeafEntry
    //    conservation still match, catching the mismatch solely via the O(1)-RAM
    //    `(tree_key, tree_id)` binding hash.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(0),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![0.0_f32],
            vec![Value::I64(2), Value::I64(0)],
        )),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(2),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![2.0_f32],
            vec![Value::I64(1), Value::I64(2)],
        )),
    )
    .await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify cross-tree swap");
    assert!(rep.complete);
    assert_eq!(kinds(&rep), vec![VerifyIssueKind::RecordProjectionMismatch]);
    // Restore original records.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(0),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![0.0_f32],
            vec![Value::I64(1), Value::I64(0)],
        )),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(2),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![2.0_f32],
            vec![Value::I64(2), Value::I64(2)],
        )),
    )
    .await;

    // 6. Compound corruption: delete TreeReverse(tid1), point TreeReverse(tid2)
    //    at a wrong TreeKey, AND swap r0's TreeKey field simultaneously. Per-tree
    //    bijection and TreeManifest-derived binding hashes must report ALL THREE
    //    defects independently without masking.
    raw_delete(&backend, keys::tree_reverse_key(index_id, tid1)).await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid2,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tree_key(999))),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(0),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![0.0_f32],
            vec![Value::I64(2), Value::I64(0)],
        )),
    )
    .await;
    let compound = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify compound corruption");
    assert!(compound.complete);
    let compound_kinds = kinds(&compound);
    assert!(
        compound_kinds.contains(&VerifyIssueKind::Reachability)
            && compound_kinds.contains(&VerifyIssueKind::Membership)
            && compound_kinds.contains(&VerifyIssueKind::RecordProjectionMismatch),
        "compound corruption must report Reachability, Membership, and RecordProjectionMismatch without masking, got {:?}",
        compound.issues
    );
    // Restore clean state.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid1,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tk1.clone())),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::TreeReverse {
            index: index_id,
            tree_id: tid2,
        },
        PersistentValue::TreeReverse(TreeReverse::new(tk2.clone())),
    )
    .await;
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Record {
            index: index_id,
            id: rid(0),
        },
        PersistentValue::VectorRecord(VectorRecord::new(
            vec![0.0_f32],
            vec![Value::I64(1), Value::I64(0)],
        )),
    )
    .await;

    // 7. verify_partition catches root-flag disagreement with TreeManifest.root
    //    and missing authoritative root partition.
    let saved_root_header = {
        let mut txn = ktann::storage::ReadLogicalTxn::for_index(
            backend.begin_read().await.expect("read"),
            &manifest,
        );
        txn.get(LogicalKey::Header {
            index: index_id,
            tree_id: tid1,
            partition: pk(1),
        })
        .await
        .expect("read root header")
        .expect("root header present")
    };
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Header {
            index: index_id,
            tree_id: tid1,
            partition: pk(1),
        },
        PersistentValue::PartitionHeader(ktann::storage::values::StoredHeader::from(
            ktann::storage::values::PartitionHeader::new(
                1,
                0,
                0,
                Some(pk(99)),
                ktann::storage::values::PartitionTransition::Ready,
            )
            .expect("header"),
        )),
    )
    .await;
    let bad_flag = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify_partition bad root flag");
    assert!(bad_flag.complete);
    assert!(
        kinds(&bad_flag).contains(&VerifyIssueKind::Membership),
        "expected Membership when root Header has parent_hint != None, got {:?}",
        bad_flag.issues
    );
    // Delete the entire root partition -> verify_partition must emit Reachability.
    raw_delete(&backend, keys::header_key(index_id, tid1, pk(1))).await;
    raw_delete(&backend, keys::leaf_counter_key(index_id, tid1, pk(1))).await;
    raw_delete(&backend, keys::leaf_center_key(index_id, tid1, pk(1))).await;
    raw_delete(
        &backend,
        keys::leaf_entry_key(index_id, tid1, pk(1), &rid(0)).unwrap(),
    )
    .await;
    raw_delete(
        &backend,
        keys::leaf_entry_key(index_id, tid1, pk(1), &rid(1)).unwrap(),
    )
    .await;
    let missing_root = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify_partition missing root");
    assert!(missing_root.complete);
    assert!(
        kinds(&missing_root).contains(&VerifyIssueKind::Reachability),
        "expected Reachability when authoritative root partition is absent, got {:?}",
        missing_root.issues
    );
    typed_put(
        &backend,
        &manifest,
        LogicalKey::Header {
            index: index_id,
            tree_id: tid1,
            partition: pk(1),
        },
        saved_root_header,
    )
    .await;

    // 8. KeyAllocator regressed below committed TreeIds.
    typed_put(
        &backend,
        &manifest,
        LogicalKey::KeyAllocator(index_id),
        PersistentValue::KeyAllocator(KeyAllocator::new(1).expect("allocator")),
    )
    .await;
    let rep = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify allocator regression");
    assert!(rep.complete);
    assert!(
        kinds(&rep).contains(&VerifyIssueKind::CountMismatch),
        "expected CountMismatch when TreeId exceeds KeyAllocator high-water, got {:?}",
        rep.issues
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_tree_key_missing_tree_manifest_is_caught_by_scoped_verify() {
    let cfg = IndexConfig::new(1, Metric::L2).expect("zero-tk config");
    let (backend, runtime, index) = setup(cfg).await;
    index
        .insert(Record::new(rid(0), vec![1.0_f32], vec![]).expect("record"))
        .await
        .expect("insert");
    let index_id = index.logical_index_id();
    let empty_tk = TreeKey::encode(&[], &[]).expect("empty tk");

    // Deleting TreeManifest("") on a populated zero-Tree-Key index must be caught
    // by verify(), verify_tree(&[]), AND verify_partition(&[], pk(1)).
    raw_delete(&backend, keys::tree_manifest_key(index_id, &empty_tk)).await;

    let full = index
        .verify(VerifyOptions::default())
        .await
        .expect("full verify");
    assert!(full.complete && kinds(&full).contains(&VerifyIssueKind::Reachability));

    let scoped_tree = index
        .verify_tree(&[], VerifyOptions::default())
        .await
        .expect("verify_tree zero-tk missing manifest");
    assert!(
        scoped_tree.complete && kinds(&scoped_tree).contains(&VerifyIssueKind::Reachability),
        "verify_tree must still audit TreeId(1) when zero-TK TreeManifest is missing: {:?}",
        scoped_tree.issues
    );

    let scoped_part = index
        .verify_partition(&[], pk(1), VerifyOptions::default())
        .await
        .expect("verify_partition zero-tk missing manifest");
    assert!(
        scoped_part.complete && kinds(&scoped_part).contains(&VerifyIssueKind::Reachability),
        "verify_partition must still audit TreeId(1) when zero-TK TreeManifest is missing: {:?}",
        scoped_part.issues
    );

    runtime.shutdown().await.expect("shutdown");
}
