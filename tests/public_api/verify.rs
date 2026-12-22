//! Public bounded read-only verification contract tests.
//!
//! Every test drives the public `Index::verify` API against the deterministic
//! in-memory backend. A healthy index verifies complete and issue-free —
//! including legal in-flight split states and under concurrent foreground
//! commits — and each injected invariant violation surfaces as a structured,
//! redacted issue of its documented kind. Reaching the issue, object, or
//! memory limit stops the audit with `complete: false`; cancellation and
//! deadline surface as errors. A transient read abort is retried within the
//! audit's snapshot contract without changing its report. Verification never
//! writes persistent data.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, CompareOp, DataType, Error, ErrorKind, FieldId,
    FieldSchema, Index, IndexConfig, Metric, Mutation, OperationOptions, PartitionKey, Predicate,
    Record, RuntimeConfig, SearchRequest, TreeId, Value, VectorPrecision, VerifyIssueKind,
    VerifyMode, VerifyOptions, VerifyReport, VerifyShardRange, VerifyShardSummary,
    merge_verify_shards,
};
use ktann::maintenance::fixup::{self, FixupKind, StepDriver, StepStatus};
use ktann::maintenance::split;
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::digest::MultisetDigest;
use ktann::storage::keys::{self, TreeKey, VerifyKey};
use ktann::storage::values::{
    ChildEntry, IndexIdAllocator, IndexManifest, LeafCounter, LeafEntry, OpaquePayload,
    PartitionHeader, PartitionState, PartitionTransition, RecordLocation, StoredHeader,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn};
use tokio_util::sync::CancellationToken;

use crate::reads::{FaultingReadBackend, ReadFaultPoint, retry_runtime, single_txn_memory_backend};
use crate::support::builders::{header_entries, pk, raw_put, tree_id_of, tree_key};
use crate::support::hook_backend::{HookBackend, ReadHookEvent};
use crate::support::topology_probe::{backend, make_runtime};
use crate::support::{MemoryBackend, TestConfig, assert_clean, audit, verify};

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
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let index = runtime
        .create_index("verify", config)
        .await
        .expect("create index");
    (backend, runtime, index)
}

async fn insert_all<B: Backend>(index: &Index<B>, records: Vec<Record>) {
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

/// Writes one raw canonical value, bypassing the mutation protocol's invariants.
async fn put_index_bytes(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: impl Into<Bytes>,
    value: impl Into<Bytes>,
) {
    let raw = backend.begin_write().await.expect("begin write");
    let mut txn = WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    );
    txn.put_bytes(key, value).await.expect("put bytes");
    txn.commit().await.expect("commit");
}

async fn raw_delete(backend: &MemoryBackend, key: Vec<u8>) {
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.delete(Bytes::from(key)).await.expect("raw delete");
    txn.commit().await.expect("commit");
}

async fn read_index_bytes(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: impl Into<Bytes>,
) -> Bytes {
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, manifest);
    txn.get_raw(key)
        .await
        .expect("read bytes")
        .expect("value present")
}

async fn read_leaf_entry(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    bucket: i64,
    partition: PartitionKey,
    id: Bytes,
) -> LeafEntry {
    let tree_id = tree_id_of(backend, manifest, &tree_key(bucket)).await;
    let raw = read_index_bytes(
        backend,
        manifest,
        keys::leaf_entry_key(manifest.logical_index_id(), tree_id, partition, &id)
            .expect("leaf entry key"),
    )
    .await;
    LeafEntry::decode(manifest, &raw).expect("decode leaf entry")
}

async fn advance_split_to_completion(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    max_steps: u32,
) {
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    for _ in 0..max_steps {
        let outcome = fixup::advance_partition(
            StepDriver::Standalone(backend),
            manifest,
            tree_id,
            partition,
            Some(FixupKind::Split),
            &retry,
        )
        .await
        .expect("advance split");
        if matches!(
            outcome,
            StepStatus::Idle | StepStatus::TopologyCompleted { .. }
        ) {
            break;
        }
    }
}

async fn put_header(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) {
    put_index_bytes(
        backend,
        manifest,
        keys::header_key(manifest.logical_index_id(), tree_id, partition),
        StoredHeader::from(header).encode().expect("encode header"),
    )
    .await;
}

async fn put_tree_reverse(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    tk: TreeKey,
) {
    put_index_bytes(
        backend,
        manifest,
        keys::tree_reverse_key(manifest.logical_index_id(), tree_id),
        ktann::storage::values::TreeReverse::new(tk)
            .encode(manifest)
            .expect("encode tree reverse"),
    )
    .await;
}

async fn put_child_entry(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    child: PartitionKey,
    entry: ChildEntry,
) {
    put_index_bytes(
        backend,
        manifest,
        keys::child_entry_key(manifest.logical_index_id(), tree_id, partition, child),
        entry.encode(manifest).expect("encode child entry"),
    )
    .await;
}

async fn put_record(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    id: Bytes,
    vector: Vec<f32>,
    fields: Vec<Value>,
) {
    put_index_bytes(
        backend,
        manifest,
        keys::record_key(manifest.logical_index_id(), &id).expect("record key"),
        ktann::storage::values::VectorRecord::new(vector, fields)
            .encode(manifest)
            .expect("encode record"),
    )
    .await;
}

fn kinds(report: &VerifyReport) -> Vec<VerifyIssueKind> {
    report.issues.iter().map(|issue| issue.kind).collect()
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
    let report = verify(&index).await;
    assert_clean(&report);
    assert_eq!(report.objects.vector_records, 6);
    assert_eq!(report.objects.record_locations, 6);
    assert_eq!(report.objects.entries, 6);
    // The namespace allocator, index KeyAllocator, Manifest, six Record/Location
    // pairs, three Tree Manifests, three TreeReverse entries, nine partition
    // bodies (a Header, a Leaf Counter, and a LeafCenter per root leaf), six
    // Leaf Entries, and the three Maintenance Hints the inserts marked (not yet
    // confirmed by a sweep).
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
    assert_eq!(counts.batch_mutate, 0);
    assert_eq!(counts.clear_range, 0);
    assert!(counts.get > 0 && counts.scan > 0);

    // The report is deterministic across runs of the same snapshot state.
    let again = verify(&index).await;
    assert_clean(&again);
    assert_eq!(again.objects, report.objects);
    assert_eq!(again.topology, report.topology);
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
    let report = verify(&index).await;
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
    assert_eq!(issue.partition_key, Some(pk(1)));
    assert_eq!(issue.record_id, Some(rid(0)));
    assert_ne!(issue.tree_key_hash, [0; 32]);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_key_is_reported_without_context() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    let mut key = keys::manifest_key(index.logical_index_id());
    key.push(0x00); // a Manifest key with trailing bytes never decodes
    raw_put(&backend, key, Bytes::from_static(b"garbage")).await;
    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    // An undecodable key carries no Tree Key, partition, or Record ID
    // context: the zero hash stands in for the Tree Key hash.
    let issue = &report.issues[0];
    assert_eq!(issue.tree_key_hash, [0; 32]);
    assert_eq!(issue.partition_key, None);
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
    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::Membership, VerifyIssueKind::Membership]
    );
    // Group validation pinpoints the dangling Location; cross-range
    // conservation detects the unmatched Leaf Entry without tree or partition
    // context.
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
    let report = verify(&index).await;
    assert_eq!(
        kinds(&report),
        vec![VerifyIssueKind::Membership, VerifyIssueKind::Membership]
    );
    // Group validation reports the Record without a Location (pinpointing
    // `rid(0)` without partition context); cross-range conservation reports the
    // unmatched Leaf Entry without tree or partition context.
    assert_eq!(report.issues[0].tree_key_hash, [0; 32]);
    assert_eq!(report.issues[0].record_id, Some(rid(0)));
    assert_eq!(report.issues[1].tree_key_hash, [0; 32]);
    assert_eq!(report.issues[1].record_id, None);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orphan_payload_is_membership() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    let payload = OpaquePayload::new(Bytes::from_static(b"blob"))
        .expect("payload")
        .encode()
        .expect("encode payload");
    raw_put(
        &backend,
        keys::payload_key(index.logical_index_id(), &rid(99)).expect("payload key"),
        Bytes::from(payload),
    )
    .await;
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    assert_eq!(report.issues[0].record_id, Some(rid(99)));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn divergent_location_is_membership_on_both_sides() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    // The Location names a leaf that is not where the Leaf Entry lives.
    put_index_bytes(
        &backend,
        &manifest,
        keys::location_key(index.logical_index_id(), &rid(0)).expect("location key"),
        RecordLocation::new(tid, pk(99)).encode(),
    )
    .await;
    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    // Scoped partition verification pinpoints the divergent Record Location.
    let part = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify partition");
    assert!(part.complete);
    assert_eq!(kinds(&part), vec![VerifyIssueKind::Membership]);
    assert_eq!(part.issues[0].partition_key, Some(pk(1)));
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
        put_index_bytes(&backend, &manifest, entry_key, value).await;
    }
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(report.issues[0].partition_key, Some(pk(1)));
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
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    raw_delete(&backend, unknown_subkind_key).await;

    // Non-zero parent_hint on root reports a Membership issue.
    let bad_root = StoredHeader::from(
        PartitionHeader::new(1, 2, 1, Some(pk(2)), PartitionTransition::Ready).expect("header"),
    )
    .encode()
    .expect("encode bad root header");
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(index.logical_index_id(), tid, pk(1))),
        Bytes::from(bad_root),
    )
    .await
    .expect("put bad root header");
    raw.commit().await.expect("commit");
    let report = verify(&index).await;
    assert!(
        report
            .issues
            .iter()
            .any(|issue| issue.kind == VerifyIssueKind::Membership),
        "expected Membership on root with non-zero parent_hint, got {:?}",
        report.issues
    );
    let scoped_root = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify_tree bad root");
    assert!(
        scoped_root.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::Membership && issue.partition_key == Some(pk(1))
        }),
        "expected scoped verify_tree to pinpoint Membership on root pk(1), got {:?}",
        scoped_root.issues
    );

    // Unassigned PartitionTransition wire tag (3) on root fails closed as InvalidEncoding.
    let mut bad_state_root = StoredHeader::from(
        PartitionHeader::new(1, 2, 1, None, PartitionTransition::Ready).expect("header"),
    )
    .encode()
    .expect("encode root header");
    bad_state_root[13] = 3;
    let mut raw = backend.begin_write().await.expect("begin write");
    raw.put(
        Bytes::from(keys::header_key(index.logical_index_id(), tid, pk(1))),
        Bytes::from(bad_state_root),
    )
    .await
    .expect("put unassigned-tag root header");
    raw.commit().await.expect("commit");
    let report = verify(&index).await;
    assert!(
        report.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::InvalidEncoding && issue.partition_key == Some(pk(1))
        }),
        "expected InvalidEncoding on unassigned PartitionTransition tag, got {:?}",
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
    advance_split_to_completion(&backend, &manifest, tid, pk(1), 16).await;

    // Build a 3-level tree where two level-2 parents both hold a ChildEntry to
    // the same level-1 leaf (`leaf_a`), keeping counts exact so only dual parent
    // ownership fires. Offline `Index::verify` must report Membership for the
    // doubly owned child (ADR 0019).
    let listed = audit::list_partitions(&backend, id).await;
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
        let mut digest = MultisetDigest::ZERO;
        for &(child, c) in children {
            digest += ktann::storage::values::child_entry_digest(
                child,
                &ktann::storage::values::PartitionCentroid::new(&[c]).unwrap(),
            );
        }
        PartitionHeader::new_internal(
            level,
            count,
            1,
            (partition != root_pk).then_some(root_pk),
            PartitionTransition::Ready,
            digest.to_be_bytes(),
        )
        .expect("header")
    };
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
            keys::decode_for_verify(&[DataType::I64], item.key()),
            Ok(VerifyKey::ChildDelta { partition, .. }) if partition == root_pk
        ) {
            raw_delete(&backend, item.key().to_vec()).await;
        }
    }
    put_index_bytes(
        &backend,
        &manifest,
        keys::key_allocator_key(id),
        ktann::storage::values::KeyAllocator::new(mid_b.get())
            .expect("allocator")
            .encode(),
    )
    .await;
    put_index_bytes(
        &backend,
        &manifest,
        keys::tree_manifest_key(id, &tk),
        ktann::storage::values::TreeManifest::new(tid, root_pk).encode(),
    )
    .await;
    for (p, h) in [
        (root_pk, hdr(root_pk, 3, 2, &[(mid_a, 0.0), (mid_b, 10.0)])),
        (mid_a, hdr(mid_a, 2, 1, &[(leaf_a, 0.0)])),
        (mid_b, hdr(mid_b, 2, 2, &[(leaf_a, 0.0), (leaf_b, 10.0)])),
    ] {
        put_header(&backend, &manifest, tid, p, h).await;
    }
    for (parent, child, centroid) in [
        (root_pk, mid_a, 0.0),
        (root_pk, mid_b, 10.0),
        (mid_a, leaf_a, 0.0),
        (mid_b, leaf_a, 0.0),
        (mid_b, leaf_b, 10.0),
    ] {
        put_child_entry(
            &backend,
            &manifest,
            tid,
            parent,
            child,
            ChildEntry::new(vec![centroid]),
        )
        .await;
    }

    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);
    assert_eq!(report.issues[0].partition_key, None);
    let tree_report = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify_tree");
    assert!(tree_report.complete);
    assert_eq!(kinds(&tree_report), vec![VerifyIssueKind::Membership]);
    assert_ne!(tree_report.issues[0].tree_key_hash, [0; 32]);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edited_leaf_projection_is_record_projection_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    // Rewrite r0's Leaf Entry with a different non-key field so only the
    // projection check fires.
    let original = read_leaf_entry(&backend, &manifest, 1, pk(1), rid(0)).await;
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_entry_key(index.logical_index_id(), tid, pk(1), &rid(0))
            .expect("leaf entry key"),
        LeafEntry::new(vec![Value::I64(1)], original.rabitq().clone())
            .encode(&manifest)
            .expect("encode leaf entry"),
    )
    .await;
    let report = verify(&index).await;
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
    let encoded = IndexIdAllocator::new(0).encode();
    raw_put(
        &backend,
        keys::index_id_allocator_key(),
        Bytes::from(encoded),
    )
    .await;
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    // The allocator is namespace state: no tree or partition context.
    assert_eq!(report.issues[0].partition_key, None);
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
    let error = index
        .with_operation(OperationOptions::default().with_cancellation(cancellation))
        .verify(VerifyOptions::default())
        .await
        .expect_err("cancelled verify");
    assert_eq!(error.kind(), ErrorKind::Cancelled);

    let error = index
        .with_operation(OperationOptions::default().with_deadline(Instant::now()))
        .verify(VerifyOptions::default())
        .await
        .expect_err("expired verify");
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
    let audit = tokio::spawn({
        let index = index
            .with_operation(OperationOptions::default().with_cancellation(cancellation.clone()));
        async move { index.verify(VerifyOptions::default()).await }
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
    assert_clean(&report);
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
    let backend = backend();
    let runtime = make_runtime(backend.clone());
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

    assert_clean(&verify(&first).await);
    let dirty = verify(&second).await;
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
    let counter_key = keys::leaf_counter_key(index.logical_index_id(), tid, pk(1));
    let orig_counter =
        LeafCounter::decode(&read_index_bytes(&backend, &manifest, counter_key.clone()).await)
            .expect("decode leaf counter");
    raw_delete(&backend, counter_key.clone()).await;
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Reachability]);
    put_index_bytes(
        &backend,
        &manifest,
        counter_key.clone(),
        LeafCounter::new(orig_counter.entry_count() + 1, orig_counter.cache_epoch()).encode(),
    )
    .await;
    let report = verify(&index).await;
    assert_eq!(kinds(&report), vec![VerifyIssueKind::CountMismatch]);
    // A counter without a partition, merged in from the separate counter
    // family, is unowned.
    put_index_bytes(&backend, &manifest, counter_key, orig_counter.encode()).await;
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(index.logical_index_id(), tid, pk(9)),
        LeafCounter::new(0, 1).encode(),
    )
    .await;
    let report = verify(&index).await;
    assert!(report.complete && kinds(&report).contains(&VerifyIssueKind::Reachability));
    assert!(
        report
            .issues
            .iter()
            .all(|issue| issue.partition_key == Some(pk(9)))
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
    split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid,
        pk(1),
        &retry,
    )
    .await
    .expect("expose");
    split::drain_batch(&backend, &manifest, tid, pk(1), &retry)
        .await
        .expect("drain");

    // Healthy mid-drain ReceivingSplit verifies clean and reports entry totals.
    let clean = verify(&index).await;
    assert_clean(&clean);
    assert_eq!(clean.topology.entries_by_level.get(&1), Some(&4));

    // Deleting a leaf target's immutable LeafCenter surfaces Reachability
    // (and RecordProjectionMismatch for entries whose RaBitQ center vanished).
    let target = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .into_iter()
        .find(|(_, _, h)| h.state() == PartitionState::ReceivingSplit)
        .map(|(_, p, _)| p)
        .expect("receiving target");
    raw_delete(
        &backend,
        keys::leaf_center_key(index.logical_index_id(), tid, target),
    )
    .await;
    let missing_center = verify(&index).await;
    assert!(
        missing_center.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::Reachability && issue.partition_key == Some(target)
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
        advance_split_to_completion(&backend, &manifest, tid, pk(1), 16).await;

        // Exercise in-place upsert on a post-split leaf.
        index
            .upsert(Record::new(rid(0), Arc::from([0.25_f32]), fields.clone()).unwrap())
            .await
            .expect("upsert");

        // Delete records from one post-split leaf until it falls below
        // min_leaf (2) while its sibling stays Ready, then drive
        // a merge step to completion.
        let leaves: Vec<PartitionKey> = audit::list_partitions(&backend, index.logical_index_id())
            .await
            .into_iter()
            .filter(|(_, _, h)| h.level() == 1)
            .map(|(_, p, _)| p)
            .collect();
        assert_eq!(leaves.len(), 2, "{name}: expected 2 post-split leaves");
        let (left_leaf, right_leaf) = (leaves[0], leaves[1]);
        let mut left_ids = Vec::new();
        for i in 0..6_u32 {
            let loc = RecordLocation::decode(
                &manifest,
                &read_index_bytes(
                    &backend,
                    &manifest,
                    keys::location_key(index.logical_index_id(), &rid(i)).expect("location key"),
                )
                .await,
            )
            .expect("decode location");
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
            let outcome = fixup::advance_partition(
                StepDriver::Standalone(&backend),
                &manifest,
                tid,
                left_leaf,
                Some(FixupKind::Merge),
                &retry,
            )
            .await
            .expect("advance merge");
            if matches!(outcome, StepStatus::TopologyCompleted { split: None }) {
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
            let _ = keys::decode_for_verify(&tk_types, item.key()).expect("canonical key");
        }
        drop(raw);

        let clean = verify(&index).await;
        assert!(
            clean.complete && clean.issues.is_empty(),
            "{name}: {clean:?}"
        );

        // Injecting an unassigned partition subkind 0x05 key on the surviving
        // leaf must fail closed as InvalidEncoding in verify.
        let mut stray_key = keys::header_key(index.logical_index_id(), tid, right_leaf);
        *stray_key.last_mut().expect("subkind byte") = 0x05;
        raw_put(
            &backend,
            stray_key.clone(),
            Bytes::from_static(b"\xff\x00\x00"),
        )
        .await;
        let report = verify(&index).await;
        assert!(
            !report.issues.is_empty(),
            "{name}: unassigned partition subkind 0x05 key must fail closed in verify"
        );
        assert!(
            kinds(&report).contains(&VerifyIssueKind::InvalidEncoding),
            "{name}: expected InvalidEncoding for unassigned subkind 0x05, got {:?}",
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

    assert_clean(&verify(&index).await);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mismatched_record_tree_key_field_is_record_projection_mismatch() {
    let (backend, runtime, index, manifest) = two_record_setup().await;
    // Rewrite r0's VectorRecord with a different Tree Key field (`bucket = 99`)
    // while leaving its non-Tree-Key field (`score = 0`), vector, and LeafEntry
    // (under `bucket = 1`) untouched. Verify must check the Tree Key bound to
    // the LeafEntry's `TreeId` against the VectorRecord's projection and flag
    // RecordProjectionMismatch.
    put_record(
        &backend,
        &manifest,
        rid(0),
        vec![0.0_f32],
        vec![Value::I64(99), Value::I64(0)],
    )
    .await;
    let report = verify(&index).await;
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
    let report = verify(&index).await;
    assert_clean(&report);
    assert_eq!(report.topology.actionable_partitions, 1);

    // An advisory stale hint (well-formed key + empty value for a non-existent
    // partition) is tolerated cleanly by offline verify.
    let stale_key = keys::maintenance_hint_key(index_id, tid, pk(99));
    raw_put(&backend, stale_key.clone(), Bytes::new()).await;
    assert_clean(&verify(&index).await);

    // Non-empty value on a MaintenanceHint key fails closed as InvalidEncoding
    // with redacted (tree_key_hash, partition) context.
    raw_put(&backend, stale_key.clone(), Bytes::from_static(b"\x00")).await;
    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::InvalidEncoding]);
    assert_eq!(report.issues[0].partition_key, Some(pk(99)));
    raw_delete(&backend, stale_key).await;

    // Truncated / trailing-byte MaintenanceHint keys fail closed as InvalidEncoding.
    let mut trailing_key = keys::maintenance_hint_key(index_id, tid, pk(42));
    trailing_key.push(0x00);
    raw_put(&backend, trailing_key.clone(), Bytes::new()).await;
    let report = verify(&index).await;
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
    assert_clean(&clean);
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
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_entry_key(index.logical_index_id(), tid, pk(1), &rid(0))
            .expect("leaf entry key"),
        LeafEntry::new(original.fields().to_vec(), Bytes::from(flipped))
            .encode(&manifest)
            .expect("encode leaf entry"),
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
    assert_eq!(report.issues[0].partition_key, Some(pk(1)));
    assert_eq!(report.issues[0].record_id, Some(rid(0)));

    // Nonexistent partition returns an empty complete report.
    let absent = index
        .verify_partition(&[Value::I64(1)], pk(99), VerifyOptions::default())
        .await
        .expect("verify absent partition");
    assert_clean(&absent);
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
    advance_split_to_completion(&backend, &manifest, tid_1, pk(1), 16).await;

    // Corrupt tree 2's LeafCounter and inject an orphan Payload in RecordGroup.
    let tree2_leaf = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .into_iter()
        .find(|(tk, _, _)| *tk == tree_key(2))
        .map(|(_, pk, _)| pk)
        .expect("tree 2 partition");
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(index.logical_index_id(), tid_2, tree2_leaf),
        LeafCounter::new(99, 1).encode(),
    )
    .await;
    let payload = OpaquePayload::new(Bytes::from_static(b"orphan"))
        .expect("payload")
        .encode()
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
    assert_clean(&tree1);
    assert_eq!(tree1.topology.trees, 1);
    assert_eq!(tree1.topology.max_level, Some(2));
    assert_eq!(tree1.objects.vector_records, 0);
    // The converged online split accounts every partition by level and leaves
    // no in-flight or actionable state behind.
    let by_level = &tree1.topology.partitions_by_level;
    assert!(by_level.contains_key(&1) && by_level.contains_key(&2));
    assert_eq!(by_level.values().sum::<u64>(), tree1.topology.partitions);
    assert_eq!(tree1.topology.partition_states.receiving_split, 0);
    assert_eq!(tree1.topology.partition_states.draining_split, 0);
    assert_eq!(tree1.topology.actionable_partitions, 0);

    // Tree 2 surfaces its own CountMismatch.
    let tree2 = index
        .verify_tree(&[Value::I64(2)], VerifyOptions::default())
        .await
        .expect("verify tree 2");
    assert!(tree2.complete);
    assert_eq!(kinds(&tree2), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(tree2.issues[0].partition_key, Some(tree2_leaf));

    // Nonexistent tree returns a clean empty report.
    let absent = index
        .verify_tree(&[Value::I64(999)], VerifyOptions::default())
        .await
        .expect("verify absent tree");
    assert_clean(&absent);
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
    assert_clean(&single);
    let single_gets = backend.operation_counts().get;
    assert_eq!(
        single_gets, 2,
        "SingleSnapshot opens one snapshot (Manifest + IndexIdAllocator get)"
    );

    backend.reset_operation_counts();
    let quiescent = index
        .verify(VerifyOptions::default().with_mode(VerifyMode::Quiescent))
        .await
        .expect("quiescent verify");
    assert_clean(&quiescent);
    assert_eq!(quiescent.objects, single.objects);
    assert_eq!(quiescent.topology, single.topology);
    let quiescent_gets = backend.operation_counts().get;
    assert!(
        quiescent_gets > single_gets,
        "Quiescent mode must renew snapshots and re-validate Manifest across pages, got {quiescent_gets} gets vs {single_gets}"
    );

    // Verify a single tree in Quiescent mode also completes cleanly.
    let tree_q = index
        .verify_tree(
            &[Value::I64(1)],
            VerifyOptions::default().with_mode(VerifyMode::Quiescent),
        )
        .await
        .expect("quiescent verify_tree");
    assert_clean(&tree_q);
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
    advance_split_to_completion(&backend, &manifest, tid, pk(1), 16).await;

    // Find r0's leaf and a sibling leaf, then clone r0's LeafEntry into the
    // sibling leaf while bumping that sibling's LeafCounter so only duplicate
    // membership (not CountMismatch) fires.
    let leaves: Vec<PartitionKey> = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .into_iter()
        .filter(|(_, _, hdr)| hdr.level() == 1)
        .map(|(_, p, _)| p)
        .collect();
    assert_eq!(leaves.len(), 2);
    let r0_loc = RecordLocation::decode(
        &manifest,
        &read_index_bytes(
            &backend,
            &manifest,
            keys::location_key(index.logical_index_id(), &rid(0)).expect("location key"),
        )
        .await,
    )
    .expect("decode location");
    let other_leaf = leaves
        .into_iter()
        .find(|&p| p != r0_loc.leaf())
        .expect("sibling leaf");
    let dup_entry = read_leaf_entry(&backend, &manifest, 1, r0_loc.leaf(), rid(0)).await;
    let other_counter = LeafCounter::decode(
        &read_index_bytes(
            &backend,
            &manifest,
            keys::leaf_counter_key(index.logical_index_id(), tid, other_leaf),
        )
        .await,
    )
    .expect("decode counter");
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_entry_key(index.logical_index_id(), tid, other_leaf, &rid(0))
            .expect("leaf entry key"),
        dup_entry.encode(&manifest).expect("encode leaf entry"),
    )
    .await;
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(index.logical_index_id(), tid, other_leaf),
        LeafCounter::new(other_counter.entry_count() + 1, other_counter.cache_epoch()).encode(),
    )
    .await;

    let report = verify(&index).await;
    assert!(report.complete);
    assert_eq!(kinds(&report), vec![VerifyIssueKind::Membership]);

    // Clean up duplicate and inject a leftover BuildState key (0x06).
    raw_delete(
        &backend,
        keys::leaf_entry_key(index.logical_index_id(), tid, other_leaf, &rid(0)).expect("dup key"),
    )
    .await;
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(index.logical_index_id(), tid, other_leaf),
        other_counter.encode(),
    )
    .await;
    raw_put(
        &backend,
        keys::build_state_key(index.logical_index_id()),
        Bytes::from_static(b"leftover"),
    )
    .await;
    let build_state_report = verify(&index).await;
    assert!(build_state_report.complete);
    assert_eq!(
        kinds(&build_state_report),
        vec![VerifyIssueKind::InvalidEncoding]
    );

    // Clean up BuildState and inject a leftover valid UnitAttempt key.
    raw_delete(&backend, keys::build_state_key(index.logical_index_id())).await;
    raw_put(
        &backend,
        keys::unit_attempt_key(index.logical_index_id(), 0),
        Bytes::from_static(b"\x10\x00\x00\x00\x00\x00\x00\x00\x01"),
    )
    .await;
    let unit_attempt_report = verify(&index).await;
    assert!(unit_attempt_report.complete);
    assert_eq!(
        kinds(&unit_attempt_report),
        vec![VerifyIssueKind::InvalidEncoding]
    );
    let metadata_shard = index
        .verify_shard(
            ktann::api::VerifyShardRange::Metadata,
            VerifyOptions::default(),
        )
        .await
        .expect("verify metadata shard");
    assert!(metadata_shard.complete());
    assert_eq!(
        metadata_shard
            .issues()
            .iter()
            .map(|issue| issue.kind)
            .collect::<Vec<_>>(),
        vec![VerifyIssueKind::InvalidEncoding]
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_id_bijection_and_cross_tree_binding_invariants_are_verified() {
    use ktann::storage::values::{KeyAllocator, TreeManifest};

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

    assert_clean(&verify(&index).await);

    // 1. TreeReverse value mismatch (`TreeReverse(tid1)` points to wrong TreeKey).
    put_tree_reverse(&backend, &manifest, tid1, tree_key(999)).await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep).contains(&VerifyIssueKind::Membership));
    let scoped = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify_tree");
    assert!(scoped.complete && kinds(&scoped).contains(&VerifyIssueKind::Membership));
    put_tree_reverse(&backend, &manifest, tid1, tk1.clone()).await;

    // 2. Duplicate TreeId across two TreeManifests.
    put_index_bytes(
        &backend,
        &manifest,
        keys::tree_manifest_key(index_id, &tk2),
        TreeManifest::new(tid1, pk(1)).encode(),
    )
    .await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep).contains(&VerifyIssueKind::Membership));
    put_index_bytes(
        &backend,
        &manifest,
        keys::tree_manifest_key(index_id, &tk2),
        TreeManifest::new(tid2, pk(1)).encode(),
    )
    .await;

    // 3. Orphan TreeReverse with no matching TreeManifest.
    let orphan_tid = crate::support::builders::tid(9_999);
    put_tree_reverse(&backend, &manifest, orphan_tid, tree_key(9999)).await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep) == vec![VerifyIssueKind::Reachability]);
    raw_delete(&backend, keys::tree_reverse_key(index_id, orphan_tid)).await;

    // 4. Orphan TreeManifest (missing TreeReverse).
    raw_delete(&backend, keys::tree_reverse_key(index_id, tid2)).await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep).contains(&VerifyIssueKind::Reachability));
    let scoped = index
        .verify_tree(&[Value::I64(2)], VerifyOptions::default())
        .await
        .expect("verify_tree");
    assert!(scoped.complete && kinds(&scoped).contains(&VerifyIssueKind::Reachability));
    put_tree_reverse(&backend, &manifest, tid2, tk2.clone()).await;

    // 5. Cross-tree record swap caught solely via the Tree Key hash bound per tree.
    put_record(
        &backend,
        &manifest,
        rid(0),
        vec![0.0],
        vec![Value::I64(2), Value::I64(0)],
    )
    .await;
    put_record(
        &backend,
        &manifest,
        rid(2),
        vec![2.0],
        vec![Value::I64(1), Value::I64(2)],
    )
    .await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep) == vec![VerifyIssueKind::RecordProjectionMismatch]);
    put_record(
        &backend,
        &manifest,
        rid(0),
        vec![0.0],
        vec![Value::I64(1), Value::I64(0)],
    )
    .await;
    put_record(
        &backend,
        &manifest,
        rid(2),
        vec![2.0],
        vec![Value::I64(2), Value::I64(2)],
    )
    .await;

    // 6. Compound corruption: missing TreeReverse(tid1), wrong TreeReverse(tid2), swapped r0.
    raw_delete(&backend, keys::tree_reverse_key(index_id, tid1)).await;
    put_tree_reverse(&backend, &manifest, tid2, tree_key(999)).await;
    put_record(
        &backend,
        &manifest,
        rid(0),
        vec![0.0],
        vec![Value::I64(2), Value::I64(0)],
    )
    .await;
    let compound = verify(&index).await;
    let ck = kinds(&compound);
    assert!(
        compound.complete
            && ck.contains(&VerifyIssueKind::Reachability)
            && ck.contains(&VerifyIssueKind::RecordProjectionMismatch),
        "{:?}",
        compound.issues
    );
    let scoped_t1 = index
        .verify_tree(&[Value::I64(1)], VerifyOptions::default())
        .await
        .expect("verify_tree tid1");
    assert!(scoped_t1.complete && kinds(&scoped_t1).contains(&VerifyIssueKind::Reachability));
    let scoped_t2 = index
        .verify_tree(&[Value::I64(2)], VerifyOptions::default())
        .await
        .expect("verify_tree tid2");
    assert!(scoped_t2.complete && kinds(&scoped_t2).contains(&VerifyIssueKind::Membership));
    put_tree_reverse(&backend, &manifest, tid1, tk1.clone()).await;
    put_tree_reverse(&backend, &manifest, tid2, tk2.clone()).await;
    put_record(
        &backend,
        &manifest,
        rid(0),
        vec![0.0],
        vec![Value::I64(1), Value::I64(0)],
    )
    .await;

    // 7. verify_partition catches root-flag disagreement and missing root partition.
    let saved_root_header =
        read_index_bytes(&backend, &manifest, keys::header_key(index_id, tid1, pk(1))).await;
    put_header(
        &backend,
        &manifest,
        tid1,
        pk(1),
        PartitionHeader::new(1, 0, 0, Some(pk(99)), PartitionTransition::Ready).expect("header"),
    )
    .await;
    let bad_flag = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify_partition bad root flag");
    assert!(bad_flag.complete && kinds(&bad_flag).contains(&VerifyIssueKind::Membership));
    for raw_key in [
        keys::header_key(index_id, tid1, pk(1)),
        keys::leaf_counter_key(index_id, tid1, pk(1)),
        keys::leaf_center_key(index_id, tid1, pk(1)),
        keys::leaf_entry_key(index_id, tid1, pk(1), &rid(0)).unwrap(),
        keys::leaf_entry_key(index_id, tid1, pk(1), &rid(1)).unwrap(),
    ] {
        raw_delete(&backend, raw_key).await;
    }
    let missing_root = index
        .verify_partition(&[Value::I64(1)], pk(1), VerifyOptions::default())
        .await
        .expect("verify_partition missing root");
    assert!(missing_root.complete && kinds(&missing_root).contains(&VerifyIssueKind::Reachability));
    put_index_bytes(
        &backend,
        &manifest,
        keys::header_key(index_id, tid1, pk(1)),
        saved_root_header,
    )
    .await;

    // 8. KeyAllocator regressed below committed TreeIds.
    put_index_bytes(
        &backend,
        &manifest,
        keys::key_allocator_key(index_id),
        KeyAllocator::new(1).expect("allocator").encode(),
    )
    .await;
    let rep = verify(&index).await;
    assert!(rep.complete && kinds(&rep).contains(&VerifyIssueKind::CountMismatch));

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

    let full = verify(&index).await;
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

/// Executes a full shard schedule through `to_bytes`/`from_bytes` wire
/// round-trips and reduces summaries in reversed order to prove determinism.
async fn run_sharded_verify(
    index: &Index<MemoryBackend>,
    plan: Vec<VerifyShardRange>,
    options: VerifyOptions,
) -> VerifyReport {
    let mut summaries = Vec::with_capacity(plan.len());
    for range in plan {
        let encoded_range = range.to_bytes().expect("encode range");
        let decoded_range = VerifyShardRange::from_bytes(&encoded_range).expect("decode range");
        assert_eq!(decoded_range, range);
        let summary = index
            .verify_shard(decoded_range, options.clone())
            .await
            .expect("verify_shard");
        let encoded_summary = summary.to_bytes().expect("encode summary");
        let decoded_summary =
            VerifyShardSummary::from_bytes(&encoded_summary).expect("decode summary");
        assert_eq!(decoded_summary, summary);
        summaries.push(decoded_summary);
    }
    // Reverse order to prove reducer output is independent of worker arrival order.
    summaries.reverse();
    merge_verify_shards(summaries).expect("merge_verify_shards")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn o1_streaming_topology_catches_every_corruption_class() {
    use ktann::storage::values::{
        ChildDelta, KeyAllocator, LeafCenterValue, PartitionCentroid, TreeManifest,
        child_entry_digest,
    };

    let build_split_tree = || async {
        let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
        insert_all(
            &index,
            (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
        )
        .await;
        let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
        let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
        advance_split_to_completion(&backend, &manifest, tid, pk(1), 16).await;
        (backend, runtime, index, manifest, tid)
    };

    async fn assert_all_modes_detect(
        index: &Index<MemoryBackend>,
        expected: VerifyIssueKind,
        label: &str,
    ) {
        let full = verify(index).await;
        assert!(
            full.complete && kinds(&full).contains(&expected),
            "{label}: full verify expected {expected:?}, got {:?}",
            full.issues
        );
        let tree = index
            .verify_tree(&[Value::I64(1)], VerifyOptions::default())
            .await
            .expect("verify_tree");
        assert!(
            tree.complete && kinds(&tree).contains(&expected),
            "{label}: verify_tree expected {expected:?}, got {:?}",
            tree.issues
        );
        let plan = index
            .plan_verify_shards(&[rid(2)], 4)
            .await
            .expect("plan shards");
        let sharded = run_sharded_verify(index, plan, VerifyOptions::default()).await;
        assert!(
            sharded.complete && kinds(&sharded).contains(&expected),
            "{label}: sharded verify expected {expected:?}, got {:?}",
            sharded.issues
        );
        assert_eq!(sharded.objects, full.objects, "{label}: objects parity");
        assert_eq!(sharded.topology, full.topology, "{label}: topology parity");
    }

    // 1. Orphan non-root partition (no incoming ChildEntry from parent).
    {
        let (backend, runtime, index, manifest, tid) = build_split_tree().await;
        let id = index.logical_index_id();
        let listed = audit::list_partitions(&backend, id).await;
        let root_pk = listed
            .iter()
            .find(|(_, _, h)| h.level() == 2)
            .map(|(_, p, _)| *p)
            .expect("root");
        let orphan = pk(root_pk.get() + 50);
        put_index_bytes(
            &backend,
            &manifest,
            keys::key_allocator_key(id),
            KeyAllocator::new(orphan.get()).expect("hw").encode(),
        )
        .await;
        for (k, v) in header_entries(
            id,
            tid,
            orphan,
            PartitionHeader::new(1, 0, 1, Some(root_pk), PartitionTransition::Ready).expect("hdr"),
        ) {
            put_index_bytes(&backend, &manifest, k, v).await;
        }
        put_index_bytes(
            &backend,
            &manifest,
            keys::leaf_center_key(id, tid, orphan),
            LeafCenterValue::quantize(&[0.0])
                .expect("center")
                .encode(&manifest)
                .expect("encode center"),
        )
        .await;
        assert_all_modes_detect(&index, VerifyIssueKind::Reachability, "orphan partition").await;
        runtime.shutdown().await.expect("shutdown");
    }

    // 2. Dangling ChildEntry (parent points to nonexistent child with matching
    //    entry_count and child_digest).
    {
        let (backend, runtime, index, manifest, tid) = build_split_tree().await;
        let id = index.logical_index_id();
        let (root_pk, root_hdr) = audit::list_partitions(&backend, id)
            .await
            .into_iter()
            .find(|(_, _, h)| h.level() == 2)
            .map(|(_, p, h)| (p, h))
            .expect("root");
        let ghost = pk(root_pk.get() + 50);
        let centroid = PartitionCentroid::new(&[9.0]).expect("centroid");
        let new_digest = (MultisetDigest::from_be_bytes(root_hdr.child_digest())
            + child_entry_digest(ghost, &centroid))
        .to_be_bytes();
        put_index_bytes(
            &backend,
            &manifest,
            keys::key_allocator_key(id),
            KeyAllocator::new(ghost.get()).expect("hw").encode(),
        )
        .await;
        put_header(
            &backend,
            &manifest,
            tid,
            root_pk,
            PartitionHeader::new_internal(
                2,
                root_hdr.entry_count() + 1,
                root_hdr.cache_epoch(),
                None,
                PartitionTransition::Ready,
                new_digest,
            )
            .expect("hdr"),
        )
        .await;
        put_child_entry(
            &backend,
            &manifest,
            tid,
            root_pk,
            ghost,
            ChildEntry::from_centroid(centroid),
        )
        .await;
        assert_all_modes_detect(&index, VerifyIssueKind::Membership, "dangling child edge").await;
        runtime.shutdown().await.expect("shutdown");
    }

    // 3. Level mismatch (level-3 root holds ChildEntry directly to level-1 leaves).
    {
        let (backend, runtime, index, manifest, tid) = build_split_tree().await;
        let (root_pk, root_hdr) = audit::list_partitions(&backend, index.logical_index_id())
            .await
            .into_iter()
            .find(|(_, _, h)| h.level() == 2)
            .map(|(_, p, h)| (p, h))
            .expect("root");
        put_header(
            &backend,
            &manifest,
            tid,
            root_pk,
            PartitionHeader::new_internal(
                3,
                root_hdr.entry_count(),
                root_hdr.cache_epoch(),
                None,
                PartitionTransition::Ready,
                root_hdr.child_digest(),
            )
            .expect("level-3 root"),
        )
        .await;
        assert_all_modes_detect(&index, VerifyIssueKind::Membership, "level mismatch").await;
        runtime.shutdown().await.expect("shutdown");
    }

    // 4. TreeManifest.root mismatch (points to a nonexistent partition).
    {
        let (backend, runtime, index, manifest, tid) = build_split_tree().await;
        let id = index.logical_index_id();
        let max_pk = audit::list_partitions(&backend, id)
            .await
            .iter()
            .map(|(_, p, _)| p.get())
            .max()
            .expect("max");
        let bogus_root = pk(max_pk + 10);
        put_index_bytes(
            &backend,
            &manifest,
            keys::key_allocator_key(id),
            KeyAllocator::new(bogus_root.get()).expect("hw").encode(),
        )
        .await;
        put_index_bytes(
            &backend,
            &manifest,
            keys::tree_manifest_key(id, &tree_key(1)),
            TreeManifest::new(tid, bogus_root).encode(),
        )
        .await;
        assert_all_modes_detect(
            &index,
            VerifyIssueKind::Membership,
            "manifest root mismatch",
        )
        .await;
        runtime.shutdown().await.expect("shutdown");
    }

    // 5. child_digest mismatch and noncontiguous ChildDelta window.
    {
        let (backend, runtime, index, manifest, tid) = build_split_tree().await;
        let id = index.logical_index_id();
        let (root_pk, root_hdr) = audit::list_partitions(&backend, id)
            .await
            .into_iter()
            .find(|(_, _, h)| h.level() == 2)
            .map(|(_, p, h)| (p, h))
            .expect("root");
        let mut bad_digest = root_hdr.child_digest();
        bad_digest[0] ^= 0xFF;
        put_header(
            &backend,
            &manifest,
            tid,
            root_pk,
            PartitionHeader::new_internal(
                2,
                root_hdr.entry_count(),
                root_hdr.cache_epoch(),
                None,
                PartitionTransition::Ready,
                bad_digest,
            )
            .expect("hdr"),
        )
        .await;
        assert_all_modes_detect(&index, VerifyIssueKind::Membership, "child_digest mismatch").await;

        put_header(&backend, &manifest, tid, root_pk, root_hdr).await;
        put_index_bytes(
            &backend,
            &manifest,
            keys::child_delta_key(id, tid, root_pk, root_hdr.cache_epoch() + 5),
            ChildDelta::new(vec![pk(1)], vec![])
                .expect("delta")
                .encode(&manifest)
                .expect("encode delta"),
        )
        .await;
        assert_all_modes_detect(
            &index,
            VerifyIssueKind::Membership,
            "noncontiguous ChildDelta",
        )
        .await;
        runtime.shutdown().await.expect("shutdown");
    }

    // 6. Broken DrainingSplit / ReceivingSplit pairs (missing back-link,
    //    orphan ReceivingSplit, and root target).
    {
        let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
        insert_all(
            &index,
            (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
        )
        .await;
        let id = index.logical_index_id();
        let manifest = crate::support::read_manifest(&backend, id).await;
        let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
        let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
        split::expose_targets(
            StepDriver::Standalone(&backend),
            &manifest,
            tid,
            pk(1),
            &retry,
        )
        .await
        .expect("expose targets");

        let listed = audit::list_partitions(&backend, id).await;
        let (source_pk, source_hdr) = listed
            .iter()
            .find(|(_, _, h)| h.state() == PartitionState::DrainingSplit)
            .map(|(_, p, h)| (*p, *h))
            .expect("draining source");
        let (target_pk, target_hdr) = listed
            .iter()
            .find(|(_, _, h)| h.state() == PartitionState::ReceivingSplit)
            .map(|(_, p, h)| (*p, *h))
            .expect("receiving target");
        let root_pk = listed
            .iter()
            .find(|(_, _, h)| h.is_root())
            .map(|(_, p, _)| *p)
            .expect("root");

        put_header(
            &backend,
            &manifest,
            tid,
            target_pk,
            target_hdr
                .with_transition(PartitionTransition::Ready)
                .expect("ready target"),
        )
        .await;
        assert_all_modes_detect(
            &index,
            VerifyIssueKind::Reachability,
            "DrainingSplit missing target ReceivingSplit",
        )
        .await;

        put_header(&backend, &manifest, tid, target_pk, target_hdr).await;
        put_header(
            &backend,
            &manifest,
            tid,
            source_pk,
            source_hdr
                .with_transition(PartitionTransition::Ready)
                .expect("ready source"),
        )
        .await;
        assert_all_modes_detect(
            &index,
            VerifyIssueKind::Reachability,
            "orphan ReceivingSplit",
        )
        .await;

        let PartitionTransition::DrainingSplit { right, .. } = source_hdr.transition() else {
            panic!("expected DrainingSplit");
        };
        put_header(
            &backend,
            &manifest,
            tid,
            source_pk,
            source_hdr
                .with_transition(PartitionTransition::DrainingSplit {
                    left: root_pk,
                    right,
                })
                .expect("draining to root"),
        )
        .await;
        assert_all_modes_detect(
            &index,
            VerifyIssueKind::Reachability,
            "DrainingSplit targeting root",
        )
        .await;
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn o1_streaming_topology_completes_under_tight_memory_on_large_forests() {
    // 1. Multi-thousand-partition single tree: Bulk Build 3,000 records with
    //    leaf max=2 / internal max=4 produces >1,500 partitions across >=5
    //    levels; O(1)-RAM streaming topology verification completes under 128 KiB.
    {
        let backend = MemoryBackend::with_test_config(TestConfig::default());
        let runtime =
            Runtime::new(backend, crate::support::manual_maintenance_config()).expect("runtime");
        let cfg = IndexConfig::new(1, Metric::L2)
            .expect("cfg")
            .with_leaf_partition_entries(1, 2)
            .expect("leaf")
            .with_internal_partition_entries(2, 4)
            .expect("internal");
        let total = 3_000_u32;
        let records: Arc<Vec<Record>> = Arc::new(
            (0..total)
                .map(|i| {
                    Record::new(
                        Bytes::from(format!("r{i:06}")),
                        Arc::from([i as f32]),
                        vec![],
                    )
                    .expect("record")
                })
                .collect(),
        );
        let job = runtime
            .start_bulk_build("large-tree", cfg)
            .await
            .expect("start bulk build");
        let records_src = Arc::clone(&records);
        let index = job
            .complete(
                move || (*records_src).clone().into_iter().map(Ok),
                BulkBuildOptions::default(),
                BulkWorkerOptions::new(),
            )
            .await
            .expect("complete bulk build");

        let tight = VerifyOptions::default()
            .with_memory_limit_bytes(128 * 1024)
            .expect("mem limit");
        let full = index.verify(tight.clone()).await.expect("full verify");
        assert_clean(&full);
        assert!(
            full.topology.partitions >= 1_500,
            "expected multi-thousand-partition tree, got {}",
            full.topology.partitions
        );
        assert!(full.topology.max_level.unwrap_or(0) >= 4);

        let tree = index
            .verify_tree(&[], tight)
            .await
            .expect("verify_tree tight");
        assert_clean(&tree);
        assert_eq!(tree.topology.partitions, full.topology.partitions);
        runtime.shutdown().await.expect("shutdown");
    }

    // 2. Multi-thousand-tree Sharded Forest: O(1)-RAM directory conservation
    //    audits 1,500 distinct Tree Keys cleanly under a 128 KiB memory limit.
    {
        let (_backend, runtime, index) = setup(config()).await;
        let trees = 1_500_u32;
        insert_all(
            &index,
            (0..trees)
                .map(|i| record(i, i as f32, i64::from(i)))
                .collect(),
        )
        .await;
        let tight = VerifyOptions::default()
            .with_memory_limit_bytes(128 * 1024)
            .expect("mem limit");
        let full = index.verify(tight).await.expect("multi-tree verify");
        assert_clean(&full);
        assert_eq!(full.topology.trees, u64::from(trees));
        assert_eq!(full.topology.partitions, u64::from(trees));
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_sharded_verify_matches_full_verify_on_clean_and_corrupted_indexes() {
    // Keyed multi-tree index with embedded 0x00 Record IDs, OpaquePayloads,
    // multi-level trees, and an active in-flight split.
    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    let mut records = Vec::new();
    for i in 0..24_u32 {
        let id = if i % 4 == 0 {
            Bytes::from(vec![b'a', 0x00, i as u8, 0x00])
        } else {
            Bytes::from(format!("rec-{i:03}"))
        };
        let mut rec = Record::new(
            id,
            Arc::from([i as f32]),
            vec![Value::I64(i64::from(i % 3)), Value::I64(i64::from(i))],
        )
        .expect("record");
        if i % 3 == 0 {
            rec = rec
                .with_payload(Bytes::from(format!("payload-{i}")))
                .expect("payload");
        }
        records.push(rec);
    }
    insert_all(&index, records).await;

    let id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, id).await;
    let tid0 = tree_id_of(&backend, &manifest, &tree_key(0)).await;
    let tid1 = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    let retry = RetryPolicy::for_fixup(&RuntimeConfig::default());
    // Split tree 0 to convergence (multi-level) and leave tree 1 mid-drain
    // (DrainingSplit + ReceivingSplit) so split pairs span separate partition shards.
    advance_split_to_completion(&backend, &manifest, tid0, pk(1), 32).await;
    split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid1,
        pk(1),
        &retry,
    )
    .await
    .expect("expose tid1");
    split::drain_batch(&backend, &manifest, tid1, pk(1), &retry)
        .await
        .expect("drain tid1");

    let full = verify(&index).await;
    assert_clean(&full);
    assert!(full.topology.partition_states.draining_split > 0);
    assert!(full.topology.partition_states.receiving_split > 0);

    // Split Records right on 0x00-containing boundaries and split Partitions
    // across many shards (including inside the mid-drain split family).
    let record_splits = vec![
        Bytes::from_static(b"a\x00\x04"),
        Bytes::from_static(b"rec-005"),
        Bytes::from_static(b"rec-015"),
    ];
    for mode in [VerifyMode::SingleSnapshot, VerifyMode::Quiescent] {
        for partition_shards in [1, 3, 8, 16] {
            let plan = index
                .plan_verify_shards(&record_splits, partition_shards)
                .await
                .expect("plan shards");
            let sharded =
                run_sharded_verify(&index, plan, VerifyOptions::default().with_mode(mode)).await;
            assert!(
                sharded.complete && sharded.issues.is_empty(),
                "mode={mode:?} partition_shards={partition_shards} issues={:?}",
                sharded.issues
            );
            assert_eq!(sharded.objects, full.objects);
            assert_eq!(sharded.topology, full.topology);
        }
    }

    // Cross-shard KeyAllocator regression is caught identically to Index::verify.
    put_index_bytes(
        &backend,
        &manifest,
        keys::key_allocator_key(id),
        ktann::storage::values::KeyAllocator::new(1)
            .expect("low hw")
            .encode(),
    )
    .await;
    let plan = index
        .plan_verify_shards(&record_splits, 4)
        .await
        .expect("plan with low hw");
    let full_low_hw = verify(&index).await;
    let sharded_low_hw = run_sharded_verify(&index, plan, VerifyOptions::default()).await;
    assert!(full_low_hw.complete && kinds(&full_low_hw).contains(&VerifyIssueKind::CountMismatch));
    assert!(
        sharded_low_hw.complete && kinds(&sharded_low_hw).contains(&VerifyIssueKind::CountMismatch)
    );
    assert_eq!(sharded_low_hw.objects, full_low_hw.objects);

    // Also verify zero-Tree-Key multi-level index planning and sharded parity.
    let zero_cfg = IndexConfig::new(1, Metric::L2)
        .expect("zero cfg")
        .with_leaf_partition_entries(1, 2)
        .expect("leaf")
        .with_internal_partition_entries(2, 4)
        .expect("internal");
    let zero_index = runtime
        .create_index("zero-tk-sharded", zero_cfg)
        .await
        .expect("create zero-tk");
    for i in 0..10_u32 {
        zero_index
            .insert(Record::new(rid(i), Arc::from([i as f32]), vec![]).expect("rec"))
            .await
            .expect("insert");
    }
    let zero_manifest =
        crate::support::read_manifest(&backend, zero_index.logical_index_id()).await;
    advance_split_to_completion(
        &backend,
        &zero_manifest,
        TreeId::new(1).expect("t1"),
        pk(1),
        16,
    )
    .await;
    let zero_full = verify(&zero_index).await;
    let zero_plan = zero_index
        .plan_verify_shards(&[rid(5)], 6)
        .await
        .expect("zero plan");
    let zero_sharded = run_sharded_verify(&zero_index, zero_plan, VerifyOptions::default()).await;
    assert_clean(&zero_sharded);
    assert_eq!(zero_sharded.objects, zero_full.objects);
    assert_eq!(zero_sharded.topology, zero_full.topology);

    runtime.shutdown().await.expect("shutdown");
}

/// Bulk-builds `config` with the tightest worker memory, so every 64 rows of a
/// multi-shard tree own a Coarse Shard with its own sparse Partition Key slice.
async fn bulk_build_many_shards(
    runtime: &Runtime<MemoryBackend>,
    name: &str,
    config: IndexConfig,
    records: Vec<Record>,
) -> Index<MemoryBackend> {
    let workspace = tempfile::tempdir().expect("workspace");
    let records = Arc::new(records);
    runtime
        .start_bulk_build(name, config)
        .await
        .expect("start bulk build")
        .complete(
            move || Vec::clone(&records).into_iter().map(Ok),
            BulkBuildOptions::default(),
            BulkWorkerOptions::new()
                .with_workspace(workspace.path())
                .and_then(|options| options.with_memory_bytes(32 * 1024))
                .expect("worker options"),
        )
        .await
        .expect("bulk build")
}

/// Splits every over-full leaf, as background maintenance would.
async fn split_overfull_leaves(backend: &MemoryBackend, index: &Index<MemoryBackend>) {
    let id = index.logical_index_id();
    let manifest = crate::support::read_manifest(backend, id).await;
    let maximum = manifest.config().max_leaf_partition_entries();
    loop {
        let overfull: Vec<_> = audit::list_partitions(backend, id)
            .await
            .into_iter()
            .filter(|(_, _, header)| header.level() == 1 && header.entry_count() > maximum)
            .collect();
        if overfull.is_empty() {
            return;
        }
        for (tree_key, partition, _) in overfull {
            let tree_id = tree_id_of(backend, &manifest, &tree_key).await;
            advance_split_to_completion(backend, &manifest, tree_id, partition, 64).await;
        }
    }
}

/// Plans `shards` partition shards, proves they reduce to exactly the full
/// audit, and returns the largest shard's leaf entries over the ideal mean.
async fn partition_shard_imbalance(index: &Index<MemoryBackend>, shards: usize) -> f64 {
    let options = VerifyOptions::default()
        .with_issue_limit(10_000)
        .expect("issue limit");
    let plan = index.plan_verify_shards(&[], shards).await.expect("plan");
    let mut entries = Vec::new();
    let mut summaries = Vec::new();
    for range in plan {
        let summary = index
            .verify_shard(range, options.clone())
            .await
            .expect("verify shard");
        if matches!(summary.range(), VerifyShardRange::Partitions { .. }) {
            // Entries read from the leaves, not claimed by their counters.
            let topology = summary.topology();
            let child_entries: u64 = topology.entries_by_level.range(2..).map(|(_, n)| n).sum();
            entries.push(summary.objects().entries - child_entries);
        }
        summaries.push(summary);
    }
    assert!((1..=shards).contains(&entries.len()));

    let merged = merge_verify_shards(summaries).expect("complete and disjoint shards");
    let full = index.verify(options).await.expect("full verify");
    assert!(merged.complete && full.complete);
    assert_eq!(merged.objects, full.objects);
    assert_eq!(merged.topology, full.topology);
    let sorted = |report: &VerifyReport| {
        let mut kinds: Vec<String> = kinds(report).iter().map(|k| format!("{k:?}")).collect();
        kinds.sort();
        kinds
    };
    assert_eq!(sorted(&merged), sorted(&full));

    let largest = entries.iter().max().copied().unwrap_or(0);
    largest as f64 * shards as f64 / entries.iter().sum::<u64>() as f64
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planned_partition_shards_balance_leaf_entries_on_every_layout() {
    let backend = backend();
    let runtime = make_runtime(backend.clone());
    let small = || {
        config_with(1, None)
            .with_leaf_partition_entries(4, 16)
            .and_then(|config| config.with_internal_partition_entries(4, 16))
            .expect("partition entries")
    };
    // Tree 0 holds 4,096 records; `light` more trees hold eight each.
    let skewed = |light: u32| -> Vec<Record> {
        (0..4_096 + light * 8)
            .map(|i| record(i, i as f32, i64::from(i.saturating_sub(4_088) / 8)))
            .collect()
    };

    let mut layouts = Vec::new();
    layouts.push((
        "bulk: heavy tree among few light trees",
        bulk_build_many_shards(&runtime, "bulk-few", small(), skewed(4)).await,
    ));
    layouts.push((
        "bulk: heavy tree among many light trees",
        bulk_build_many_shards(&runtime, "bulk-many", small(), skewed(1_100)).await,
    ));
    let zero = IndexConfig::new(1, Metric::L2)
        .and_then(|config| config.with_leaf_partition_entries(4, 16))
        .and_then(|config| config.with_internal_partition_entries(4, 16))
        .expect("zero-Tree-Key config");
    let records = (0..4_096_u32)
        .map(|i| Record::new(rid(i), Arc::from([i as f32]), vec![]).expect("record"))
        .collect();
    layouts.push((
        "bulk: zero-Tree-Key tree with a tree top",
        bulk_build_many_shards(&runtime, "bulk-zero", zero, records).await,
    ));

    let online = runtime
        .create_index("online", small())
        .await
        .expect("create index");
    insert_all(
        &online,
        (0..600)
            .map(|i| record(i, i as f32, i64::from(i % 60)))
            .collect(),
    )
    .await;
    split_overfull_leaves(&backend, &online).await;
    layouts.push(("online: even forest", online));

    let giant = runtime
        .create_index("online-giant", small())
        .await
        .expect("create index");
    insert_all(
        &giant,
        (0..1_000)
            .map(|i| record(i, i as f32, i64::from(i.saturating_sub(592) / 8)))
            .collect(),
    )
    .await;
    split_overfull_leaves(&backend, &giant).await;
    layouts.push(("online: giant tree among small trees", giant));

    // Mixed: Bulk Build's sparse IDs plus online trees and splits above them.
    let mixed = bulk_build_many_shards(&runtime, "mixed", small(), skewed(40)).await;
    insert_all(
        &mixed,
        (0..800)
            .map(|i| record(100_000 + i, i as f32, i64::from(i % 80)))
            .collect(),
    )
    .await;
    split_overfull_leaves(&backend, &mixed).await;
    layouts.push(("mixed: bulk-built then written online", mixed));

    let mut unbalanced = Vec::new();
    for (layout, index) in &layouts {
        for shards in [1, 8, 32] {
            let imbalance = partition_shard_imbalance(index, shards).await;
            if imbalance > 1.35 {
                unbalanced.push(format!("{layout}, {shards} shards: {imbalance:.2}x"));
            }
        }
    }
    assert!(unbalanced.is_empty(), "{unbalanced:#?}");

    // Damaged counters stay diagnosable. Malformed keys and values and a count
    // that drifted below zero barely move the plan.
    let (_, damaged) = &layouts[0];
    let id = damaged.logical_index_id();
    let counters = keys::leaf_counter_range(id);
    let keys: Vec<Bytes> = {
        let limits = ScanLimits {
            item_limit: 10_000,
            byte_limit: 4 << 20,
        };
        let mut txn = backend.begin_read().await.expect("read");
        let page = txn.scan(&counters, limits).await.expect("scan");
        page.items().iter().map(|item| item.key().clone()).collect()
    };
    let wrapped = LeafCounter::new(u64::MAX, 1).encode();
    raw_put(&backend, keys[5].to_vec(), Bytes::from(wrapped)).await;
    raw_put(&backend, keys[9].to_vec(), Bytes::from_static(b"bad")).await;
    raw_put(
        &backend,
        [keys[9].as_ref(), b"x"].concat(),
        Bytes::from_static(b"bad"),
    )
    .await;
    let imbalance = partition_shard_imbalance(damaged, 8).await;
    assert!(imbalance <= 1.35, "damaged counters: {imbalance:.2}x");

    // Without the family there is nothing to balance by, but still a full plan.
    let mut txn = backend.begin_write().await.expect("write");
    txn.clear_range(&counters).await.expect("clear counters");
    txn.commit().await.expect("commit");
    let imbalance = partition_shard_imbalance(damaged, 8).await;
    assert_eq!(imbalance, 8.0, "one shard holds everything");
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sharded_verify_rejects_invalid_input_and_reports_allocator_damage() {
    let (backend, runtime, index, _manifest) = two_record_setup().await;
    let other_index = runtime
        .create_index("other", config())
        .await
        .expect("other index");

    // 1. Public shard range & planner input validation reject malformed bounds.
    let bad_range = VerifyShardRange::Records {
        start: Some(Bytes::from_static(b"b")),
        end: Some(Bytes::from_static(b"a")),
    };
    assert_eq!(
        index
            .verify_shard(bad_range, VerifyOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    for (splits, part_shards) in [
        (vec![], 0_usize),
        (vec![], 65_537_usize),
        (vec![Bytes::new()], 1),
        (vec![Bytes::from_static(b"b"), Bytes::from_static(b"a")], 1),
        (vec![Bytes::from_static(b"a"), Bytes::from_static(b"a")], 1),
    ] {
        assert_eq!(
            index
                .plan_verify_shards(&splits, part_shards)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    // 2. Cross-index merge fails closed, and a truncated shard suppresses global conservation.
    let meta = index
        .verify_shard(VerifyShardRange::Metadata, VerifyOptions::default())
        .await
        .expect("meta");
    let rec_all = index
        .verify_shard(
            VerifyShardRange::Records {
                start: None,
                end: None,
            },
            VerifyOptions::default(),
        )
        .await
        .expect("rec all");
    let part_all = index
        .verify_shard(
            VerifyShardRange::Partitions {
                start: None,
                end: None,
            },
            VerifyOptions::default(),
        )
        .await
        .expect("part all");
    let other_meta = other_index
        .verify_shard(VerifyShardRange::Metadata, VerifyOptions::default())
        .await
        .expect("other meta");
    assert_eq!(
        merge_verify_shards([other_meta, rec_all, part_all.clone()])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    let truncated_rec = index
        .verify_shard(
            VerifyShardRange::Records {
                start: None,
                end: None,
            },
            VerifyOptions::default()
                .with_object_limit(1)
                .expect("limit"),
        )
        .await
        .expect("truncated rec");
    assert!(!truncated_rec.complete());
    let truncated_report = merge_verify_shards([meta, truncated_rec, part_all]).expect("merge");
    assert!(!truncated_report.complete && truncated_report.issues.is_empty());

    // 3. Corrupt KeyAllocator: both full verify and sharded verify emit exactly
    //    one InvalidEncoding issue (no duplicate report or spurious Reachability).
    raw_put(
        &backend,
        keys::key_allocator_key(index.logical_index_id()),
        Bytes::from_static(b"\xff\x00"),
    )
    .await;
    let corrupt_full = verify(&index).await;
    assert!(corrupt_full.complete);
    assert_eq!(kinds(&corrupt_full), vec![VerifyIssueKind::InvalidEncoding]);
    let corrupt_plan = index
        .plan_verify_shards(&[], 4)
        .await
        .expect("plan with corrupt allocator");
    let corrupt_sharded = run_sharded_verify(&index, corrupt_plan, VerifyOptions::default()).await;
    assert!(corrupt_sharded.complete);
    assert_eq!(
        kinds(&corrupt_sharded),
        vec![VerifyIssueKind::InvalidEncoding]
    );
    assert_eq!(corrupt_sharded.objects, corrupt_full.objects);

    // 4. Missing KeyAllocator: sharded verify reports Reachability.
    raw_delete(&backend, keys::key_allocator_key(index.logical_index_id())).await;
    let missing_plan = index
        .plan_verify_shards(&[], 4)
        .await
        .expect("plan with missing allocator");
    let diag = run_sharded_verify(&index, missing_plan, VerifyOptions::default()).await;
    assert!(diag.complete && kinds(&diag).contains(&VerifyIssueKind::Reachability));

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_transition_preserves_closing_hash_and_bare_index_prefix_does_not_drain_cursors() {
    let (backend, runtime, index) = setup(config()).await;
    insert_all(&index, vec![record(0, 0.0, 1), record(1, 1.0, 2)]).await;
    let id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, id).await;
    let tid1 = tree_id_of(&backend, &manifest, &tree_key(1)).await;

    // 1. Corrupt Tree 1's last (and only) partition LeafCounter while Tree 2
    //    follows immediately in `(tree_id, pk)` order. Advancing `TreeReverse`
    //    to Tree 2 before closing Tree 1's last partition must preserve Tree 1's
    //    non-zero `tree_key_hash` in both full `verify` and sharded `verify`.
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(id, tid1, pk(1)),
        LeafCounter::new(99, 1).encode(),
    )
    .await;
    let full = verify(&index).await;
    assert!(full.complete);
    assert_eq!(kinds(&full), vec![VerifyIssueKind::CountMismatch]);
    assert_eq!(full.issues[0].partition_key, Some(pk(1)));
    assert_ne!(
        full.issues[0].tree_key_hash, [0; 32],
        "closing Tree 1's last partition before Tree 2 must keep Tree 1's tree_key_hash"
    );
    let plan = index
        .plan_verify_shards(&[], 1)
        .await
        .expect("plan single partition shard");
    let sharded = run_sharded_verify(&index, plan, VerifyOptions::default()).await;
    assert_eq!(sharded.issues, full.issues);

    // Restore LeafCounter and inject a corrupt bare 9-byte `index_prefix` key
    // (missing kind byte), which sorts before `0x00 Manifest`. Neither full
    // verify nor sharded verify may drain `LeafCounter`/`TreeReverse` early.
    put_index_bytes(
        &backend,
        &manifest,
        keys::leaf_counter_key(id, tid1, pk(1)),
        LeafCounter::new(1, 1).encode(),
    )
    .await;
    let bare_prefix = keys::index_range(id).start().to_vec();
    assert_eq!(bare_prefix.len(), 9);
    raw_put(&backend, bare_prefix, Bytes::from_static(b"corrupt")).await;

    let full_bare = verify(&index).await;
    assert!(full_bare.complete);
    assert_eq!(kinds(&full_bare), vec![VerifyIssueKind::InvalidEncoding]);
    let plan_bare = index
        .plan_verify_shards(&[], 2)
        .await
        .expect("plan bare prefix");
    let sharded_bare = run_sharded_verify(&index, plan_bare, VerifyOptions::default()).await;
    assert!(sharded_bare.complete);
    assert_eq!(sharded_bare.issues, full_bare.issues);
    assert_eq!(sharded_bare.objects, full_bare.objects);
    assert_eq!(sharded_bare.topology, full_bare.topology);

    runtime.shutdown().await.expect("shutdown");
}

/// Verifies a 3-level high-dimension (`D = 260 > 256`) index across both Bulk
/// Build and online maintenance:
/// - Level-2 `ChildEntry` rows encode as `U4` (`1 + 8 + ceil(260/2) + 8 = 147 B`),
/// - Level-3+ `ChildEntry` rows encode as `I8` (`1 + 8 + 260 + 8 = 277 B`),
/// - `LeafCenter` rows stay `I8` (`1 + 8 + 260 = 269 B`),
/// - Search and `Index::verify` pass cleanly, and injecting an `I8` `ChildEntry`
///   into a level-2 partition (even with matching `child_digest`) fails closed
///   in both `Index::verify` (`InvalidEncoding`) and `Index::search` (`Corruption`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn high_dimension_three_level_tree_enforces_u4_at_level2_and_i8_at_level3() {
    use ktann::api::{BulkBuildOptions, BulkWorkerOptions, LogicalIndexId, TreeId};
    use ktann::storage::values::{PartitionCentroid, StoredHeader, child_entry_digest};

    const DIM: usize = 260;
    const EXPECTED_U4_CHILD_LEN: usize = 1 + 8 + DIM.div_ceil(2) + 8;
    const EXPECTED_I8_CHILD_LEN: usize = 1 + 8 + DIM + 8;
    const EXPECTED_LEAF_CENTER_LEN: usize = 1 + 8 + DIM;

    let make_vec = |seed: usize| -> Vec<f32> {
        (0..DIM)
            .map(|d| {
                let x = ((seed * 37 + d * 17 + 11) % 101) as f32 - 50.0;
                x / 50.0
            })
            .collect()
    };

    let cfg = IndexConfig::new(DIM, Metric::Cosine)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|c| c.with_internal_partition_entries(1, 2))
        .unwrap();

    // 1. Bulk Build produces a 3-level tree with U4 at level 2 and I8 at level 3+.
    let records: Arc<Vec<Record>> = Arc::new(
        (0..24_usize)
            .map(|i| Record::new(rid(i as u32), make_vec(i), vec![]).unwrap())
            .collect(),
    );
    let backend = MemoryBackend::new();
    let runtime = Runtime::new(backend.clone(), RuntimeConfig::default()).unwrap();
    let job = runtime
        .start_bulk_build("bulk_hi_dim", cfg.clone())
        .await
        .expect("start bulk build");
    let stream_records = Arc::clone(&records);
    let handle = job
        .complete(
            move || {
                let recs = Arc::clone(&stream_records);
                Box::new((0..recs.len()).map(move |i| Ok(recs[i].clone())))
            },
            BulkBuildOptions::new().with_sample_items(8).unwrap(),
            BulkWorkerOptions::new(),
        )
        .await
        .expect("bulk build 3-level D=260");
    assert_clean(&verify(&handle).await);

    // Check raw ChildEntry & LeafCenter wire lengths by partition level.
    let inspect_wire_formats = |backend: &MemoryBackend, index_id: LogicalIndexId| {
        let backend = backend.clone();
        async move {
            let parts = audit::list_partitions(&backend, index_id).await;
            let mut levels = std::collections::BTreeMap::new();
            for (_, pk, h) in &parts {
                levels.insert(*pk, h.level());
            }
            let max_level = levels.values().copied().max().unwrap_or(0);
            assert!(max_level >= 3, "expected >= 3 levels, got {max_level}");

            let mut txn = backend.begin_read().await.expect("read");
            let page = txn
                .scan(
                    &keys::index_range(index_id),
                    ScanLimits {
                        item_limit: 10_000,
                        byte_limit: 16 << 20,
                    },
                )
                .await
                .expect("scan");
            assert!(page.next_start().is_none(), "fixture fits in one scan page");
            let mut seen_l2 = 0_usize;
            let mut seen_l3 = 0_usize;
            let mut seen_centers = 0_usize;
            let mut first_l2_edge = None;
            for item in page.items() {
                match keys::decode_for_verify(&[], item.key()).expect("decode key") {
                    VerifyKey::ChildEntry {
                        partition, child, ..
                    } => {
                        let lvl = levels[&partition];
                        if lvl == 2 {
                            assert_eq!(
                                item.value().len(),
                                EXPECTED_U4_CHILD_LEN,
                                "level-2 ChildEntry must be U4"
                            );
                            seen_l2 += 1;
                            if first_l2_edge.is_none() {
                                first_l2_edge = Some((partition, child));
                            }
                        } else {
                            assert_eq!(
                                item.value().len(),
                                EXPECTED_I8_CHILD_LEN,
                                "level-{lvl} ChildEntry must be I8"
                            );
                            seen_l3 += 1;
                        }
                    }
                    VerifyKey::LeafCenter { .. } => {
                        assert_eq!(
                            item.value().len(),
                            EXPECTED_LEAF_CENTER_LEN,
                            "LeafCenter must stay I8"
                        );
                        seen_centers += 1;
                    }
                    _ => {}
                }
            }
            assert!(seen_l2 > 0 && seen_l3 > 0 && seen_centers > 0);
            first_l2_edge.expect("at least one level-2 edge")
        }
    };

    let _ = inspect_wire_formats(&backend, handle.logical_index_id()).await;
    // Both cold and warm search find the exact nearest record.
    for _ in 0..2 {
        let res = handle
            .search(SearchRequest::new(make_vec(7), 5).unwrap())
            .await
            .expect("search bulk");
        assert_eq!(res.hits[0].id().as_ref(), rid(7).as_ref());
    }
    runtime.shutdown().await.expect("shutdown bulk runtime");

    // 2. Online inserts + splits + deletes + merges produce a clean 3-level tree,
    //    and corrupting a level-2 ChildEntry to I8 (even with updated digest) fails closed.
    let backend = MemoryBackend::new();
    let runtime = Runtime::new(backend.clone(), RuntimeConfig::default()).unwrap();
    let index = runtime
        .create_index("online_hi_dim", cfg)
        .await
        .expect("create online index");
    for rec in records.iter().cloned() {
        index.insert(rec).await.expect("online insert");
    }
    // Wait for background splits to settle into a 3-level tree.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let parts = audit::list_partitions(&backend, index.logical_index_id()).await;
        let max_level = parts.iter().map(|(_, _, h)| h.level()).max().unwrap_or(0);
        let all_ready = parts.iter().all(|(_, _, h)| {
            h.state() == PartitionState::Ready
                && h.entry_count() <= if h.level() == 1 { 4 } else { 2 }
        });
        if max_level >= 3 && all_ready {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for 3-level online tree settlement"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Exercise deletes + merges too.
    for i in 0..4_u32 {
        index.delete(rid(i)).await.expect("delete");
    }
    let clean = verify(&index).await;
    assert_clean(&clean);
    let (l2_parent, l2_child) = inspect_wire_formats(&backend, index.logical_index_id()).await;

    // Warm search succeeds on the clean tree.
    let hit = index
        .search(SearchRequest::new(make_vec(12), 5).unwrap())
        .await
        .expect("online search");
    assert_eq!(hit.hits[0].id().as_ref(), rid(12).as_ref());

    // Rewrite one level-2 ChildEntry to valid I8 AND update the parent's child_digest
    // so only level-format validation detects the corruption.
    let index_id = index.logical_index_id();
    let tid = TreeId::new(1).unwrap();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let bad_i8 = PartitionCentroid::new(&make_vec(0)).unwrap();
    let bad_entry = ChildEntry::from_centroid(bad_i8.clone());
    let raw_edge_key = keys::child_entry_key(index_id, tid, l2_parent, l2_child);
    let raw_header_key = keys::header_key(index_id, tid, l2_parent);
    let (old_raw, header_raw) = {
        let mut r = backend.begin_read().await.expect("read");
        let e = r
            .get(Bytes::from(raw_edge_key.clone()))
            .await
            .unwrap()
            .expect("existing edge");
        let h = r
            .get(Bytes::from(raw_header_key.clone()))
            .await
            .unwrap()
            .expect("parent header");
        (e, h)
    };
    let old_entry = ChildEntry::decode(&manifest, &old_raw).unwrap();
    let StoredHeader::Internal(header) = StoredHeader::decode(&header_raw).unwrap() else {
        panic!("expected internal header");
    };
    let mut digest_val = u128::from_be_bytes(header.child_digest());
    let old_d = u128::from_be_bytes(child_entry_digest(l2_child, old_entry.model()).to_be_bytes());
    let new_d = u128::from_be_bytes(child_entry_digest(l2_child, &bad_i8).to_be_bytes());
    digest_val = digest_val.wrapping_sub(old_d).wrapping_add(new_d);
    let updated_header = PartitionHeader::new_internal(
        header.level(),
        header.entry_count(),
        header.cache_epoch() + 1,
        header.parent_hint(),
        PartitionTransition::Ready,
        digest_val.to_be_bytes(),
    )
    .unwrap();
    raw_put(
        &backend,
        raw_edge_key,
        Bytes::from(bad_entry.encode(&manifest).unwrap()),
    )
    .await;
    raw_put(
        &backend,
        raw_header_key,
        Bytes::from(StoredHeader::Internal(updated_header).encode().unwrap()),
    )
    .await;

    let corrupt_verify = verify(&index).await;
    assert!(
        corrupt_verify.issues.iter().any(|issue| {
            issue.kind == VerifyIssueKind::InvalidEncoding && issue.partition_key == Some(l2_parent)
        }),
        "expected InvalidEncoding on level-2 I8 ChildEntry, got {:?}",
        corrupt_verify.issues
    );

    // Search with cold cache (fresh runtime) must fail closed with Corruption.
    runtime.shutdown().await.expect("shutdown");
    let cold_runtime = Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_partition_cache_bytes(0)
            .unwrap(),
    )
    .unwrap();
    let cold_index = cold_runtime
        .open_index("online_hi_dim")
        .await
        .expect("reopen");
    let err = cold_index
        .search(SearchRequest::new(make_vec(12), 5).unwrap())
        .await
        .expect_err("search must fail closed on wrong-format level-2 ChildEntry");
    assert_eq!(err.kind(), ErrorKind::Corruption);
    cold_runtime.shutdown().await.expect("shutdown cold");
}

/// F16 Vector Records persist two bytes per component and read back the
/// widened canonical binary16 values; F16 overflow reports its batch position
/// ahead of a later schema error. Online split/drain, Bulk Build, search, and
/// verify over F16 live in the data-driven corpus.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn f16_vector_record_persists_two_byte_components_and_widens_canonically() {
    let dim = 16;
    let backend = MemoryBackend::new();
    let runtime = Runtime::new(backend.clone(), RuntimeConfig::default()).unwrap();
    let config = IndexConfig::new(dim, Metric::Cosine)
        .unwrap()
        .with_vector_precision(VectorPrecision::F16)
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::I64).unwrap(),
            FieldSchema::new("tag", DataType::String).unwrap(),
        ])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap();
    let index = runtime.create_index("f16", config).await.unwrap();
    let fields = || vec![Value::I64(7), Value::string("a").unwrap()];
    let mut vector = vec![0.125_f32; dim];
    vector[0] = 1.000_4; // rounds to exactly 1.0 in binary16
    vector[1] = -0.0;
    vector[2] = -1.0e-9; // underflows to -0.0, stored as canonical +0.0
    vector[3] = 2.0_f32.powi(-20); // binary16 subnormal is preserved
    let id = Bytes::from_static(b"r0");
    index
        .insert(Record::new(id.clone(), vector, fields()).unwrap())
        .await
        .expect("insert");

    // 1 tag byte + 2 bytes per component + fields (1B tag + 8B i64,
    // 1B tag + 4B length + 1B string).
    let mut txn = backend.begin_read().await.unwrap();
    let record_key = keys::record_key(index.logical_index_id(), &id).unwrap();
    let raw = txn
        .get(record_key.into())
        .await
        .unwrap()
        .expect("raw record");
    drop(txn);
    assert_eq!(raw.len(), 1 + dim * 2 + (1 + 8) + (1 + 4 + 1));
    let stored = index
        .get(id, ktann::api::GetOptions::default())
        .await
        .expect("get")
        .expect("stored");
    let widened: Vec<u32> = stored.vector()[..4].iter().map(|c| c.to_bits()).collect();
    assert_eq!(
        widened,
        [1.0_f32.to_bits(), 0, 0, 2.0_f32.powi(-20).to_bits()]
    );

    let mut overflow = vec![0.25_f32; dim];
    overflow[0] = 65_520.0;
    let error = index
        .batch_mutate(vec![
            Mutation::Insert(Record::new(Bytes::from_static(b"ovf"), overflow, fields()).unwrap()),
            Mutation::Insert(
                Record::new(
                    Bytes::from_static(b"bad"),
                    vec![0.25_f32; dim],
                    vec![Value::I64(7), Value::I64(99)],
                )
                .unwrap(),
            ),
        ])
        .await
        .expect_err("F16 overflow fails closed");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.position(), Some(0));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verify_detects_missing_leading_child_deltas_in_rolling_window() {
    use ktann::storage::values::{CHILD_DELTA_WINDOW, ChildDelta};

    let (backend, runtime, index) = setup(config_with(1, Some((1, 2)))).await;
    insert_all(
        &index,
        (0..4_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;
    let id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, id).await;
    let tid = tree_id_of(&backend, &manifest, &tree_key(1)).await;
    advance_split_to_completion(&backend, &manifest, tid, pk(1), 16).await;

    let listed = audit::list_partitions(&backend, id).await;
    let (root_pk, root_hdr) = listed
        .iter()
        .find(|(_, _, h)| h.is_root())
        .map(|(_, p, h)| (*p, *h))
        .expect("internal root");
    assert!(root_hdr.level() > 1);

    let delta_bytes = ChildDelta::new(vec![pk(1)], vec![])
        .expect("delta")
        .encode(&manifest)
        .expect("encode delta");

    let clear_root_deltas = |backend: &MemoryBackend| {
        let backend = backend.clone();
        async move {
            let page = backend
                .begin_read()
                .await
                .expect("read")
                .scan(
                    &keys::partition_range(id, tid, root_pk),
                    ScanLimits {
                        item_limit: 4_096,
                        byte_limit: 4 << 20,
                    },
                )
                .await
                .expect("scan deltas");
            for item in page.items() {
                if matches!(
                    keys::decode_for_verify(&[DataType::I64], item.key()),
                    Ok(VerifyKey::ChildDelta { partition, .. }) if partition == root_pk
                ) {
                    raw_delete(&backend, item.key().to_vec()).await;
                }
            }
        }
    };

    let set_root_epoch = |backend: &MemoryBackend, manifest: &IndexManifest, ce: u64| {
        let backend = backend.clone();
        let manifest = manifest.clone();
        async move {
            put_header(
                &backend,
                &manifest,
                tid,
                root_pk,
                PartitionHeader::new_internal(
                    root_hdr.level(),
                    root_hdr.entry_count(),
                    ce,
                    None,
                    PartitionTransition::Ready,
                    root_hdr.child_digest(),
                )
                .expect("header"),
            )
            .await;
        }
    };

    let put_deltas = |backend: &MemoryBackend,
                      manifest: &IndexManifest,
                      range: std::ops::RangeInclusive<u64>| {
        let backend = backend.clone();
        let manifest = manifest.clone();
        let delta_bytes = delta_bytes.clone();
        async move {
            let epochs: Vec<u64> = range.collect();
            for chunk in epochs.chunks(128) {
                let raw = backend.begin_write().await.expect("begin write");
                let mut txn = WriteLogicalTxn::for_index(
                    raw,
                    &manifest,
                    backend.hard_limits(),
                    backend.admission_budget(),
                );
                for &epoch in chunk {
                    txn.put_bytes(
                        keys::child_delta_key(id, tid, root_pk, epoch),
                        delta_bytes.clone(),
                    )
                    .await
                    .expect("put delta");
                }
                txn.commit().await.expect("commit deltas");
            }
        }
    };

    // Case 1: `ce = 5 <= CHILD_DELTA_WINDOW`.
    // Both `[1..=5]` (started at epoch 0) and `[2..=5]` (started at epoch 1) are valid.
    set_root_epoch(&backend, &manifest, 5).await;
    for valid_start in [1_u64, 2] {
        clear_root_deltas(&backend).await;
        put_deltas(&backend, &manifest, valid_start..=5).await;
        let report = verify(&index).await;
        assert!(
            report.complete && report.issues.is_empty(),
            "ce=5 with {valid_start}..=5 should be valid: {:?}",
            report.issues
        );
    }

    // Missing leading deltas (`[3..=5]` or `[5..=5]`) must fail as `Membership`.
    for invalid_start in [3_u64, 5] {
        clear_root_deltas(&backend).await;
        put_deltas(&backend, &manifest, invalid_start..=5).await;
        let report = verify(&index).await;
        assert!(report.complete);
        assert_eq!(
            kinds(&report),
            vec![VerifyIssueKind::Membership],
            "ce=5 with {invalid_start}..=5 must flag Membership"
        );
        let part_report = index
            .verify_partition(&[Value::I64(1)], root_pk, VerifyOptions::default())
            .await
            .expect("verify_partition");
        assert_eq!(kinds(&part_report), vec![VerifyIssueKind::Membership]);
    }

    // Case 2: `ce = CHILD_DELTA_WINDOW + 1` (1025).
    // Exact valid window is `[2..=1025]`; missing leading delta 2 (`[3..=1025]`)
    // and unpruned expired delta 1 (`[1..=1025]`) must both fail as `Membership`.
    let rolled_ce = CHILD_DELTA_WINDOW + 1;
    set_root_epoch(&backend, &manifest, rolled_ce).await;
    clear_root_deltas(&backend).await;
    put_deltas(&backend, &manifest, 2..=rolled_ce).await;
    assert_clean(&verify(&index).await);

    // Missing leading delta 2 -> Membership.
    raw_delete(&backend, keys::child_delta_key(id, tid, root_pk, 2)).await;
    let missing_leading = verify(&index).await;
    assert_eq!(kinds(&missing_leading), vec![VerifyIssueKind::Membership]);

    // Restore delta 2 and add unpruned expired delta 1 -> Membership.
    put_deltas(&backend, &manifest, 1..=2).await;
    let unpruned_expired = verify(&index).await;
    assert_eq!(kinds(&unpruned_expired), vec![VerifyIssueKind::Membership]);

    runtime.shutdown().await.expect("shutdown");
}

/// Whole-attempt budget of every retry test Runtime.
const RETRY_ATTEMPTS: u32 = 3;

/// Records in the retry fixture's single leaf: enough for more than sixteen
/// scan pages (one Quiescent renewal) and several batched
/// `Record`+`Location` lookups.
const RETRY_RECORDS: u32 = 2_000;

/// One index whose every read can be aborted. The backend admits one open
/// transaction, so an audit that kept a failed snapshot while opening the next
/// would fail.
struct RetryFixture {
    memory: MemoryBackend,
    faults: FaultingReadBackend,
    runtime: Runtime<HookBackend>,
    index: Index<HookBackend>,
}

async fn retry_fixture() -> RetryFixture {
    let memory = single_txn_memory_backend();
    let faults = FaultingReadBackend::new(memory.clone());
    let runtime = retry_runtime(faults.clone(), RETRY_ATTEMPTS, Duration::from_nanos(1));
    let index = runtime
        .create_index("verify", config())
        .await
        .expect("create index");
    insert_all(
        &index,
        (0..RETRY_RECORDS)
            .map(|id| record(id, id as f32, 1))
            .collect(),
    )
    .await;
    RetryFixture {
        memory,
        faults,
        runtime,
        index,
    }
}

#[derive(Clone, Copy, Debug)]
enum Audit {
    Full,
    Tree,
    Partition,
    Shards,
}

/// Runs one audit of the retry fixture's index; `Shards` plans, audits, and
/// merges the whole shard schedule.
async fn run_audit(
    index: &Index<HookBackend>,
    audit: Audit,
    options: VerifyOptions,
) -> ktann::api::Result<VerifyReport> {
    let tree_key = [Value::I64(1)];
    match audit {
        Audit::Full => index.verify(options).await,
        Audit::Tree => index.verify_tree(&tree_key, options).await,
        Audit::Partition => index.verify_partition(&tree_key, pk(1), options).await,
        Audit::Shards => {
            let mut summaries = Vec::new();
            for range in index.plan_verify_shards(&[], 1).await? {
                summaries.push(index.verify_shard(range, options.clone()).await?);
            }
            merge_verify_shards(summaries)
        }
    }
}

fn mode_options(mode: VerifyMode) -> VerifyOptions {
    VerifyOptions::default().with_mode(mode)
}

/// Compile-time check that callers generic over the backend can spawn every
/// audit; the borrowed retry steps must not cost the futures their `Send`.
#[allow(dead_code, reason = "compile-time assertion")]
fn verify_futures_are_send<B: Backend>(index: &Index<B>, partition: PartitionKey) {
    fn assert_send(_: impl Send) {}
    let options = VerifyOptions::default;
    assert_send(index.verify(options()));
    assert_send(index.verify_tree(&[], options()));
    assert_send(index.verify_partition(&[], partition, options()));
    assert_send(index.verify_shard(VerifyShardRange::Metadata, options()));
    assert_send(index.plan_verify_shards(&[], 1));
}

/// Asserts `actual` reports exactly what the unfaulted `expected` audit did.
fn assert_same_report(actual: &VerifyReport, expected: &VerifyReport, case: &str) {
    assert_eq!(actual.complete, expected.complete, "{case}");
    assert_eq!(kinds(actual), kinds(expected), "{case}");
    assert_eq!(actual.objects, expected.objects, "{case}");
    assert_eq!(actual.topology, expected.topology, "{case}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quiescent_audit_retries_only_the_aborted_step() {
    let fixture = retry_fixture().await;
    let RetryFixture { faults, index, .. } = &fixture;

    for (audit, point, skip) in [
        // The first snapshot: transaction open, Manifest, IndexIdAllocator.
        (Audit::Full, ReadFaultPoint::BeginRead, 0),
        (Audit::Full, ReadFaultPoint::Get, 0),
        (Audit::Full, ReadFaultPoint::Get, 1),
        // A middle page.
        (Audit::Full, ReadFaultPoint::Scan, 9),
        // The first proactive renewal: transaction open and Manifest.
        (Audit::Full, ReadFaultPoint::BeginRead, 1),
        (Audit::Full, ReadFaultPoint::Get, 2),
        // The batched KeyAllocator + TreeManifest lookup, then a middle page.
        (Audit::Tree, ReadFaultPoint::BatchGet, 0),
        (Audit::Tree, ReadFaultPoint::Scan, 4),
        // A middle page of the Records shard.
        (Audit::Shards, ReadFaultPoint::Scan, 9),
    ] {
        let case = format!("{audit:?} {point:?} after {skip}");
        faults.arm(point, 0, ErrorKind::RetryableAbort);
        let baseline = run_audit(index, audit, mode_options(VerifyMode::Quiescent))
            .await
            .expect("unfaulted audit");
        assert_clean(&baseline);
        let pages = faults.scan_calls();

        // An object limit equal to the visited total proves no step is charged
        // twice.
        faults.arm_after(point, skip, vec![ErrorKind::RetryableAbort]);
        let report = run_audit(
            index,
            audit,
            mode_options(VerifyMode::Quiescent)
                .with_object_limit(baseline.objects.total)
                .expect("valid limit"),
        )
        .await
        .unwrap_or_else(|error| panic!("{case}: {error:?}"));
        assert_same_report(&report, &baseline, &case);
        assert_eq!(faults.pending_errors(), 0, "{case}: fault injected");
        assert_eq!(
            faults.scan_calls(),
            pages + usize::from(point == ReadFaultPoint::Scan),
            "{case}: completed pages are never re-read"
        );
        assert_eq!(faults.active_transactions(), 0, "{case}");
    }

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planning_retries_only_the_aborted_page_across_snapshots() {
    // Four counters per page make 100 leaves span 25 pages and one renewal.
    let faults = FaultingReadBackend::new(MemoryBackend::with_test_config(TestConfig {
        max_active_transactions: 1,
        max_scan_page_items: 4,
        ..TestConfig::default()
    }));
    let runtime = retry_runtime(faults.clone(), RETRY_ATTEMPTS, Duration::from_nanos(1));
    let index = runtime
        .create_index("verify", config())
        .await
        .expect("create index");
    insert_all(
        &index,
        (0..100).map(|i| record(i, 0.0, i64::from(i))).collect(),
    )
    .await;

    faults.arm(ReadFaultPoint::Scan, 0, ErrorKind::RetryableAbort);
    let plan = index.plan_verify_shards(&[], 4).await.expect("plan");
    assert_eq!(plan.len(), 2 + 4);
    assert_eq!((faults.scan_calls(), faults.begin_read_calls()), (25, 2));

    for (point, skip) in [
        (ReadFaultPoint::BeginRead, 0),
        (ReadFaultPoint::Get, 1),
        (ReadFaultPoint::Scan, 9),
    ] {
        faults.arm_after(point, skip, vec![ErrorKind::RetryableAbort]);
        let retried = index.plan_verify_shards(&[], 4).await.expect("plan");
        assert_eq!(retried, plan, "{point:?}");
        assert_eq!(faults.pending_errors(), 0, "{point:?}: fault injected");
        assert_eq!(
            faults.scan_calls(),
            25 + usize::from(point == ReadFaultPoint::Scan),
            "{point:?}: completed pages are never re-read"
        );
        assert_eq!(faults.active_transactions(), 0, "{point:?}");
    }

    faults.arm(ReadFaultPoint::Scan, 10, ErrorKind::RetryableAbort);
    let error = index.plan_verify_shards(&[], 4).await.expect_err("aborts");
    assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
    assert_eq!(faults.scan_calls(), RETRY_ATTEMPTS as usize);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quiescent_retry_budget_bounds_consecutive_failures_not_the_audit() {
    // Every page aborts twice before it succeeds, so the audit absorbs far more
    // aborts than one budget while each step stays inside it.
    let scans = Arc::new(AtomicUsize::new(0));
    let backend = HookBackend::new(backend()).on_read_op({
        let scans = Arc::clone(&scans);
        move |event| {
            let aborted = matches!(event, ReadHookEvent::Scan(_))
                && scans.fetch_add(1, Ordering::Relaxed) % 3 != 2;
            Box::pin(std::future::ready(if aborted {
                Err(Error::new(ErrorKind::RetryableAbort))
            } else {
                Ok(())
            }))
        }
    });
    let runtime = Runtime::new(
        backend,
        RuntimeConfig::read_only()
            .with_attempts(RETRY_ATTEMPTS, RETRY_ATTEMPTS)
            .and_then(|config| {
                config.with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
            })
            .expect("valid config"),
    )
    .expect("valid runtime");
    let index = runtime
        .create_index("verify", config())
        .await
        .expect("create index");
    insert_all(
        &index,
        (0..1_000_u32).map(|id| record(id, id as f32, 1)).collect(),
    )
    .await;

    scans.store(0, Ordering::Relaxed);
    let report = index
        .verify(mode_options(VerifyMode::Quiescent))
        .await
        .expect("every step succeeds within its own budget");
    assert_clean(&report);
    assert_eq!(report.objects.vector_records, 1_000);
    assert!(scans.load(Ordering::Relaxed) > 3 * RETRY_ATTEMPTS as usize);

    // One snapshot must cover the whole audit, so the same faults exhaust it.
    scans.store(0, Ordering::Relaxed);
    let error = index
        .verify(mode_options(VerifyMode::SingleSnapshot))
        .await
        .expect_err("no single snapshot survives");
    assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_snapshot_audit_restarts_with_fresh_state() {
    let fixture = retry_fixture().await;
    let RetryFixture { faults, index, .. } = &fixture;

    for (audit, point, skip) in [
        (Audit::Full, ReadFaultPoint::BeginRead, 0),
        (Audit::Full, ReadFaultPoint::Get, 0),
        (Audit::Full, ReadFaultPoint::Scan, 9),
        (Audit::Tree, ReadFaultPoint::BatchGet, 0),
        (Audit::Tree, ReadFaultPoint::Scan, 4),
        (Audit::Partition, ReadFaultPoint::BeginRead, 0),
        (Audit::Partition, ReadFaultPoint::Scan, 4),
        // The second batched Record + Location lookup, behind the two metadata
        // lookups.
        (Audit::Partition, ReadFaultPoint::BatchGet, 3),
        // The plan's snapshot, then a middle page of the Records shard.
        (Audit::Shards, ReadFaultPoint::BeginRead, 0),
        (Audit::Shards, ReadFaultPoint::Scan, 9),
    ] {
        let case = format!("{audit:?} {point:?} after {skip}");
        faults.arm(point, 0, ErrorKind::RetryableAbort);
        let baseline = run_audit(index, audit, mode_options(VerifyMode::SingleSnapshot))
            .await
            .expect("unfaulted audit");
        assert_clean(&baseline);
        let snapshots = faults.begin_read_calls();

        // An object limit equal to the visited total only suffices when the
        // aborted attempt's charges are discarded.
        faults.arm_after(point, skip, vec![ErrorKind::RetryableAbort]);
        let report = run_audit(
            index,
            audit,
            mode_options(VerifyMode::SingleSnapshot)
                .with_object_limit(baseline.objects.total)
                .expect("valid limit"),
        )
        .await
        .unwrap_or_else(|error| panic!("{case}: {error:?}"));
        assert_same_report(&report, &baseline, &case);
        assert_eq!(faults.pending_errors(), 0, "{case}: fault injected");
        assert_eq!(faults.begin_read_calls(), snapshots + 1, "{case}");
        assert_eq!(faults.active_transactions(), 0, "{case}");
    }

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn audits_exhaust_persistent_aborts_and_never_retry_other_errors() {
    let fixture = retry_fixture().await;
    let RetryFixture { faults, index, .. } = &fixture;

    for (fault, expected, attempts) in [
        (
            ErrorKind::RetryableAbort,
            ErrorKind::ContentionExhausted,
            RETRY_ATTEMPTS as usize,
        ),
        (ErrorKind::Backend, ErrorKind::Backend, 1),
        (ErrorKind::Corruption, ErrorKind::Corruption, 1),
    ] {
        for mode in [VerifyMode::SingleSnapshot, VerifyMode::Quiescent] {
            for audit in [Audit::Full, Audit::Tree, Audit::Partition, Audit::Shards] {
                for point in [ReadFaultPoint::BeginRead, ReadFaultPoint::Scan] {
                    let case = format!("{audit:?} {mode:?} {point:?} {fault:?}");
                    faults.arm(point, 10, fault);
                    let error = run_audit(index, audit, mode_options(mode))
                        .await
                        .expect_err(&case);
                    assert_eq!(error.kind(), expected, "{case}");
                    let observed = match point {
                        ReadFaultPoint::Scan => faults.scan_calls(),
                        _ => faults.begin_read_calls(),
                    };
                    assert_eq!(observed, attempts, "{case}");
                    assert_eq!(faults.active_transactions(), 0, "{case}");
                }
            }
        }
    }

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retried_audits_still_report_corruption() {
    let fixture = retry_fixture().await;
    let RetryFixture {
        memory,
        faults,
        index,
        ..
    } = &fixture;
    let id = index.logical_index_id();
    let manifest = crate::support::read_manifest(memory, id).await;
    let tid = tree_id_of(memory, &manifest, &tree_key(1)).await;
    // The first Record Group and the leaf's exact count sit before and after
    // the aborted pages.
    raw_delete(memory, keys::location_key(id, &rid(0)).expect("key")).await;
    raw_put(
        memory,
        keys::leaf_counter_key(id, tid, pk(1)),
        LeafCounter::new(7, 1).encode().into(),
    )
    .await;

    for mode in [VerifyMode::SingleSnapshot, VerifyMode::Quiescent] {
        for (audit, point, skip) in [
            (Audit::Full, ReadFaultPoint::Scan, 9),
            (Audit::Tree, ReadFaultPoint::Scan, 4),
            (Audit::Partition, ReadFaultPoint::BatchGet, 3),
            (Audit::Shards, ReadFaultPoint::Scan, 9),
        ] {
            let case = format!("{audit:?} {mode:?}");
            faults.arm(point, 0, ErrorKind::RetryableAbort);
            let expected = run_audit(index, audit, mode_options(mode))
                .await
                .expect("unfaulted audit");
            assert!(
                kinds(&expected).contains(&VerifyIssueKind::CountMismatch),
                "{case}"
            );

            faults.arm_after(point, skip, vec![ErrorKind::RetryableAbort]);
            let report = run_audit(index, audit, mode_options(mode))
                .await
                .unwrap_or_else(|error| panic!("{case}: {error:?}"));
            assert_same_report(&report, &expected, &case);
            assert_eq!(faults.pending_errors(), 0, "{case}: fault injected");
        }
    }

    fixture.runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retried_audit_revalidates_the_manifest() {
    for mode in [VerifyMode::SingleSnapshot, VerifyMode::Quiescent] {
        // The aborted page drops the index before the retry opens its snapshot.
        let memory = backend();
        let hook = HookBackend::new(memory.clone()).on_read_op({
            let memory = memory.clone();
            move |event| {
                let aborted = matches!(event, ReadHookEvent::Scan(_));
                let memory = memory.clone();
                Box::pin(async move {
                    if !aborted {
                        return Ok(());
                    }
                    make_runtime(memory).drop_index("verify").await?;
                    Err(Error::new(ErrorKind::RetryableAbort))
                })
            }
        });
        let runtime = Runtime::new(hook, RuntimeConfig::read_only()).expect("valid runtime");
        let index = runtime
            .create_index("verify", config())
            .await
            .expect("create index");
        let error = index
            .verify(mode_options(mode))
            .await
            .expect_err("dropped index");
        assert_eq!(error.kind(), ErrorKind::IndexNotFound, "{mode:?}");
        runtime.shutdown().await.expect("shutdown");
    }
}
