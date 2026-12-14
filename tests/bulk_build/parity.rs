//! Sharded Bulk Build parity tests: resident vs. disk spill, online codec parity,
//! canonical key ordering, cross-segment deduplication, and payload residency.

use std::fs;
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildStatus, BulkWorkerOptions, CompareOp, DataType, ErrorKind, FieldId, FieldSchema,
    GetOptions, IndexConfig, Metric, Mutation, PayloadProjection, Predicate, Record, RuntimeConfig,
    SearchRequest, Value, VerifyOptions,
};
use ktann::maintenance::{merge, split};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{Backend, HardLimits, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, LeafEntry, PersistentValue, ValueCodec,
};
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::TestConfig;

use crate::common::{assert_verified, config, construction_options, record, runtime};

async fn put_manifest(backend: &MemoryBackend, manifest: &IndexManifest) {
    let mut txn = backend.begin_write().await.unwrap();
    txn.put(
        Bytes::from(keys::manifest_key(manifest.logical_index_id())),
        Bytes::from(
            ValueCodec::bootstrap()
                .encode(&PersistentValue::IndexManifest(Box::new(manifest.clone())))
                .unwrap(),
        ),
    )
    .await
    .unwrap();
    txn.commit().await.unwrap();
}

/// Returns one record's stored Leaf Entry.
async fn stored_leaf(backend: &MemoryBackend, manifest: &IndexManifest, id: u64) -> LeafEntry {
    let mut txn = ReadLogicalTxn::for_index(backend.begin_read().await.unwrap(), manifest);
    let record_id = record(id).id().clone();
    let Some(PersistentValue::RecordLocation(location)) = txn
        .get(LogicalKey::Location {
            index: manifest.logical_index_id(),
            id: record_id.clone(),
        })
        .await
        .unwrap()
    else {
        panic!("location")
    };
    let Some(PersistentValue::LeafEntry(entry)) = txn
        .get(LogicalKey::LeafEntry {
            index: manifest.logical_index_id(),
            tree_id: location.tree_id(),
            partition: location.leaf(),
            id: record_id,
        })
        .await
        .unwrap()
    else {
        panic!("entry")
    };
    entry
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_emits_record_groups_in_canonical_escaped_id_order() {
    let backend = MemoryBackend::new();
    let rt = runtime(backend.clone());
    let cfg = IndexConfig::new(3, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|c| c.with_internal_partition_entries(2, 4))
        .unwrap();
    let ids: &[&[u8]] = &[b"a\xff", b"\0\0", b"a", b"\xff", b"a\0", b"\0"];
    let records: Arc<Vec<Record>> = Arc::new(
        ids.iter()
            .map(|id| {
                Record::new(Bytes::copy_from_slice(id), vec![1.0, 2.0, 3.0], vec![])
                    .unwrap()
                    .with_payload(Bytes::from_static(b"payload"))
                    .unwrap()
            })
            .collect(),
    );
    let job = rt
        .start_bulk_build("escaped", cfg, records.len() as u64, [1; 32])
        .await
        .unwrap();
    let index = job
        .complete(
            super::common::record_stream(records),
            construction_options(),
            BulkWorkerOptions::new(),
        )
        .await
        .unwrap();
    assert_verified(&index, None).await;

    let id_num = index.logical_index_id();
    let mut start = keys::index_range(id_num).start().to_vec();
    start.push(0x01);
    let mut end = keys::index_range(id_num).start().to_vec();
    end.push(0x02);
    let mut rtxn = backend.begin_read().await.unwrap();
    let page = rtxn
        .scan(
            &keys::KeyRange::new(start, end),
            ScanLimits {
                item_limit: 100,
                byte_limit: 100_000,
            },
        )
        .await
        .unwrap();
    let actual: Vec<Bytes> = page.items().iter().map(|it| it.key().clone()).collect();
    let mut expected = Vec::new();
    for id in ids {
        let id = Bytes::copy_from_slice(id);
        for key in [
            keys::record_key(id_num, &id),
            keys::location_key(id_num, &id),
            keys::payload_key(id_num, &id),
        ] {
            expected.push(Bytes::from(key.unwrap()));
        }
    }
    expected.sort();
    assert_eq!(actual, expected);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_memory_and_disk_modes_match_each_other_and_online_leaf_values() {
    // Cover all three metrics, both keyed (0 leaf fields) and unkeyed (projected leaf fields)
    // layouts, and all three build modes without repeating orthogonal combinations.
    for (metric, keyed) in [
        (Metric::L2, false),
        (Metric::L2, true),
        (Metric::Cosine, false),
        (Metric::InnerProduct, true),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let backend = MemoryBackend::new();
        let rt = runtime(backend.clone());
        let cfg = config(metric, keyed);
        let records: Arc<Vec<Record>> = Arc::new((0..73).rev().map(record).collect());

        // Build 1: zero-disk in-memory mode with workspace supplied (still zero disk I/O).
        let job_mem = rt
            .start_bulk_build("bulk-mem", cfg.clone(), 73, [1; 32])
            .await
            .unwrap();
        let work_mem = directory.path().join("work-mem");
        fs::create_dir(&work_mem).unwrap();
        let recs_mem = Arc::clone(&records);
        let (idx_mem, rep_mem) = job_mem
            .complete_with_report(
                super::common::record_stream(recs_mem),
                construction_options(),
                BulkWorkerOptions::new()
                    .with_workspace(work_mem.clone())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(rep_mem.in_memory_mode());
        assert_eq!(rep_mem.scratch_written_bytes(), 0);
        assert!(
            fs::read_dir(&work_mem).unwrap().next().is_none(),
            "zero-disk in_memory_mode must not create workspace files"
        );

        // Build 2: constrained spill mode (`memory_bytes` forces disk spill).
        let job_disk = rt
            .start_bulk_build("bulk-disk", cfg.clone(), 73, [2; 32])
            .await
            .unwrap();
        let work_disk = directory.path().join("work-disk");
        fs::create_dir(&work_disk).unwrap();
        let disk_opts = BulkWorkerOptions::new()
            .with_workspace(work_disk)
            .unwrap()
            .with_memory_bytes(8 * 1024) // < needed resident footprint, >= 16 rows
            .unwrap();
        let recs_disk = Arc::clone(&records);
        let (idx_disk, rep_disk) = job_disk
            .complete_with_report(
                super::common::record_stream(recs_disk),
                construction_options(),
                disk_opts,
            )
            .await
            .unwrap();
        assert!(!rep_disk.in_memory_mode());
        assert!(rep_disk.scratch_written_bytes() > 0);

        // Build 3: spill mode with multi-round refinement (heavy + light shards).
        let job_disk_ref = rt
            .start_bulk_build("bulk-disk-ref", cfg.clone(), 73, [3; 32])
            .await
            .unwrap();
        let work_disk_ref = directory.path().join("work-disk-ref");
        fs::create_dir(&work_disk_ref).unwrap();
        let disk_ref_opts = BulkWorkerOptions::new()
            .with_workspace(work_disk_ref)
            .unwrap()
            .with_memory_bytes(16 * 1024)
            .unwrap();
        let recs_ref = Arc::clone(&records);
        let (idx_disk_ref, rep_disk_ref) = job_disk_ref
            .complete_with_report(
                super::common::record_stream(recs_ref),
                construction_options().with_refinement_rounds(2).unwrap(),
                disk_ref_opts,
            )
            .await
            .unwrap();
        assert!(!rep_disk_ref.in_memory_mode());
        assert!(rep_disk_ref.scratch_written_bytes() > 0);
        assert_eq!(
            job_disk_ref.status().await.unwrap(),
            BulkBuildStatus::Published
        );

        for idx in [&idx_mem, &idx_disk, &idx_disk_ref] {
            assert_verified(idx, Some(73)).await;
            for id in 0..73 {
                let expected = record(id);
                let actual = idx
                    .get(expected.id().clone(), GetOptions::default().with_payload())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(actual.vector(), expected.vector());
                assert_eq!(actual.fields(), expected.fields());
                let payload = expected.payload().map_or(PayloadProjection::Absent, |p| {
                    PayloadProjection::Present(p.clone())
                });
                assert_eq!(actual.payload(), &payload);
            }
            // Activation deletes the transient `BuildState` atomically.
            let lid = idx.logical_index_id();
            let mut rtxn = ReadLogicalTxn::bootstrap(backend.begin_read().await.unwrap());
            assert!(
                rtxn.get(LogicalKey::BuildState(lid))
                    .await
                    .unwrap()
                    .is_none()
            );
        }

        // Idempotent `complete_with_report` after publication returns the Active index
        // without reading reclaimed `BuildState` counts or re-reading the source.
        let (idx_again, rep_again) = job_mem
            .complete_with_report(
                std::iter::empty,
                construction_options(),
                BulkWorkerOptions::new(),
            )
            .await
            .unwrap();
        assert_eq!(idx_again.logical_index_id(), idx_mem.logical_index_id());
        assert_eq!(rep_again.records(), 0);
        assert_eq!(rep_again.rotation_seed(), rep_mem.rotation_seed());

        // Compare Leaf Entry field projections against online inserts sharing
        // rotation_seed; codes differ because Bulk Build centers each leaf on
        // its centroid while an online root leaf centers on its first vector.
        let mut rtxn = ReadLogicalTxn::bootstrap(backend.begin_read().await.unwrap());
        let Some(PersistentValue::IndexManifest(manifest)) = rtxn
            .get(LogicalKey::Manifest(idx_mem.logical_index_id()))
            .await
            .unwrap()
        else {
            panic!("manifest")
        };
        drop(rtxn);
        let online = rt.create_index("online", cfg.clone()).await.unwrap();
        let online_manifest = IndexManifest::new(
            IndexLifecycle::Active,
            online.logical_index_id(),
            cfg,
            *manifest.rotation_seed(),
        )
        .unwrap();
        put_manifest(&backend, &online_manifest).await;
        let online = rt.open_index("online").await.unwrap();
        online
            .batch_mutate((0..73).map(|id| Mutation::Insert(record(id))).collect())
            .await
            .unwrap();
        for id in 0..73 {
            assert_eq!(
                stored_leaf(&backend, &manifest, id).await.fields(),
                stored_leaf(&backend, &online_manifest, id).await.fields()
            );
        }
        rt.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_ids_fail_with_record_already_exists() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory.clone());
    let cfg = IndexConfig::new(2, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|c| c.with_internal_partition_entries(2, 4))
        .unwrap();
    // 17,000 items span several Record-ID buckets; the duplicate ID `42` is rejected by its
    // `IngestBucket` unit before any shard is clustered or emitted.
    let records: Arc<Vec<Record>> = Arc::new(
        (0..17_000_u64)
            .map(|i| {
                let id = if i == 16_900 { 42 } else { i };
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![i as f32 + 1.0, 1.0],
                    vec![],
                )
                .unwrap()
            })
            .collect(),
    );
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let spill = BulkWorkerOptions::new()
        .with_workspace(work.clone())
        .unwrap()
        .with_memory_bytes(1 << 20)
        .unwrap();
    for (name, opts) in [("dup", BulkWorkerOptions::new()), ("dup-spill", spill)] {
        let job = rt
            .start_bulk_build(name, cfg.clone(), 17_000, [1; 32])
            .await
            .unwrap();
        let r1 = Arc::clone(&records);
        assert_eq!(
            job.complete(
                super::common::record_stream(r1),
                construction_options(),
                opts.clone(),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::RecordAlreadyExists
        );
        // The failed attempt produces no complete receipt set, so the index stays Building,
        // and it failed in Wave 0: no partition was built or written.
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        let range = keys::index_range(job.logical_index_id());
        let mut txn = memory.begin_read().await.unwrap();
        let page = txn
            .scan(
                &keys::KeyRange::new(range.start().to_vec(), range.end().to_vec()),
                ScanLimits {
                    item_limit: 1 << 20,
                    byte_limit: 1 << 30,
                },
            )
            .await
            .unwrap();
        assert!(page.next_start().is_none());
        assert!(page.items().iter().all(|item| !matches!(
            keys::decode_key(&[], item.key()).unwrap(),
            LogicalKey::Header { .. } | LogicalKey::LeafEntry { .. } | LogicalKey::Location { .. }
        )));
        let r2 = Arc::clone(&records);
        assert_eq!(
            job.complete(
                super::common::record_stream(r2),
                construction_options(),
                opts,
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::RecordAlreadyExists
        );
        assert_eq!(
            rt.open_index(name).await.unwrap_err().kind(),
            ErrorKind::IndexBuilding
        );
        job.abort().await.unwrap();
    }
    assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn optional_workspace_runs_resident_and_rejects_spill_cleanly() {
    let rt = runtime(MemoryBackend::new());
    let cfg = config(Metric::L2, false);
    let records: Arc<Vec<Record>> = Arc::new((0..40).map(record).collect());
    let job = rt
        .start_bulk_build("no-ws", cfg, 40, [1; 32])
        .await
        .unwrap();

    // Constrained memory requiring spill without a workspace fails cleanly before claiming.
    let spill_no_ws = BulkWorkerOptions::new()
        .with_memory_bytes(8 * 1024)
        .unwrap();
    let r1 = Arc::clone(&records);
    assert_eq!(
        job.complete(
            super::common::record_stream(r1),
            construction_options(),
            spill_no_ws,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Ample memory with `workspace = None` completes with zero disk I/O.
    let (idx, rep) = job
        .complete_with_report(
            super::common::record_stream(records),
            construction_options(),
            BulkWorkerOptions::new(),
        )
        .await
        .unwrap();
    assert!(rep.in_memory_mode());
    assert_eq!(rep.scratch_written_bytes(), 0);
    assert_eq!(rep.records(), 40);
    assert_verified(&idx, None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fits_in_memory_accounts_for_wide_strings_and_large_payloads() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());

    // 1. Wide string filter schema: 4 x 512 B strings (~2 KiB/row x 2,000 = ~4 MiB resident
    // leaf fields) must spill under a 2 MiB budget.
    let wide_cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_fields(vec![
            FieldSchema::new("s0", DataType::String).unwrap(),
            FieldSchema::new("s1", DataType::String).unwrap(),
            FieldSchema::new("s2", DataType::String).unwrap(),
            FieldSchema::new("s3", DataType::String).unwrap(),
        ])
        .unwrap()
        .with_leaf_partition_entries(8, 32)
        .and_then(|c| c.with_internal_partition_entries(4, 16))
        .unwrap();
    let wide_val = Value::string("x".repeat(512)).unwrap();
    let wide_records: Arc<Vec<Record>> = Arc::new(
        (0..2_000_u64)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![i as f32, 1.0, 2.0, 3.0],
                    vec![
                        wide_val.clone(),
                        wide_val.clone(),
                        wide_val.clone(),
                        wide_val.clone(),
                    ],
                )
                .unwrap()
            })
            .collect(),
    );
    let work = dir.path().join("wide-work");
    fs::create_dir(&work).unwrap();
    let wide_job = rt
        .start_bulk_build("wide-strings", wide_cfg, 2_000, [1; 32])
        .await
        .unwrap();
    let (wide_idx, wide_rep) = wide_job
        .complete_with_report(
            super::common::record_stream(wide_records),
            construction_options(),
            BulkWorkerOptions::new()
                .with_workspace(work.clone())
                .unwrap()
                .with_memory_bytes(2 * 1024 * 1024)
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(!wide_rep.in_memory_mode());
    assert!(wide_rep.scratch_written_bytes() > 0);
    assert_eq!(wide_rep.records(), 2_000);
    assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
    assert_verified(&wide_idx, Some(2_000)).await;

    // 2. Large payloads (~32 MiB total): 1,000 x 32 KiB exceeds an 8 MiB budget and spills
    // cleanly via bounded-memory `SortedSpillRecords`, while a 64 MiB budget runs resident.
    let payload_cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(8, 32)
        .and_then(|c| c.with_internal_partition_entries(4, 16))
        .unwrap();
    let big_payload = Bytes::from(vec![0xCD_u8; 32 * 1024]);
    let payload_records: Arc<Vec<Record>> = Arc::new(
        (0..1_000_u64)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![i as f32, 0.5, 1.0, 2.0],
                    vec![],
                )
                .unwrap()
                .with_payload(big_payload.clone())
                .unwrap()
            })
            .collect(),
    );
    let pay_work = dir.path().join("payload-work");
    fs::create_dir(&pay_work).unwrap();
    let payload_job = rt
        .start_bulk_build("spilled-payload", payload_cfg.clone(), 1_000, [2; 32])
        .await
        .unwrap();
    let recs_spill = Arc::clone(&payload_records);
    let (payload_idx, payload_rep) = payload_job
        .complete_with_report(
            super::common::record_stream(recs_spill),
            construction_options(),
            BulkWorkerOptions::new()
                .with_workspace(pay_work.clone())
                .unwrap()
                .with_memory_bytes(8 * 1024 * 1024)
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(!payload_rep.in_memory_mode());
    assert!(payload_rep.scratch_written_bytes() > 0);
    assert_eq!(payload_rep.records(), 1_000);
    assert_eq!(fs::read_dir(&pay_work).unwrap().count(), 0);
    let sample = payload_idx
        .get(
            Bytes::copy_from_slice(&999_u64.to_be_bytes()),
            GetOptions::default().with_payload(),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(sample.payload(), &PayloadProjection::Present(big_payload));

    let res_job = rt
        .start_bulk_build("resident-payload", payload_cfg, 1_000, [3; 32])
        .await
        .unwrap();
    let (_, res_rep) = res_job
        .complete_with_report(
            super::common::record_stream(payload_records),
            construction_options(),
            BulkWorkerOptions::new()
                .with_memory_bytes(64 * 1024 * 1024)
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(res_rep.in_memory_mode());
    assert_eq!(res_rep.scratch_written_bytes(), 0);
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_level_spill_over_64_shards_and_grouped_upper_tree_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let cfg = IndexConfig::new(2, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(4, 8)
        .and_then(|c| c.with_internal_partition_entries(2, 4))
        .unwrap();
    // 4,400 items with `max_leaf = 8` (`min_shard_rows = 64`) under `32 KiB` produces > 64
    // Coarse Shards, exercising 2-level `ShuffleStore` splits, remapping, single-pass
    // shard-local level-2 emission, and multi-level `EmitTreeTop` end to end.
    let records: Arc<Vec<Record>> = Arc::new(
        (0..4_400_u64)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![(i % 97) as f32 * 0.25, (i / 97) as f32 * 0.5],
                    vec![],
                )
                .unwrap()
            })
            .collect(),
    );
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let job = rt
        .start_bulk_build("multi-level-spill", cfg, 4_400, [1; 32])
        .await
        .unwrap();
    let (index, report) = job
        .complete_with_report(
            super::common::record_stream(records),
            construction_options(),
            BulkWorkerOptions::new()
                .with_workspace(work.clone())
                .unwrap()
                .with_memory_bytes(32 * 1024)
                .unwrap()
                .with_parallelism(2)
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(!report.in_memory_mode());
    assert!(report.scratch_written_bytes() > 0);
    assert_eq!(report.records(), 4_400);
    assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
    let verified = index
        .verify(ktann::api::VerifyOptions::default())
        .await
        .unwrap();
    assert!(
        verified.complete && verified.issues.is_empty(),
        "{:?}",
        verified.issues
    );
    assert_eq!(verified.objects.vector_records, 4_400);
    assert_eq!(verified.topology.actionable_partitions, 0);
    rt.shutdown().await.unwrap();
}

/// Multi-KiB escaped `TreeKey`s combined with maximum-length Record IDs fit
/// inside a backend `max_key_bytes` tight enough to exclude embedded-`TreeKey`
/// partition/leaf keys, across online insert/split/merge/search/verify and Bulk Build.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn near_max_tree_key_bytes_lifecycle_and_bulk_build() {
    // Three 1,024-byte NUL-heavy strings encode to ~6,150 bytes of TreeKey;
    // combined with 256-byte Record IDs, embedding TreeKey in LeafEntry keys
    // would exceed `max_key_bytes = 6_250`, whereas `TreeId`-keyed partition
    // keys stay fixed-size (~290 bytes) and TreeManifest stays under 6,170 bytes.
    let backend = MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 6_250,
            max_value_bytes: 100_000,
        },
        TestConfig::default().admission_budget,
    ));
    let rt = Runtime::new(backend.clone(), RuntimeConfig::read_only()).unwrap();
    let cfg = IndexConfig::new(2, Metric::L2)
        .unwrap()
        .with_fields(vec![
            FieldSchema::new("s0", DataType::String).unwrap(),
            FieldSchema::new("s1", DataType::String).unwrap(),
            FieldSchema::new("s2", DataType::String).unwrap(),
        ])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0), FieldId(1), FieldId(2)])
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .unwrap()
        .with_internal_partition_entries(2, 4)
        .unwrap();

    let make_wide_fields = |tag: char| {
        let mut s = "\0".repeat(1_023);
        s.push(tag);
        vec![
            Value::String(s.clone()),
            Value::String(s.clone()),
            Value::String(s),
        ]
    };
    let make_max_id = |prefix: u8, n: u8| {
        let mut id = vec![prefix; 256];
        id[255] = n;
        Bytes::from(id)
    };
    let wide_a = make_wide_fields('A');
    let wide_b = make_wide_fields('B');
    let tk_a = TreeKey::encode(&[DataType::String; 3], &wide_a).unwrap();
    assert!(
        tk_a.as_bytes().len() > 6_000 && tk_a.as_bytes().len() <= keys::MAX_TREE_KEY_BYTES,
        "encoded TreeKey length = {}",
        tk_a.as_bytes().len()
    );

    // 1. Online lifecycle: insert, split, search, delete + merge, verify.
    let online = rt.create_index("wide-online", cfg.clone()).await.unwrap();
    for i in 0..6_u8 {
        let x = if i < 3 {
            f32::from(i) * 0.1
        } else {
            10.0 + f32::from(i - 3) * 0.1
        };
        online
            .insert(Record::new(make_max_id(b'a', i), vec![x, 0.0], wide_a.clone()).unwrap())
            .await
            .unwrap();
    }
    let manifest = {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await.unwrap());
        match txn
            .get(LogicalKey::Manifest(online.logical_index_id()))
            .await
            .unwrap()
            .unwrap()
        {
            PersistentValue::IndexManifest(m) => *m,
            other => panic!("expected manifest, got {other:?}"),
        }
    };
    let tree_id = {
        let mut txn = ReadLogicalTxn::for_index(backend.begin_read().await.unwrap(), &manifest);
        match txn
            .get(LogicalKey::TreeManifest {
                index: online.logical_index_id(),
                tree_key: tk_a.clone(),
            })
            .await
            .unwrap()
            .unwrap()
        {
            PersistentValue::TreeManifest(tm) => tm.tree_id(),
            other => panic!("expected TreeManifest, got {other:?}"),
        }
    };
    let retry = RetryPolicy::for_fixup(rt.config());
    let split::Advance::Completed { left, right, .. } = split::advance_in_runtime(
        &rt,
        &manifest,
        tree_id,
        ktann::api::PartitionKey::new(1).unwrap(),
        &retry,
    )
    .await
    .unwrap() else {
        panic!("expected 1-txn atomic root split");
    };
    let search_req = SearchRequest::new(vec![0.05, 0.0], 3)
        .unwrap()
        .with_predicate(Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: wide_a[0].clone(),
        });
    let hit_res = online.search(search_req.clone()).await.unwrap();
    assert_eq!(hit_res.hits.len(), 3);
    assert_eq!(hit_res.hits[0].id(), &make_max_id(b'a', 0));

    // Delete 2 entries from the lower cluster so one leaf drops below min=2 and merges.
    assert!(online.delete(make_max_id(b'a', 0)).await.unwrap());
    assert!(online.delete(make_max_id(b'a', 1)).await.unwrap());
    let mut merged = false;
    for candidate in [left, right] {
        if merge::advance(&backend, &manifest, tree_id, candidate, &retry)
            .await
            .unwrap()
            == merge::Advance::Completed
        {
            merged = true;
            break;
        }
    }
    assert!(merged, "expected undersized leaf to merge cleanly");
    let verified = online.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        verified.complete && verified.issues.is_empty(),
        "{:?}",
        verified.issues
    );
    assert_eq!(verified.objects.vector_records, 4);

    // 2. Bulk Build across two near-max TreeKeys with max-length Record IDs.
    let mut bulk_records = Vec::with_capacity(24);
    for i in 0..12_u8 {
        bulk_records.push(
            Record::new(
                make_max_id(b'A', i),
                vec![f32::from(i), 0.0],
                wide_a.clone(),
            )
            .unwrap(),
        );
        bulk_records.push(
            Record::new(
                make_max_id(b'B', i),
                vec![f32::from(i), 1.0],
                wide_b.clone(),
            )
            .unwrap(),
        );
    }
    let job = rt
        .start_bulk_build("wide-bulk", cfg.clone(), bulk_records.len() as u64, [7; 32])
        .await
        .unwrap();
    let bulk_idx = job
        .complete(
            super::common::record_stream(Arc::new(bulk_records)),
            construction_options(),
            BulkWorkerOptions::new(),
        )
        .await
        .unwrap();
    let bulk_hits = bulk_idx.search(search_req).await.unwrap();
    assert_eq!(bulk_hits.hits.len(), 3);
    assert_eq!(bulk_hits.hits[0].id(), &make_max_id(b'A', 0));
    let bulk_verified = bulk_idx.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        bulk_verified.complete && bulk_verified.issues.is_empty(),
        "{:?}",
        bulk_verified.issues
    );
    assert_eq!(bulk_verified.objects.vector_records, 24);
    assert_eq!(bulk_verified.topology.trees, 2);

    // 3. Scatter fails fast with LimitExceeded when a record's TreeManifest key
    //    or TreeReverse value exceeds the backend's HardLimits before Wave 0 writes.
    let tight_backend = MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 100_000,
        },
        TestConfig::default().admission_budget,
    ));
    let tight_rt = Runtime::new(tight_backend.clone(), RuntimeConfig::read_only()).unwrap();
    let tight_job = tight_rt
        .start_bulk_build("wide-too-big", cfg, 2, [8; 32])
        .await
        .unwrap();
    let too_big = Arc::new(vec![
        Record::new(Bytes::from_static(b"r0"), vec![0.0, 0.0], wide_a).unwrap(),
        Record::new(Bytes::from_static(b"r1"), vec![1.0, 0.0], wide_b).unwrap(),
    ]);
    let err = tight_job
        .complete(
            super::common::record_stream(too_big),
            construction_options(),
            BulkWorkerOptions::new(),
        )
        .await
        .expect_err("oversized TreeManifest key must fail fast in Scatter");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    tight_rt.shutdown().await.unwrap();

    rt.shutdown().await.unwrap();
}
