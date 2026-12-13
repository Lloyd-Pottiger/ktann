//! Sharded Bulk Build parity tests: resident vs. disk spill, online codec parity,
//! canonical key ordering, cross-segment deduplication, and payload residency.

use std::fs;

use bytes::Bytes;
use ktann::api::{
    BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, FieldSchema, GetOptions, IndexConfig,
    Metric, Mutation, PayloadProjection, Record, Value,
};
use ktann::bulk::InputSnapshot;
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey};
use ktann::storage::values::{
    IndexLifecycle, IndexManifest, LeafEntry, PersistentValue, ValueCodec,
};
use ktann_memory::MemoryBackend;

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
            tree_key: location.tree_key().clone(),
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
    let directory = tempfile::tempdir().unwrap();
    let backend = MemoryBackend::new();
    let rt = runtime(backend.clone());
    let cfg = IndexConfig::new(3, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|c| c.with_internal_partition_entries(2, 4))
        .unwrap();
    let ids: &[&[u8]] = &[b"a\xff", b"\0\0", b"a", b"\xff", b"a\0", b"\0"];
    let input = InputSnapshot::create(
        &directory.path().join("input"),
        cfg,
        1 << 20,
        ids.iter().map(|id| {
            Record::new(Bytes::copy_from_slice(id), vec![1.0, 2.0, 3.0], vec![])?
                .with_payload(Bytes::from_static(b"payload"))
        }),
    )
    .unwrap();
    let job = rt
        .start_bulk_build("escaped", &input, construction_options())
        .await
        .unwrap();
    let index = job.complete(BulkWorkerOptions::new()).await.unwrap();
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
        let input = InputSnapshot::create(
            &directory.path().join("input"),
            cfg.clone(),
            1024 * 1024,
            (0..73).rev().map(|id| Ok(record(id))),
        )
        .unwrap();

        // Build 1: zero-disk in-memory mode with workspace supplied (still zero disk I/O).
        let job_mem = rt
            .start_bulk_build("bulk-mem", &input, construction_options())
            .await
            .unwrap();
        let work_mem = directory.path().join("work-mem");
        fs::create_dir(&work_mem).unwrap();
        let (idx_mem, rep_mem) = job_mem
            .complete_with_report(
                BulkWorkerOptions::new()
                    .with_workspace(work_mem.clone())
                    .unwrap(),
                Default::default(),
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
            .start_bulk_build("bulk-disk", &input, construction_options())
            .await
            .unwrap();
        let work_disk = directory.path().join("work-disk");
        fs::create_dir(&work_disk).unwrap();
        let disk_opts = BulkWorkerOptions::new()
            .with_workspace(work_disk)
            .unwrap()
            .with_memory_bytes(8 * 1024) // < needed resident footprint, >= 16 rows
            .unwrap();
        let (idx_disk, rep_disk) = job_disk
            .complete_with_report(disk_opts, Default::default())
            .await
            .unwrap();
        assert!(!rep_disk.in_memory_mode());
        assert!(rep_disk.scratch_written_bytes() > 0);

        // Build 3: spill mode with multi-round refinement (heavy + light shards).
        let job_disk_ref = rt
            .start_bulk_build(
                "bulk-disk-ref",
                &input,
                construction_options().with_refinement_rounds(2).unwrap(),
            )
            .await
            .unwrap();
        let work_disk_ref = directory.path().join("work-disk-ref");
        fs::create_dir(&work_disk_ref).unwrap();
        let disk_ref_opts = BulkWorkerOptions::new()
            .with_workspace(work_disk_ref)
            .unwrap()
            .with_memory_bytes(16 * 1024)
            .unwrap();
        let (idx_disk_ref, rep_disk_ref) = job_disk_ref
            .complete_with_report(disk_ref_opts, Default::default())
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
        // without reading reclaimed `BuildState` counts.
        let (idx_again, rep_again) = job_mem
            .complete_with_report(BulkWorkerOptions::new(), Default::default())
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
async fn cross_segment_duplicate_ids_fail_with_record_already_exists() {
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let cfg = IndexConfig::new(2, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|c| c.with_internal_partition_entries(2, 4))
        .unwrap();
    // 17,000 items span two segments (`seg-00000000.bin` and `seg-00000001.bin`);
    // duplicate ID `42` in segment 1 shares its Tree Key, so Leaves sees both copies before
    // Records emission rejects them.
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        cfg,
        64 << 20,
        (0..17_000_u64).map(|i| {
            let id = if i == 16_900 { 42 } else { i };
            Record::new(
                Bytes::copy_from_slice(&id.to_be_bytes()),
                vec![i as f32 + 1.0, 1.0],
                vec![],
            )
        }),
    )
    .unwrap();
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let spill = BulkWorkerOptions::new()
        .with_workspace(work.clone())
        .unwrap()
        .with_memory_bytes(1 << 20)
        .unwrap();
    for (name, opts) in [("dup", BulkWorkerOptions::new()), ("dup-spill", spill)] {
        let job = rt
            .start_bulk_build(name, &input, construction_options())
            .await
            .unwrap();
        assert_eq!(
            job.complete(opts.clone()).await.unwrap_err().kind(),
            ErrorKind::RecordAlreadyExists
        );
        // The failed attempt produces no complete receipt set, so the index stays Building.
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        assert_eq!(
            job.complete(opts).await.unwrap_err().kind(),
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
    let dir = tempfile::tempdir().unwrap();
    let rt = runtime(MemoryBackend::new());
    let cfg = config(Metric::L2, false);
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        cfg,
        1 << 20,
        (0..40).map(|id| Ok(record(id))),
    )
    .unwrap();
    let job = rt
        .start_bulk_build("no-ws", &input, construction_options())
        .await
        .unwrap();

    // Constrained memory requiring spill without a workspace fails cleanly before claiming.
    let spill_no_ws = BulkWorkerOptions::new()
        .with_memory_bytes(8 * 1024)
        .unwrap();
    assert_eq!(
        job.complete(spill_no_ws).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Ample memory with `workspace = None` completes with zero disk I/O.
    let (idx, rep) = job
        .complete_with_report(BulkWorkerOptions::new(), Default::default())
        .await
        .unwrap();
    assert!(rep.in_memory_mode());
    assert_eq!(rep.scratch_written_bytes(), 0);
    assert_eq!(rep.records(), 40);
    assert_verified(&idx, None).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fits_in_memory_spills_wide_string_schema_and_keeps_rolled_payload_segments_resident() {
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
    let wide_input = InputSnapshot::create(
        &dir.path().join("wide-source"),
        wide_cfg,
        64 << 20,
        (0..2_000_u64).map(|i| {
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
        }),
    )
    .unwrap();
    let work = dir.path().join("wide-work");
    fs::create_dir(&work).unwrap();
    let wide_job = rt
        .start_bulk_build("wide-strings", &wide_input, construction_options())
        .await
        .unwrap();
    let (wide_idx, wide_rep) = wide_job
        .complete_with_report(
            BulkWorkerOptions::new()
                .with_workspace(work.clone())
                .unwrap()
                .with_memory_bytes(2 * 1024 * 1024)
                .unwrap(),
            Default::default(),
        )
        .await
        .unwrap();
    assert!(!wide_rep.in_memory_mode());
    assert!(wide_rep.scratch_written_bytes() > 0);
    assert_eq!(wide_rep.records(), 2_000);
    assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
    assert_verified(&wide_idx, Some(2_000)).await;

    // 2. Large payloads rolling across `SEGMENT_MAX_BYTES` (64 MiB): 2,200 x 32 KiB (~70 MiB,
    // 2 rolled segments) with `workspace = None` and an 8 MiB budget stays resident because
    // `OpaquePayload` frames stream without pinning in `MemoryStore`.
    let payload_cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(8, 32)
        .and_then(|c| c.with_internal_partition_entries(4, 16))
        .unwrap();
    let big_payload = Bytes::from(vec![0xCD_u8; 32 * 1024]);
    let payload_input = InputSnapshot::create(
        &dir.path().join("payload-source"),
        payload_cfg,
        128 << 20,
        (0..2_200_u64).map(|i| {
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![i as f32, 0.5, 1.0, 2.0],
                vec![],
            )
            .and_then(|r| r.with_payload(big_payload.clone()))
        }),
    )
    .unwrap();
    let payload_job = rt
        .start_bulk_build("rolled-payload", &payload_input, construction_options())
        .await
        .unwrap();
    let (payload_idx, payload_rep) = payload_job
        .complete_with_report(
            BulkWorkerOptions::new()
                .with_memory_bytes(8 * 1024 * 1024)
                .unwrap(),
            Default::default(),
        )
        .await
        .unwrap();
    assert!(payload_rep.in_memory_mode());
    assert_eq!(payload_rep.scratch_written_bytes(), 0);
    assert_eq!(payload_rep.records(), 2_200);
    let sample = payload_idx
        .get(
            Bytes::copy_from_slice(&2_199_u64.to_be_bytes()),
            GetOptions::default().with_payload(),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(sample.payload(), &PayloadProjection::Present(big_payload));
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
    // Coarse Shards, exercising multi-level `SpillBuckets` splits, remapping, single-pass
    // shard-local level-2 emission, and multi-level `EmitTreeTop` end to end.
    let input = InputSnapshot::create(
        &dir.path().join("source"),
        cfg,
        64 << 20,
        (0..4_400_u64).map(|i| {
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![(i % 97) as f32 * 0.25, (i / 97) as f32 * 0.5],
                vec![],
            )
        }),
    )
    .unwrap();
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let job = rt
        .start_bulk_build("multi-level-spill", &input, construction_options())
        .await
        .unwrap();
    let (index, report) = job
        .complete_with_report(
            BulkWorkerOptions::new()
                .with_workspace(work.clone())
                .unwrap()
                .with_memory_bytes(32 * 1024)
                .unwrap()
                .with_parallelism(2)
                .unwrap(),
            Default::default(),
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
