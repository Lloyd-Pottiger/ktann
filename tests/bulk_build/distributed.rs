//! External-engine Bulk Build through the stage primitives: byte parity with the local
//! driver under duplicated, interrupted, and lost tasks, epoch fencing, and adversarial
//! receipt and artifact sets that must fail before the index becomes Active.

use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, GetOptions,
    LogicalIndexId, Metric, PayloadProjection, Record,
};
use ktann::bulk::{ArtifactKey, StageArtifact, UnitKind, UnitReceipt};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, LogicalKey};
use ktann_memory::MemoryBackend;

use crate::bulk_driver::{Engine, Faults, Prepared};
use crate::common::{
    assert_verified, config, construction_options, record, runtime, with_contents,
};

/// One reservation shared by several worker Runtimes over one backend.
struct Cluster {
    memory: MemoryBackend,
    runtimes: Vec<Runtime<MemoryBackend>>,
    engine: Engine<MemoryBackend>,
    keyed: bool,
}

impl Cluster {
    /// `keyed` builds many light trees; unkeyed with `8 KiB` builds one grouped heavy tree.
    async fn new(keyed: bool, count: u64) -> Self {
        let memory = MemoryBackend::new();
        let records: Arc<Vec<Record>> = Arc::new((0..count).rev().map(record).collect());
        let first = runtime(memory.clone());
        let job = first
            .start_bulk_build("bulk", config(Metric::L2, keyed), count, [1; 32])
            .await
            .unwrap();
        let mut runtimes = vec![first];
        let mut workers = vec![job];
        for _ in 1..3 {
            let rt = runtime(memory.clone());
            workers.push(rt.open_bulk_build("bulk").await.unwrap());
            runtimes.push(rt);
        }
        let memory_bytes = if keyed { 8 << 20 } else { 8 * 1024 };
        // Workers differ in parallelism; output bytes must not.
        let options = [1, 2, 4]
            .map(|p| {
                BulkWorkerOptions::new()
                    .with_parallelism(p)
                    .unwrap()
                    .with_memory_bytes(memory_bytes)
                    .unwrap()
                    .with_txn_limits(16, 8192)
                    .unwrap()
            })
            .to_vec();
        Self {
            memory,
            runtimes,
            engine: Engine {
                workers,
                records,
                build_options: construction_options(),
                options,
            },
            keyed,
        }
    }

    fn job(&self) -> &BulkBuildJob<MemoryBackend> {
        &self.engine.workers[0]
    }

    fn id(&self) -> LogicalIndexId {
        self.job().logical_index_id()
    }

    /// Every serving KV of the index, excluding the Manifest and Build State.
    async fn serving(&self) -> Vec<(Bytes, Bytes)> {
        let types: &[DataType] = if self.keyed {
            &[DataType::String, DataType::I64]
        } else {
            &[]
        };
        let range = keys::index_range(self.id());
        let mut txn = self.memory.begin_read().await.unwrap();
        let mut out = Vec::new();
        let mut start = range.start().to_vec();
        loop {
            let page = txn
                .scan(
                    &KeyRange::new(start.clone(), range.end().to_vec()),
                    ScanLimits {
                        item_limit: 4_096,
                        byte_limit: 16 << 20,
                    },
                )
                .await
                .unwrap();
            for item in page.items() {
                let key = keys::decode_key(types, item.key()).unwrap();
                if !matches!(
                    key,
                    LogicalKey::Manifest(_)
                        | LogicalKey::BuildState(_)
                        | LogicalKey::KeyAllocator(_)
                ) {
                    out.push((item.key().clone(), item.value().clone()));
                }
            }
            match page.next_start() {
                Some(next) => start = next.to_vec(),
                None => return out,
            }
        }
    }

    async fn shutdown(self) {
        for rt in self.runtimes {
            rt.shutdown().await.unwrap();
        }
    }
}

/// The engine, with speculative duplicates and interrupted retries across workers of
/// different parallelism, writes exactly the local driver's bytes and publishes them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_writes_local_driver_bytes_under_duplicates_and_retries() {
    for keyed in [true, false] {
        let cluster = Cluster::new(keyed, if keyed { 300 } else { 1_500 }).await;
        let faults = Faults {
            duplicate: true,
            interrupt: true,
        };
        let (prepared, _, receipts) = cluster.engine.load(faults).await.unwrap();
        if !keyed {
            assert!(
                prepared
                    .map
                    .units()
                    .iter()
                    .any(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. })),
                "the unkeyed build must exercise multi-shard heavy-tree EmitTreeTop units"
            );
        }
        // Duplicate attempts produced byte-identical receipts.
        assert!(receipts.len() >= 2 * prepared.map.units().len());
        let engine_bytes = cluster.serving().await;
        assert!(!engine_bytes.is_empty());

        // The local driver (spilling to a private workspace) rebuilds the same reservation
        // in a new epoch.
        let workspace = tempfile::tempdir().unwrap();
        let recs = Arc::clone(&cluster.engine.records);
        let local = cluster
            .job()
            .complete(
                super::common::record_stream(recs),
                cluster.engine.build_options,
                cluster.engine.options[1]
                    .clone()
                    .with_workspace(workspace.path().to_path_buf())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cluster.serving().await, engine_bytes);
        let verified = local
            .verify(ktann::api::VerifyOptions::default())
            .await
            .unwrap();
        assert!(
            verified.complete && verified.issues.is_empty(),
            "{:?}",
            verified.issues
        );
        assert_eq!(verified.topology.actionable_partitions, 0);
        cluster.shutdown().await;
    }
}

/// Lost receipts and lost tasks block publication until the engine re-runs those units.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_receipts_block_publication_until_units_rerun() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, grant, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let lost: Vec<u32> = (0..prepared.map.units().len() as u32).step_by(3).collect();
    let kept: Vec<UnitReceipt> = receipts
        .into_iter()
        .filter(|r| !lost.contains(&r.unit()))
        .collect();
    assert_eq!(
        cluster
            .job()
            .publish(kept.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        cluster.job().status().await.unwrap(),
        BulkBuildStatus::Building
    );
    let mut recovered = kept;
    for (w, &unit) in lost.iter().enumerate() {
        let out = cluster
            .engine
            .run_unit(&prepared, &grant, unit, w)
            .await
            .unwrap();
        recovered.push(out.receipt);
    }
    let index = cluster.job().publish(recovered).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// Incomplete and stale-epoch receipt sets fail through `publish` before `Active` (the
/// full forged-receipt matrix is covered by the receipt verifier's unit tests), and the
/// genuine set then publishes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adversarial_receipts_fail_before_activation() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, grant, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;

    let mut missing = receipts.clone();
    missing.pop();
    assert_eq!(
        cluster.job().publish(missing).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    // A record stream whose vector changed since Scatter fails its `EmitRecords` unit
    // with `InvalidArgument` against the per-location record fingerprint.
    let (records_unit, bucket) = map
        .units()
        .iter()
        .find_map(|u| match u.kind {
            UnitKind::EmitRecords { bucket } => Some((u.id, bucket)),
            _ => None,
        })
        .unwrap();
    let mut drifted = Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, map, bucket);
    let mut vector = drifted[0].vector().to_vec();
    vector[0] += 0.5;
    drifted[0] = with_contents(&drifted[0], vector, drifted[0].fields().to_vec());
    let error = cluster
        .job()
        .emit_records(
            &grant,
            map,
            records_unit,
            Engine::<MemoryBackend>::inputs(&prepared, records_unit),
            drifted.into_iter().map(Ok),
            &cluster.engine.options[0],
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    // Receipts of a superseded epoch fail binding; its writers are fenced.
    let (old_prepared, old_grant) = (&prepared, cluster.job().claim(map).await.unwrap());
    let new_grant = cluster.job().claim(map).await.unwrap();
    assert_eq!(
        cluster
            .job()
            .publish(receipts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        cluster
            .engine
            .run_unit(old_prepared, &old_grant, 0, 1)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let mut fresh = Vec::new();
    for spec in map.units() {
        fresh.push(
            cluster
                .engine
                .run_unit(&prepared, &new_grant, spec.id, spec.id as usize)
                .await
                .unwrap()
                .receipt,
        );
    }
    let index = cluster.job().publish(fresh).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// A record stream whose payload differs from Scatter's (added, removed, or changed) fails
/// its `EmitRecords` unit with `InvalidArgument` before that record's KVs are sent, so an
/// attempt that streamed a payload Scatter never saw cannot leave an `OpaquePayload` that
/// the successful attempt (blind puts, no deletes) never overwrites.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn payload_drift_fails_and_leaves_no_stale_payload() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, grant, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;
    let (unit, records, bare, full) = map
        .units()
        .iter()
        .find_map(|u| {
            let UnitKind::EmitRecords { bucket } = u.kind else {
                return None;
            };
            let records =
                Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, map, bucket);
            let bare = records.iter().position(|r| r.payload().is_none())?;
            let full = records
                .iter()
                .position(|r| r.payload().is_some_and(|p| !p.is_empty()))?;
            Some((u.id, records, bare, full))
        })
        .unwrap();
    let without_payload =
        |r: &Record| Record::new(r.id().clone(), r.vector().to_vec(), r.fields().to_vec()).unwrap();
    let with_payload = |r: &Record, payload: &'static [u8]| {
        without_payload(r)
            .with_payload(Bytes::from_static(payload))
            .unwrap()
    };
    let drifts = [
        (bare, with_payload(&records[bare], b"stale")),
        (full, without_payload(&records[full])),
        (full, with_payload(&records[full], b"payloaD")),
    ];
    for (at, drifted_record) in drifts {
        let mut drifted = records.clone();
        drifted[at] = drifted_record;
        let error = cluster
            .job()
            .emit_records(
                &grant,
                map,
                unit,
                Engine::<MemoryBackend>::inputs(&prepared, unit),
                drifted.into_iter().map(Ok),
                &cluster.engine.options[0],
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    // The same epoch's receipts publish, and the record Scatter saw without a payload
    // still has none.
    let index = cluster.job().publish(receipts).await.unwrap();
    let stored = index
        .get(
            records[bare].id().clone(),
            GetOptions::default().with_payload(),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(stored.payload(), PayloadProjection::Absent));
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// A new claim clears an older epoch's serving KVs, a stale writer cannot add any, and a
/// unit of another Unit Plan is refused before it writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_writers_and_foreign_plans_leave_no_extra_kvs() {
    let cluster = Cluster::new(true, 200).await;
    let mut prepared = cluster.engine.prepare().await.unwrap();
    let old = cluster.job().claim(&prepared.map).await.unwrap();
    // The old epoch commits its first wave, then a new driver claims.
    let first_wave: Vec<u32> = prepared
        .map
        .units()
        .iter()
        .filter(|u| u.wave == 0)
        .map(|u| u.id)
        .collect();
    for &unit in &first_wave {
        cluster
            .engine
            .run_unit(&prepared, &old, unit, unit as usize)
            .await
            .unwrap();
    }
    assert!(!cluster.serving().await.is_empty());
    let new = cluster.job().claim(&prepared.map).await.unwrap();
    assert!(cluster.serving().await.is_empty(), "claim clears old epoch");
    for &unit in &first_wave {
        assert_eq!(
            cluster
                .engine
                .run_unit(&prepared, &old, unit, 0)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::BulkBuildSuperseded
        );
    }
    assert!(cluster.serving().await.is_empty(), "stale writer is fenced");

    // A Shard Map of a different memory budget is refused before any write.
    let other = Engine {
        workers: cluster.engine.workers.clone(),
        records: Arc::clone(&cluster.engine.records),
        build_options: cluster.engine.build_options,
        options: vec![
            cluster.engine.options[0]
                .clone()
                .with_memory_bytes(4 << 20)
                .unwrap(),
        ],
    };
    let foreign: Prepared = other.prepare().await.unwrap();
    // Neither job accepts the other's Shard Map.
    let rt = &cluster.runtimes[0];
    let twin = rt
        .start_bulk_build(
            "twin",
            config(Metric::L2, true),
            cluster.engine.records.len() as u64,
            [2; 32],
        )
        .await
        .unwrap();
    let twin_map = Engine {
        workers: vec![twin.clone()],
        records: Arc::clone(&cluster.engine.records),
        build_options: cluster.engine.build_options,
        options: cluster.engine.options.clone(),
    }
    .prepare()
    .await
    .unwrap()
    .map;
    assert_eq!(
        cluster.job().claim(&twin_map).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        twin.claim(&prepared.map).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    twin.abort().await.unwrap();
    assert_ne!(foreign.map.digest(), prepared.map.digest());
    assert_eq!(
        other
            .run_unit(&foreign, &new, 0, 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert!(cluster.serving().await.is_empty());

    let receipts = cluster
        .engine
        .run_units(&mut prepared, &new, Faults::default())
        .await
        .unwrap();
    let index = cluster.job().publish(receipts).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// Primitives reject foreign, misrouted, missing, double-counted, and conflicting inputs
/// before any write, without failing the build.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn primitives_reject_bad_artifacts_before_writing() {
    let cluster = Cluster::new(false, 1_500).await;
    let mut prepared = cluster.engine.prepare().await.unwrap();
    let job = cluster.job();
    let options = &cluster.engine.options[0];
    let (plan, map) = (&prepared.plan, &prepared.map);
    let shard_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitShard { .. }))
        .unwrap()
        .id;
    let rows = Engine::<MemoryBackend>::inputs(&prepared, shard_unit);
    let misrouted = prepared
        .store
        .artifacts
        .iter()
        .find(|(k, _)| {
            matches!(k, ArtifactKey::ScatterRows { .. }) && !map.consumers(k).contains(&shard_unit)
        })
        .map(|(_, b)| StageArtifact::from_bytes(b.clone()).unwrap())
        .unwrap();

    // Tampered bytes and a foreign format version are rejected at decode.
    let mut tampered = rows[0].as_bytes().to_vec();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 1;
    assert_eq!(
        StageArtifact::from_bytes(tampered.into())
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );
    let mut version = rows[0].as_bytes().to_vec();
    version[8] ^= 0x40;
    assert_eq!(
        StageArtifact::from_bytes(version.into())
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedFormat
    );

    // Summaries: speculative duplicate collapses; empty summary list fails shard_map.
    let split0: Vec<_> = cluster.engine.records[..100]
        .iter()
        .cloned()
        .map(Ok)
        .collect();
    let summary = job.scatter_records(plan, 0, split0).await.unwrap();
    let summary = summary
        .into_iter()
        .find(|a| a.key() == ArtifactKey::ScatterSummary)
        .unwrap();
    let merged = job
        .merge_summaries(plan, vec![summary.clone(), summary.clone()])
        .await
        .unwrap();
    assert_eq!(merged, summary);
    assert_eq!(
        job.shard_map(plan, Vec::new()).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    // Complete summaries whose totals miss `expected_items` (one split yielded one
    // record fewer) fail shard_map, as the local driver's scatter count check does.
    let chunk = cluster
        .engine
        .records
        .len()
        .div_ceil(plan.scatter_units() as usize);
    let mut short = Vec::new();
    for (unit, split) in cluster.engine.records.chunks(chunk).enumerate() {
        let kept = if unit == 0 { &split[1..] } else { split };
        let batch: Vec<_> = kept.iter().cloned().map(Ok).collect();
        let artifacts = job.scatter_records(plan, unit as u32, batch).await.unwrap();
        short.extend(
            artifacts
                .into_iter()
                .filter(|a| a.key() == ArtifactKey::ScatterSummary),
        );
    }
    assert_eq!(short.len(), plan.scatter_units() as usize);
    assert_eq!(
        job.shard_map(plan, short).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    // Misrouted or missing inputs fail `run_unit` before writing and do not fail the build.
    let grant = job.claim(map).await.unwrap();
    let mut with_misrouted = rows.clone();
    with_misrouted.push(misrouted);
    for bad in [with_misrouted, Vec::new()] {
        assert_eq!(
            job.run_unit(&grant, map, shard_unit, bad, options)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    assert!(cluster.serving().await.is_empty());
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Exact duplicate inputs are accepted cleanly.
    let mut doubled = rows.clone();
    doubled.extend(rows.iter().cloned());
    job.run_unit(&grant, map, shard_unit, doubled, options)
        .await
        .unwrap();

    // Passing an EmitRecords unit to `run_unit` fails with InvalidArgument.
    let rec_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitRecords { .. }))
        .unwrap()
        .id;
    assert_eq!(
        job.run_unit(&grant, map, rec_unit, Vec::new(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    // A Wave 1 unit missing an input fails before writing.
    let top_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        .unwrap()
        .id;
    assert_eq!(
        job.run_unit(&grant, map, top_unit, Vec::new(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    let receipts = cluster
        .engine
        .run_units(&mut prepared, &grant, Faults::default())
        .await
        .unwrap();

    // Mutating only a record's Tree Key field between Wave 0 and Wave 1 must fail
    // fast in `emit_records` with `InvalidArgument` via the per-location record
    // fingerprint, which covers the Tree Key.
    let UnitKind::EmitRecords { bucket: rec_bucket } = prepared.map.units()[rec_unit as usize].kind
    else {
        panic!("expected EmitRecords unit");
    };
    let mut bad_bucket_recs =
        Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, &prepared.map, rec_bucket);
    let orig = bad_bucket_recs[0].clone();
    let mut mutated_fields = orig.fields().to_vec();
    mutated_fields[0] = ktann::api::Value::String("mutated-tree-key".to_owned());
    bad_bucket_recs[0] =
        Record::new(orig.id().clone(), orig.vector().to_vec(), mutated_fields).unwrap();
    assert_eq!(
        job.emit_records(
            &grant,
            &prepared.map,
            rec_unit,
            Engine::<MemoryBackend>::inputs(&prepared, rec_unit),
            bad_bucket_recs.into_iter().map(Ok),
            options,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );

    assert_verified(&job.publish(receipts).await.unwrap(), Some(1_500)).await;
    cluster.shutdown().await;
}

/// 4D multi-tenant config and tight worker options that keep `target_shard_rows` small so
/// both heavy tenants and the light pool split across multiple shards.
fn multi_tenant_test_setup() -> (ktann::api::IndexConfig, BulkWorkerOptions) {
    use ktann::api::{FieldId, FieldSchema, IndexConfig};

    let cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap()
        .with_leaf_partition_entries(4, 16)
        .unwrap()
        .with_internal_partition_entries(2, 16)
        .unwrap();
    let worker_opts = BulkWorkerOptions::new()
        .with_parallelism(2)
        .unwrap()
        .with_memory_bytes(32 * 1024)
        .unwrap()
        .with_txn_limits(64, 64 * 1024)
        .unwrap();
    (cfg, worker_opts)
}

/// A mixed index with thousands of light tenants and a heavy tenant whose Tree Key sits
/// strictly inside a light shard's `[first, last]` span builds across multiple contiguous
/// light shards, produces O(1)-size receipts independent of tenant count, and verifies.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_heavy_and_many_light_tenants_emit_constant_size_receipts_and_verify() {
    use ktann::api::Value;

    let light_tenants = 2_000_u32;
    let heavy_rows = 300_u32;
    let total = u64::from(light_tenants + heavy_rows);
    let mut records = Vec::with_capacity(total as usize);
    let mut next_id = 0_u32;
    for i in 0..light_tenants {
        records.push(
            Record::new(
                Bytes::from(format!("r-{next_id:06}")),
                vec![
                    (i % 29) as f32 * 0.1 + 0.1,
                    ((i / 29) % 29) as f32 * 0.1 + 0.1,
                    (i % 7) as f32 * 0.25,
                    1.0,
                ],
                vec![Value::string(format!("tenant-{i:04}")).unwrap()],
            )
            .unwrap(),
        );
        next_id += 1;
    }
    // Heavy tenant `"tenant-1000"` sits strictly in the middle of the light keyspace.
    for j in 0..heavy_rows {
        records.push(
            Record::new(
                Bytes::from(format!("r-{next_id:06}")),
                vec![
                    (j % 19) as f32 * 0.2 - 1.5,
                    (j / 19) as f32 * 0.2 - 1.5,
                    (j % 5) as f32 * 0.3,
                    -0.5,
                ],
                vec![Value::string("tenant-1000").unwrap()],
            )
            .unwrap(),
        );
        next_id += 1;
    }

    let (cfg, worker_opts) = multi_tenant_test_setup();
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("many-tenants", cfg, total, [9; 32])
        .await
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records: Arc::new(records),
        build_options: construction_options(),
        options: vec![worker_opts],
    };
    let (prepared, _grant, receipts) = engine.load(Faults::default()).await.unwrap();
    let emit_shards: Vec<u32> = prepared
        .map
        .units()
        .iter()
        .filter_map(|u| match u.kind {
            UnitKind::EmitShard { shard } => Some(shard),
            _ => None,
        })
        .collect();
    let heavy_emit_shards = emit_shards
        .iter()
        .filter(|&&s| {
            prepared
                .store
                .artifacts
                .keys()
                .any(|k| matches!(k, ArtifactKey::ShardUpper { shard, .. } if *shard == s))
        })
        .count();
    let light_emit_shards = emit_shards.len() - heavy_emit_shards;
    let tree_tops = prepared
        .map
        .units()
        .iter()
        .filter(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        .count();
    assert!(
        tree_tops >= 1 && heavy_emit_shards >= 2,
        "heavy tenant must split into a multi-shard heavy tree: tree_tops={tree_tops}, heavy_emit_shards={heavy_emit_shards}"
    );
    assert!(
        light_emit_shards >= 4,
        "light pool must span multiple contiguous light shards, got {light_emit_shards} (total emit_shards={})",
        emit_shards.len()
    );
    // Every receipt stays O(1) bytes even though shards own hundreds of light tenants each.
    for receipt in &receipts {
        let encoded_len = receipt.to_bytes().unwrap().len();
        assert!(
            encoded_len <= 320,
            "UnitReceipt must be O(1) bytes, got {encoded_len} bytes for unit {}",
            receipt.unit()
        );
    }
    let index = job.publish(receipts).await.unwrap();
    assert_verified(&index, Some(total)).await;
    rt.shutdown().await.unwrap();
}

/// A heavy tree whose key lies strictly inside a light shard's `[first, last]` span and
/// whose populated shards collapse to a single `HeavySingleShard` during `shard_map`
/// remapping emits zero `EmitTreeTop` units, publishes alongside multiple light shards,
/// and passes `Index::verify`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remap_collapsed_heavy_single_shard_publishes_alongside_light_shards() {
    use ktann::api::Value;
    use std::collections::BTreeSet;

    let mut records = Vec::with_capacity(1_000);
    let mut sample = Vec::with_capacity(100);
    let mut next_id = 0_u32;
    for i in 0..989_u32 {
        if i == 500 {
            continue;
        }
        let rec = Record::new(
            Bytes::from(format!("r-{next_id:06}")),
            vec![
                (i % 23) as f32 * 0.1 + 0.1,
                ((i / 23) % 23) as f32 * 0.1 + 0.1,
                (i % 5) as f32 * 0.25,
                1.0,
            ],
            vec![Value::string(format!("tenant-{i:04}")).unwrap()],
        )
        .unwrap();
        if sample.len() < 88 && i.is_multiple_of(11) {
            sample.push(rec.clone());
        }
        records.push(rec);
        next_id += 1;
    }
    // Heavy tenant `"tenant-0500"` sits strictly inside the light keyspace with 12 rows
    // (`<= max_leaf = 16`) split across two distant spatial clusters: over-represented in
    // the 100-row sample (`est_rows = 120 > target_shard_rows = 64`), it plans 2 heavy
    // shards, scatters across both, and remaps down to 1 `HeavySingleShard`.
    for j in 0..12_u32 {
        let sign = if j < 6 { -10.0 } else { 10.0 };
        let rec = Record::new(
            Bytes::from(format!("r-{next_id:06}")),
            vec![sign + (j % 6) as f32 * 0.1, 0.2 * (j as f32), 0.0, 1.0],
            vec![Value::string("tenant-0500").unwrap()],
        )
        .unwrap();
        sample.push(rec.clone());
        records.push(rec);
        next_id += 1;
    }
    let total = records.len() as u64;
    assert_eq!((total, sample.len()), (1_000, 100));

    let (cfg, worker_opts) = multi_tenant_test_setup();
    let rt = runtime(MemoryBackend::new());
    let job = rt
        .start_bulk_build("heavy-single-collapse", cfg, total, [11; 32])
        .await
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records: Arc::new(records),
        build_options: construction_options(),
        options: vec![worker_opts],
    };
    let (prepared, _grant, receipts) = engine
        .load_with_sample(&sample, Faults::default())
        .await
        .unwrap();

    let scattered_shards: BTreeSet<u32> = prepared
        .store
        .artifacts
        .keys()
        .filter_map(|k| match k {
            ArtifactKey::ScatterRows { shard, .. } => Some(*shard),
            _ => None,
        })
        .collect();
    let emit_shards = prepared
        .map
        .units()
        .iter()
        .filter(|u| matches!(u.kind, UnitKind::EmitShard { .. }))
        .count();
    let tree_tops = prepared
        .map
        .units()
        .iter()
        .filter(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        .count();
    assert_eq!(
        tree_tops, 0,
        "collapsed HeavySingleShard must emit zero EmitTreeTop units"
    );
    assert!(
        emit_shards < scattered_shards.len(),
        "heavy tree's 2 populated scatter shards must remap down to 1 HeavySingleShard: emit_shards={emit_shards} scattered_shards={}",
        scattered_shards.len()
    );
    assert!(
        emit_shards >= 5,
        "must have 1 HeavySingleShard plus >= 4 light shards, got {emit_shards}"
    );

    let index = job.publish(receipts).await.unwrap();
    assert_verified(&index, Some(total)).await;
    let heavy_rec = index
        .get(Bytes::from("r-000999"), GetOptions::default())
        .await
        .unwrap()
        .expect("heavy-single-shard record must be readable after publish");
    assert_eq!(
        heavy_rec.fields()[0],
        Value::String("tenant-0500".to_owned())
    );
    rt.shutdown().await.unwrap();
}

/// `claim()` rejects a `ShardMap` whose planned row count disagrees with the job's
/// `expected_items` (`InvalidArgument`) without mutating `BuildState`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn claim_rejects_shard_map_with_mismatched_expected_items() {
    let cfg = config(Metric::L2, false);
    let rt_a = runtime(MemoryBackend::new());
    let rt_b = runtime(MemoryBackend::new());
    let opts = BulkWorkerOptions::new();

    // Job A is empty (`expected_items = 0`, index ID 1); Job B is non-empty (`expected_items = 4`,
    // index ID 1 on a separate backend so `index_id` matches and only `total_rows` differs).
    let empty_job = rt_a
        .start_bulk_build("idx", cfg.clone(), 0, [1; 32])
        .await
        .unwrap();
    let nonempty_job = rt_b.start_bulk_build("idx", cfg, 4, [2; 32]).await.unwrap();

    let empty_plan = empty_job
        .plan_from_sample(std::iter::empty(), 0, construction_options(), &opts)
        .await
        .unwrap();
    let empty_map = empty_job.shard_map(&empty_plan, Vec::new()).await.unwrap();

    let recs: Vec<Record> = (0..4).map(record).collect();
    let nonempty_plan = nonempty_job
        .plan_from_sample(
            recs.clone().into_iter().map(Ok),
            1,
            construction_options(),
            &opts,
        )
        .await
        .unwrap();
    let scattered = nonempty_job
        .scatter_records(&nonempty_plan, 0, recs.into_iter().map(Ok))
        .await
        .unwrap();
    let summaries: Vec<StageArtifact> = scattered
        .into_iter()
        .filter(|a| a.key() == ArtifactKey::ScatterSummary)
        .collect();
    let nonempty_map = nonempty_job
        .shard_map(&nonempty_plan, summaries)
        .await
        .unwrap();

    // Round-trip both Shard Maps through `from_artifact` so they are unbound (`index_id == 1`,
    // identical schema) and only `total_rows != expected_items` distinguishes the cross-claims.
    let empty_map = ktann::bulk::ShardMap::from_artifact(empty_map.to_artifact()).unwrap();
    let nonempty_map = ktann::bulk::ShardMap::from_artifact(nonempty_map.to_artifact()).unwrap();

    assert_eq!(
        nonempty_job.claim(&empty_map).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        empty_job.claim(&nonempty_map).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    // Neither failed claim mutated `BuildState`: both jobs remain unclaimed (`BulkBuildBusy`).
    assert_eq!(
        nonempty_job.publish(Vec::new()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildBusy
    );
    assert_eq!(
        empty_job.publish(Vec::new()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildBusy
    );

    rt_a.shutdown().await.unwrap();
    rt_b.shutdown().await.unwrap();
}
