//! External-engine Bulk Build through the stage primitives: byte parity with the local
//! driver under duplicated, interrupted, and lost tasks, epoch fencing, and adversarial
//! receipt and artifact sets that must fail before the index becomes Active.

use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, GetOptions,
    LogicalIndexId, Metric, PartitionKey, PayloadProjection, Record, RuntimeConfig, TreeId,
};
use ktann::bulk::{ArtifactKey, StageArtifact, UnitKind, UnitReceipt};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use ktann::storage::values::{PersistentValue, ValueCodec};
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{CommitOutcome, TestConfig};

use crate::bulk_driver::{Engine, Faults, Prepared};
use crate::common::{
    assert_verified, config, construction_options, record, runtime, with_contents,
};
use crate::load::{Gate, Gated};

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
                        | LogicalKey::UnitAttempt { .. }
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
        // Every unit completed at least once under speculative duplicates and 2ms
        // interruptions (losing copies are fenced with `BulkBuildSuperseded` via
        // `UnitAttempt`), and serving KVs match the local driver byte-for-byte.
        assert!(receipts.len() >= prepared.map.units().len());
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
    // The failed retry bumped `UnitAttempt(records_unit)` to 2 and cleared its slice,
    // so publishing the stale attempt-1 receipt set fails with `BulkBuildSuperseded`.
    assert_eq!(
        cluster
            .job()
            .publish(receipts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );

    // Switching to a different Shard Map bumps `map_epoch`, clears prior serving data and
    // `UnitAttempt` keys, invalidates old receipts, and fences old writers.
    let other_engine = Engine {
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
    let other_prepared = other_engine.prepare().await.unwrap();
    assert_ne!(other_prepared.map.digest(), map.digest());
    let new_grant = cluster.job().claim(&other_prepared.map).await.unwrap();
    assert!(new_grant.map_epoch() > grant.map_epoch());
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
            .run_unit(&prepared, &grant, 0, 1)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let mut fresh = Vec::new();
    let mut other_prepared = other_prepared;
    for spec in other_prepared.map.units().to_vec() {
        let out = other_engine
            .run_unit(&other_prepared, &new_grant, spec.id, spec.id as usize)
            .await
            .unwrap();
        for artifact in out.artifacts {
            other_prepared
                .store
                .artifacts
                .insert(artifact.key(), artifact.as_bytes().clone());
        }
        fresh.push(out.receipt);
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

    // The failed retries bumped `UnitAttempt(unit)` and cleared the bucket's slice, so
    // the stale attempt-1 receipt is rejected until the unit re-runs cleanly (producing a
    // higher-attempt receipt that publication selects over the superseded attempt-1 copy).
    assert_eq!(
        cluster
            .job()
            .publish(receipts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let clean = cluster
        .engine
        .run_unit(&prepared, &grant, unit, 0)
        .await
        .unwrap();
    assert!(clean.receipt.attempt() > 1);
    let mut receipts = receipts;
    receipts.push(clean.receipt);

    // The same `map_epoch`'s receipts publish, and the record Scatter saw without a
    // payload still has none.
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

/// Re-claiming the same Shard Map fences stale writers while keeping its serving data,
/// switching to a different Shard Map atomically clears serving data and `UnitAttempt`
/// rows, and foreign plans are refused before writing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_writers_and_foreign_plans_leave_no_extra_kvs() {
    let cluster = Cluster::new(true, 200).await;
    let prepared = cluster.engine.prepare().await.unwrap();
    let old = cluster.job().claim(&prepared.map).await.unwrap();
    // The old epoch commits its first wave, then a new driver re-claims the same map.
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
    let wave0_kvs = cluster.serving().await;
    assert!(!wave0_kvs.is_empty());
    let same_map_grant = cluster.job().claim(&prepared.map).await.unwrap();
    assert_eq!(same_map_grant.map_epoch(), old.map_epoch());
    assert!(same_map_grant.epoch() > old.epoch());
    assert_eq!(
        cluster.serving().await,
        wave0_kvs,
        "same-map re-claim preserves committed serving data"
    );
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

    // A Shard Map of a different memory budget is refused under `same_map_grant`, and
    // claiming it atomically clears the old map's serving data and `UnitAttempt` keys.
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
    let mut foreign: Prepared = other.prepare().await.unwrap();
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
            .run_unit(&foreign, &same_map_grant, 0, 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    let foreign_grant = cluster.job().claim(&foreign.map).await.unwrap();
    assert_eq!(foreign_grant.map_epoch(), foreign_grant.epoch());
    assert!(foreign_grant.map_epoch() > same_map_grant.map_epoch());
    assert!(
        cluster.serving().await.is_empty(),
        "different-map claim atomically clears old map serving data"
    );
    assert_eq!(
        cluster
            .engine
            .run_unit(&prepared, &same_map_grant, first_wave[0], 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    assert!(cluster.serving().await.is_empty(), "stale writer is fenced");

    let receipts = other
        .run_units(&mut foreign, &foreign_grant, Faults::default())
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

    assert_eq!(
        job.publish(receipts.clone()).await.unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let refreshed = cluster
        .engine
        .run_unit(&prepared, &grant, rec_unit, 0)
        .await
        .unwrap();
    let mut receipts = receipts;
    receipts.push(refreshed.receipt);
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

/// Dataset with 2,000 light tenants and 300 rows of heavy tenant `"tenant-1000"` sitting
/// strictly in the middle of the light keyspace.
fn mixed_heavy_light_records() -> Vec<Record> {
    use ktann::api::Value;

    let light_tenants = 2_000_u32;
    let heavy_rows = 300_u32;
    let mut records = Vec::with_capacity((light_tenants + heavy_rows) as usize);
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
    records
}

/// Dataset + 100-row sample where heavy tenant `"tenant-0500"` sits inside the light
/// keyspace with 12 rows split across two distant spatial clusters that plan 2 heavy
/// shards and remap down to 1 `HeavySingleShard`.
fn remap_collapsed_heavy_records() -> (Vec<Record>, Vec<Record>) {
    use ktann::api::Value;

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
    assert_eq!((records.len(), sample.len()), (1_000, 100));
    (records, sample)
}

/// A mixed index with thousands of light tenants and a heavy tenant whose Tree Key sits
/// strictly inside a light shard's `[first, last]` span builds across multiple contiguous
/// light shards, produces O(1)-size receipts independent of tenant count, and verifies.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_heavy_and_many_light_tenants_emit_constant_size_receipts_and_verify() {
    let records = mixed_heavy_light_records();
    let total = records.len() as u64;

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

    let (records, sample) = remap_collapsed_heavy_records();
    let total = records.len() as u64;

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

async fn raw_put(backend: &MemoryBackend, key: Vec<u8>, value: Bytes) {
    let mut txn = backend.begin_write().await.unwrap();
    txn.put(Bytes::from(key), value).await.unwrap();
    txn.commit().await.unwrap();
}

async fn raw_get(backend: &MemoryBackend, key: &[u8]) -> Option<Bytes> {
    let mut txn = backend.begin_read().await.unwrap();
    txn.get(Bytes::copy_from_slice(key)).await.unwrap()
}

/// Retrying any Build Unit (`MultiShardHeavy`, `HeavySingleShard`, keyed `Light` with an
/// interior heavy tree, zero-Tree-Key `Light`, `EmitTreeTop`, or `EmitRecords`) clears
/// injected orphan KVs inside that unit's disjoint key slice without disturbing sibling
/// units or interior heavy trees, and the resulting index passes `Index::verify`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unit_retry_clears_orphans_across_all_roles_without_touching_siblings() {
    use ktann::api::Value;

    const SHARD_KEY_STRIDE: u64 = 1 << 24;
    const TREE_TOP_KEY_BASE: u64 = 2 + 65_536 * SHARD_KEY_STRIDE;

    let enc_str_tk =
        |s: &str| TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()]).unwrap();

    // Part 1: MultiShardHeavy + EmitTreeTop + keyed Light (with interior heavy tree) + EmitRecords.
    {
        let records = mixed_heavy_light_records();
        let total = records.len() as u64;
        let root_pk = PartitionKey::new(1).unwrap();

        let (cfg, worker_opts) = multi_tenant_test_setup();
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let job = rt
            .start_bulk_build("all-roles-mixed", cfg, total, [21; 32])
            .await
            .unwrap();
        let idx = job.logical_index_id();
        let manifest = job.index_manifest().clone();
        let codec = ValueCodec::for_index(&manifest);
        let engine = Engine {
            workers: vec![job.clone()],
            records: Arc::new(records),
            build_options: construction_options(),
            options: vec![worker_opts],
        };
        let (prepared, grant, mut receipts) = engine.load(Faults::default()).await.unwrap();
        let map = &prepared.map;
        let heavy_tid = TreeId::new(1).unwrap();
        let heavy_tk = enc_str_tk("tenant-1000");

        // Locate two MultiShardHeavy units and the EmitTreeTop unit for heavy tree 0.
        let mut heavy_shard_units: Vec<(u32, u32)> = map
            .units()
            .iter()
            .filter_map(|u| match u.kind {
                UnitKind::EmitShard { shard }
                    if prepared
                        .store
                        .artifacts
                        .contains_key(&ArtifactKey::ShardUpper { tree: 0, shard }) =>
                {
                    Some((u.id, shard))
                }
                _ => None,
            })
            .collect();
        heavy_shard_units.sort_unstable();
        assert!(heavy_shard_units.len() >= 2);
        let (h0_unit, h0_shard) = heavy_shard_units[0];
        let (_h1_unit, h1_shard) = heavy_shard_units[1];
        let top_unit = map
            .units()
            .iter()
            .find(|u| matches!(u.kind, UnitKind::EmitTreeTop { tree: 0 }))
            .unwrap()
            .id;

        // 1a. MultiShardHeavy retry clears orphans in shard `h0_shard` without touching
        // sibling shard `h1_shard` or EmitTreeTop's directory/root.
        let h0_orphan_pk =
            PartitionKey::new(2 + u64::from(h0_shard) * SHARD_KEY_STRIDE + 9_999).unwrap();
        let h1_live_pk = PartitionKey::new(2 + u64::from(h1_shard) * SHARD_KEY_STRIDE).unwrap();
        let h0_orphan_cnt = keys::leaf_counter_key(idx, heavy_tid, h0_orphan_pk);
        let h0_orphan_hdr = keys::header_key(idx, heavy_tid, h0_orphan_pk);
        let h1_live_hdr = keys::header_key(idx, heavy_tid, h1_live_pk);
        let heavy_manifest_key = keys::tree_manifest_key(idx, &heavy_tk);
        let heavy_root_hdr = keys::header_key(idx, heavy_tid, root_pk);
        let h1_before = raw_get(&memory, &h1_live_hdr).await.unwrap();
        let heavy_tm_before = raw_get(&memory, &heavy_manifest_key).await.unwrap();
        let heavy_root_before = raw_get(&memory, &heavy_root_hdr).await.unwrap();
        raw_put(&memory, h0_orphan_cnt.clone(), Bytes::from_static(b"bad")).await;
        raw_put(&memory, h0_orphan_hdr.clone(), Bytes::from_static(b"bad")).await;

        let rerun = engine
            .run_unit(&prepared, &grant, h0_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        assert!(raw_get(&memory, &h0_orphan_cnt).await.is_none());
        assert!(raw_get(&memory, &h0_orphan_hdr).await.is_none());
        assert_eq!(raw_get(&memory, &h1_live_hdr).await.unwrap(), h1_before);
        assert_eq!(
            raw_get(&memory, &heavy_manifest_key).await.unwrap(),
            heavy_tm_before
        );
        assert_eq!(
            raw_get(&memory, &heavy_root_hdr).await.unwrap(),
            heavy_root_before
        );

        // 1b. EmitTreeTop retry clears upper-slice orphans and root orphans without touching
        // MultiShardHeavy shard slices.
        let top_orphan_hdr = keys::header_key(
            idx,
            heavy_tid,
            PartitionKey::new(TREE_TOP_KEY_BASE + 9_999).unwrap(),
        );
        let top_orphan_child =
            keys::child_entry_key(idx, heavy_tid, root_pk, PartitionKey::new(999_999).unwrap());
        let h0_live_hdr = keys::header_key(
            idx,
            heavy_tid,
            PartitionKey::new(2 + u64::from(h0_shard) * SHARD_KEY_STRIDE).unwrap(),
        );
        let h0_before = raw_get(&memory, &h0_live_hdr).await.unwrap();
        raw_put(&memory, top_orphan_hdr.clone(), Bytes::from_static(b"bad")).await;
        raw_put(
            &memory,
            top_orphan_child.clone(),
            Bytes::from_static(b"bad"),
        )
        .await;

        let rerun = engine
            .run_unit(&prepared, &grant, top_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        assert!(raw_get(&memory, &top_orphan_hdr).await.is_none());
        assert!(raw_get(&memory, &top_orphan_child).await.is_none());
        assert_eq!(raw_get(&memory, &h0_live_hdr).await.unwrap(), h0_before);

        // 1c. Keyed Light shard enclosing interior heavy key `"tenant-1000"` clears orphans
        // on BOTH sides of `"tenant-1000"` and inside its TreeId slice without touching
        // `"tenant-1000"` or a sibling light shard.
        let decode_tid = |raw: Bytes, tk: &TreeKey| -> TreeId {
            let PersistentValue::TreeManifest(tm) = codec
                .decode(
                    &LogicalKey::TreeManifest {
                        index: idx,
                        tree_key: tk.clone(),
                    },
                    raw,
                )
                .unwrap()
            else {
                unreachable!()
            };
            tm.tree_id()
        };
        let tk_before = enc_str_tk("tenant-0999");
        let tk_after = enc_str_tk("tenant-1001");
        let tid_before = decode_tid(
            raw_get(&memory, &keys::tree_manifest_key(idx, &tk_before))
                .await
                .unwrap(),
            &tk_before,
        );
        let tid_after = decode_tid(
            raw_get(&memory, &keys::tree_manifest_key(idx, &tk_after))
                .await
                .unwrap(),
            &tk_after,
        );
        let light_shard = ((tid_before.get() - 1 - 65_536) >> 32) as u32;
        assert_eq!(
            light_shard,
            ((tid_after.get() - 1 - 65_536) >> 32) as u32,
            "\"tenant-1000\" must sit strictly inside one light shard"
        );
        let light_unit = map
            .units()
            .iter()
            .find(|u| matches!(u.kind, UnitKind::EmitShard { shard } if shard == light_shard))
            .unwrap()
            .id;
        let sibling_light_tk = enc_str_tk("tenant-0000");
        let sibling_light_key = keys::tree_manifest_key(idx, &sibling_light_tk);
        let sibling_light_before = raw_get(&memory, &sibling_light_key).await.unwrap();
        let heavy_rev_key = keys::tree_reverse_key(idx, heavy_tid);
        let heavy_rev_before = raw_get(&memory, &heavy_rev_key).await.unwrap();

        let light_orphan_left = keys::tree_manifest_key(idx, &enc_str_tk("tenant-0999~orphan"));
        let light_orphan_right = keys::tree_manifest_key(idx, &enc_str_tk("tenant-1000~orphan"));
        let light_orphan_tid =
            TreeId::new(1 + 65_536 + (u64::from(light_shard) << 32) + 500_000).unwrap();
        let light_orphan_rev = keys::tree_reverse_key(idx, light_orphan_tid);
        let light_orphan_cnt =
            keys::leaf_counter_key(idx, light_orphan_tid, PartitionKey::new(99).unwrap());
        let light_orphan_hdr =
            keys::header_key(idx, light_orphan_tid, PartitionKey::new(99).unwrap());
        for k in [
            &light_orphan_left,
            &light_orphan_right,
            &light_orphan_rev,
            &light_orphan_cnt,
            &light_orphan_hdr,
        ] {
            raw_put(&memory, k.clone(), Bytes::from_static(b"bad")).await;
        }

        let rerun = engine
            .run_unit(&prepared, &grant, light_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        for k in [
            &light_orphan_left,
            &light_orphan_right,
            &light_orphan_rev,
            &light_orphan_cnt,
            &light_orphan_hdr,
        ] {
            assert!(raw_get(&memory, k).await.is_none());
        }
        assert_eq!(
            raw_get(&memory, &heavy_manifest_key).await.unwrap(),
            heavy_tm_before
        );
        assert_eq!(
            raw_get(&memory, &heavy_rev_key).await.unwrap(),
            heavy_rev_before
        );
        assert_eq!(
            raw_get(&memory, &heavy_root_hdr).await.unwrap(),
            heavy_root_before
        );
        assert_eq!(
            raw_get(&memory, &sibling_light_key).await.unwrap(),
            sibling_light_before
        );

        // 1d. EmitRecords retry clears orphan Record and Payload KVs in its bucket slice
        // without touching a sibling bucket.
        let rec_units: Vec<(u32, u32)> = map
            .units()
            .iter()
            .filter_map(|u| match u.kind {
                UnitKind::EmitRecords { bucket } => Some((u.id, bucket)),
                _ => None,
            })
            .collect();
        let (rec_unit, rec_bucket) = rec_units[0];
        let bucket_recs = Engine::<MemoryBackend>::bucket_records(&engine.records, map, rec_bucket);
        assert!(bucket_recs.len() >= 2);
        let orphan_rec_id = Bytes::from([bucket_recs[0].id().as_ref(), b"~orphan"].concat());
        assert_eq!(map.id_bucket(&orphan_rec_id), rec_bucket);
        let orphan_rec_key = keys::record_key(idx, &orphan_rec_id).unwrap();
        let orphan_payload_key = keys::payload_key(idx, bucket_recs[0].id()).unwrap();
        assert!(raw_get(&memory, &orphan_payload_key).await.is_none());
        raw_put(&memory, orphan_rec_key.clone(), Bytes::from_static(b"bad")).await;
        raw_put(
            &memory,
            orphan_payload_key.clone(),
            Bytes::from_static(b"stale-payload"),
        )
        .await;
        let sibling_rec_key = if rec_units.len() > 1 {
            let sib_recs =
                Engine::<MemoryBackend>::bucket_records(&engine.records, map, rec_units[1].1);
            Some(keys::record_key(idx, sib_recs[0].id()).unwrap())
        } else {
            None
        };
        let sibling_rec_before = match &sibling_rec_key {
            Some(k) => Some(raw_get(&memory, k).await.unwrap()),
            None => None,
        };

        let rerun = engine
            .run_unit(&prepared, &grant, rec_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        assert!(raw_get(&memory, &orphan_rec_key).await.is_none());
        assert!(raw_get(&memory, &orphan_payload_key).await.is_none());
        if let (Some(k), Some(before)) = (&sibling_rec_key, sibling_rec_before) {
            assert_eq!(raw_get(&memory, k).await.unwrap(), before);
        }

        let index = job.publish(receipts).await.unwrap();
        assert_verified(&index, Some(total)).await;
        rt.shutdown().await.unwrap();
    }

    // Part 2: Remap-collapsed HeavySingleShard retry clears its full tree slice cleanly.
    {
        let (records, sample) = remap_collapsed_heavy_records();
        let total = records.len() as u64;
        let (cfg, worker_opts) = multi_tenant_test_setup();
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let job = rt
            .start_bulk_build("retry-heavy-single", cfg, total, [22; 32])
            .await
            .unwrap();
        let idx = job.logical_index_id();
        let engine = Engine {
            workers: vec![job.clone()],
            records: Arc::new(records),
            build_options: construction_options(),
            options: vec![worker_opts],
        };
        let (prepared, grant, mut receipts) = engine
            .load_with_sample(&sample, Faults::default())
            .await
            .unwrap();
        assert!(
            !prepared
                .map
                .units()
                .iter()
                .any(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        );
        // Heavy tree 0's surviving shard is the first EmitShard unit (shard 0 or 1).
        let heavy_unit = prepared
            .map
            .units()
            .iter()
            .find(|u| matches!(u.kind, UnitKind::EmitShard { shard } if shard < 2))
            .unwrap()
            .id;
        let heavy_tid = TreeId::new(1).unwrap();
        let orphan_pk = PartitionKey::new(99_999).unwrap();
        let orphan_cnt = keys::leaf_counter_key(idx, heavy_tid, orphan_pk);
        let orphan_hdr = keys::header_key(idx, heavy_tid, orphan_pk);
        let sibling_tk = keys::tree_manifest_key(idx, &enc_str_tk("tenant-0000"));
        let sibling_before = raw_get(&memory, &sibling_tk).await.unwrap();
        raw_put(&memory, orphan_cnt.clone(), Bytes::from_static(b"bad")).await;
        raw_put(&memory, orphan_hdr.clone(), Bytes::from_static(b"bad")).await;

        let rerun = engine
            .run_unit(&prepared, &grant, heavy_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        assert!(raw_get(&memory, &orphan_cnt).await.is_none());
        assert!(raw_get(&memory, &orphan_hdr).await.is_none());
        assert_eq!(raw_get(&memory, &sibling_tk).await.unwrap(), sibling_before);

        let index = job.publish(receipts).await.unwrap();
        assert_verified(&index, Some(total)).await;
        rt.shutdown().await.unwrap();
    }

    // Part 3: Zero-Tree-Key Light shard (single tree under `TreeId::INITIAL`).
    {
        let total = 12_u64;
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let job = rt
            .start_bulk_build(
                "retry-zero-tk-light",
                config(Metric::L2, false),
                total,
                [23; 32],
            )
            .await
            .unwrap();
        let idx = job.logical_index_id();
        let engine = Engine {
            workers: vec![job.clone()],
            records: Arc::new((0..total).map(record).collect()),
            build_options: construction_options(),
            options: vec![
                BulkWorkerOptions::new()
                    .with_parallelism(1)
                    .unwrap()
                    .with_memory_bytes(8 << 20)
                    .unwrap(),
            ],
        };
        let (prepared, grant, mut receipts) = engine.load(Faults::default()).await.unwrap();
        assert!(
            !prepared
                .map
                .units()
                .iter()
                .any(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. })),
            "zero-Tree-Key build with 8 MiB memory must use a single Light shard"
        );
        let light_unit = prepared
            .map
            .units()
            .iter()
            .find(|u| matches!(u.kind, UnitKind::EmitShard { .. }))
            .unwrap()
            .id;
        let initial_tid = TreeId::new(1).unwrap();
        let orphan_pk = PartitionKey::new(99_999).unwrap();
        let orphan_cnt = keys::leaf_counter_key(idx, initial_tid, orphan_pk);
        let orphan_hdr = keys::header_key(idx, initial_tid, orphan_pk);
        raw_put(&memory, orphan_cnt.clone(), Bytes::from_static(b"bad")).await;
        raw_put(&memory, orphan_hdr.clone(), Bytes::from_static(b"bad")).await;

        let rerun = engine
            .run_unit(&prepared, &grant, light_unit, 0)
            .await
            .unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        receipts.push(rerun.receipt);
        assert!(raw_get(&memory, &orphan_cnt).await.is_none());
        assert!(raw_get(&memory, &orphan_hdr).await.is_none());

        let index = job.publish(receipts).await.unwrap();
        assert_verified(&index, Some(total)).await;
        rt.shutdown().await.unwrap();
    }
}

/// A `Light` shard retry with multiple interior heavy trees chunks its clear operations
/// across transactions when `max_txn_mutations` is tight, preserving every heavy tree and
/// every transaction budget bound, and aborts cleanly with `BulkBuildSuperseded` if a
/// newer attempt preempts it mid-clear.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn light_shard_retry_clear_chunks_across_tight_txn_budget_and_fences_mid_clear() {
    use ktann::api::{FieldId, FieldSchema, IndexConfig, Value};

    let enc_str_tk =
        |s: &str| TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()]).unwrap();

    // 3 heavy tenants interleaved among ~30 light tenants with 1 light shard (`light_pool`
    // has 0 splitters) -> 3 TreeId clears + 4 TreeManifest excluded ranges = 7 clear ops.
    let heavy_names = ["tenant-0200", "tenant-0500", "tenant-0800"];
    let mut records = Vec::new();
    let mut next_id = 0_u32;
    for i in (0..1_000_u32).step_by(32) {
        let name = format!("tenant-{i:04}");
        if heavy_names.contains(&name.as_str()) {
            continue;
        }
        records.push(
            Record::new(
                Bytes::from(format!("r-{next_id:06}")),
                vec![(i % 13) as f32 * 0.2, (i / 13) as f32 * 0.1, 0.5, 1.0],
                vec![Value::string(name).unwrap()],
            )
            .unwrap(),
        );
        next_id += 1;
    }
    for (h_idx, &heavy) in heavy_names.iter().enumerate() {
        for j in 0..80_u32 {
            records.push(
                Record::new(
                    Bytes::from(format!("r-{next_id:06}")),
                    vec![
                        (h_idx as f32) * 5.0 + (j % 11) as f32 * 0.15,
                        (j / 11) as f32 * 0.2,
                        -1.0,
                        0.5,
                    ],
                    vec![Value::string(heavy).unwrap()],
                )
                .unwrap(),
            );
            next_id += 1;
        }
    }
    let total = records.len() as u64;

    let cfg = IndexConfig::new(4, Metric::L2)
        .unwrap()
        .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap()
        .with_leaf_partition_entries(2, 8)
        .unwrap()
        .with_internal_partition_entries(2, 8)
        .unwrap();
    let base_opts = BulkWorkerOptions::new()
        .with_parallelism(1)
        .unwrap()
        .with_memory_bytes(32 * 1024)
        .unwrap()
        .with_txn_limits(64, 64 * 1024)
        .unwrap();

    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let rt = Runtime::new(
        Gated {
            memory: memory.clone(),
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let job = rt
        .start_bulk_build("chunked-clear", cfg, total, [24; 32])
        .await
        .unwrap();
    let idx = job.logical_index_id();
    let engine = Engine {
        workers: vec![job.clone()],
        records: Arc::new(records),
        build_options: construction_options(),
        options: vec![base_opts.clone()],
    };
    let (prepared, grant, mut receipts) = engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;
    let tree_tops = map
        .units()
        .iter()
        .filter(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        .count();
    assert_eq!(
        tree_tops, 3,
        "expected all 3 heavy tenants to be multi-shard"
    );

    // Pick a Light shard whose range encloses at least 2 of the 3 heavy tenants (so
    // `unit_clear_ops` has >= 6 ops and cannot fit in a `max_txn_mutations = 3` txn).
    let light_units: Vec<(u32, u32)> = map
        .units()
        .iter()
        .filter_map(|u| match u.kind {
            UnitKind::EmitShard { shard }
                if !prepared.store.artifacts.keys().any(
                    |k| matches!(k, ArtifactKey::ShardUpper { shard: s, .. } if *s == shard),
                ) =>
            {
                Some((u.id, shard))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        light_units.len(),
        1,
        "60 light tenants should stay in one Light shard enclosing all 3 heavy trees"
    );
    let (light_unit, _light_shard) = light_units[0];

    // Inject one orphan TreeManifest in each of the 4 excluded intervals around the 3 heavy keys.
    let orphan_tks = [
        "tenant-0001~orphan",
        "tenant-0300~orphan",
        "tenant-0600~orphan",
        "tenant-0900~orphan",
    ];
    let orphan_keys: Vec<Vec<u8>> = orphan_tks
        .iter()
        .map(|s| keys::tree_manifest_key(idx, &enc_str_tk(s)))
        .collect();
    for k in &orphan_keys {
        raw_put(&memory, k.clone(), Bytes::from_static(b"bad")).await;
    }
    let heavy_tm_keys: Vec<Vec<u8>> = heavy_names
        .iter()
        .map(|s| keys::tree_manifest_key(idx, &enc_str_tk(s)))
        .collect();
    let mut heavy_tm_before = Vec::new();
    for k in &heavy_tm_keys {
        heavy_tm_before.push(raw_get(&memory, k).await.unwrap());
    }

    // Retry with `max_txn_mutations = 3`: 7 clear ops + `UnitAttempt` put require >= 3
    // committed clear transactions, and every committed txn obeys `mutations <= 3`.
    let tight_opts = base_opts.clone().with_txn_limits(3, 4096).unwrap();
    let history_before = memory.history().len();
    let out = job
        .run_unit(
            &grant,
            map,
            light_unit,
            Engine::<Gated>::inputs(&prepared, light_unit),
            &tight_opts,
        )
        .await
        .unwrap();
    assert_eq!(out.receipt.attempt(), 2);
    receipts.push(out.receipt);
    let retry_commits: Vec<_> = memory.history()[history_before..]
        .iter()
        .filter(|h| h.outcome == CommitOutcome::Committed)
        .cloned()
        .collect();
    assert!(
        retry_commits.len() >= 4,
        "tight budget must chunk clear ops + chunks across multiple transactions"
    );
    for h in &retry_commits {
        assert!(
            h.mutations <= 3,
            "committed txn exceeded max_txn_mutations=3: {}",
            h.mutations
        );
    }
    for k in &orphan_keys {
        assert!(raw_get(&memory, k).await.is_none());
    }
    for (k, before) in heavy_tm_keys.iter().zip(&heavy_tm_before) {
        assert_eq!(raw_get(&memory, k).await.unwrap(), *before);
    }

    // Preempt a second chunked retry right before its 2nd clear txn (mid-clear) with a
    // newer attempt; the paused attempt must fail with `BulkBuildSuperseded`.
    gate.arm(2);
    let job_paused = job.clone();
    let map_paused = map.clone();
    let inputs_paused = Engine::<Gated>::inputs(&prepared, light_unit);
    let tight_paused = tight_opts.clone();
    let paused = tokio::spawn(async move {
        job_paused
            .run_unit(
                &grant,
                &map_paused,
                light_unit,
                inputs_paused,
                &tight_paused,
            )
            .await
    });
    gate.wait().await;
    let winner = job
        .run_unit(
            &grant,
            map,
            light_unit,
            Engine::<Gated>::inputs(&prepared, light_unit),
            &base_opts,
        )
        .await
        .unwrap();
    assert_eq!(winner.receipt.attempt(), 4);
    receipts.push(winner.receipt);
    gate.release.notify_one();
    assert_eq!(
        paused.await.unwrap().unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );

    let index = job.publish(receipts).await.unwrap();
    assert_verified(&index, Some(total)).await;
    rt.shutdown().await.unwrap();
}

/// Publication range-protects `0x09` `UnitAttempt`: a concurrent unit retry committing
/// between `publish`'s `0x09` scan and activation commit aborts publication via
/// `WriteTxn::protect_range`, fails with `BulkBuildSuperseded`, and keeps the index
/// `Building` until the updated receipt set is supplied.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn publish_protect_range_aborts_on_concurrent_unit_retry() {
    let gate = Arc::new(Gate::default());
    let memory = MemoryBackend::new();
    let rt = Runtime::new(
        Gated {
            memory,
            gate: gate.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let count = 73_u64;
    let records: Arc<Vec<Record>> = Arc::new((0..count).map(record).collect());
    let job = rt
        .start_bulk_build("publish-skew", config(Metric::L2, true), count, [25; 32])
        .await
        .unwrap();
    let opts = BulkWorkerOptions::new()
        .with_parallelism(1)
        .unwrap()
        .with_txn_limits(32, 8192)
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records,
        build_options: construction_options(),
        options: vec![opts],
    };
    let (prepared, grant, mut receipts) = engine.load(Faults::default()).await.unwrap();

    // Pause `publish`'s activation commit after `protect_range(0x09)` and the `0x09` scan.
    gate.arm(1);
    let pub_job = job.clone();
    let stale_receipts = receipts.clone();
    let pending_publish = tokio::spawn(async move { pub_job.publish(stale_receipts).await });
    gate.wait().await;

    // Concurrently retry unit 0 (bumping `UnitAttempt(0)` from 1 -> 2 and rewriting its slice).
    let retry = engine.run_unit(&prepared, &grant, 0, 0).await.unwrap();
    assert_eq!(retry.receipt.attempt(), 2);

    gate.release.notify_one();
    assert_eq!(
        pending_publish.await.unwrap().unwrap_err().kind(),
        ErrorKind::BulkBuildSuperseded
    );
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Adding the attempt-2 receipt lets publication succeed cleanly.
    receipts.push(retry.receipt);
    let index = job.publish(receipts).await.unwrap();
    assert_verified(&index, Some(count)).await;
    rt.shutdown().await.unwrap();
}

/// Re-claiming the same `ShardMap` fences the previous grant while reusing completed
/// units and `map_epoch`; switching `M_a -> M_b -> M_a` atomically wipes serving and
/// attempt state and bumps `map_epoch`, blocking ABA reuse of pre-switch receipts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_map_reclaim_reuses_completed_units_and_map_switch_prevents_aba() {
    let cluster = Cluster::new(true, 200).await;
    let mut prep_a = cluster.engine.prepare().await.unwrap();
    let engine_b = Engine {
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
    let prep_b = engine_b.prepare().await.unwrap();
    assert_ne!(prep_a.map.digest(), prep_b.map.digest());

    // Claim `map_a` -> `g1(epoch=1, map_epoch=1)`, run Wave 0 under `g1`.
    let g1 = cluster.job().claim(&prep_a.map).await.unwrap();
    assert_eq!((g1.epoch(), g1.map_epoch()), (1, 1));
    let mut wave0_a = Vec::new();
    for spec in prep_a.map.units().iter().filter(|u| u.wave == 0) {
        let out = cluster
            .engine
            .run_unit(&prep_a, &g1, spec.id, 0)
            .await
            .unwrap();
        assert_eq!((out.receipt.map_epoch(), out.receipt.attempt()), (1, 1));
        for artifact in out.artifacts {
            prep_a
                .store
                .artifacts
                .insert(artifact.key(), artifact.as_bytes().clone());
        }
        wave0_a.push(out.receipt);
    }

    // Re-claim the SAME `map_a` -> `g2(epoch=2, map_epoch=1)`: fences `g1` while keeping
    // Wave 0's KVs and `UnitAttempt` rows. Run ONLY Wave 1 under `g2`.
    let g2 = cluster.job().claim(&prep_a.map).await.unwrap();
    assert_eq!((g2.epoch(), g2.map_epoch()), (2, 1));
    assert_eq!(
        cluster
            .engine
            .run_unit(&prep_a, &g1, 0, 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    let mut receipts_a = wave0_a;
    for spec in prep_a.map.units().iter().filter(|u| u.wave == 1) {
        let out = cluster
            .engine
            .run_unit(&prep_a, &g2, spec.id, 1)
            .await
            .unwrap();
        assert_eq!((out.receipt.map_epoch(), out.receipt.attempt()), (1, 1));
        receipts_a.push(out.receipt);
    }

    // Switch `map_a -> map_b -> map_a`: `g3(epoch=3, map_epoch=3)` wipes serving data and
    // `UnitAttempt` keys atomically; switching back to `map_a` installs `g4(epoch=4, map_epoch=4)`
    // so the earlier `map_epoch=1` receipts for `map_a` cannot pass ABA.
    let g3 = cluster.job().claim(&prep_b.map).await.unwrap();
    assert_eq!((g3.epoch(), g3.map_epoch()), (3, 3));
    assert!(cluster.serving().await.is_empty());
    assert!(
        raw_get(&cluster.memory, &keys::unit_attempt_key(cluster.id(), 0))
            .await
            .is_none()
    );
    assert_eq!(
        cluster
            .job()
            .publish(receipts_a.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    let g4 = cluster.job().claim(&prep_a.map).await.unwrap();
    assert_eq!((g4.epoch(), g4.map_epoch()), (4, 4));
    assert_eq!(
        cluster.job().publish(receipts_a).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument,
        "M_a -> M_b -> M_a ABA must reject map_epoch=1 receipts under map_epoch=4"
    );

    // Complete Wave 0 under `g4`, re-claim same `map_a` -> `g5(epoch=5, map_epoch=4)`,
    // finish ONLY Wave 1 under `g5`, and publish the mixed-grant receipt set.
    let mut mixed_receipts = Vec::new();
    for spec in prep_a.map.units().iter().filter(|u| u.wave == 0) {
        let out = cluster
            .engine
            .run_unit(&prep_a, &g4, spec.id, 0)
            .await
            .unwrap();
        assert_eq!((out.receipt.map_epoch(), out.receipt.attempt()), (4, 1));
        mixed_receipts.push(out.receipt);
    }
    let g5 = cluster.job().claim(&prep_a.map).await.unwrap();
    assert_eq!((g5.epoch(), g5.map_epoch()), (5, 4));
    assert_eq!(
        cluster
            .engine
            .run_unit(&prep_a, &g4, 0, 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::BulkBuildSuperseded
    );
    for spec in prep_a.map.units().iter().filter(|u| u.wave == 1) {
        let out = cluster
            .engine
            .run_unit(&prep_a, &g5, spec.id, 1)
            .await
            .unwrap();
        assert_eq!((out.receipt.map_epoch(), out.receipt.attempt()), (4, 1));
        mixed_receipts.push(out.receipt);
    }
    let index = cluster.job().publish(mixed_receipts).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}
