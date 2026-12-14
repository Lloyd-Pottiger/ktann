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
