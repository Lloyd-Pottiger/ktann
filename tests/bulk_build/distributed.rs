//! External-engine Bulk Build through the stage primitives: byte parity with the local
//! driver under duplicated, interrupted, and lost tasks, epoch fencing, and adversarial
//! receipt and artifact sets that must fail before the index becomes Active.

use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, LogicalIndexId, Metric,
    Record,
};
use ktann::bulk::{ArtifactKey, StageArtifact, UnitKind, UnitReceipt};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, LogicalKey};
use ktann_memory::MemoryBackend;

use crate::bulk_driver::{Engine, Faults};
use crate::common::{assert_verified, config, construction_options, record, runtime};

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
        // Duplicate attempts of every wave produced byte-identical receipts.
        assert!(receipts.len() >= 2 * prepared.map.units().len());
        assert!(
            prepared
                .map
                .units()
                .iter()
                .any(|u| matches!(u.kind, UnitKind::IngestBucket { .. }))
        );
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

/// Lost receipts and lost tasks (of every wave, including Wave 0 after the Shard Map is
/// bound) block publication until the engine re-runs those units.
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
    let (prepared, _, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;

    let mut missing = receipts.clone();
    missing.pop();
    assert_eq!(
        cluster.job().publish(missing).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        cluster.job().status().await.unwrap(),
        BulkBuildStatus::Building
    );

    // Receipts of a superseded epoch fail binding; its writers are fenced.
    let (old_prepared, old_grants) = cluster
        .engine
        .ingest(prepared.plan.clone(), Faults::default())
        .await
        .unwrap();
    let (new_prepared, new_grants) = cluster
        .engine
        .ingest(prepared.plan.clone(), Faults::default())
        .await
        .unwrap();
    assert_eq!(old_prepared.map.digest(), map.digest());
    assert_eq!(
        cluster
            .job()
            .publish(receipts.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    let shard_unit = map.units().iter().find(|u| u.wave == 1).unwrap().id;
    for unit in [0, shard_unit] {
        assert_eq!(
            cluster
                .engine
                .run_unit(&old_prepared, &old_grants, unit, 1)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::BulkBuildSuperseded
        );
    }
    let mut new_prepared = new_prepared;
    let mut fresh = new_prepared.ingest_receipts.clone();
    fresh.extend(
        cluster
            .engine
            .run_units(&mut new_prepared, &new_grants, Faults::default())
            .await
            .unwrap(),
    );
    let index = cluster.job().publish(fresh).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// A new claim clears an older epoch's serving KVs, a stale writer cannot add any, and a
/// plan or Shard Map of another job is refused before it writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_writers_and_foreign_plans_leave_no_extra_kvs() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, old) = cluster.engine.prepare().await.unwrap();
    // The old epoch commits Wave 0 and Wave 1, then a new driver claims.
    let first_waves: Vec<u32> = prepared
        .map
        .units()
        .iter()
        .filter(|u| u.wave <= 1)
        .map(|u| u.id)
        .collect();
    for &unit in &first_waves {
        cluster
            .engine
            .run_unit(&prepared, &old, unit, unit as usize)
            .await
            .unwrap();
    }
    assert!(!cluster.serving().await.is_empty());
    let new_ingest = cluster.job().claim(&prepared.plan).await.unwrap();
    assert!(cluster.serving().await.is_empty(), "claim clears old epoch");
    for &unit in &first_waves {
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

    // Neither job accepts the other's Build Plan or Shard Map.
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
    let twin_engine = Engine {
        workers: vec![twin.clone()],
        records: Arc::clone(&cluster.engine.records),
        build_options: cluster.engine.build_options,
        options: cluster.engine.options.clone(),
    };
    let (twin_prepared, twin_grants) = twin_engine.prepare().await.unwrap();
    assert_eq!(
        cluster
            .job()
            .claim(&twin_prepared.plan)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        twin.claim(&prepared.plan).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        cluster
            .job()
            .bind_shard_map(&new_ingest, &twin_prepared.map)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    let shard_unit = twin_prepared
        .map
        .units()
        .iter()
        .find(|u| u.wave == 1)
        .unwrap()
        .id;
    assert_eq!(
        cluster
            .job()
            .run_unit(
                &twin_grants.emit,
                &twin_prepared.map,
                shard_unit,
                Engine::<MemoryBackend>::inputs(&twin_prepared, shard_unit),
                &cluster.engine.options[0],
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    twin.abort().await.unwrap();
    assert!(cluster.serving().await.is_empty());

    let (mut prepared, grants) = cluster
        .engine
        .ingest_with(prepared.plan.clone(), new_ingest, Faults::default())
        .await
        .unwrap();
    let mut receipts = prepared.ingest_receipts.clone();
    receipts.extend(
        cluster
            .engine
            .run_units(&mut prepared, &grants, Faults::default())
            .await
            .unwrap(),
    );
    let index = cluster.job().publish(receipts).await.unwrap();
    assert_verified(&index, Some(200)).await;
    cluster.shutdown().await;
}

/// Primitives reject foreign, misrouted, missing, double-counted, and conflicting inputs
/// before any write, without failing the build.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn primitives_reject_bad_artifacts_before_writing() {
    let cluster = Cluster::new(false, 1_500).await;
    let (mut prepared, grants) = cluster.engine.prepare().await.unwrap();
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
    let bucket0: Vec<_> = Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, plan, 0);
    let summary = job
        .ingest_bucket(
            &grants.ingest,
            plan,
            0,
            bucket0.iter().cloned().map(Ok).collect::<Vec<_>>(),
            options,
        )
        .await
        .unwrap()
        .artifacts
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

    // `IngestBucket` fails fast, before any clustering, on a duplicate Record ID
    // (`RecordAlreadyExists`) and on an unsorted stream or a record of another bucket
    // (`InvalidArgument`).
    let mut duplicated = bucket0.clone();
    duplicated.insert(1, bucket0[0].clone());
    let mut unsorted = bucket0.clone();
    unsorted.swap(0, 1);
    let mut foreign = bucket0.clone();
    foreign
        .push(Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, plan, 1)[0].clone());
    for (records, kind) in [
        (duplicated, ErrorKind::RecordAlreadyExists),
        (unsorted, ErrorKind::InvalidArgument),
        (foreign, ErrorKind::InvalidArgument),
    ] {
        assert_eq!(
            job.ingest_bucket(
                &grants.ingest,
                plan,
                0,
                records.into_iter().map(Ok).collect::<Vec<_>>(),
                options,
            )
            .await
            .unwrap_err()
            .kind(),
            kind
        );
    }

    // Misrouted or missing inputs fail `run_unit` before writing and do not fail the build.
    let serving_before = cluster.serving().await;
    let grant = grants.emit;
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
    assert_eq!(cluster.serving().await, serving_before);
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Exact duplicate inputs are accepted cleanly.
    let mut doubled = rows.clone();
    doubled.extend(rows.iter().cloned());
    job.run_unit(&grant, map, shard_unit, doubled, options)
        .await
        .unwrap();

    // Passing an `IngestBucket` unit to `run_unit`, or running a unit under the plan-bound
    // grant, fails with InvalidArgument.
    let ingest_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::IngestBucket { .. }))
        .unwrap()
        .id;
    assert_eq!(
        job.run_unit(&grant, map, ingest_unit, Vec::new(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        job.run_unit(&grants.ingest, map, shard_unit, rows.clone(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    // A Wave 2 unit missing an input fails before writing.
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

    let mut receipts = prepared.ingest_receipts.clone();
    receipts.extend(
        cluster
            .engine
            .run_units(&mut prepared, &grants, Faults::default())
            .await
            .unwrap(),
    );
    assert_verified(&job.publish(receipts).await.unwrap(), Some(1_500)).await;
    cluster.shutdown().await;
}
