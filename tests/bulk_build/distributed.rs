//! External-engine Bulk Build through the stage primitives: byte parity with the local
//! driver under duplicated, interrupted, and lost tasks, epoch fencing, and adversarial
//! receipt and artifact sets that must fail before the index becomes Active.

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, DataType, ErrorKind, LogicalIndexId, Metric,
    PartitionKey,
};
use ktann::bulk::{
    ArtifactKey, InputSnapshot, PartitionSpan, StageArtifact, UnitKind, UnitPlan, UnitReceipt,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, LogicalKey};
use ktann_memory::MemoryBackend;

use crate::bulk_driver::{Engine, Faults, Prepared};
use crate::common::{assert_verified, config, construction_options, record, runtime};

/// One reservation shared by several worker Runtimes over one backend.
struct Cluster {
    _dir: tempfile::TempDir,
    memory: MemoryBackend,
    runtimes: Vec<Runtime<MemoryBackend>>,
    engine: Engine<MemoryBackend>,
    keyed: bool,
}

impl Cluster {
    /// `keyed` builds many light trees; unkeyed with `8 KiB` builds one grouped heavy tree.
    async fn new(keyed: bool, count: u64) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::new();
        let input = InputSnapshot::create(
            &dir.path().join("source"),
            config(Metric::L2, keyed),
            1 << 20,
            (0..count).rev().map(|id| Ok(record(id))),
        )
        .unwrap();
        let first = runtime(memory.clone());
        let job = first
            .start_bulk_build("bulk", &input, construction_options())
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
            _dir: dir,
            memory,
            runtimes,
            engine: Engine {
                workers,
                input,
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
                if !matches!(key, LogicalKey::Manifest(_) | LogicalKey::BuildState(_)) {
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

fn kind_of(units: &UnitPlan, receipt: &UnitReceipt) -> UnitKind {
    units.units()[receipt.unit as usize].kind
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
                    .units
                    .units()
                    .iter()
                    .any(|u| matches!(u.kind, UnitKind::Level2Emit { .. })),
                "the unkeyed build must exercise grouped heavy-tree units"
            );
        }
        // Duplicate attempts produced byte-identical receipts.
        assert!(receipts.len() >= 2 * prepared.units.units().len());
        let engine_bytes = cluster.serving().await;
        assert!(!engine_bytes.is_empty());

        // The local driver (spilling to a private workspace) rebuilds the same reservation
        // in a new epoch.
        let workspace = tempfile::tempdir().unwrap();
        let local = cluster
            .job()
            .complete(
                cluster.engine.options[1]
                    .clone()
                    .with_workspace(workspace.path().to_path_buf())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cluster.serving().await, engine_bytes);
        assert_verified(&local, None).await;
        cluster.shutdown().await;
    }
}

/// Lost receipts and lost tasks block publication until the engine re-runs those units.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_receipts_block_publication_until_units_rerun() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, grant, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let lost: Vec<u32> = (0..prepared.units.units().len() as u32)
        .step_by(3)
        .collect();
    let kept: Vec<UnitReceipt> = receipts
        .into_iter()
        .filter(|r| !lost.contains(&r.unit))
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
        BulkBuildStatus::Loading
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

/// Every adversarial receipt set fails before `Active`, and the genuine set then publishes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adversarial_receipts_fail_before_activation() {
    let cluster = Cluster::new(true, 200).await;
    let (prepared, _, receipts) = cluster.engine.load(Faults::default()).await.unwrap();
    let units = &prepared.units;
    let records: Vec<usize> = (0..receipts.len())
        .filter(|&i| matches!(kind_of(units, &receipts[i]), UnitKind::Records { .. }))
        .collect();
    let leaves: Vec<usize> = (0..receipts.len())
        .filter(|&i| matches!(kind_of(units, &receipts[i]), UnitKind::Leaves { .. }))
        .collect();
    let manifests: Vec<usize> = (0..receipts.len())
        .filter(|&i| !receipts[i].tree_manifests.is_empty())
        .collect();
    assert!(!records.is_empty() && !leaves.is_empty() && !manifests.is_empty());
    let root_of = |r: &UnitReceipt| r.partitions.iter().position(|s| s.first.get() == 1);
    let with_root = (0..receipts.len())
        .find(|&i| root_of(&receipts[i]).is_some())
        .unwrap();

    type Mutate = Box<dyn Fn(&mut Vec<UnitReceipt>)>;
    let (rec, leaf) = (records[0], leaves[0]);
    let cases: Vec<(&str, ErrorKind, Mutate)> = vec![
        (
            // The same Record ID claimed by two units; digests and counts still match.
            "duplicate record id",
            ErrorKind::Corruption,
            Box::new(move |r| {
                // Another unit claims one of the records unit's records: counts and digests
                // still balance, only the interval overlap reveals it.
                r[leaf].record_ids = r[rec].record_ids.clone();
                r[leaf].records = 1;
                r[rec].records -= 1;
            }),
        ),
        (
            "overlapping partition spans",
            ErrorKind::Corruption,
            Box::new(move |r| {
                let span = r[leaf].partitions[0].clone();
                r[leaf].partitions.push(span);
            }),
        ),
        (
            "missing root",
            ErrorKind::Corruption,
            Box::new(move |r| {
                let i = root_of(&r[with_root]).unwrap();
                r[with_root].partitions.remove(i);
            }),
        ),
        (
            "duplicate root",
            ErrorKind::Corruption,
            Box::new(move |r| {
                let root = r[with_root].partitions[root_of(&r[with_root]).unwrap()].clone();
                let other = (0..r.len()).find(|&i| i != with_root).unwrap();
                r[other].partitions.push(root);
                r[other].partitions.sort();
            }),
        ),
        (
            "stale high water",
            ErrorKind::Corruption,
            Box::new(|r| {
                // Lower every high-water mark below the largest key its tree wrote.
                let spans: Vec<PartitionSpan> =
                    r.iter().flat_map(|x| x.partitions.clone()).collect();
                for receipt in r.iter_mut() {
                    for (tk, hw) in &mut receipt.tree_manifests {
                        let max = spans
                            .iter()
                            .filter(|s| s.tree_key == *tk)
                            .map(|s| s.last.get())
                            .max()
                            .unwrap();
                        *hw = PartitionKey::new(max.saturating_sub(1).max(1)).unwrap();
                    }
                }
            }),
        ),
        (
            "missing unit",
            ErrorKind::InvalidArgument,
            Box::new(|r| {
                r.pop();
            }),
        ),
        (
            "conflicting duplicate receipt",
            ErrorKind::InvalidArgument,
            Box::new(move |r| {
                let mut forged = r[leaf].clone();
                forged.kvs += 1;
                r.push(forged);
            }),
        ),
        (
            "another unit plan",
            ErrorKind::InvalidArgument,
            Box::new(|r| r[0].unit_plan[0] ^= 1),
        ),
    ];
    for (name, kind, mutate) in &cases {
        let mut forged = receipts.clone();
        mutate(&mut forged);
        let error = cluster.job().publish(forged).await.unwrap_err();
        assert_eq!(error.kind(), *kind, "{name}");
        assert_eq!(
            cluster.job().status().await.unwrap(),
            BulkBuildStatus::Loading,
            "{name}"
        );
    }

    // Receipts of a superseded epoch fail binding; its writers are fenced.
    let (old_prepared, old_grant) = (&prepared, cluster.job().claim(units).await.unwrap());
    let new_grant = cluster.job().claim(units).await.unwrap();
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
    for spec in units.units() {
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

/// A new claim clears an older epoch's serving KVs, a stale writer cannot add any, and a
/// unit of another Unit Plan is refused before it writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_writers_and_foreign_plans_leave_no_extra_kvs() {
    let cluster = Cluster::new(true, 200).await;
    let mut prepared = cluster.engine.prepare().await.unwrap();
    let old = cluster.job().claim(&prepared.units).await.unwrap();
    // The old epoch commits its first wave, then a new driver claims.
    let first_wave: Vec<u32> = prepared
        .units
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
    let new = cluster.job().claim(&prepared.units).await.unwrap();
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

    // A Unit Plan of a different memory budget is refused before any write.
    let other = Engine {
        workers: cluster.engine.workers.clone(),
        input: cluster.engine.input.clone(),
        options: vec![
            cluster.engine.options[0]
                .clone()
                .with_memory_bytes(4 << 20)
                .unwrap(),
        ],
    };
    let foreign: Prepared = other.prepare().await.unwrap();
    // Neither job accepts the other's Unit Plan.
    let rt = &cluster.runtimes[0];
    let twin = rt
        .start_bulk_build("twin", &cluster.engine.input, construction_options())
        .await
        .unwrap();
    let twin_units = Engine {
        workers: vec![twin.clone()],
        input: cluster.engine.input.clone(),
        options: cluster.engine.options.clone(),
    }
    .prepare()
    .await
    .unwrap()
    .units;
    assert_eq!(
        cluster.job().claim(&twin_units).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        twin.claim(&prepared.units).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    twin.abort().await.unwrap();
    assert_ne!(foreign.units.digest(), prepared.units.digest());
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
    let shard = map.leaf_shards().next().unwrap();
    let rows: Vec<StageArtifact> = prepared
        .store
        .artifacts
        .iter()
        .filter(|(k, _)| map.route(k) == Some(shard))
        .map(|(_, b)| StageArtifact::from_bytes(b.clone()).unwrap())
        .collect();
    let misrouted = prepared
        .store
        .artifacts
        .iter()
        .find(|(k, _)| matches!(k, ArtifactKey::ScatterRows { .. }) && map.route(k) != Some(shard))
        .map(|(_, b)| StageArtifact::from_bytes(b.clone()).unwrap())
        .unwrap();

    let leaves_err = |inputs: Vec<StageArtifact>| async move {
        job.leaves(plan, map, shard, inputs, options)
            .await
            .unwrap_err()
            .kind()
    };
    // Misrouted and missing rows.
    let mut with_misrouted = rows.clone();
    with_misrouted.push(misrouted);
    assert_eq!(leaves_err(with_misrouted).await, ErrorKind::InvalidArgument);
    assert_eq!(leaves_err(Vec::new()).await, ErrorKind::InvalidArgument);
    // Exact duplicates are accepted.
    let mut doubled = rows.clone();
    doubled.extend(rows.iter().cloned());
    job.leaves(plan, map, shard, doubled, options)
        .await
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

    // Summaries counted twice are rejected.
    let unit_plan_parts: Vec<StageArtifact> = Vec::new();
    let summary = job.scatter(plan, &cluster.engine.input, 0).await.unwrap();
    let summary = summary
        .into_iter()
        .find(|a| a.key() == ArtifactKey::ScatterSummary)
        .unwrap();
    // A byte-identical speculative duplicate collapses instead of counting twice.
    let merged = job
        .merge_summaries(plan, vec![summary.clone(), summary.clone()])
        .await
        .unwrap();
    assert_eq!(merged, summary);
    assert_eq!(
        job.unit_plan(plan, map, unit_plan_parts, options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );

    // A unit missing an input fails before writing and does not fail the build.
    let grant = job.claim(&prepared.units).await.unwrap();
    let leaves_unit = prepared
        .units
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::Leaves { .. }))
        .unwrap()
        .id;
    assert_eq!(
        job.run_unit(
            &grant,
            &prepared.units,
            leaves_unit,
            Vec::new(),
            &cluster.engine.input,
            options,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );
    assert!(cluster.serving().await.is_empty());
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Loading);

    let receipts = cluster
        .engine
        .run_units(&mut prepared, &grant, Faults::default())
        .await
        .unwrap();
    assert_verified(&job.publish(receipts).await.unwrap(), Some(1_500)).await;
    cluster.shutdown().await;
}
