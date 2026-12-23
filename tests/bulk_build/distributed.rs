//! External-engine Bulk Build through the stage primitives: byte parity with the local
//! driver under duplicated, interrupted, and lost tasks, epoch fencing, and adversarial
//! receipt and artifact sets that must fail before the index becomes Active.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, DataType, Error, ErrorKind, GetOptions,
    LogicalIndexId, Metric, PartitionKey, PayloadProjection, Record, RuntimeConfig, SampledSource,
    TreeId,
};
use ktann::bulk::{BuildSpec, ShardMap, UnitKind, UnitReceipt, WriterGrant};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, KeyRange, TreeKey, VerifyKey};
use ktann::storage::values::TreeManifest;
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{CommitOutcome, TestConfig};

use crate::bulk_driver::{Engine, Faults, Prepared};
use crate::common::{
    assert_verified, config, construction_options, record, runtime, with_contents,
};
use crate::load::Gate;
use crate::support::hook_backend::HookBackend;

/// One reservation shared by several worker Runtimes over one backend.
struct Cluster {
    memory: MemoryBackend,
    runtimes: Vec<Runtime<MemoryBackend>>,
    engine: Engine<MemoryBackend>,
    keyed: bool,
}

impl Cluster {
    /// `keyed` builds many light trees and unkeyed one grouped heavy tree; `spill` gives
    /// workers `8 KiB` (the local driver spills) instead of `8 MiB` (it stays resident).
    async fn new(metric: Metric, keyed: bool, spill: bool, count: u64) -> Self {
        let memory = MemoryBackend::new();
        let records: Arc<Vec<Record>> = Arc::new((0..count).rev().map(record).collect());
        let first = runtime(memory.clone());
        let job = first
            .start_bulk_build("bulk", config(metric, keyed))
            .await
            .unwrap();
        let mut runtimes = vec![first];
        let mut workers = vec![job];
        for _ in 1..3 {
            let rt = runtime(memory.clone());
            workers.push(rt.open_bulk_build("bulk").await.unwrap());
            runtimes.push(rt);
        }
        let memory_bytes = if spill { 8 * 1024 } else { 8 << 20 };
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
                let key = keys::decode_for_verify(types, item.key()).unwrap();
                if !matches!(
                    key,
                    VerifyKey::Manifest(_)
                        | VerifyKey::BuildState(_)
                        | VerifyKey::KeyAllocator(_)
                        | VerifyKey::UnitAttempt { .. }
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

/// How the local driver's plan input is supplied in [`drivers_write_identical_serving_bytes`].
#[derive(Clone, Copy, Debug)]
enum LocalPlan {
    /// Full scan of `records()`; the engine plans from all records.
    FullScan,
    /// The full source passed as a `SampledSource` sample with `estimated_items = count`.
    FullSample,
    /// Every fifth record as a `SampledSource` sample; the engine plans from the same sample.
    Sampled,
}

/// The engine, with speculative duplicates and interrupted retries across workers of
/// different parallelism, and the local driver write identical serving bytes for the same
/// plan input across metrics, keyed (many light trees, Tree Keys with embedded NUL strings)
/// and unkeyed (grouped heavy tree) layouts, resident and spilled local builds, and
/// full-scan, full-sample, and bounded-sample planning.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drivers_write_identical_serving_bytes() {
    for (metric, keyed, spill, plan) in [
        (Metric::L2, true, false, LocalPlan::FullScan),
        (Metric::L2, false, true, LocalPlan::FullScan),
        (Metric::Cosine, false, true, LocalPlan::FullScan),
        (Metric::InnerProduct, true, true, LocalPlan::FullScan),
        (Metric::L2, false, true, LocalPlan::FullSample),
        (Metric::L2, true, false, LocalPlan::Sampled),
        (Metric::L2, false, true, LocalPlan::Sampled),
    ] {
        let count = if keyed { 300 } else { 1_500 };
        let cluster = Cluster::new(metric, keyed, spill, count).await;
        let records = Arc::clone(&cluster.engine.records);
        let faults = Faults {
            duplicate: true,
            interrupt: true,
        };
        let sample: Arc<Vec<Record>> = match plan {
            LocalPlan::FullScan | LocalPlan::FullSample => Arc::clone(&records),
            LocalPlan::Sampled => Arc::new(records.iter().step_by(5).cloned().collect()),
        };
        let (prepared, _, receipts) = match plan {
            LocalPlan::Sampled => cluster.engine.load_with_sample(&sample, faults).await,
            LocalPlan::FullScan | LocalPlan::FullSample => cluster.engine.load(faults).await,
        }
        .unwrap();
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
        // Every unit completed at least once; losing copies are fenced via `UnitAttempt`.
        assert!(receipts.len() >= prepared.map.units().len());
        let engine_bytes = cluster.serving().await;
        assert!(!engine_bytes.is_empty());

        // The local driver rebuilds the same reservation in a new epoch.
        let workspace = tempfile::tempdir().unwrap();
        let worker = cluster.engine.options[1]
            .clone()
            .with_workspace(workspace.path().to_path_buf())
            .unwrap();
        let build_options = cluster.engine.build_options;
        let (local, report) = match plan {
            LocalPlan::FullScan => {
                let src = super::common::record_stream(Arc::clone(&records));
                cluster
                    .job()
                    .complete_with_report(src, build_options, worker)
                    .await
            }
            LocalPlan::FullSample | LocalPlan::Sampled => {
                let src = SampledSource::new(
                    super::common::record_stream(Arc::clone(&records)),
                    super::common::record_stream(sample),
                    count,
                )
                .unwrap();
                cluster
                    .job()
                    .complete_with_report(src, build_options, worker)
                    .await
            }
        }
        .unwrap();
        assert_eq!(report.in_memory_mode, !spill, "{metric:?} {plan:?}");
        assert_eq!(cluster.serving().await, engine_bytes, "{metric:?} {plan:?}");
        let verified = local
            .verify(ktann::api::VerifyOptions::default())
            .await
            .unwrap();
        assert!(
            verified.complete && verified.issues.is_empty(),
            "{:?}",
            verified.issues
        );
        assert_eq!(verified.objects.vector_records, count);
        assert_eq!(verified.topology.actionable_partitions, 0);
        for expected in records.iter() {
            let actual = local
                .get(expected.id().clone(), GetOptions::default().with_payload())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(actual.vector(), expected.vector());
            assert_eq!(actual.fields(), expected.fields());
            let payload = expected.payload().cloned();
            assert_eq!(
                actual.payload(),
                &payload.map_or(PayloadProjection::Absent, PayloadProjection::Present)
            );
        }
        cluster.shutdown().await;
    }
}

/// Lost receipts and lost tasks block publication until the engine re-runs those units.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_receipts_block_publication_until_units_rerun() {
    let cluster = Cluster::new(Metric::L2, true, false, 200).await;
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
    let cluster = Cluster::new(Metric::L2, true, false, 200).await;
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
            prepared
                .store
                .locations_for(map, records_unit)
                .into_iter()
                .map(Ok),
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
        build_options: cluster
            .engine
            .build_options
            .with_refinement_rounds(u8::from(
                cluster.engine.build_options.refinement_rounds() == 0,
            ))
            .unwrap(),
        options: vec![cluster.engine.options[0].clone()],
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
        if let UnitKind::EmitShard { shard } = spec.kind {
            other_prepared.store.put_shard_output(shard, &out);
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
    let cluster = Cluster::new(Metric::L2, true, false, 200).await;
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
                prepared.store.locations_for(map, unit).into_iter().map(Ok),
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

/// Primitives reject foreign, misrouted, missing, double-counted, and conflicting inputs
/// before any write, without failing the build.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn primitives_reject_bad_artifacts_before_writing() {
    let cluster = Cluster::new(Metric::L2, false, true, 1_500).await;
    let mut prepared = cluster.engine.prepare().await.unwrap();
    let job = cluster.job();
    let options = &cluster.engine.options[0];
    let map = &prepared.map;
    let shard_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitShard { .. }))
        .unwrap()
        .id;
    let rows = prepared.store.shard_rows_for(map, shard_unit);
    let other_shard_rows = prepared
        .store
        .scatter_rows
        .iter()
        .find(|&(&s, _)| map.shard_unit(s) != Some(shard_unit))
        .map(|(_, b)| b.clone())
        .unwrap();

    // Extra, missing, or truncated plain rows fail `emit_shard` before writing and do not fail the build.
    let grant = job.claim(map).await.unwrap();
    let mut with_extra = rows.clone();
    with_extra.push(other_shard_rows);
    for bad in [with_extra, Vec::new()] {
        assert_eq!(
            job.emit_shard(&grant, map, shard_unit, bad.into_iter().map(Ok), options)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    let truncated_row = rows[0].slice(..rows[0].len() - 1);
    assert_eq!(
        job.emit_shard(
            &grant,
            map,
            shard_unit,
            std::iter::once(Ok(truncated_row)),
            options,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    assert!(cluster.serving().await.is_empty());
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

    // Arbitrary concatenation + empty chunks decode identically in `emit_shard`.
    let single_concat: Vec<u8> = rows.iter().flat_map(|c| c.iter().copied()).collect();
    let out = job
        .emit_shard(
            &grant,
            map,
            shard_unit,
            vec![
                Ok(Bytes::new()),
                Ok(Bytes::from(single_concat)),
                Ok(Bytes::new()),
            ],
            options,
        )
        .await
        .unwrap();
    assert!(out.upper.is_some());

    // Wrong unit kind and missing `ShardUpper` fail before writing.
    let rec_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitRecords { .. }))
        .unwrap()
        .id;
    let top_unit = map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
        .unwrap()
        .id;
    assert_eq!(
        job.emit_shard(&grant, map, rec_unit, std::iter::empty(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    for bad_top in [shard_unit, top_unit] {
        assert_eq!(
            job.emit_tree_top(&grant, map, bad_top, Vec::new(), options)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    assert_eq!(
        job.emit_records(
            &grant,
            map,
            shard_unit,
            std::iter::empty(),
            std::iter::empty(),
            options,
        )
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

    // Exact duplicate `ShardUpper` collapses cleanly in `emit_tree_top`.
    let mut doubled_uppers = prepared.store.uppers_for(&prepared.map, top_unit);
    doubled_uppers.push(doubled_uppers[0].clone());
    let dedup_top_receipt = job
        .emit_tree_top(&grant, &prepared.map, top_unit, doubled_uppers, options)
        .await
        .unwrap();

    // Truncated, misrouted, or Tree-Key-mutated inputs fail `emit_records`.
    let UnitKind::EmitRecords { bucket: rec_bucket } = prepared.map.units()[rec_unit as usize].kind
    else {
        panic!("expected EmitRecords unit");
    };
    let loc_chunks = prepared.store.locations_for(&prepared.map, rec_unit);
    let good_bucket_recs =
        Engine::<MemoryBackend>::bucket_records(&cluster.engine.records, &prepared.map, rec_bucket);
    assert_eq!(
        job.emit_records(
            &grant,
            &prepared.map,
            rec_unit,
            std::iter::once(Ok(loc_chunks[0].slice(..loc_chunks[0].len() - 1))),
            good_bucket_recs.clone().into_iter().map(Ok),
            options,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    if let Some(other_rec_unit) = prepared
        .map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitRecords { .. }) && u.id != rec_unit)
        .map(|u| u.id)
    {
        let err = job
            .emit_records(
                &grant,
                &prepared.map,
                rec_unit,
                prepared
                    .store
                    .locations_for(&prepared.map, other_rec_unit)
                    .into_iter()
                    .map(Ok),
                good_bucket_recs.clone().into_iter().map(Ok),
                options,
            )
            .await
            .unwrap_err()
            .kind();
        assert!(matches!(
            err,
            ErrorKind::InvalidArgument | ErrorKind::Corruption
        ));
    }
    let mut bad_bucket_recs = good_bucket_recs;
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
            loc_chunks.into_iter().map(Ok),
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
    receipts.push(dedup_top_receipt);
    receipts.push(refreshed.receipt);
    assert_verified(&job.publish(receipts).await.unwrap(), Some(1_500)).await;
    cluster.shutdown().await;
}

/// While the backend stalls every chunk commit, `emit_records` stops reading its records
/// once the commit pipeline fills its half of `memory_bytes`, at any parallelism, and
/// finishes the unit when commits resume.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_commits_bound_emitted_bytes_by_worker_memory() {
    const PAYLOAD: usize = 1_024;
    const MEMORY: usize = 1 << 20;
    const TXN_BYTES: usize = 32 * 1024;

    let pulled = Arc::new(AtomicUsize::new(0));
    let (resume, resumed) = tokio::sync::watch::channel(false);
    // Commits stall once the records unit has started encoding.
    let pulled_c = Arc::clone(&pulled);
    let backend = HookBackend::new(MemoryBackend::new()).on_commit(move |_| {
        let stall = pulled_c.load(Ordering::SeqCst) > 0;
        let mut resumed = resumed.clone();
        Box::pin(async move {
            if stall {
                resumed.wait_for(|&go| go).await.unwrap();
            }
            Ok(())
        })
    });
    let runtime = Runtime::new(backend, RuntimeConfig::read_only()).unwrap();
    let job = runtime
        .start_bulk_build("bulk", config(Metric::L2, false))
        .await
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records: Arc::new(
            (0..2_000)
                .map(|id| {
                    record(id)
                        .with_payload(Bytes::from(vec![7; PAYLOAD]))
                        .unwrap()
                })
                .collect(),
        ),
        build_options: construction_options(),
        options: vec![BulkWorkerOptions::new()],
    };
    let (prepared, grant, mut receipts) = engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;
    let (unit, bucket) = map
        .units()
        .iter()
        .find_map(|u| match u.kind {
            UnitKind::EmitRecords { bucket } => Some((u.id, bucket)),
            _ => None,
        })
        .unwrap();
    let records = Engine::<HookBackend>::bucket_records(&engine.records, map, bucket);
    assert!(records.len() * PAYLOAD > MEMORY);

    let options = BulkWorkerOptions::new()
        .with_parallelism(16)
        .and_then(|options| options.with_memory_bytes(MEMORY))
        .and_then(|options| options.with_txn_limits(64, TXN_BYTES))
        .unwrap();
    let source = {
        let pulled = Arc::clone(&pulled);
        records.into_iter().map(move |record| {
            pulled.fetch_add(1, Ordering::SeqCst);
            Ok(record)
        })
    };
    let locations = prepared.store.locations_for(map, unit).into_iter().map(Ok);
    let emit = job.emit_records(&grant, map, unit, locations, source, &options);
    let observe = async {
        // The encoder blocks once the pipeline is full: wait until it reads no more records.
        let mut last = 0;
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let now = pulled.load(Ordering::SeqCst);
            if now > 0 && now == last {
                break;
            }
            last = now;
        }
        resume.send(true).unwrap();
        last
    };
    let (receipt, stalled_at) = tokio::join!(emit, observe);
    // Transactions stage a second copy of the lanes' chunks, and the encoder holds one more.
    let held = stalled_at * PAYLOAD;
    assert!(
        held <= MEMORY / 4 + TXN_BYTES,
        "{held} payload bytes left the source while no chunk could commit"
    );

    receipts.push(receipt.unwrap());
    let index = job.publish(receipts).await.unwrap();
    assert_verified(&index, Some(2_000)).await;
    runtime.shutdown().await.unwrap();
}

/// A unit whose record stream fails while its commit lanes wait for a throttled backend
/// reports that failure without waiting out the throttle.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unit_failure_interrupts_throttled_commit_lanes() {
    let throttling = Arc::new(AtomicBool::new(false));
    let rejected = Arc::new(AtomicUsize::new(0));
    let (throttling_c, rejected_c) = (Arc::clone(&throttling), Arc::clone(&rejected));
    let backend = HookBackend::new(MemoryBackend::new()).on_before_write(move |_| {
        let reject = throttling_c.load(Ordering::SeqCst);
        if reject {
            rejected_c.fetch_add(1, Ordering::SeqCst);
        }
        async move {
            if reject {
                return Err(Error::new(ErrorKind::RetryableAbort));
            }
            Ok(())
        }
    });
    let runtime = Runtime::new(backend, RuntimeConfig::read_only()).unwrap();
    let job = runtime
        .start_bulk_build("bulk", config(Metric::L2, false))
        .await
        .unwrap();
    let engine = Engine {
        workers: vec![job.clone()],
        records: Arc::new((0..64).map(record).collect()),
        build_options: construction_options(),
        options: vec![BulkWorkerOptions::new()],
    };
    let (prepared, grant, _) = engine.load(Faults::default()).await.unwrap();
    let map = &prepared.map;
    let (unit, bucket) = map
        .units()
        .iter()
        .find_map(|u| match u.kind {
            UnitKind::EmitRecords { bucket } => Some((u.id, bucket)),
            _ => None,
        })
        .unwrap();
    let mut records = Engine::<HookBackend>::bucket_records(&engine.records, map, bucket);
    records.truncate(8);

    // The stream starts the throttle once the unit owns its attempt, and fails only after a
    // lane has met it.
    let failure = std::iter::once_with(move || {
        while rejected.load(Ordering::SeqCst) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(Error::new(ErrorKind::Corruption))
    });
    let source = records
        .into_iter()
        .map(move |record| {
            throttling.store(true, Ordering::SeqCst);
            Ok(record)
        })
        .chain(failure);
    let options = BulkWorkerOptions::new()
        .with_parallelism(16)
        .and_then(|options| options.with_txn_limits(7, 2_048))
        .unwrap();
    let locations = prepared.store.locations_for(map, unit).into_iter().map(Ok);
    let error = tokio::time::timeout(
        Duration::from_secs(20),
        job.emit_records(&grant, map, unit, locations, source, &options),
    )
    .await
    .expect("a failed unit must not wait out the throttle")
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Corruption);
    runtime.shutdown().await.unwrap();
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
    let job = rt.start_bulk_build("many-tenants", cfg).await.unwrap();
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
                .shard_uppers
                .keys()
                .any(|&(_, shard)| shard == s)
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
        let encoded_len = receipt.to_bytes().len();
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
        .start_bulk_build("heavy-single-collapse", cfg)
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

    let scattered_shards: BTreeSet<u32> = prepared.store.scatter_rows.keys().copied().collect();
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

/// `claim()` locks `ShardMap::total_rows()` into `BuildState.total_items`, updates it
/// atomically when switching to a different-size `ShardMap` (including a filtered empty
/// build whose splits yield zero rows after a non-empty sample), and rejects foreign-index
/// maps (`InvalidArgument`) without mutating `BuildState`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn claim_locks_and_switches_total_items_and_supports_filtered_empty_build() {
    let cfg = config(Metric::L2, false);
    let rt = runtime(MemoryBackend::new());
    let opts = BulkWorkerOptions::new();

    let job_a = rt.start_bulk_build("idx-a", cfg.clone()).await.unwrap();
    let job_b = rt.start_bulk_build("idx-b", cfg).await.unwrap();
    let spec_a = BuildSpec::from_bytes(&job_a.build_spec().to_bytes().unwrap()).unwrap();
    let spec_b = BuildSpec::from_bytes(&job_b.build_spec().to_bytes().unwrap()).unwrap();

    // Job A's foreign map is rejected by Job B without mutating BuildState.
    let recs4: Vec<Record> = (0..4).map(record).collect();
    let plan_a = spec_a
        .plan_from_sample(
            recs4.clone().into_iter().map(Ok),
            Some(4),
            1,
            construction_options(),
            &opts,
        )
        .unwrap();
    let sum_a = spec_a
        .scatter_records(&plan_a, 0, recs4.into_iter().map(Ok), |_, _| Ok(()))
        .unwrap();
    let map_a =
        ShardMap::from_bytes(spec_a.shard_map(&plan_a, &[sum_a]).unwrap().to_bytes()).unwrap();
    assert_eq!(map_a.total_rows(), 4);
    assert_eq!(
        job_b.claim(&map_a).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        job_b.publish(Vec::new()).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    // Filtered empty build on Job B: non-empty sample, scatter yields 0 rows -> canonical
    // empty `ShardMap` -> claim locks `total_items = 0, units = 0` -> publishes empty index.
    let sample_b: Vec<Record> = (0..4).map(record).collect();
    let plan_b = spec_b
        .plan_from_sample(
            sample_b.into_iter().map(Ok),
            Some(100),
            2,
            construction_options(),
            &opts,
        )
        .unwrap();
    let e0 = spec_b
        .scatter_records(&plan_b, 0, std::iter::empty(), |_, _| Ok(()))
        .unwrap();
    let e1 = spec_b
        .scatter_records(&plan_b, 1, std::iter::empty(), |_, _| Ok(()))
        .unwrap();
    let filtered_empty_map = spec_b.shard_map(&plan_b, &[e0, e1]).unwrap();
    assert_eq!(filtered_empty_map.total_rows(), 0);
    assert!(filtered_empty_map.units().is_empty());
    let empty_grant = job_b.claim(&filtered_empty_map).await.unwrap();
    assert_eq!((empty_grant.epoch(), empty_grant.map_epoch()), (1, 1));
    let empty_index = job_b.publish(Vec::new()).await.unwrap();
    assert_verified(&empty_index, Some(0)).await;

    // On Job A, first claim & load 4 records, then switch to a 6-record ShardMap without
    // aborting/re-reserving: `claim()` atomically updates `total_items` from 4 -> 6, wipes
    // prior serving data, rejects the 4-record receipts, and publishes the 6-record index.
    let engine4 = Engine {
        workers: vec![job_a.clone()],
        records: Arc::new((0..4).map(record).collect()),
        build_options: construction_options(),
        options: vec![opts.clone()],
    };
    let (_, g4, receipts4) = engine4.load(Faults::default()).await.unwrap();
    assert_eq!((g4.epoch(), g4.map_epoch()), (1, 1));

    let engine6 = Engine {
        workers: vec![job_a.clone()],
        records: Arc::new((0..6).map(record).collect()),
        build_options: construction_options(),
        options: vec![opts],
    };
    let (prep6, g6, mut receipts6) = engine6.load(Faults::default()).await.unwrap();
    assert_eq!(prep6.map.total_rows(), 6);
    assert_eq!((g6.epoch(), g6.map_epoch()), (2, 2));
    assert_eq!(
        job_a.publish(receipts4).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    // Re-run `EmitRecords` with empty + individual per-shard plain location chunks to verify
    // arbitrary multi-chunk streaming produces an equally publishable receipt.
    let rec_spec = prep6
        .map
        .units()
        .iter()
        .find(|u| matches!(u.kind, UnitKind::EmitRecords { .. }))
        .copied()
        .unwrap();
    let UnitKind::EmitRecords { bucket } = rec_spec.kind else {
        unreachable!()
    };
    let mut loc_chunks: Vec<ktann::api::Result<Bytes>> = vec![Ok(Bytes::new())];
    for (&(_, b), bytes) in &prep6.store.shard_locations {
        if b == bucket {
            loc_chunks.push(Ok(bytes.clone()));
            loc_chunks.push(Ok(Bytes::new()));
        }
    }
    let recs_for_bucket: Vec<_> =
        Engine::<MemoryBackend>::bucket_records(&engine6.records, &prep6.map, bucket)
            .into_iter()
            .map(Ok)
            .collect();
    let retry_rec = job_a
        .emit_records(
            &g6,
            &prep6.map,
            rec_spec.id,
            loc_chunks,
            recs_for_bucket,
            &engine6.options[0],
        )
        .await
        .unwrap();
    receipts6.push(retry_rec);
    let index6 = job_a.publish(receipts6).await.unwrap();
    assert_verified(&index6, Some(6)).await;

    rt.shutdown().await.unwrap();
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

    async fn assert_retry_clears_orphans(
        memory: &MemoryBackend,
        engine: &Engine<MemoryBackend>,
        prepared: &Prepared,
        grant: &WriterGrant,
        unit: u32,
        orphans: &[Vec<u8>],
        preserved: &[Vec<u8>],
    ) -> UnitReceipt {
        let mut before = Vec::with_capacity(preserved.len());
        for k in preserved {
            before.push(raw_get(memory, k).await.expect("preserved key present"));
        }
        for k in orphans {
            raw_put(memory, k.clone(), Bytes::from_static(b"bad")).await;
        }
        let rerun = engine.run_unit(prepared, grant, unit, 0).await.unwrap();
        assert_eq!(rerun.receipt.attempt(), 2);
        for k in orphans {
            assert!(raw_get(memory, k).await.is_none());
        }
        for (k, val) in preserved.iter().zip(before) {
            assert_eq!(raw_get(memory, k).await.unwrap(), val);
        }
        rerun.receipt
    }

    // Part 1: MultiShardHeavy + EmitTreeTop + keyed Light (with interior heavy tree) + EmitRecords.
    {
        let records = mixed_heavy_light_records();
        let total = records.len() as u64;
        let root_pk = PartitionKey::new(1).unwrap();

        let (cfg, worker_opts) = multi_tenant_test_setup();
        let memory = MemoryBackend::new();
        let rt = runtime(memory.clone());
        let job = rt.start_bulk_build("all-roles-mixed", cfg).await.unwrap();
        let idx = job.logical_index_id();
        let manifest = job.index_manifest().clone();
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
                    if prepared.store.shard_uppers.contains_key(&(0, shard)) =>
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

        let heavy_manifest_key = keys::tree_manifest_key(idx, &heavy_tk);
        let heavy_root_hdr = keys::header_key(idx, heavy_tid, root_pk);
        let h0_live_hdr = keys::header_key(
            idx,
            heavy_tid,
            PartitionKey::new(2 + u64::from(h0_shard) * SHARD_KEY_STRIDE).unwrap(),
        );
        let h1_live_hdr = keys::header_key(
            idx,
            heavy_tid,
            PartitionKey::new(2 + u64::from(h1_shard) * SHARD_KEY_STRIDE).unwrap(),
        );

        // 1a. MultiShardHeavy retry.
        let h0_orphan_pk =
            PartitionKey::new(2 + u64::from(h0_shard) * SHARD_KEY_STRIDE + 9_999).unwrap();
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                h0_unit,
                &[
                    keys::leaf_counter_key(idx, heavy_tid, h0_orphan_pk),
                    keys::header_key(idx, heavy_tid, h0_orphan_pk),
                ],
                &[
                    h1_live_hdr,
                    heavy_manifest_key.clone(),
                    heavy_root_hdr.clone(),
                ],
            )
            .await,
        );

        // 1b. EmitTreeTop retry.
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                top_unit,
                &[
                    keys::header_key(
                        idx,
                        heavy_tid,
                        PartitionKey::new(TREE_TOP_KEY_BASE + 9_999).unwrap(),
                    ),
                    keys::child_entry_key(
                        idx,
                        heavy_tid,
                        root_pk,
                        PartitionKey::new(999_999).unwrap(),
                    ),
                ],
                &[h0_live_hdr],
            )
            .await,
        );

        // 1c. Keyed Light shard enclosing interior heavy key `"tenant-1000"`.
        let decode_tid = |raw: Bytes, _tk: &TreeKey| -> TreeId {
            TreeManifest::decode(&manifest, &raw).unwrap().tree_id()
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
        let light_orphan_tid =
            TreeId::new(1 + 65_536 + (u64::from(light_shard) << 32) + 500_000).unwrap();
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                light_unit,
                &[
                    keys::tree_manifest_key(idx, &enc_str_tk("tenant-0999~orphan")),
                    keys::tree_manifest_key(idx, &enc_str_tk("tenant-1000~orphan")),
                    keys::tree_reverse_key(idx, light_orphan_tid),
                    keys::leaf_counter_key(idx, light_orphan_tid, PartitionKey::new(99).unwrap()),
                    keys::header_key(idx, light_orphan_tid, PartitionKey::new(99).unwrap()),
                ],
                &[
                    heavy_manifest_key,
                    keys::tree_reverse_key(idx, heavy_tid),
                    heavy_root_hdr,
                    keys::tree_manifest_key(idx, &enc_str_tk("tenant-0000")),
                ],
            )
            .await,
        );

        // 1d. EmitRecords retry.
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
        let orphan_payload_key = keys::payload_key(idx, bucket_recs[0].id()).unwrap();
        assert!(raw_get(&memory, &orphan_payload_key).await.is_none());
        let preserved_sib: Vec<Vec<u8>> = rec_units
            .get(1)
            .map(|&(_, b)| {
                let sib_recs = Engine::<MemoryBackend>::bucket_records(&engine.records, map, b);
                keys::record_key(idx, sib_recs[0].id()).unwrap()
            })
            .into_iter()
            .collect();
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                rec_unit,
                &[
                    keys::record_key(idx, &orphan_rec_id).unwrap(),
                    orphan_payload_key,
                ],
                &preserved_sib,
            )
            .await,
        );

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
            .start_bulk_build("retry-heavy-single", cfg)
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
        let heavy_unit = prepared
            .map
            .units()
            .iter()
            .find(|u| matches!(u.kind, UnitKind::EmitShard { shard } if shard < 2))
            .unwrap()
            .id;
        let heavy_tid = TreeId::new(1).unwrap();
        let orphan_pk = PartitionKey::new(99_999).unwrap();
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                heavy_unit,
                &[
                    keys::leaf_counter_key(idx, heavy_tid, orphan_pk),
                    keys::header_key(idx, heavy_tid, orphan_pk),
                ],
                &[keys::tree_manifest_key(idx, &enc_str_tk("tenant-0000"))],
            )
            .await,
        );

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
            .start_bulk_build("retry-zero-tk-light", config(Metric::L2, false))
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
        receipts.push(
            assert_retry_clears_orphans(
                &memory,
                &engine,
                &prepared,
                &grant,
                light_unit,
                &[
                    keys::leaf_counter_key(idx, initial_tid, orphan_pk),
                    keys::header_key(idx, initial_tid, orphan_pk),
                ],
                &[],
            )
            .await,
        );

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
    let rt = Runtime::new(gate.backend(memory.clone()), RuntimeConfig::read_only()).unwrap();
    let job = rt.start_bulk_build("chunked-clear", cfg).await.unwrap();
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
                if !prepared.store.shard_uppers.keys().any(|&(_, s)| s == shard) =>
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
        .emit_shard(
            &grant,
            map,
            light_unit,
            prepared
                .store
                .shard_rows_for(map, light_unit)
                .into_iter()
                .map(Ok),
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
    let rows_paused = prepared.store.shard_rows_for(map, light_unit);
    let tight_paused = tight_opts.clone();
    let paused = tokio::spawn(async move {
        job_paused
            .emit_shard(
                &grant,
                &map_paused,
                light_unit,
                rows_paused.into_iter().map(Ok),
                &tight_paused,
            )
            .await
    });
    gate.wait().await;
    let winner = job
        .emit_shard(
            &grant,
            map,
            light_unit,
            prepared
                .store
                .shard_rows_for(map, light_unit)
                .into_iter()
                .map(Ok),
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
    let rt = Runtime::new(gate.backend(memory), RuntimeConfig::read_only()).unwrap();
    let count = 73_u64;
    let records: Arc<Vec<Record>> = Arc::new((0..count).map(record).collect());
    let job = rt
        .start_bulk_build("publish-skew", config(Metric::L2, true))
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
    let cluster = Cluster::new(Metric::L2, true, false, 200).await;
    let mut prep_a = cluster.engine.prepare().await.unwrap();
    let engine_b = Engine {
        workers: cluster.engine.workers.clone(),
        records: Arc::clone(&cluster.engine.records),
        build_options: cluster
            .engine
            .build_options
            .with_refinement_rounds(u8::from(
                cluster.engine.build_options.refinement_rounds() == 0,
            ))
            .unwrap(),
        options: vec![cluster.engine.options[0].clone()],
    };
    let prep_b = engine_b.prepare().await.unwrap();
    assert_ne!(prep_a.map.digest(), prep_b.map.digest());

    // Foreign job Shard Map and mismatched-map unit execution are refused before writing.
    let twin = cluster.runtimes[0]
        .start_bulk_build("twin", config(Metric::L2, true))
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
        twin.claim(&prep_a.map).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    twin.abort().await.unwrap();

    // Claim `map_a` -> `g1(epoch=1, map_epoch=1)`, run Wave 0 under `g1`.
    let g1 = cluster.job().claim(&prep_a.map).await.unwrap();
    assert_eq!((g1.epoch(), g1.map_epoch()), (1, 1));
    assert_eq!(
        engine_b
            .run_unit(&prep_b, &g1, 0, 0)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    let mut wave0_a = Vec::new();
    for spec in prep_a.map.units().iter().filter(|u| u.wave == 0) {
        let out = cluster
            .engine
            .run_unit(&prep_a, &g1, spec.id, 0)
            .await
            .unwrap();
        assert_eq!((out.receipt.map_epoch(), out.receipt.attempt()), (1, 1));
        if let UnitKind::EmitShard { shard } = spec.kind {
            prep_a.store.put_shard_output(shard, &out);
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

/// End-to-end distributed two-stage planning (`plan_coarse -> route_plan_sample ->
/// train_plan_bucket -> finish_plan`) through full emission, publication, verification,
/// and search on both a heavily skewed 50%-duplicate single-tree dataset and a mixed
/// heavy+light multi-tree dataset under speculative duplicates and interrupted retries.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_two_stage_plan_builds_verifies_and_bounds_skewed_shards() {
    use ktann::api::{FieldId, FieldSchema, IndexConfig, SearchRequest, Value};

    // 1. Single-tree 50%-duplicate + 25%-near-duplicate + 25%-spread dataset.
    let n = 2_400_u64;
    let dim = 8_usize;
    let cfg = IndexConfig::new(dim, Metric::L2)
        .unwrap()
        .with_leaf_partition_entries(4, 16)
        .unwrap()
        .with_internal_partition_entries(2, 16)
        .unwrap();
    let records: Arc<Vec<Record>> = Arc::new(
        (0..n)
            .map(|i| {
                let v = if i < n / 2 {
                    vec![0.0_f32; dim]
                } else if i < (n * 3) / 4 {
                    let eps = ((i % 73) as f32) * 1e-5;
                    let mut v = vec![eps; dim];
                    v[0] = 50.0 + eps;
                    v
                } else {
                    (0..dim as u64)
                        .map(|d| {
                            (((i.wrapping_mul(2_654_435_761) + d * 40_503) % 1000) as f32) - 500.0
                        })
                        .collect()
                };
                Record::new(Bytes::copy_from_slice(&i.to_be_bytes()), v, vec![]).unwrap()
            })
            .collect(),
    );

    let memory = MemoryBackend::new();
    let rt0 = runtime(memory.clone());
    let rt1 = runtime(memory.clone());
    let job0 = rt0.start_bulk_build("skew-2stage", cfg).await.unwrap();
    let job1 = rt1.open_bulk_build("skew-2stage").await.unwrap();
    let opts = [1, 2]
        .map(|p| {
            BulkWorkerOptions::new()
                .with_parallelism(p)
                .unwrap()
                .with_memory_bytes(16 << 20)
                .unwrap()
                .with_txn_limits(32, 32 * 1024)
                .unwrap()
        })
        .to_vec();
    let engine = Engine {
        workers: vec![job0.clone(), job1],
        records: Arc::clone(&records),
        build_options: construction_options(),
        options: opts,
    };

    let stage0a: Vec<Record> = records.iter().step_by(4).cloned().collect();
    // Scale `estimated_items` above `128 * 16_384` to trigger a multi-bucket Stage 0b plan
    // (`plan_buckets >= 2`) exercising L1 `i8` routing and cross-bucket `finish_plan` assembly.
    let (coarse, mut prepared) = engine
        .prepare_two_stage(&stage0a, Some(3_000_000))
        .await
        .unwrap();
    assert!(
        coarse.plan_buckets() >= 2,
        "expected multi-bucket Stage 0b plan, got {}",
        coarse.plan_buckets()
    );
    assert!(
        prepared
            .map
            .units()
            .iter()
            .any(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
    );

    // Every EmitShard unit receives far fewer rows than the 50% (1,200-row) duplicate spike.
    let emit_shards: Vec<u32> = prepared
        .map
        .units()
        .iter()
        .filter_map(|u| match u.kind {
            UnitKind::EmitShard { .. } => Some(u.id),
            _ => None,
        })
        .collect();
    assert!(emit_shards.len() >= 8);
    let max_unit_bytes = emit_shards
        .iter()
        .map(|&uid| {
            prepared
                .store
                .shard_rows_for(&prepared.map, uid)
                .iter()
                .map(Bytes::len)
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0);
    let total_bytes: usize = prepared.store.scatter_rows.values().map(Bytes::len).sum();
    assert!(
        max_unit_bytes * 4 < total_bytes,
        "expected salted two-stage sharding to break 50% duplicate pileup: max={max_unit_bytes}, total={total_bytes}"
    );

    let grant = job0.claim(&prepared.map).await.unwrap();
    let receipts = engine
        .run_units(
            &mut prepared,
            &grant,
            Faults {
                duplicate: true,
                interrupt: true,
            },
        )
        .await
        .unwrap();
    let index = job0.publish(receipts).await.unwrap();
    assert_verified(&index, Some(n)).await;

    // Spot-check search on both the duplicate spike and a distinct vector.
    let dup_hits = index
        .search(SearchRequest::new(vec![0.0_f32; dim], 10).unwrap())
        .await
        .unwrap();
    assert_eq!(dup_hits.hits.len(), 10);
    assert!(dup_hits.hits.iter().all(|h| h.distance() == 0.0));
    let spread_target = &records[(n - 1) as usize];
    let spread_hits = index
        .search(SearchRequest::new(spread_target.vector().to_vec(), 5).unwrap())
        .await
        .unwrap();
    assert_eq!(spread_hits.hits[0].id(), spread_target.id());
    rt0.shutdown().await.unwrap();
    rt1.shutdown().await.unwrap();

    // 2. Multi-tree mixed (`TwoStage` heavy tree + `LightPool`).
    let cfg_multi = IndexConfig::new(4, Metric::Cosine)
        .unwrap()
        .with_leaf_partition_entries(2, 8)
        .unwrap()
        .with_internal_partition_entries(2, 8)
        .unwrap()
        .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap();
    let mut multi_recs = Vec::new();
    for i in 0..800_u64 {
        let v = vec![
            ((i % 31) as f32) + 0.1,
            ((i / 31) as f32) + 0.2,
            ((i % 7) as f32) + 0.3,
            1.0,
        ];
        multi_recs.push(
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                v,
                vec![Value::string("heavy_t").unwrap()],
            )
            .unwrap(),
        );
    }
    for i in 0..100_u64 {
        let t = format!("light_{:03}", i % 25);
        multi_recs.push(
            Record::new(
                Bytes::copy_from_slice(&(10_000 + i).to_be_bytes()),
                vec![1.0, (i % 5) as f32 + 0.1, 0.2, 0.3],
                vec![Value::string(t).unwrap()],
            )
            .unwrap(),
        );
    }
    let multi_mem = MemoryBackend::new();
    let mrt = runtime(multi_mem);
    let mjob = mrt
        .start_bulk_build("multi-2stage", cfg_multi)
        .await
        .unwrap();
    let m_engine = Engine {
        workers: vec![mjob.clone()],
        records: Arc::new(multi_recs.clone()),
        build_options: construction_options(),
        options: vec![
            BulkWorkerOptions::new()
                .with_parallelism(2)
                .unwrap()
                .with_memory_bytes(16 << 20)
                .unwrap(),
        ],
    };
    let m_stage0a: Vec<Record> = multi_recs.iter().step_by(2).cloned().collect();
    let (m_coarse, mut m_prep) = m_engine
        .prepare_two_stage(&m_stage0a, Some(3_000_000))
        .await
        .unwrap();
    assert!(
        m_coarse.plan_buckets() >= 2,
        "expected multi-bucket Stage 0b plan for heavy tenant, got {}",
        m_coarse.plan_buckets()
    );
    let m_grant = mjob.claim(&m_prep.map).await.unwrap();
    let m_receipts = m_engine
        .run_units(&mut m_prep, &m_grant, Faults::default())
        .await
        .unwrap();
    let m_index = mjob.publish(m_receipts).await.unwrap();
    assert_verified(&m_index, Some(multi_recs.len() as u64)).await;
    mrt.shutdown().await.unwrap();
}
