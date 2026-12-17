//! Reference external-engine driver for the source-agnostic Bulk Build stage primitives.
//!
//! Simulates an engine with several workers — each its own `Runtime` and job handle over one
//! shared backend — that exchange only artifact bytes, writer grants, and receipt bytes, the
//! way Spark or Ray tasks would over Parquet/S3/Iceberg splits without any POSIX snapshot
//! directory. Pure stages and Build Units run concurrently as tokio tasks; [`Faults`] injects
//! speculative duplicates and interrupted (cancelled, then retried) units.
#![allow(
    dead_code,
    reason = "each suite drives a different subset of the engine"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{BulkBuildJob, BulkBuildOptions, BulkWorkerOptions, ErrorKind, Record, Result};
use ktann::bulk::{
    ArtifactKey, BuildPlan, ShardMap, StageArtifact, UnitKind, UnitReceipt, WriterGrant,
};
use ktann::storage::backend::Backend;
use tokio::task::JoinSet;

/// Uniform unit output returned by [`Engine::run_unit`] across both `run_unit` and `emit_records`.
#[derive(Debug)]
pub struct DriverUnitOutput {
    pub receipt: UnitReceipt,
    pub artifacts: Vec<StageArtifact>,
}

/// Engine-side object store: artifacts addressed by routing key, plus scatter summaries.
#[derive(Default)]
pub struct Store {
    pub artifacts: BTreeMap<ArtifactKey, Bytes>,
    scatter_summaries: Vec<Bytes>,
}

impl Store {
    /// Stores artifact bytes; a second, different value for one key is an engine bug.
    fn put(&mut self, artifact: StageArtifact) {
        let bytes = artifact.as_bytes().clone();
        match artifact.key() {
            ArtifactKey::ScatterSummary => self.scatter_summaries.push(bytes),
            key => {
                if let Some(prev) = self.artifacts.insert(key, bytes.clone()) {
                    assert_eq!(prev, bytes, "nondeterministic artifact {key:?}");
                }
            }
        }
    }

    fn select(&self, keep: impl Fn(&ArtifactKey) -> bool) -> Vec<StageArtifact> {
        self.artifacts
            .iter()
            .filter(|(k, _)| keep(k))
            .map(|(_, b)| ship(b))
            .collect()
    }
}

/// Simulates a network hop: only bytes cross, and the receiver re-validates them.
fn ship(bytes: &Bytes) -> StageArtifact {
    StageArtifact::from_bytes(Bytes::copy_from_slice(bytes)).unwrap()
}

/// Barrier artifacts and the object store after the pure stages (`Plan -> Scatter -> ShardMap`).
pub struct Prepared {
    pub plan: BuildPlan,
    pub map: ShardMap,
    pub store: Store,
}

/// Faults injected while running Build Units.
#[derive(Clone, Copy, Default)]
pub struct Faults {
    /// Run every unit twice concurrently on different workers (speculative execution).
    pub duplicate: bool,
    /// Cancel a first attempt of every unit shortly after it starts, then retry it.
    pub interrupt: bool,
}

/// A reference engine over `workers` job handles and an in-memory record dataset.
pub struct Engine<B: Backend> {
    pub workers: Vec<BulkBuildJob<B>>,
    pub records: Arc<Vec<Record>>,
    pub build_options: BulkBuildOptions,
    /// Per-worker options, cycling over workers (parallelism may differ per worker).
    pub options: Vec<BulkWorkerOptions>,
}

impl<B: Backend> Engine<B> {
    fn worker(&self, i: usize) -> (BulkBuildJob<B>, BulkWorkerOptions) {
        (
            self.workers[i % self.workers.len()].clone(),
            self.options[i % self.options.len()].clone(),
        )
    }

    /// Number of splits this simulated engine divides `records` into during Scatter.
    fn scatter_units(&self) -> u32 {
        if self.records.is_empty() {
            0
        } else {
            (self.records.len().div_ceil(64)).clamp(1, 8) as u32
        }
    }

    fn split_records(&self, split: u32, splits: u32) -> Vec<Record> {
        let total = self.records.len();
        let chunk = total.div_ceil(splits as usize).max(1);
        let start = (split as usize * chunk).min(total);
        let end = (start + chunk).min(total);
        self.records[start..end].to_vec()
    }

    /// Extracts and sorts all records belonging to Record-ID `bucket` (simulating an
    /// engine's native SortShuffle partitioned by `ShardMap::id_bucket`).
    pub fn bucket_records(records: &[Record], map: &ShardMap, bucket: u32) -> Vec<Record> {
        let mut out: Vec<Record> = records
            .iter()
            .filter(|r| map.id_bucket(r.id()) == bucket)
            .cloned()
            .collect();
        out.sort_unstable_by(|a, b| a.id().cmp(b.id()));
        out
    }

    /// Tree-reduces scatter summaries pairwise on workers, as an engine would before the driver.
    async fn reduce(&self, plan: &BuildPlan, mut parts: Vec<Bytes>) -> Result<StageArtifact> {
        while parts.len() > 1 {
            let mut next = Vec::new();
            for (i, pair) in parts.chunks(2).enumerate() {
                if pair.len() == 1 {
                    next.push(pair[0].clone());
                    continue;
                }
                let (job, _) = self.worker(i);
                let merged = job
                    .merge_summaries(plan, pair.iter().map(ship).collect())
                    .await?;
                next.push(merged.as_bytes().clone());
            }
            parts = next;
        }
        Ok(ship(&parts[0]))
    }

    /// Runs Plan, Scatter, and Shard Map across the workers using the full dataset as sample.
    pub async fn prepare(&self) -> Result<Prepared> {
        self.prepare_with_sample(&self.records).await
    }

    /// Runs Plan (from `sample`), Scatter (over all `self.records`), and Shard Map across
    /// the workers.
    pub async fn prepare_with_sample(&self, sample: &[Record]) -> Result<Prepared> {
        let (driver, options) = self.worker(0);
        let splits = self.scatter_units();
        let sample: Vec<Result<Record>> = sample.iter().cloned().map(Ok).collect();
        let plan = driver
            .plan_from_sample(sample, splits, self.build_options, &options)
            .await?;
        // Workers receive the plan as bytes.
        let plan = BuildPlan::from_artifact(ship(plan.to_artifact().as_bytes())).unwrap();
        let mut store = Store::default();

        let mut tasks = JoinSet::new();
        for unit in 0..plan.scatter_units() {
            let (job, _) = self.worker(unit as usize);
            let plan = plan.clone();
            let batch: Vec<Result<Record>> = self
                .split_records(unit, splits)
                .into_iter()
                .map(Ok)
                .collect();
            tasks.spawn(async move { job.scatter_records(&plan, unit, batch).await });
        }
        for artifacts in tasks.join_all().await {
            for artifact in artifacts? {
                store.put(artifact);
            }
        }
        let summaries = std::mem::take(&mut store.scatter_summaries);
        let summary = if summaries.is_empty() {
            Vec::new()
        } else {
            vec![self.reduce(&plan, summaries).await?]
        };
        let map = driver.shard_map(&plan, summary).await?;
        let map = ShardMap::from_artifact(ship(map.to_artifact().as_bytes())).unwrap();
        Ok(Prepared { plan, map, store })
    }

    /// Inputs of `unit`: every stored artifact the Shard Map routes to it.
    pub fn inputs(p: &Prepared, unit: u32) -> Vec<StageArtifact> {
        p.store.select(|k| p.map.consumers(k).contains(&unit))
    }

    /// Runs one unit on worker `w`, shipping the grant, Shard Map, and receipt as bytes so
    /// worker primitives exercise cold `ShardMap::bind`.
    pub async fn run_unit(
        &self,
        p: &Prepared,
        grant: &WriterGrant,
        unit: u32,
        w: usize,
    ) -> Result<DriverUnitOutput> {
        let (job, options) = self.worker(w);
        let grant = WriterGrant::from_bytes(&grant.to_bytes()).unwrap();
        let map = ShardMap::from_artifact(ship(p.map.to_artifact().as_bytes())).unwrap();
        let spec = map.units()[unit as usize];
        let mut out = match spec.kind {
            UnitKind::EmitRecords { bucket } => {
                let bucket_recs: Vec<Result<Record>> =
                    Self::bucket_records(&self.records, &map, bucket)
                        .into_iter()
                        .map(Ok)
                        .collect();
                let receipt = job
                    .emit_records(
                        &grant,
                        &map,
                        unit,
                        Self::inputs(p, unit),
                        bucket_recs,
                        &options,
                    )
                    .await?;
                DriverUnitOutput {
                    receipt,
                    artifacts: Vec::new(),
                }
            }
            _ => {
                let out = job
                    .run_unit(&grant, &map, unit, Self::inputs(p, unit), &options)
                    .await?;
                DriverUnitOutput {
                    receipt: out.receipt,
                    artifacts: out.artifacts,
                }
            }
        };
        out.receipt = UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap();
        Ok(out)
    }

    /// Runs every unit wave by wave (`0..=1`), returning all receipts the engine collected
    /// (duplicates included).
    pub async fn run_units(
        &self,
        p: &mut Prepared,
        grant: &WriterGrant,
        faults: Faults,
    ) -> Result<Vec<UnitReceipt>> {
        let mut receipts = Vec::new();
        for wave in 0..=1_u8 {
            let specs: Vec<_> = p
                .map
                .units()
                .iter()
                .copied()
                .filter(|u| u.wave == wave)
                .collect();
            let mut tasks = JoinSet::new();
            for (i, spec) in specs.iter().enumerate() {
                let attempts = if faults.duplicate { 2 } else { 1 };
                for attempt in 0..attempts {
                    let (job, options) = self.worker(i + attempt);
                    let grant = *grant;
                    let map =
                        ShardMap::from_artifact(ship(p.map.to_artifact().as_bytes())).unwrap();
                    let inputs = Self::inputs(p, spec.id);
                    let records = Arc::clone(&self.records);
                    let interrupt = faults.interrupt;
                    let spec = *spec;
                    tasks.spawn(async move {
                        let res: Result<DriverUnitOutput> = match spec.kind {
                            UnitKind::EmitRecords { bucket } => {
                                let bucket_recs = Self::bucket_records(&records, &map, bucket);
                                if interrupt {
                                    let _ = tokio::time::timeout(
                                        Duration::from_millis(2),
                                        job.emit_records(
                                            &grant,
                                            &map,
                                            spec.id,
                                            inputs.clone(),
                                            bucket_recs.iter().cloned().map(Ok).collect::<Vec<_>>(),
                                            &options,
                                        ),
                                    )
                                    .await;
                                }
                                job.emit_records(
                                    &grant,
                                    &map,
                                    spec.id,
                                    inputs,
                                    bucket_recs.into_iter().map(Ok).collect::<Vec<_>>(),
                                    &options,
                                )
                                .await
                                .map(|receipt| DriverUnitOutput {
                                    receipt,
                                    artifacts: Vec::new(),
                                })
                            }
                            _ => {
                                if interrupt {
                                    let _ = tokio::time::timeout(
                                        Duration::from_millis(2),
                                        job.run_unit(
                                            &grant,
                                            &map,
                                            spec.id,
                                            inputs.clone(),
                                            &options,
                                        ),
                                    )
                                    .await;
                                }
                                job.run_unit(&grant, &map, spec.id, inputs, &options)
                                    .await
                                    .map(|out| DriverUnitOutput {
                                        receipt: out.receipt,
                                        artifacts: out.artifacts,
                                    })
                            }
                        };
                        (spec.id, res)
                    });
                }
            }
            let mut succeeded = BTreeSet::new();
            for (unit_id, out) in tasks.join_all().await {
                match out {
                    Ok(out) => {
                        succeeded.insert(unit_id);
                        receipts.push(
                            UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap(),
                        );
                        for artifact in out.artifacts {
                            p.store.put(ship(artifact.as_bytes()));
                        }
                    }
                    // Speculative duplicates race on `UnitAttempt(unit_id)`, so the losing
                    // copy is legitimately fenced with `BulkBuildSuperseded`.
                    Err(e) if faults.duplicate && e.kind() == ErrorKind::BulkBuildSuperseded => {}
                    Err(e) => return Err(e),
                }
            }
            for spec in &specs {
                if !succeeded.contains(&spec.id) {
                    let out = self.run_unit(p, grant, spec.id, spec.id as usize).await?;
                    receipts.push(out.receipt);
                    for artifact in out.artifacts {
                        p.store.put(ship(artifact.as_bytes()));
                    }
                }
            }
        }
        Ok(receipts)
    }

    /// Runs the pure stages, claims an epoch, and runs every unit, stopping before
    /// publication; returns the receipts and the grant.
    pub async fn load(&self, faults: Faults) -> Result<(Prepared, WriterGrant, Vec<UnitReceipt>)> {
        self.load_with_sample(&self.records, faults).await
    }

    /// Runs the pure stages (planning from `sample`), claims an epoch, and runs every unit,
    /// stopping before publication.
    pub async fn load_with_sample(
        &self,
        sample: &[Record],
        faults: Faults,
    ) -> Result<(Prepared, WriterGrant, Vec<UnitReceipt>)> {
        let mut prepared = self.prepare_with_sample(sample).await?;
        let grant = self.workers[0].claim(&prepared.map).await?;
        let receipts = self.run_units(&mut prepared, &grant, faults).await?;
        Ok((prepared, grant, receipts))
    }
}

/// Loads one build on a single worker, stopping before publication.
pub async fn load<B: Backend>(
    job: &BulkBuildJob<B>,
    records: Arc<Vec<Record>>,
    build_options: BulkBuildOptions,
    options: &BulkWorkerOptions,
) -> Result<Vec<UnitReceipt>> {
    let engine = Engine {
        workers: vec![job.clone()],
        records,
        build_options,
        options: vec![options.clone()],
    };
    Ok(engine.load(Faults::default()).await?.2)
}
