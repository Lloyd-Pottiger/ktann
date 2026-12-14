//! Reference external-engine driver for the source-agnostic Bulk Build stage primitives.
//!
//! Simulates an engine with several workers — each its own `Runtime` and job handle over one
//! shared backend — that exchange only artifact bytes, writer grants, and receipt bytes, the
//! way Spark or Ray tasks would over Parquet/S3/Iceberg splits without any POSIX snapshot
//! directory. Wave 0 (`IngestBucket`) units, pure stages, and later Build Units run
//! concurrently as tokio tasks; [`Faults`] injects speculative duplicates and interrupted
//! (cancelled, then retried) units.
#![allow(
    dead_code,
    reason = "each suite drives a different subset of the engine"
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{BulkBuildJob, BulkBuildOptions, BulkWorkerOptions, Record, Result};
use ktann::bulk::{
    ArtifactKey, BuildPlan, ShardMap, StageArtifact, UnitKind, UnitReceipt, WriterGrant,
};
use ktann::storage::backend::Backend;
use tokio::task::JoinSet;

/// Uniform unit output returned by [`Engine::run_unit`] across `ingest_bucket` and `run_unit`.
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
            // Speculative duplicates of one bucket's summary collapse before reduction.
            ArtifactKey::ScatterSummary => {
                if !self.scatter_summaries.contains(&bytes) {
                    self.scatter_summaries.push(bytes);
                }
            }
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

/// One epoch's two writer grants: the plan-bound Wave 0 grant and the Shard-Map-bound grant
/// of every later unit.
#[derive(Clone, Copy, Debug)]
pub struct Grants {
    pub ingest: WriterGrant,
    pub emit: WriterGrant,
}

/// One epoch after Wave 0: the plan, the bound Shard Map, the object store, and the Wave 0
/// receipts (duplicates included).
pub struct Prepared {
    pub plan: BuildPlan,
    pub map: ShardMap,
    pub store: Store,
    pub ingest_receipts: Vec<UnitReceipt>,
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

    /// Extracts and sorts all records belonging to Record-ID `bucket` (simulating an
    /// engine's native SortShuffle partitioned by `BuildPlan::id_bucket`).
    pub fn bucket_records(records: &[Record], plan: &BuildPlan, bucket: u32) -> Vec<Record> {
        let mut out: Vec<Record> = records
            .iter()
            .filter(|r| plan.id_bucket(r.id()) == bucket)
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

    /// Builds the Build Plan from the full dataset as its sample (pure).
    pub async fn plan(&self) -> Result<BuildPlan> {
        let (driver, options) = self.worker(0);
        let sample: Vec<Result<Record>> = self.records.iter().cloned().map(Ok).collect();
        let plan = driver
            .plan_from_sample(sample, self.build_options, &options)
            .await?;
        // Workers receive the plan as bytes.
        Ok(BuildPlan::from_artifact(ship(plan.to_artifact().as_bytes())).unwrap())
    }

    /// Runs one `IngestBucket` attempt of `bucket` on worker `w`.
    async fn ingest_attempt(
        job: &BulkBuildJob<B>,
        options: &BulkWorkerOptions,
        records: &[Record],
        plan: &BuildPlan,
        grant: &WriterGrant,
        bucket: u32,
    ) -> Result<DriverUnitOutput> {
        let recs: Vec<Result<Record>> = Self::bucket_records(records, plan, bucket)
            .into_iter()
            .map(Ok)
            .collect();
        let out = job
            .ingest_bucket(grant, plan, bucket, recs, options)
            .await?;
        Ok(DriverUnitOutput {
            receipt: out.receipt,
            artifacts: out.artifacts,
        })
    }

    /// Runs Wave 0 under the plan-bound `ingest` grant, derives and binds the Shard Map, and
    /// returns the epoch's state and grants.
    pub async fn ingest_with(
        &self,
        plan: BuildPlan,
        ingest: WriterGrant,
        faults: Faults,
    ) -> Result<(Prepared, Grants)> {
        let mut tasks = JoinSet::new();
        for bucket in 0..plan.id_buckets() {
            let attempts = if faults.duplicate { 2 } else { 1 };
            for attempt in 0..attempts {
                let (job, options) = self.worker(bucket as usize + attempt);
                let (plan, records) = (plan.clone(), Arc::clone(&self.records));
                let grant = WriterGrant::from_bytes(&ingest.to_bytes()).unwrap();
                let interrupt = faults.interrupt;
                tasks.spawn(async move {
                    if interrupt {
                        let _ = tokio::time::timeout(
                            Duration::from_millis(2),
                            Self::ingest_attempt(&job, &options, &records, &plan, &grant, bucket),
                        )
                        .await;
                    }
                    Self::ingest_attempt(&job, &options, &records, &plan, &grant, bucket).await
                });
            }
        }
        let mut store = Store::default();
        let mut ingest_receipts = Vec::new();
        for out in tasks.join_all().await {
            let out = out?;
            ingest_receipts
                .push(UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap());
            for artifact in out.artifacts {
                store.put(ship(artifact.as_bytes()));
            }
        }
        let summaries = std::mem::take(&mut store.scatter_summaries);
        let summary = if summaries.is_empty() {
            Vec::new()
        } else {
            vec![self.reduce(&plan, summaries).await?]
        };
        let (driver, _) = self.worker(0);
        let map = driver.shard_map(&plan, summary).await?;
        let map = ShardMap::from_artifact(ship(map.to_artifact().as_bytes())).unwrap();
        let emit = driver.bind_shard_map(&ingest, &map).await?;
        let grants = Grants { ingest, emit };
        Ok((
            Prepared {
                plan,
                map,
                store,
                ingest_receipts,
            },
            grants,
        ))
    }

    /// Claims a new epoch for `plan` and runs [`Self::ingest_with`].
    pub async fn ingest(&self, plan: BuildPlan, faults: Faults) -> Result<(Prepared, Grants)> {
        let ingest = self.workers[0].claim(&plan).await?;
        self.ingest_with(plan, ingest, faults).await
    }

    /// Plans, claims an epoch, runs Wave 0, and binds the Shard Map.
    pub async fn prepare(&self) -> Result<(Prepared, Grants)> {
        let plan = self.plan().await?;
        self.ingest(plan, Faults::default()).await
    }

    /// Inputs of `unit`: every stored artifact the Shard Map routes to it.
    pub fn inputs(p: &Prepared, unit: u32) -> Vec<StageArtifact> {
        p.store.select(|k| p.map.consumers(k).contains(&unit))
    }

    /// Runs one unit on worker `w`, shipping the grant and receipt as bytes.
    pub async fn run_unit(
        &self,
        p: &Prepared,
        grants: &Grants,
        unit: u32,
        w: usize,
    ) -> Result<DriverUnitOutput> {
        let (job, options) = self.worker(w);
        let spec = p.map.units()[unit as usize];
        let mut out = match spec.kind {
            UnitKind::IngestBucket { bucket } => {
                let grant = WriterGrant::from_bytes(&grants.ingest.to_bytes()).unwrap();
                Self::ingest_attempt(&job, &options, &self.records, &p.plan, &grant, bucket).await?
            }
            _ => {
                let grant = WriterGrant::from_bytes(&grants.emit.to_bytes()).unwrap();
                let out = job
                    .run_unit(&grant, &p.map, unit, Self::inputs(p, unit), &options)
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

    /// Runs every `EmitShard` and `EmitTreeTop` unit wave by wave (`1..=2`), returning all
    /// receipts the engine collected (duplicates included).
    pub async fn run_units(
        &self,
        p: &mut Prepared,
        grants: &Grants,
        faults: Faults,
    ) -> Result<Vec<UnitReceipt>> {
        let mut receipts = Vec::new();
        for wave in 1..=2_u8 {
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
                    let (grant, map) = (grants.emit, p.map.clone());
                    let inputs = Self::inputs(p, spec.id);
                    let interrupt = faults.interrupt;
                    let spec = *spec;
                    tasks.spawn(async move {
                        if interrupt {
                            let _ = tokio::time::timeout(
                                Duration::from_millis(2),
                                job.run_unit(&grant, &map, spec.id, inputs.clone(), &options),
                            )
                            .await;
                        }
                        job.run_unit(&grant, &map, spec.id, inputs, &options).await
                    });
                }
            }
            for out in tasks.join_all().await {
                let out = out?;
                receipts.push(UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap());
                for artifact in out.artifacts {
                    p.store.put(ship(artifact.as_bytes()));
                }
            }
        }
        Ok(receipts)
    }

    /// Plans, claims an epoch, and runs every unit, stopping before publication; returns the
    /// epoch, its grants, and every receipt (Wave 0 included).
    pub async fn load(&self, faults: Faults) -> Result<(Prepared, Grants, Vec<UnitReceipt>)> {
        let plan = self.plan().await?;
        let (mut prepared, grants) = self.ingest(plan, faults).await?;
        let mut receipts = prepared.ingest_receipts.clone();
        receipts.extend(self.run_units(&mut prepared, &grants, faults).await?);
        Ok((prepared, grants, receipts))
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
