//! Reference external-engine driver for the Bulk Build stage primitives.
//!
//! Simulates an engine with several workers — each its own `Runtime` and job handle over one
//! shared backend — that exchange only artifact bytes, writer grants, and receipt bytes, the
//! way Spark or Ray tasks would. Pure stages and Build Units run concurrently as tokio tasks;
//! [`Faults`] injects speculative duplicates and interrupted (cancelled, then retried) units.
#![allow(
    dead_code,
    reason = "each suite drives a different subset of the engine"
)]

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{BulkBuildJob, BulkWorkerOptions, Result, UnitOutput};
use ktann::bulk::{
    ArtifactKey, BuildPlan, InputSnapshot, ShardMap, StageArtifact, UnitPlan, UnitReceipt,
    WriterGrant,
};
use ktann::storage::backend::Backend;
use tokio::task::JoinSet;

/// Engine-side object store: artifacts addressed by routing key, plus summaries.
#[derive(Default)]
pub struct Store {
    pub artifacts: BTreeMap<ArtifactKey, Bytes>,
    scatter_summaries: Vec<Bytes>,
    shard_summaries: Vec<Bytes>,
}

impl Store {
    /// Stores artifact bytes; a second, different value for one key is an engine bug.
    fn put(&mut self, artifact: StageArtifact) {
        let bytes = artifact.as_bytes().clone();
        match artifact.key() {
            ArtifactKey::ScatterSummary => self.scatter_summaries.push(bytes),
            ArtifactKey::ShardSummary => self.shard_summaries.push(bytes),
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

/// Barrier artifacts and the object store after the pure stages.
pub struct Prepared {
    pub plan: BuildPlan,
    pub map: ShardMap,
    pub units: UnitPlan,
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

/// A reference engine over `workers` job handles for one build.
pub struct Engine<B: Backend> {
    pub workers: Vec<BulkBuildJob<B>>,
    pub input: InputSnapshot,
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

    /// Tree-reduces summaries pairwise on workers, as an engine would before the driver.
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

    /// Runs Plan, Scatter, Shard Map, Leaves, and Unit Plan across the workers.
    pub async fn prepare(&self) -> Result<Prepared> {
        let (driver, options) = self.worker(0);
        let plan = driver.plan(&self.input, &options).await?;
        // Workers receive the plan as bytes.
        let plan = BuildPlan::from_artifact(ship(plan.to_artifact().as_bytes())).unwrap();
        let mut store = Store::default();

        let mut tasks = JoinSet::new();
        for unit in 0..plan.scatter_units() {
            let (job, _) = self.worker(unit as usize);
            let (plan, input) = (plan.clone(), self.input.clone());
            tasks.spawn(async move { job.scatter(&plan, &input, unit).await });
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

        let mut tasks = JoinSet::new();
        for (i, shard) in map.leaf_shards().enumerate() {
            let (job, options) = self.worker(i);
            let rows = store.select(|k| map.route(k) == Some(shard));
            let (plan, map) = (plan.clone(), map.clone());
            tasks.spawn(async move { job.leaves(&plan, &map, shard, rows, &options).await });
        }
        for artifacts in tasks.join_all().await {
            for artifact in artifacts? {
                store.put(artifact);
            }
        }
        let summaries = std::mem::take(&mut store.shard_summaries);
        let summary = if summaries.is_empty() {
            Vec::new()
        } else {
            vec![self.reduce(&plan, summaries).await?]
        };
        let units = driver.unit_plan(&plan, &map, summary, &options).await?;
        let units = UnitPlan::from_artifact(ship(units.to_artifact().as_bytes()))?;
        Ok(Prepared {
            plan,
            map,
            units,
            store,
        })
    }

    /// Inputs of `unit`: every stored artifact the Unit Plan routes to it.
    pub fn inputs(p: &Prepared, unit: u32) -> Vec<StageArtifact> {
        p.store.select(|k| p.units.consumers(k).contains(&unit))
    }

    /// Runs one unit on worker `w`, shipping the grant and receipt as bytes.
    pub async fn run_unit(
        &self,
        p: &Prepared,
        grant: &WriterGrant,
        unit: u32,
        w: usize,
    ) -> Result<UnitOutput> {
        let (job, options) = self.worker(w);
        let grant = WriterGrant::from_bytes(&grant.to_bytes()).unwrap();
        let mut out = job
            .run_unit(
                &grant,
                &p.units,
                unit,
                Self::inputs(p, unit),
                &self.input,
                &options,
            )
            .await?;
        out.receipt = UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap();
        Ok(out)
    }

    /// Runs every unit wave by wave, returning all receipts the engine collected
    /// (duplicates included).
    pub async fn run_units(
        &self,
        p: &mut Prepared,
        grant: &WriterGrant,
        faults: Faults,
    ) -> Result<Vec<UnitReceipt>> {
        let mut receipts = Vec::new();
        for wave in 0..=2_u8 {
            let ids: Vec<u32> = p
                .units
                .units()
                .iter()
                .filter(|u| u.wave == wave)
                .map(|u| u.id)
                .collect();
            let mut tasks = JoinSet::new();
            for (i, &unit) in ids.iter().enumerate() {
                let attempts = if faults.duplicate { 2 } else { 1 };
                for attempt in 0..attempts {
                    let (job, options) = self.worker(i + attempt);
                    let (grant, units, input) = (*grant, p.units.clone(), self.input.clone());
                    let inputs = Self::inputs(p, unit);
                    let interrupt = faults.interrupt;
                    tasks.spawn(async move {
                        if interrupt {
                            // A first attempt cancelled mid-way leaves a committed prefix.
                            let _ = tokio::time::timeout(
                                Duration::from_millis(2),
                                job.run_unit(
                                    &grant,
                                    &units,
                                    unit,
                                    inputs.clone(),
                                    &input,
                                    &options,
                                ),
                            )
                            .await;
                        }
                        job.run_unit(&grant, &units, unit, inputs, &input, &options)
                            .await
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

    /// Runs the pure stages, claims an epoch, and runs every unit, stopping before
    /// publication; returns the receipts and the grant.
    pub async fn load(&self, faults: Faults) -> Result<(Prepared, WriterGrant, Vec<UnitReceipt>)> {
        let mut prepared = self.prepare().await?;
        let grant = self.workers[0].claim(&prepared.units).await?;
        let receipts = self.run_units(&mut prepared, &grant, faults).await?;
        Ok((prepared, grant, receipts))
    }
}

/// Loads one build on a single worker, stopping before publication.
pub async fn load<B: Backend>(
    job: &BulkBuildJob<B>,
    input: &InputSnapshot,
    options: &BulkWorkerOptions,
) -> Result<Vec<UnitReceipt>> {
    let engine = Engine {
        workers: vec![job.clone()],
        input: input.clone(),
        options: vec![options.clone()],
    };
    Ok(engine.load(Faults::default()).await?.2)
}
