//! Reference external-engine driver for the source-agnostic Bulk Build stage primitives.
//!
//! Simulates an engine whose stateless map/reduce workers execute all four pure stages
//! synchronously over serialized [`BuildSpec`] bytes (zero `Runtime` or backend dependency),
//! shuffle plain concatenable `ScatterRows` and `ShardLocations` bytes plus compact
//! [`ShardUpper`] frames, and run Build Units on separate backend-connected `Runtime`
//! workers exchanging only serialized tokens and grants. [`Faults`] injects speculative
//! duplicates and interrupted (cancelled, then retried) units.
#![allow(
    dead_code,
    reason = "each suite drives a different subset of the engine"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildOptions, BulkWorkerOptions, ErrorKind, OperationOptions, Record, Result,
};
use ktann::bulk::{
    BuildPlan, BuildSpec, CoarsePlan, PlanBucket, ScatterSummary, ShardMap, ShardUpper, UnitKind,
    UnitReceipt, WriterGrant,
};
use ktann::storage::backend::Backend;
use tokio::task::JoinSet;

/// Uniform unit output returned by [`Engine::run_unit`] across `emit_shard`, `emit_tree_top`,
/// and `emit_records`.
#[derive(Debug)]
pub struct DriverUnitOutput {
    pub receipt: UnitReceipt,
    pub locations: Vec<(u32, Bytes)>,
    pub upper: Option<ShardUpper>,
}

/// Engine-side shuffle store: plain concatenable row/location buffers plus compact
/// `ShardUpper` and `ScatterSummary` frames.
#[derive(Default)]
pub struct Store {
    /// Concatenated plain `ScatterRows` bytes keyed by `source_shard`.
    pub scatter_rows: BTreeMap<u32, Bytes>,
    /// Plain `ShardLocations` bytes keyed by `(dst_shard, bucket)`.
    pub shard_locations: BTreeMap<(u32, u32), Bytes>,
    /// Serialized [`ShardUpper`] frames keyed by `(tree, dst_shard)`.
    pub shard_uppers: BTreeMap<(u32, u32), Bytes>,
    scatter_summaries: Vec<Bytes>,
}

impl Store {
    /// Records one `EmitShard` unit's derived location slices and optional `ShardUpper`.
    pub fn put_shard_output(&mut self, shard: u32, out: &DriverUnitOutput) {
        for (bucket, bytes) in &out.locations {
            if let Some(prev) = self.shard_locations.insert((shard, *bucket), bytes.clone()) {
                assert_eq!(
                    prev, *bytes,
                    "nondeterministic ShardLocations ({shard}, {bucket})"
                );
            }
        }
        if let Some(upper) = &out.upper {
            let bytes = upper.to_bytes();
            let key = (upper.tree(), upper.shard());
            if let Some(prev) = self.shard_uppers.insert(key, bytes.clone()) {
                assert_eq!(prev, bytes, "nondeterministic ShardUpper {key:?}");
            }
        }
    }

    /// Returns plain row chunks routed to Wave 0 `EmitShard` `unit`.
    pub fn shard_rows_for(&self, map: &ShardMap, unit: u32) -> Vec<Bytes> {
        self.scatter_rows
            .iter()
            .filter(|&(&src_shard, _)| map.shard_unit(src_shard) == Some(unit))
            .map(|(_, bytes)| Bytes::copy_from_slice(bytes))
            .collect()
    }

    /// Returns [`ShardUpper`] inputs routed to Wave 1 `EmitTreeTop` `unit`.
    pub fn uppers_for(&self, map: &ShardMap, unit: u32) -> Vec<ShardUpper> {
        self.shard_uppers
            .iter()
            .filter(|&(&(tree, _), _)| map.tree_top_unit(tree) == Some(unit))
            .map(|(_, bytes)| ShardUpper::from_bytes(Bytes::copy_from_slice(bytes)).unwrap())
            .collect()
    }

    /// Returns concatenated plain location bytes routed to Wave 1 `EmitRecords` `unit`.
    pub fn locations_for(&self, map: &ShardMap, unit: u32) -> Vec<Bytes> {
        let mut concat = Vec::new();
        for (&(_, bucket), bytes) in &self.shard_locations {
            if map.records_unit(bucket) == Some(unit) {
                concat.extend_from_slice(bytes);
            }
        }
        if concat.is_empty() {
            Vec::new()
        } else {
            vec![Bytes::from(concat)]
        }
    }
}

fn ship_summary(bytes: &Bytes) -> ScatterSummary {
    ScatterSummary::from_bytes(Bytes::copy_from_slice(bytes)).unwrap()
}

/// Barrier tokens and shuffle store after the pure stages (`Plan -> Scatter -> ShardMap`).
pub struct Prepared {
    pub spec: BuildSpec,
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

    /// Tree-reduces scatter summaries pairwise on stateless workers using only serialized
    /// [`BuildSpec`] and [`BuildPlan`] bytes.
    fn reduce(
        spec_bytes: &[u8],
        plan_bytes: &Bytes,
        mut parts: Vec<Bytes>,
    ) -> Result<ScatterSummary> {
        while parts.len() > 1 {
            let mut next = Vec::new();
            for pair in parts.chunks(2) {
                if pair.len() == 1 {
                    next.push(pair[0].clone());
                    continue;
                }
                let spec = BuildSpec::from_bytes(spec_bytes)?;
                let plan = BuildPlan::from_bytes(Bytes::copy_from_slice(plan_bytes))?;
                let summaries: Vec<ScatterSummary> = pair.iter().map(ship_summary).collect();
                let merged = spec.merge_summaries(&plan, &summaries)?;
                next.push(merged.to_bytes());
            }
            parts = next;
        }
        Ok(ship_summary(&parts[0]))
    }

    /// Runs Plan, Scatter, and Shard Map on stateless workers using the full dataset as sample
    /// (`estimated_items = None`, exercising unknown-`N` threshold sampling parity).
    pub async fn prepare(&self) -> Result<Prepared> {
        self.prepare_with_sample_and_estimate(&self.records, None)
            .await
    }

    /// Runs Plan (from `sample`, scaled by `self.records.len()`), Scatter (over all
    /// `self.records`), and Shard Map on stateless workers.
    pub async fn prepare_with_sample(&self, sample: &[Record]) -> Result<Prepared> {
        self.prepare_with_sample_and_estimate(sample, Some(self.records.len() as u64))
            .await
    }

    /// Runs distributed two-stage planning (`plan_coarse -> route_plan_sample ->
    /// train_plan_bucket -> finish_plan`) followed by Scatter and Shard Map on stateless
    /// workers using only serialized `BuildSpec`, `CoarsePlan`, `PlanBucket`, and `BuildPlan`
    /// bytes.
    pub async fn prepare_two_stage(
        &self,
        stage0a_sample: &[Record],
        estimated_items: Option<u64>,
    ) -> Result<(CoarsePlan, Prepared)> {
        let (driver, options) = self.worker(0);
        let spec_bytes = driver.build_spec().to_bytes()?;
        let spec = BuildSpec::from_bytes(&spec_bytes)?;
        let splits = self.scatter_units();
        let coarse = CoarsePlan::from_bytes(
            spec.plan_coarse(
                stage0a_sample.iter().cloned().map(Ok),
                estimated_items,
                splits,
                self.build_options,
                &options,
            )?
            .to_bytes(),
        )?;
        let coarse_bytes = coarse.to_bytes();

        // Stage 0b map across splits on stateless workers.
        let mut by_bucket: BTreeMap<u32, Vec<Bytes>> = BTreeMap::new();
        if coarse.plan_buckets() > 0 {
            let mut map_tasks = JoinSet::new();
            for unit in 0..splits {
                let spec_bytes = spec_bytes.clone();
                let coarse_bytes = coarse_bytes.clone();
                let batch: Vec<Result<Record>> = self
                    .split_records(unit, splits)
                    .into_iter()
                    .map(Ok)
                    .collect();
                map_tasks.spawn_blocking(move || -> Result<BTreeMap<u32, Vec<u8>>> {
                    let spec = BuildSpec::from_bytes(&spec_bytes)?;
                    let coarse = CoarsePlan::from_bytes(Bytes::copy_from_slice(&coarse_bytes))?;
                    let mut local: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
                    spec.route_plan_sample(&coarse, batch, |b, row| {
                        local.entry(b).or_default().extend_from_slice(row);
                        Ok(())
                    })?;
                    Ok(local)
                });
            }
            for joined in map_tasks.join_all().await {
                for (b, buf) in joined? {
                    by_bucket.entry(b).or_default().push(Bytes::from(buf));
                }
            }
        }

        // Stage 0b reduce per bucket on stateless workers with differing parallelism.
        let mut plan_buckets = Vec::with_capacity(coarse.plan_buckets() as usize);
        if coarse.plan_buckets() > 0 {
            let mut reduce_tasks = JoinSet::new();
            for b in 0..coarse.plan_buckets() {
                let spec_bytes = spec_bytes.clone();
                let coarse_bytes = coarse_bytes.clone();
                let chunks = by_bucket.remove(&b).unwrap_or_default();
                let opts = self.worker(b as usize).1;
                reduce_tasks.spawn_blocking(move || -> Result<Bytes> {
                    let spec = BuildSpec::from_bytes(&spec_bytes)?;
                    let coarse = CoarsePlan::from_bytes(Bytes::copy_from_slice(&coarse_bytes))?;
                    let pb =
                        spec.train_plan_bucket(&coarse, b, chunks.into_iter().map(Ok), &opts)?;
                    Ok(pb.to_bytes())
                });
            }
            for joined in reduce_tasks.join_all().await {
                let bytes = joined?;
                plan_buckets.push(PlanBucket::from_bytes(Bytes::copy_from_slice(&bytes))?);
            }
        }

        // Stage 0c driver assembly.
        let plan = BuildPlan::from_bytes(spec.finish_plan(&coarse, &plan_buckets)?.to_bytes())?;
        let prepared = self
            .scatter_and_map_with_plan(spec_bytes, spec, splits, plan)
            .await?;
        Ok((coarse, prepared))
    }

    async fn prepare_with_sample_and_estimate(
        &self,
        sample: &[Record],
        estimated_items: Option<u64>,
    ) -> Result<Prepared> {
        let (driver, options) = self.worker(0);
        // Pure stages run exclusively through serialized `BuildSpec` bytes with zero Runtime.
        let spec_bytes = driver.build_spec().to_bytes()?;
        let spec = BuildSpec::from_bytes(&spec_bytes)?;
        let splits = self.scatter_units();
        let plan = spec.plan_from_sample(
            sample.iter().cloned().map(Ok),
            estimated_items,
            splits,
            self.build_options,
            &options,
        )?;
        let plan = BuildPlan::from_bytes(Bytes::copy_from_slice(&plan.to_bytes()))?;
        self.scatter_and_map_with_plan(spec_bytes, spec, splits, plan)
            .await
    }

    async fn scatter_and_map_with_plan(
        &self,
        spec_bytes: Bytes,
        spec: BuildSpec,
        splits: u32,
        plan: BuildPlan,
    ) -> Result<Prepared> {
        let plan_bytes = plan.to_bytes();
        let mut store = Store::default();

        let mut tasks = JoinSet::new();
        for unit in 0..plan.scatter_units() {
            let spec_bytes = spec_bytes.clone();
            let plan_bytes = plan_bytes.clone();
            let batch: Vec<Result<Record>> = self
                .split_records(unit, splits)
                .into_iter()
                .map(Ok)
                .collect();
            tasks.spawn_blocking(
                move || -> Result<(ScatterSummary, BTreeMap<u32, Vec<u8>>)> {
                    let spec = BuildSpec::from_bytes(&spec_bytes)?;
                    let plan = BuildPlan::from_bytes(Bytes::copy_from_slice(&plan_bytes))?;
                    let mut by_shard: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
                    let summary = spec.scatter_records(&plan, unit, batch, |shard, row| {
                        by_shard.entry(shard).or_default().extend_from_slice(row);
                        Ok(())
                    })?;
                    Ok((summary, by_shard))
                },
            );
        }
        let mut merged_rows: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        for joined in tasks.join_all().await {
            let (summary, by_shard) = joined?;
            store.scatter_summaries.push(summary.to_bytes());
            for (shard, buf) in by_shard {
                merged_rows
                    .entry(shard)
                    .or_default()
                    .extend_from_slice(&buf);
            }
        }
        for (shard, buf) in merged_rows {
            store.scatter_rows.insert(shard, Bytes::from(buf));
        }

        let summaries = std::mem::take(&mut store.scatter_summaries);
        let summary = if summaries.is_empty() {
            Vec::new()
        } else {
            vec![Self::reduce(&spec_bytes, &plan_bytes, summaries)?]
        };
        let map = spec.shard_map(&plan, &summary)?;
        let map = ShardMap::from_bytes(Bytes::copy_from_slice(&map.to_bytes()))?;
        Ok(Prepared {
            spec,
            plan,
            map,
            store,
        })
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
        let map = ShardMap::from_bytes(Bytes::copy_from_slice(&p.map.to_bytes())).unwrap();
        let spec = map.units()[unit as usize];
        let mut out = match spec.kind {
            UnitKind::EmitShard { .. } => {
                let rows = p.store.shard_rows_for(&map, unit);
                let out = job
                    .emit_shard(&grant, &map, unit, rows.into_iter().map(Ok), &options)
                    .await?;
                DriverUnitOutput {
                    receipt: out.receipt,
                    locations: out.locations,
                    upper: out.upper,
                }
            }
            UnitKind::EmitTreeTop { .. } => {
                let uppers = p.store.uppers_for(&map, unit);
                let receipt = job
                    .emit_tree_top(&grant, &map, unit, uppers, &options)
                    .await?;
                DriverUnitOutput {
                    receipt,
                    locations: Vec::new(),
                    upper: None,
                }
            }
            UnitKind::EmitRecords { bucket } => {
                let locs = p.store.locations_for(&map, unit);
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
                        locs.into_iter().map(Ok),
                        bucket_recs,
                        &options,
                    )
                    .await?;
                DriverUnitOutput {
                    receipt,
                    locations: Vec::new(),
                    upper: None,
                }
            }
            _ => unreachable!("unknown UnitKind"),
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
                        ShardMap::from_bytes(Bytes::copy_from_slice(&p.map.to_bytes())).unwrap();
                    let rows = matches!(spec.kind, UnitKind::EmitShard { .. })
                        .then(|| p.store.shard_rows_for(&map, spec.id));
                    let uppers = matches!(spec.kind, UnitKind::EmitTreeTop { .. })
                        .then(|| p.store.uppers_for(&map, spec.id));
                    let locs = matches!(spec.kind, UnitKind::EmitRecords { .. })
                        .then(|| p.store.locations_for(&map, spec.id));
                    let records = Arc::clone(&self.records);
                    let interrupt = faults.interrupt;
                    let spec = *spec;
                    tasks.spawn(async move {
                        // Interrupt via `OperationOptions::with_deadline` rather than
                        // `tokio::time::timeout` so `cancel_task_before_commit` joins the
                        // aborted foreground task before the retry starts; dropping a future
                        // leaves an in-flight `begin_unit_attempt` able to bump `UnitAttempt`
                        // after `run_units` returns and supersede `publish`.
                        let interrupted_job = || {
                            job.with_operation(
                                OperationOptions::default()
                                    .with_deadline(Instant::now() + Duration::from_millis(2)),
                            )
                        };
                        let res: Result<DriverUnitOutput> = match spec.kind {
                            UnitKind::EmitShard { .. } => {
                                let rows = rows.unwrap_or_default();
                                if interrupt {
                                    let _ = interrupted_job()
                                        .emit_shard(
                                            &grant,
                                            &map,
                                            spec.id,
                                            rows.iter().cloned().map(Ok).collect::<Vec<_>>(),
                                            &options,
                                        )
                                        .await;
                                }
                                job.emit_shard(
                                    &grant,
                                    &map,
                                    spec.id,
                                    rows.into_iter().map(Ok),
                                    &options,
                                )
                                .await
                                .map(|out| DriverUnitOutput {
                                    receipt: out.receipt,
                                    locations: out.locations,
                                    upper: out.upper,
                                })
                            }
                            UnitKind::EmitTreeTop { .. } => {
                                let uppers = uppers.unwrap_or_default();
                                if interrupt {
                                    let _ = interrupted_job()
                                        .emit_tree_top(
                                            &grant,
                                            &map,
                                            spec.id,
                                            uppers.clone(),
                                            &options,
                                        )
                                        .await;
                                }
                                job.emit_tree_top(&grant, &map, spec.id, uppers, &options)
                                    .await
                                    .map(|receipt| DriverUnitOutput {
                                        receipt,
                                        locations: Vec::new(),
                                        upper: None,
                                    })
                            }
                            UnitKind::EmitRecords { bucket } => {
                                let locs = locs.unwrap_or_default();
                                let bucket_recs = Self::bucket_records(&records, &map, bucket);
                                if interrupt {
                                    let _ = interrupted_job()
                                        .emit_records(
                                            &grant,
                                            &map,
                                            spec.id,
                                            locs.iter().cloned().map(Ok).collect::<Vec<_>>(),
                                            bucket_recs.iter().cloned().map(Ok).collect::<Vec<_>>(),
                                            &options,
                                        )
                                        .await;
                                }
                                job.emit_records(
                                    &grant,
                                    &map,
                                    spec.id,
                                    locs.into_iter().map(Ok),
                                    bucket_recs.into_iter().map(Ok),
                                    &options,
                                )
                                .await
                                .map(|receipt| DriverUnitOutput {
                                    receipt,
                                    locations: Vec::new(),
                                    upper: None,
                                })
                            }
                            _ => unreachable!("unknown UnitKind"),
                        };
                        (spec, res)
                    });
                }
            }
            let mut succeeded = BTreeSet::new();
            for (spec, out) in tasks.join_all().await {
                match out {
                    Ok(out) => {
                        succeeded.insert(spec.id);
                        receipts.push(
                            UnitReceipt::from_bytes(&out.receipt.to_bytes().unwrap()).unwrap(),
                        );
                        if let UnitKind::EmitShard { shard } = spec.kind {
                            p.store.put_shard_output(shard, &out);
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
                    receipts.push(out.receipt.clone());
                    if let UnitKind::EmitShard { shard } = spec.kind {
                        p.store.put_shard_output(shard, &out);
                    }
                }
            }
        }
        Ok(receipts)
    }

    /// Runs the pure stages, claims an epoch, and runs every unit, stopping before
    /// publication; returns the receipts and the grant.
    pub async fn load(&self, faults: Faults) -> Result<(Prepared, WriterGrant, Vec<UnitReceipt>)> {
        let mut prepared = self.prepare().await?;
        let grant = self.workers[0].claim(&prepared.map).await?;
        let receipts = self.run_units(&mut prepared, &grant, faults).await?;
        Ok((prepared, grant, receipts))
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
