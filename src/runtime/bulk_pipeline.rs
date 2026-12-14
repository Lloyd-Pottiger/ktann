//! The local Bulk Build driver: the stage primitives run in one process over a
//! caller-provided re-iterable record source and unified [`ShuffleStore`].
//!
//! It samples the source in Pass 1 to build `ShardPlan`, selects `InMemory` or 2-level
//! `Spilled` mode from exact plan sizes and sampled record footprints, claims an epoch bound
//! to the plan, buckets Pass 2 by Record ID into [`ShuffleStore`]'s `rec` shuffle, runs
//! Wave 0 (`IngestBucket`: records written, duplicates rejected, rows routed into `vec`),
//! derives and binds the Shard Map, drops the planning structures, runs Wave 1 (`EmitShard`,
//! emitting `loc` and `upper`) and Wave 2 (`EmitTreeTop` and `EmitLocations`) through
//! [`super::bulk_units`], and publishes the collected receipts.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::api::{
    BulkBuildOptions, BulkBuildReport, BulkWorkerOptions, Error, ErrorKind, OperationOptions,
    PartitionKey, Record, Result,
};
use crate::bulk::sharded::{ShardLocation, ShardRows};
use crate::bulk::spill::{
    LocationShuffleBatch, MAX_LOCAL_PARTITIONS, RecordShuffleBatch, ScratchDir, ShuffleStore,
    VecShuffleBatch,
};
use crate::bulk::stage::{BuildPlan, ShardMap, ShardMapData, UnitKind};
use crate::bulk::{ShardPlan, UnitReceipt, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildRequest, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, ChunkCommitSender, IngestOutput, StageEnv, UnitContext, UnitSink,
    UnitSource, UnitTally, ingest_bucket_body, run_unit_body,
};
use super::{BulkContext, CpuAdmission, bind_shard_map, claim_epoch, corrupt, effective_budget};

/// `IngestBucket` bytes per bucket entry beyond its routed row and `4 x` its Record ID (the
/// sorted spill-frame reference and the encoded record batch).
const INGEST_ENTRY_OVERHEAD: u64 = 160;

// ============================================================================
// Resident vs. Spill Mode Selection & Concurrency Sizing
// ============================================================================

fn fits_in_memory(
    index: &IndexManifest,
    expected_items: u64,
    shard: &ShardPlan,
    plan_footprint: usize,
    build_options: BulkBuildOptions,
    options: &BulkWorkerOptions,
) -> bool {
    if expected_items == 0 {
        return true;
    }
    let effective_mem = options.memory_bytes as u64;
    let config = index.config();
    let dim = config.dimension() as u64;
    let mean_id = shard.sampled_mean_id_bytes;
    let mean_meta = shard.sampled_mean_meta_bytes;
    let mean_rec = shard.sampled_mean_record_bytes;
    let total_shards = u64::from(shard.total_shards).max(1);

    let min_leaf = u64::from(config.min_leaf_partition_entries()).max(1);
    let max_leaf = u64::from(config.max_leaf_partition_entries()).max(min_leaf);
    let avg_leaf_rows = min_leaf.saturating_add(max_leaf).div_ceil(2).max(1);
    let est_total_leaves = expected_items.div_ceil(avg_leaf_rows).max(1);
    let shard_upper_bytes =
        est_total_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(64));

    let refine_bytes = if build_options.refinement_rounds > 0 {
        let conc_shards = (options.parallelism.clamp(1, 8) as u64).min(total_shards);
        let est_shard_rows = expected_items.div_ceil(total_shards).max(1);
        let est_shard_leaves = est_shard_rows.div_ceil(min_leaf).max(1);
        let per_shard = est_shard_rows.saturating_mul(64).saturating_add(
            est_shard_leaves.saturating_mul(dim.saturating_mul(4).saturating_add(256)),
        );
        conc_shards.saturating_mul(per_shard)
    } else {
        0
    };

    // Wave 0 (`IngestBucket`) moves bucketed raw `rec` records into rotated `vec` rows, so
    // its peak is bounded by the larger of the two plus the resident plan.
    let vec_per_row = dim
        .saturating_mul(4)
        .saturating_add(mean_meta)
        .saturating_add(mean_id)
        .saturating_add(96);
    let rec_per_row = mean_rec.saturating_add(mean_id).saturating_add(112);
    let wave0_peak = expected_items
        .saturating_mul(vec_per_row.max(rec_per_row))
        .saturating_add(plan_footprint as u64);

    // Wave 1 (`EmitShard`) holds `vec` + `loc` + `ShardUpper` + refinement scratch.
    let loc_per_row = mean_id.saturating_add(64);
    let wave1_peak = expected_items
        .saturating_mul(vec_per_row.saturating_add(loc_per_row))
        .saturating_add(shard_upper_bytes)
        .saturating_add(refine_bytes);

    wave0_peak.max(wave1_peak).saturating_add(4096) <= effective_mem
}

/// Inputs shared by the local driver's memory-bounded concurrency formulas.
#[derive(Clone, Copy)]
struct ConcurrencyLimits {
    dim: usize,
    mean_id_bytes: u64,
    mean_meta_bytes: u64,
    mean_record_bytes: u64,
    min_leaf: u32,
    refinement_rounds: u8,
    effective_mem: usize,
    parallelism: usize,
    in_memory: bool,
}

impl ConcurrencyLimits {
    /// Concurrent Wave 1 `EmitShard` units (`<= 8` so `vec` readers stay well under `64` FDs).
    fn emit_shards(self, max_shard_rows: u64, non_empty_shards: usize) -> usize {
        let cap = self.parallelism.clamp(1, 8).min(non_empty_shards.max(1));
        if self.in_memory || max_shard_rows == 0 {
            return cap;
        }
        let vec_bytes = (self.dim as u64).saturating_mul(4);
        let refine_per_row = if self.refinement_rounds > 0 {
            64_u64
        } else {
            0
        };
        let kv_per_row = ((self.dim as u64).div_ceil(8))
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96);
        let per_row = vec_bytes
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96)
            .saturating_add(refine_per_row)
            .saturating_add(kv_per_row);
        let est_leaves = max_shard_rows
            .div_ceil(u64::from(self.min_leaf).max(1))
            .max(1);
        let leaf_bytes = est_leaves.saturating_mul(vec_bytes.saturating_add(256));
        let shard_bytes = max_shard_rows
            .saturating_mul(per_row)
            .saturating_add(leaf_bytes)
            .max(1);
        usize::try_from((self.effective_mem as u64) / shard_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }

    /// Concurrent Wave 0 `IngestBucket` units sized to the largest bucket's loaded records and
    /// routed rows
    /// (`<= 8` so `rec` readers plus `vec` writers stay `<= 64` FDs).
    fn ingest_units(self, max_bucket_rows: u64) -> usize {
        let cap = self.parallelism.clamp(1, 8);
        if self.in_memory || max_bucket_rows == 0 {
            return cap;
        }
        let entry_bytes = (self.dim as u64)
            .saturating_mul(4)
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(self.mean_record_bytes)
            .saturating_add(self.mean_id_bytes.saturating_mul(4))
            .saturating_add(INGEST_ENTRY_OVERHEAD);
        let bucket_bytes = max_bucket_rows.saturating_mul(entry_bytes).max(1);
        let avail = (self.effective_mem as u64 / 2).max(1);
        usize::try_from(avail / bucket_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, cap)
    }
}

// ============================================================================
// Local Unit Adapter over `ShuffleStore`
// ============================================================================

struct LocalUnits<'a> {
    store: &'a ShuffleStore,
    manifest: &'a IndexManifest,
    vec_batch: Option<&'a VecShuffleBatch>,
    loc_batch: Option<&'a LocationShuffleBatch>,
    check: &'a (dyn Fn() -> Result<()> + Sync),
}

impl UnitSource for LocalUnits<'_> {
    fn take_shard_rows(&self, shard: u32) -> Result<ShardRows> {
        self.vec_batch
            .ok_or_else(corrupt)?
            .take_rows(self.store, shard, self.manifest, self.check)
    }

    fn take_bucket_locations(&self, bucket: u32) -> Result<Vec<ShardLocation>> {
        self.loc_batch.ok_or_else(corrupt)?.take_locations(
            self.store,
            bucket,
            self.manifest,
            self.check,
        )
    }

    fn take_shard_upper(
        &self,
        tree: u32,
        shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        self.store
            .take_shard_upper(tree, shard, self.manifest.config().dimension())
    }
}

impl UnitSink for LocalUnits<'_> {
    fn put_shard_locations(&self, _shard: u32, by_bucket: Vec<Vec<ShardLocation>>) -> Result<()> {
        self.store.put_shard_locations(by_bucket, self.check)
    }

    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()> {
        self.store.put_shard_upper(
            tree,
            shard,
            self.manifest.config().dimension(),
            entries,
            self.check,
        )
    }
}

// ============================================================================
// Pipeline Orchestration (`PipelineContext` & `EmitContext`)
// ============================================================================

struct PipelineContext<B: Backend> {
    control: OperationOptions,
    admission: CpuAdmission<B>,
    manifest: IndexManifest,
    kernel: Arc<VectorKernel>,
    store: ShuffleStore,
    hard_limits: HardLimits,
    effective_mem: usize,
    parallelism: usize,
    id_buckets: u32,
    limits: ConcurrencyLimits,
}

struct EmitContext<B: Backend> {
    ctx: Arc<PipelineContext<B>>,
    map: Arc<ShardMap>,
    heavy_trees: Arc<Vec<TreeKey>>,
}

impl<B: Backend> PipelineContext<B> {
    fn new(
        bulk: &BulkContext<'_, B>,
        manifest: &IndexManifest,
        shard: &ShardPlan,
        spill_dir: Option<&Path>,
        build_options: BulkBuildOptions,
        options: &BulkWorkerOptions,
    ) -> Result<Arc<Self>> {
        let id_buckets = shard.id_bucket_count();
        let store = match spill_dir {
            None => ShuffleStore::in_memory(
                shard.total_shards,
                id_buckets,
                manifest.config().dimension(),
            ),
            Some(dir) => ShuffleStore::spilled(
                dir.to_path_buf(),
                options.scratch_bytes,
                shard.total_shards,
                id_buckets,
            )?,
        };
        let parallelism = options.parallelism.max(1);
        let limits = ConcurrencyLimits {
            dim: manifest.config().dimension(),
            mean_id_bytes: shard.sampled_mean_id_bytes,
            mean_meta_bytes: shard.sampled_mean_meta_bytes,
            mean_record_bytes: shard.sampled_mean_record_bytes,
            min_leaf: manifest.config().min_leaf_partition_entries(),
            refinement_rounds: build_options.refinement_rounds,
            effective_mem: options.memory_bytes,
            parallelism,
            in_memory: store.is_in_memory(),
        };
        Ok(Arc::new(Self {
            control: bulk.options().clone(),
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            kernel: manifest.vector_kernel_arc()?,
            store,
            hard_limits: bulk.backend().hard_limits(),
            effective_mem: options.memory_bytes,
            parallelism,
            id_buckets,
            limits,
        }))
    }

    async fn spawn_cpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        crate::runtime::check_control(&self.control)?;
        crate::runtime::compute::controlled_compute(
            self.control.clone(),
            self.admission.clone(),
            work,
        )
        .await
    }

    /// Pass 2 and Wave 0: buckets `source()` by Record ID into `store.rec`, then runs every
    /// `IngestBucket` unit over uniform resident or spill batches through one commit pipeline,
    /// appending routed rows to `store.vec`. Returns the receipts, per-source-shard row
    /// counts, and per-bucket record counts.
    async fn run_ingest_stage<F, I>(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        plan: Arc<BuildPlan>,
        shard: Arc<ShardPlan>,
        source: Arc<F>,
        expected_items: u64,
    ) -> Result<(Vec<UnitReceipt>, Vec<u64>, Vec<u64>)>
    where
        F: Fn() -> I + Send + Sync + 'static,
        I: Iterator<Item = Result<Record>>,
    {
        let total_shards = shard.total_shards as usize;
        let (ctx_c, plan_c) = (Arc::clone(self), Arc::clone(&plan));
        let bucket_rows = self
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                ctx_c
                    .store
                    .scatter_records_by_bucket(&ctx_c.manifest, &plan_c, source(), &check)
            })
            .await?;
        if bucket_rows.iter().sum::<u64>() != expected_items {
            return Err(Error::invalid_argument());
        }
        let max_bucket_rows = bucket_rows.iter().copied().max().unwrap_or(0);
        let conc = self.limits.ingest_units(max_bucket_rows);
        let memory_share = (self.effective_mem / conc).max(1);

        let ctx_c = Arc::clone(self);
        let cursor = Arc::new(Mutex::new(
            self.spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                ctx_c.store.open_record_batches(ctx_c.id_buckets, &check)
            })
            .await?,
        ));
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let mut outputs: Vec<(u32, IngestOutput)> = Vec::new();
        let body: Result<()> = async {
            loop {
                let (cursor_c, ctx_c) = (Arc::clone(&cursor), Arc::clone(self));
                let batch = self
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        lock_mutex(&cursor_c).next_batch(&ctx_c.store, &check)
                    })
                    .await?;
                let Some(batch) = batch else {
                    break;
                };
                let buckets: Vec<u32> = batch.range().collect();
                let done = self
                    .run_ingest_batch(
                        Arc::new(buckets),
                        Arc::new(batch),
                        Arc::clone(&shard),
                        conc,
                        memory_share,
                        &sender,
                    )
                    .await?;
                outputs.extend(done);
            }
            Ok(())
        }
        .await;
        drop(sender);
        pipeline.finish(body).await?;
        let ctx_c = Arc::clone(self);
        self.spawn_cpu(move |_| ctx_c.store.finish_scatter())
            .await?;

        let mut shard_rows = vec![0_u64; total_shards];
        let mut bucket_ids = vec![0_u64; self.id_buckets as usize];
        let mut receipts = Vec::with_capacity(outputs.len());
        for (bucket, output) in outputs {
            for (acc, n) in shard_rows.iter_mut().zip(&output.shard_rows) {
                *acc = acc.checked_add(*n).ok_or_else(corrupt)?;
            }
            *bucket_ids.get_mut(bucket as usize).ok_or_else(corrupt)? = output.tally.records;
            receipts.push(output.tally.into_receipt(env.fence, bucket));
        }
        Ok((receipts, shard_rows, bucket_ids))
    }

    /// Runs the `IngestBucket` units of one `rec` batch with bounded concurrency.
    async fn run_ingest_batch(
        self: &Arc<Self>,
        buckets: Arc<Vec<u32>>,
        batch: Arc<RecordShuffleBatch>,
        shard: Arc<ShardPlan>,
        concurrency: usize,
        memory_share: usize,
        sender: &ChunkCommitSender,
    ) -> Result<Vec<(u32, IngestOutput)>> {
        let ctx = Arc::clone(self);
        let sender = sender.clone();
        drive_local_stage(&self.control, buckets.len() as u32, concurrency, move |i| {
            let (ctx, sender, batch, shard) = (
                Arc::clone(&ctx),
                sender.clone(),
                Arc::clone(&batch),
                Arc::clone(&shard),
            );
            let bucket = buckets[i as usize];
            async move {
                let ctx_c = Arc::clone(&ctx);
                ctx.spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let records = batch.take_records(
                        &ctx_c.store,
                        bucket,
                        ctx_c.manifest.config(),
                        &check,
                    )?;
                    let output = ingest_bucket_body(
                        &ctx_c.manifest,
                        &ctx_c.kernel,
                        &shard,
                        bucket,
                        ctx_c.hard_limits,
                        memory_share,
                        records,
                        &mut |rows| {
                            ctx_c
                                .store
                                .put_scatter_shards(&ctx_c.manifest, rows, &check)
                        },
                        &sender,
                        &check,
                    )?;
                    Ok((bucket, output))
                })
                .await
            }
        })
        .await
    }
}

impl<B: Backend> EmitContext<B> {
    /// Wave 1: builds and emits every non-empty destination Coarse Shard over uniform
    /// resident or spill `vec` batches while keeping one commit pipeline hot across batches.
    async fn run_emit_shards(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        shard_conc: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let mut shard_to_unit: HashMap<u32, u32> = HashMap::new();
        for spec in self.map.units() {
            if let UnitKind::EmitShard { shard } = spec.kind {
                shard_to_unit.insert(shard, spec.id);
            }
        }
        if shard_to_unit.is_empty() {
            return Ok(Vec::new());
        }
        let (ctx_c, map_c) = (Arc::clone(&self.ctx), Arc::clone(&self.map));
        let cursor = Arc::new(Mutex::new(
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    ctx_c.store.open_vec_batches(&map_c, &check)
                })
                .await?,
        ));
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let eff_conc = shard_conc.min(shard_to_unit.len()).max(1);
        let intra_shard_parallelism = (self.ctx.parallelism / eff_conc).max(1);
        let mut all_tallies = Vec::with_capacity(shard_to_unit.len());
        let body: Result<Vec<(u32, UnitTally)>> = async {
            loop {
                let (cursor_c, ctx_c) = (Arc::clone(&cursor), Arc::clone(&self.ctx));
                let batch = self
                    .ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        lock_mutex(&cursor_c).next_batch(&ctx_c.store, &check)
                    })
                    .await?;
                let Some(batch) = batch else {
                    break;
                };
                let batch_units: Vec<u32> = batch
                    .range()
                    .filter_map(|s| shard_to_unit.get(&s).copied())
                    .collect();
                if batch_units.is_empty() {
                    continue;
                }
                let batch = Arc::new(batch);
                let tallies = self
                    .run_unit_batch(
                        batch_units,
                        eff_conc,
                        intra_shard_parallelism,
                        &sender,
                        (Some(batch), None),
                    )
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        }
        .await;
        drop(sender);
        let outputs = pipeline.finish(body).await?;
        let ctx_c = Arc::clone(&self.ctx);
        self.ctx
            .spawn_cpu(move |_| ctx_c.store.finish_emit_shards())
            .await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Wave 2: emits `TreeManifest`, `ROOT`, and upper internal levels for every
    /// multi-shard heavy tree through one shared commit pipeline.
    async fn run_tree_tops(self: &Arc<Self>, env: &StageEnv<B>) -> Result<Vec<UnitReceipt>> {
        let ids: Vec<u32> = self
            .map
            .units()
            .iter()
            .filter(|u| matches!(u.kind, UnitKind::EmitTreeTop { .. }))
            .map(|u| u.id)
            .collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let outputs = self
            .run_unit_batch(ids, 1, self.ctx.parallelism, &sender, (None, None))
            .await;
        drop(sender);
        let outputs = pipeline.finish(outputs).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    /// Wave 2: emits every bucket's sorted `RecordLocation`s over uniform resident or spill
    /// `loc` batches through one shared commit pipeline.
    async fn run_locations(self: &Arc<Self>, env: &StageEnv<B>) -> Result<Vec<UnitReceipt>> {
        let mut bucket_to_unit: HashMap<u32, u32> = HashMap::new();
        for spec in self.map.units() {
            if let UnitKind::EmitLocations { bucket } = spec.kind {
                bucket_to_unit.insert(bucket, spec.id);
            }
        }
        if bucket_to_unit.is_empty() {
            return Ok(Vec::new());
        }
        let ctx_c = Arc::clone(&self.ctx);
        let cursor = Arc::new(Mutex::new(
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    ctx_c.store.open_location_batches(ctx_c.id_buckets, &check)
                })
                .await?,
        ));
        let (pipeline, sender) = ChunkCommitPipeline::new(env);
        let conc = self.ctx.parallelism.clamp(1, 8);
        let mut all_tallies = Vec::with_capacity(bucket_to_unit.len());
        let body: Result<Vec<(u32, UnitTally)>> = async {
            loop {
                let cursor_c = Arc::clone(&cursor);
                let batch = self
                    .ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        lock_mutex(&cursor_c).next_batch(&check)
                    })
                    .await?;
                let Some(batch) = batch else {
                    break;
                };
                let units: Vec<u32> = batch
                    .range()
                    .filter_map(|b| bucket_to_unit.get(&b).copied())
                    .collect();
                let tallies = self
                    .run_unit_batch(units, conc, 1, &sender, (None, Some(Arc::new(batch))))
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        }
        .await;
        drop(sender);
        let outputs = pipeline.finish(body).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, tally)| tally.into_receipt(env.fence, unit))
            .collect())
    }

    async fn run_unit_batch(
        self: &Arc<Self>,
        ids: Vec<u32>,
        concurrency: usize,
        unit_parallelism: usize,
        sender: &ChunkCommitSender,
        (vec_batch, loc_batch): (
            Option<Arc<VecShuffleBatch>>,
            Option<Arc<LocationShuffleBatch>>,
        ),
    ) -> Result<Vec<(u32, UnitTally)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids = Arc::new(ids);
        let emit = Arc::clone(self);
        let sender = sender.clone();
        drive_local_stage(&self.ctx.control, ids.len() as u32, concurrency, move |i| {
            let emit = Arc::clone(&emit);
            let sender = sender.clone();
            let (vec_batch, loc_batch) = (vec_batch.clone(), loc_batch.clone());
            let unit = ids[i as usize];
            async move {
                let emit_c = Arc::clone(&emit);
                emit.ctx
                    .spawn_cpu(move |ctrl| {
                        let check = || crate::runtime::check_control(ctrl);
                        let spec = emit_c.map.unit(unit)?;
                        let unit_ctx = UnitContext {
                            manifest: &emit_c.ctx.manifest,
                            kernel: &emit_c.ctx.kernel,
                            map: &emit_c.map,
                            heavy_trees: &emit_c.heavy_trees,
                            hard_limits: emit_c.ctx.hard_limits,
                            parallelism: unit_parallelism,
                        };
                        let local = LocalUnits {
                            store: &emit_c.ctx.store,
                            manifest: &emit_c.ctx.manifest,
                            vec_batch: vec_batch.as_deref(),
                            loc_batch: loc_batch.as_deref(),
                            check: &check,
                        };
                        let tally =
                            run_unit_body(&unit_ctx, spec.kind, &local, &local, &sender, &check)?;
                        Ok((unit, tally))
                    })
                    .await
            }
        })
        .await
    }
}

/// Runs the local driver over a finite, immutable, re-iterable record source through atomic
/// publication. Any spill directory is removed before returning.
pub(crate) async fn run_pipeline<B, F, I>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    request: BuildRequest,
    source: Arc<F>,
    build_options: BulkBuildOptions,
    options: &BulkWorkerOptions,
) -> Result<(IndexManifest, BulkBuildReport)>
where
    B: Backend,
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
{
    effective_budget(
        bulk.backend().admission_budget(),
        options.max_txn_mutations,
        options.max_txn_bytes,
    )?;

    let expected_items = request.expected_items();
    let plan_start = Instant::now();
    let (plan, shard) = {
        let manifest = index.clone();
        let source_c = Arc::clone(&source);
        let memory_bytes = options.memory_bytes;
        let parallelism = options.parallelism.max(1);
        bulk.compute(move |control| {
            let check = || crate::runtime::check_control(control);
            let (shard, seen) = ShardPlan::build_from_sample(
                source_c(),
                expected_items,
                &manifest,
                build_options.sample_items,
                memory_bytes,
                parallelism,
                &check,
            )?;
            if seen != expected_items {
                return Err(Error::invalid_argument());
            }
            let plan = BuildPlan::new(
                manifest.logical_index_id().get(),
                expected_items,
                build_options,
                memory_bytes as u64,
                shard,
            )?;
            let shard = plan.bind(&manifest, expected_items)?;
            Ok((Arc::new(plan), shard))
        })
        .await?
    };
    let plan_elapsed = plan_start.elapsed();
    let plan_footprint = plan.footprint_bytes(&shard);

    let resident = fits_in_memory(
        index,
        expected_items,
        &shard,
        plan_footprint,
        build_options,
        options,
    );
    let scratch = if resident {
        None
    } else {
        if shard.total_shards > MAX_LOCAL_PARTITIONS
            || shard.id_bucket_count() > MAX_LOCAL_PARTITIONS
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let root = options
            .workspace
            .clone()
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let id = index.logical_index_id();
        Some(bulk.blocking(move || ScratchDir::create(&root, id)).await?)
    };
    let spill_dir = scratch.as_ref().and_then(ScratchDir::path);

    let ctx = PipelineContext::new(bulk, index, &shard, spill_dir, build_options, options)?;
    let mut result = run_pipeline_body(
        bulk,
        ctx,
        index,
        request,
        source,
        options,
        plan,
        shard,
        plan_elapsed,
    )
    .await;
    if let Some(scratch) = scratch {
        let removed = bulk.blocking(move || scratch.remove_now()).await;
        if let (Ok(_), Err(error)) = (&result, removed) {
            result = Err(error);
        }
    }
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs the pipeline body inside the `ScratchDir` cleanup guard"
)]
async fn run_pipeline_body<B, F, I>(
    bulk: &mut BulkContext<'_, B>,
    ctx: Arc<PipelineContext<B>>,
    index: &IndexManifest,
    request: BuildRequest,
    source: Arc<F>,
    options: &BulkWorkerOptions,
    plan: Arc<BuildPlan>,
    shard: Arc<ShardPlan>,
    plan_elapsed: std::time::Duration,
) -> Result<(IndexManifest, BulkBuildReport)>
where
    B: Backend,
    F: Fn() -> I + Send + Sync + 'static,
    I: Iterator<Item = Result<Record>>,
{
    let expected_items = request.expected_items();
    let mut report = BulkBuildReport {
        in_memory_mode: ctx.store.is_in_memory(),
        rotation_seed: *index.rotation_seed(),
        plan: plan_elapsed,
        ..BulkBuildReport::default()
    };

    let fence = claim_epoch(bulk, index, request, &plan).await?;
    let env = StageEnv::new(bulk, index, fence, options)?;
    let ingest_start = Instant::now();
    let (mut receipts, rows, bucket_ids) = if expected_items == 0 {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        ctx.run_ingest_stage(
            &env,
            Arc::clone(&plan),
            Arc::clone(&shard),
            source,
            expected_items,
        )
        .await?
    };
    let map = {
        let (ctx_c, plan_c, shard_c) = (Arc::clone(&ctx), Arc::clone(&plan), Arc::clone(&shard));
        Arc::new(
            ctx.spawn_cpu(move |_| {
                ShardMapData::build(
                    &plan_c,
                    &shard_c,
                    &ctx_c.manifest,
                    &ctx_c.kernel,
                    &rows,
                    bucket_ids,
                )
            })
            .await?,
        )
    };
    // Release `BuildPlan` + `ShardPlan` before Wave 1.
    drop(plan);
    drop(shard);
    report.ingest = ingest_start.elapsed();

    let non_empty_shards = map.shard_rows().iter().filter(|&&n| n > 0).count();
    let max_shard_rows = map.shard_rows().iter().copied().max().unwrap_or(0);
    let shard_conc = ctx.limits.emit_shards(max_shard_rows, non_empty_shards);

    let fence = bind_shard_map(bulk, index, fence, &map).await?;
    let env = StageEnv::new(bulk, index, fence, options)?;
    let emit = Arc::new(EmitContext {
        ctx: Arc::clone(&ctx),
        heavy_trees: map.bind(index)?,
        map: Arc::clone(&map),
    });

    receipts.reserve(map.units().len());
    let construct_start = Instant::now();
    receipts.extend(emit.run_emit_shards(&env, shard_conc).await?);
    report.construct = construct_start.elapsed();

    let emit_start = Instant::now();
    receipts.extend(emit.run_tree_tops(&env).await?);
    receipts.extend(emit.run_locations(&env).await?);
    ctx.store.finish_units();
    report.emit = emit_start.elapsed();

    let publish_start = Instant::now();
    let (active, totals) =
        super::super::bulk_publish::publish_receipts(bulk, index, request, receipts).await?;
    report.publish = publish_start.elapsed();
    report.records = totals.records;
    report.trees = totals.trees;
    report.partitions = totals.partitions;
    report.entries = totals.entries;
    let (written, peak) = ctx.store.scratch_stats();
    report.scratch_written_bytes = written;
    report.peak_scratch_bytes = peak;
    Ok((active, report))
}

// ============================================================================
// Stage Executor
// ============================================================================

async fn drive_local_stage<T, F, Fut>(
    control: &OperationOptions,
    unit_count: u32,
    concurrency: usize,
    work: F,
) -> Result<Vec<T>>
where
    T: Send + 'static,
    F: Fn(u32) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<T>> + Send + 'static,
{
    let work = Arc::new(work);
    let next_unit = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut tasks = tokio::task::JoinSet::<Result<Vec<(u32, T)>>>::new();
    for _ in 0..concurrency.max(1).min(unit_count as usize) {
        let (counter, control, work) = (Arc::clone(&next_unit), control.clone(), Arc::clone(&work));
        tasks.spawn(async move {
            let mut local_done = Vec::new();
            loop {
                crate::runtime::check_control(&control)?;
                let u = counter.fetch_add(1, Ordering::Relaxed);
                if u >= unit_count {
                    return Ok(local_done);
                }
                local_done.push((u, work(u).await?));
            }
        });
    }
    let mut results = Vec::with_capacity(unit_count as usize);
    while let Some(res) = tasks.join_next().await {
        results.extend(res.map_err(|e| Error::with_source(ErrorKind::Other, e))??);
    }
    results.sort_unstable_by_key(|(u, _)| *u);
    Ok(results.into_iter().map(|(_, out)| out).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_stage_concurrencies_scale_with_actual_shard_bucket_and_metadata_bytes() {
        let mib = 1024 * 1024;
        let tight = ConcurrencyLimits {
            dim: 768,
            mean_id_bytes: 16,
            mean_meta_bytes: 32,
            mean_record_bytes: 768 * 4 + 64,
            min_leaf: 64,
            refinement_rounds: 4,
            effective_mem: 512 * mib,
            parallelism: 8,
            in_memory: false,
        };
        assert_eq!(tight.emit_shards(152_588, 4_096), 1);
        assert!(tight.ingest_units(600_000) <= 2);

        let ample = ConcurrencyLimits {
            effective_mem: 16 * 1024 * mib,
            ..tight
        };
        assert_eq!(ample.emit_shards(16_384, 4_096), 8);
        assert_eq!(ample.ingest_units(16_384), 8);
    }
}
