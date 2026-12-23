//! The local Bulk Build driver: the stage primitives run in one process over a
//! caller-provided re-iterable [`BulkSource`] and unified [`ShuffleStore`].
//!
//! Pass 1 builds `ShardPlan` from either a caller-supplied bounded sample
//! ([`BulkSource::sample`]) or a full scan of [`BulkSource::records`], selects `InMemory`
//! or 2-level `Spilled` mode from exact plan sizes and sampled record footprints (with
//! mid-scatter promotion to `Spilled` if a caller sample underestimated dataset size),
//! scatters Pass 2 through [`ShuffleStore`], drops the planning structures before claiming
//! an epoch, runs Wave 0 (`EmitShard`) and Wave 1 (`EmitTreeTop` + Pass 3 `EmitRecords`)
//! through [`super::units`], and publishes the collected receipts.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tokio_util::sync::CancellationToken;

use crate::api::{
    BulkBuildOptions, BulkBuildReport, BulkSource, BulkWorkerOptions, Error, ErrorKind,
    IndexConfig, OperationOptions, Record, Result, Value,
};
use crate::bulk::plan::{FootprintMode, ID_BUCKET_ENTRY_OVERHEAD, SampleFootprint};
use crate::bulk::sharded::{
    BucketLocations, CompactMeta, ShardLocation, ingest_records, verify_bucket_locations,
};
use crate::bulk::spill::{
    BucketRecords, MAX_LOCAL_PARTITIONS, ScratchDir, ShuffleStore, SpillFallback,
};
use crate::bulk::stage::{BuildPlan, ShardMap, ShardMapData, UnitKind};
use crate::bulk::{ShardPlan, UnitReceipt};
use crate::runtime::lock_mutex;
use crate::search::numeric::VectorKernel;
use crate::search::rabitq;
use crate::storage::backend::{AdmissionBudget, Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, UnitAttempt};

use super::units::{
    ChunkCommitPipeline, ChunkCommitSender, CommitSizing, SortedRecordSource, StageEnv,
    UnitChunkSender, UnitContext, emit_records_verified,
};
use super::{BulkContext, CpuAdmission, claim_epoch, effective_budget};
use crate::bulk::receipt::UnitTally;

/// Target records per streamed scatter chunk.
const SCATTER_CHUNK_ROWS: usize = 16_384;

/// Fixed in-memory bytes of one routed row's `CompactMeta` (including its record
/// fingerprint) beyond the variable-length Tree Key, Record ID, and field bytes that
/// `SampleFootprint::mean_meta_bytes` counts.
const ROW_META_BYTES: u64 = size_of::<CompactMeta>() as u64;

/// Fixed in-memory bytes of one Wave 0 `ShardLocation` (including its record fingerprint)
/// beyond its Record ID bytes.
const LOCATION_ROW_BYTES: u64 = size_of::<ShardLocation>() as u64;

/// Fixed in-memory bytes of one buffered source `Record` beyond the ID, vector, field, and
/// payload bytes that `SampleFootprint::mean_record_bytes` counts: the struct, its vector `Arc`
/// header (strong and weak counts), and its boxed `Value` slots, one per schema field.
fn record_fixed_bytes(config: &IndexConfig) -> u64 {
    (size_of::<Record>() + 2 * size_of::<usize>())
        .saturating_add(config.fields().len().saturating_mul(size_of::<Value>())) as u64
}

/// Passes `records` through; when `total_items` is `Some(limit)`, fails with
/// `InvalidArgument` on the first item beyond `limit` and ends there so a source that grew
/// past a prior pass's exact count stops at once. Callers still reject a shorter source
/// after the pass.
fn bounded_source(
    mut records: impl Iterator<Item = Result<Record>>,
    total_items: Option<u64>,
) -> impl Iterator<Item = Result<Record>> {
    let mut remaining = total_items;
    let mut exhausted = false;
    std::iter::from_fn(move || {
        if exhausted {
            return None;
        }
        match remaining {
            Some(0) => {
                exhausted = true;
                // The surplus item's own error (e.g. the source's I/O failure) wins.
                records
                    .next()
                    .map(|item| item.and_then(|_| Err(Error::invalid_argument())))
            }
            Some(n) => {
                remaining = Some(n - 1);
                records.next()
            }
            None => records.next(),
        }
    })
}

// ============================================================================
// Resident vs. Spill Mode Selection & Concurrency Sizing
// ============================================================================

/// Concurrency of one Wave 0 or Wave 1 stage: its Build Units and the lanes of the commit
/// pipeline they share, which together fit the memory budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WaveSize {
    units: usize,
    lanes: usize,
}

/// Fixed and per-record resident bytes of one resident wave, excluding its commit pipeline.
#[derive(Clone, Copy)]
struct ResidentWave {
    fixed: u64,
    per_row: u64,
}

/// Inputs shared by the local driver's mode selection and memory-bounded concurrency
/// formulas.
#[derive(Clone, Copy)]
struct ConcurrencyLimits {
    dim: usize,
    mean_id_bytes: u64,
    mean_meta_bytes: u64,
    mean_record_bytes: u64,
    /// [`record_fixed_bytes`] of the index schema.
    record_fixed_bytes: u64,
    min_leaf: u32,
    refinement_rounds: u8,
    /// Sizes each producer's streaming KV chunk buffers and the wave's commit pipeline.
    commit: CommitSizing,
    effective_mem: usize,
    parallelism: usize,
    /// Whether the build runs in `InMemory` mode; see [`Self::fits_in_memory`].
    in_memory: bool,
}

impl ConcurrencyLimits {
    /// Sizes the local driver from `footprint`, selecting `InMemory` mode when the whole
    /// build fits `options.memory_bytes`.
    #[expect(
        clippy::too_many_arguments,
        reason = "local residency sizing binds index config, shard plan, sample footprint, total items, plan footprint, build/worker options, and admission budget"
    )]
    fn new(
        config: &IndexConfig,
        shard: &ShardPlan,
        footprint: SampleFootprint,
        total_items: u64,
        plan_footprint: usize,
        build_options: BulkBuildOptions,
        options: &BulkWorkerOptions,
        budget: AdmissionBudget,
    ) -> Self {
        let mut limits = Self {
            dim: config.dimension(),
            mean_id_bytes: footprint.mean_id_bytes,
            mean_meta_bytes: footprint.mean_meta_bytes,
            mean_record_bytes: footprint.mean_record_bytes,
            record_fixed_bytes: record_fixed_bytes(config),
            min_leaf: config.min_leaf_partition_entries(),
            refinement_rounds: build_options.refinement_rounds,
            commit: CommitSizing::new(options, budget),
            effective_mem: options.memory_bytes,
            parallelism: options.parallelism.max(1),
            in_memory: false,
        };
        limits.in_memory = limits.fits_in_memory(
            total_items,
            shard.total_shards,
            config.max_leaf_partition_entries(),
            plan_footprint,
            shard.est_shard_map_footprint_bytes(),
        );
        limits
    }

    /// Lanes every wave keeps before its units or resident records claim memory: those an
    /// eighth of the budget holds.
    fn reserved_lanes(self) -> usize {
        self.commit.lanes_within(self.effective_mem as u64 / 8)
    }

    /// Splits what `fixed` bytes leave of the budget between up to `max_units` concurrent
    /// spilled units of `unit_bytes` each and their commit pipeline: units fit beside the
    /// reserved lanes, then lanes grow into what the units leave. One unit and one lane
    /// always run, even over budget.
    fn spilled_wave(self, fixed: usize, unit_bytes: u64, max_units: usize) -> WaveSize {
        let avail = self.effective_mem.saturating_sub(fixed) as u64;
        let reserved = self.commit.pipeline_bytes(self.reserved_lanes());
        let unit_bytes = unit_bytes.max(1);
        let units = usize::try_from(avail.saturating_sub(reserved) / unit_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, max_units);
        let left = avail.saturating_sub(unit_bytes.saturating_mul(units as u64));
        WaveSize {
            units,
            lanes: self.commit.lanes_within(left),
        }
    }

    /// Bytes the rows of resident Wave 0 and the records of resident Wave 1 may fill beside
    /// `fixed` bytes and the reserved lanes.
    ///
    /// Wave 0 keeps its rows until a shard is emitted, so the whole pipeline adds to them,
    /// while Wave 1 frees each record as it encodes it, so only the staged copies do. Either
    /// way the pipeline never holds more copies of a wave's KVs than that, each about the
    /// size of the wave, which bounds what small builds reserve.
    fn resident_wave_bytes(self, fixed: [u64; 2]) -> [u64; 2] {
        let lanes = self.reserved_lanes();
        let [wave0, wave1] = fixed.map(|fixed| (self.effective_mem as u64).saturating_sub(fixed));
        [
            wave0
                .saturating_sub(self.commit.pipeline_bytes(lanes))
                .max(wave0 / 3),
            wave1
                .saturating_sub(self.commit.staged_bytes(lanes))
                .max(wave1 / 2),
        ]
    }

    /// Sizes both waves of a resident build of `total_items` records once its plan is
    /// dropped: lanes grow into what each wave leaves. `counted` holds the bytes Scatter
    /// measured per wave, which exceed the estimate when a caller's sample understated it.
    fn resident_sizes(
        self,
        total_items: u64,
        counted: [u64; 2],
        total_shards: u32,
        max_leaf: u32,
        map_footprint: usize,
    ) -> [WaveSize; 2] {
        let [wave0, wave1] = self.resident_waves(total_shards, max_leaf, 0, map_footprint);
        let left = |wave: ResidentWave, counted: u64| {
            let rows = wave.per_row.saturating_mul(total_items).max(counted);
            (self.effective_mem as u64).saturating_sub(wave.fixed.saturating_add(rows))
        };
        [
            self.commit.lanes_within(left(wave0, counted[0])),
            self.commit.lanes_staged_within(left(wave1, counted[1])),
        ]
        .map(|lanes| WaveSize {
            units: self.parallelism.clamp(1, 8),
            lanes,
        })
    }

    /// Whether the resident peak of Wave 0 or Wave 1 over `total_items` records fits
    /// `effective_mem`.
    fn fits_in_memory(
        self,
        total_items: u64,
        total_shards: u32,
        max_leaf: u32,
        plan_footprint: usize,
        est_map_footprint: usize,
    ) -> bool {
        total_items
            <= self.max_resident_items(total_shards, max_leaf, plan_footprint, est_map_footprint)
    }

    /// Closed-form maximum record count whose Wave 0 and Wave 1 resident peaks both fit
    /// `effective_mem`.
    fn max_resident_items(
        self,
        total_shards: u32,
        max_leaf: u32,
        plan_footprint: usize,
        est_map_footprint: usize,
    ) -> u64 {
        let waves = self.resident_waves(total_shards, max_leaf, plan_footprint, est_map_footprint);
        let bytes = self.resident_wave_bytes(waves.map(|wave| wave.fixed));
        (bytes[0] / waves[0].per_row).min(bytes[1] / waves[1].per_row)
    }

    /// Resident footprints of Wave 0 and Wave 1.
    fn resident_waves(
        self,
        total_shards: u32,
        max_leaf: u32,
        plan_footprint: usize,
        est_map_footprint: usize,
    ) -> [ResidentWave; 2] {
        let dim = self.dim as u64;
        let total_shards = u64::from(total_shards).max(1);
        let min_leaf = u64::from(self.min_leaf).max(1);
        let max_leaf = u64::from(max_leaf).max(min_leaf);
        let avg_leaf_rows = min_leaf.saturating_add(max_leaf).div_ceil(2).max(1);

        let upper_per_leaf = dim.saturating_mul(4).saturating_add(64);
        let upper_per_row = upper_per_leaf.div_ceil(avg_leaf_rows);

        let (refine_fixed, refine_per_row) = if self.refinement_rounds > 0 {
            let conc_shards = (self.parallelism.clamp(1, 8) as u64).min(total_shards);
            let refine_per_leaf = dim.saturating_mul(4).saturating_add(256);
            let fixed = conc_shards.saturating_mul(64_u64.saturating_add(refine_per_leaf));
            let per_row = conc_shards
                .saturating_mul(64)
                .div_ceil(total_shards)
                .saturating_add(
                    conc_shards
                        .saturating_mul(refine_per_leaf)
                        .div_ceil(total_shards.saturating_mul(min_leaf)),
                );
            (fixed, per_row)
        } else {
            (0, 0)
        };

        // Wave 0 holds rotated `vec` + `loc` + `ShardUpper` + refinement scratch (plus plan
        // and newly constructed `ShardMap` briefly overlapping before `plan` drops).
        let wave0_fixed = (plan_footprint as u64)
            .saturating_add(est_map_footprint as u64)
            .saturating_add(upper_per_leaf)
            .saturating_add(refine_fixed)
            .saturating_add(4096);
        let wave0_per_row = dim
            .saturating_mul(4)
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(self.mean_id_bytes)
            .saturating_add(ROW_META_BYTES + LOCATION_ROW_BYTES)
            .saturating_add(upper_per_row)
            .saturating_add(refine_per_row)
            .max(1);

        // Wave 1 runs after `vec` is freed and holds bucketed `rec` (each a buffered `Record`)
        // + `loc` + `ShardUpper` + resident `ShardMap`.
        let wave1_fixed = (est_map_footprint as u64)
            .saturating_add(upper_per_leaf)
            .saturating_add(4096);
        let wave1_per_row = self
            .mean_record_bytes
            .saturating_add(self.mean_id_bytes)
            .saturating_add(LOCATION_ROW_BYTES)
            .saturating_add(self.record_fixed_bytes)
            .saturating_add(upper_per_row)
            .max(1);

        [
            ResidentWave {
                fixed: wave0_fixed,
                per_row: wave0_per_row,
            },
            ResidentWave {
                fixed: wave1_fixed,
                per_row: wave1_per_row,
            },
        ]
    }

    /// Returns `(scatter_workers, rows_per_chunk)` bounded by `effective_mem` and `plan_footprint`.
    fn scatter_chunking(self, plan_footprint: usize) -> (usize, usize) {
        let max_conc = self
            .parallelism
            .clamp(1, if self.in_memory { 16 } else { 8 });
        // An in-flight source `Record` plus its routed row and rotated vector.
        let per_row = (self.dim as u64)
            .saturating_mul(4)
            .saturating_add(self.mean_record_bytes)
            .saturating_add(self.record_fixed_bytes)
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(ROW_META_BYTES)
            .max(1);
        let avail = (self.effective_mem.saturating_sub(plan_footprint) / 2).max(1) as u64;
        let max_in_flight_rows = usize::try_from(avail / per_row)
            .unwrap_or(usize::MAX)
            .max(1);
        let chunk_rows = (max_in_flight_rows / max_conc.saturating_mul(2).max(1))
            .clamp(256, SCATTER_CHUNK_ROWS)
            .min(max_in_flight_rows);
        let conc = (max_in_flight_rows / chunk_rows.max(1)).clamp(1, max_conc);
        (conc, chunk_rows.max(1))
    }

    /// Spilled Wave 0 `EmitShard` units (`<= 8` so `vec` readers + `loc` writers stay
    /// `<= 256` FDs) and their commit lanes.
    fn emit_shards(
        self,
        max_shard_rows: u64,
        non_empty_shards: usize,
        map_footprint: usize,
    ) -> WaveSize {
        let vec_bytes = (self.dim as u64).saturating_mul(4);
        let refine_per_row = if self.refinement_rounds > 0 {
            64_u64
        } else {
            0
        };
        let kv_per_row = (rabitq::encoded_len(self.dim).unwrap_or(self.dim.div_ceil(8)) as u64)
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(96);
        // Each row holds its routed row and, once built, its `ShardLocation`; encoded KVs
        // stream through up to four transaction-budget `ChunkBuffer`s (`0x02..=0x05`) per
        // shard instead of buffering the entire shard's encoded KVs in memory.
        let per_row = vec_bytes
            .saturating_add(self.mean_meta_bytes)
            .saturating_add(ROW_META_BYTES + LOCATION_ROW_BYTES)
            .saturating_add(refine_per_row);
        let kv_buffer_bytes = max_shard_rows
            .saturating_mul(kv_per_row)
            .min(self.commit.chunk_bytes.saturating_mul(4));
        let est_leaves = max_shard_rows
            .div_ceil(u64::from(self.min_leaf).max(1))
            .max(1);
        let leaf_bytes = est_leaves.saturating_mul(vec_bytes.saturating_add(256));
        let shard_bytes = max_shard_rows
            .saturating_mul(per_row)
            .saturating_add(leaf_bytes)
            .saturating_add(kv_buffer_bytes);
        let max_units = self.parallelism.clamp(1, 8).min(non_empty_shards.max(1));
        self.spilled_wave(map_footprint, shard_bytes, max_units)
    }

    /// Bytes the spilled record slabs of all concurrent `EmitRecords` units share.
    fn record_slab_bytes(self) -> usize {
        self.effective_mem / 4
    }

    /// Spilled Wave 1 `EmitRecords` units, sized to actual maximum ID-bucket working bytes
    /// plus each worker's streaming transaction `ChunkBuffer`, and their commit lanes.
    fn records_emit(self, max_bucket_ids: u64, map_footprint: usize) -> WaveSize {
        let entry_bytes = self
            .mean_id_bytes
            .saturating_mul(4)
            .saturating_add(ID_BUCKET_ENTRY_OVERHEAD);
        let locs_bytes = max_bucket_ids.saturating_mul(entry_bytes);
        let per_worker = locs_bytes
            .saturating_mul(2)
            .max(locs_bytes.saturating_add(self.commit.chunk_bytes));
        self.spilled_wave(
            map_footprint.saturating_add(self.record_slab_bytes()),
            per_worker,
            self.parallelism.clamp(1, 8),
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
        scratch: Option<ScratchDir>,
        spill_fallback: Option<SpillFallback>,
        limits: ConcurrencyLimits,
        options: &BulkWorkerOptions,
    ) -> Result<Arc<Self>> {
        let id_buckets = shard.id_bucket_count();
        let store = match scratch {
            None => ShuffleStore::in_memory(
                shard.total_shards,
                id_buckets,
                manifest.config().dimension(),
                spill_fallback,
            ),
            Some(scratch) => {
                let dir = scratch.path().ok_or_else(Error::corruption)?.to_path_buf();
                ShuffleStore::spilled(
                    dir,
                    Some(scratch),
                    options.scratch_bytes,
                    shard.total_shards,
                    id_buckets,
                )?
            }
        };
        Ok(Arc::new(Self {
            control: bulk.options().clone(),
            admission: bulk.cpu_admission(),
            manifest: manifest.clone(),
            kernel: manifest.vector_kernel_arc()?,
            store,
            hard_limits: bulk.backend().hard_limits(),
            id_buckets,
            limits,
        }))
    }

    fn current_limits(&self) -> ConcurrencyLimits {
        ConcurrencyLimits {
            in_memory: self.store.is_in_memory(),
            ..self.limits
        }
    }

    async fn spawn_cpu<T: Send + 'static>(
        &self,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.admission.run(&self.control, work).await
    }

    async fn spawn_cpu_with<T: Send + 'static>(
        &self,
        control: &OperationOptions,
        work: impl FnOnce(&OperationOptions) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.admission.run(control, work).await
    }

    /// Pass 2: streams `source.records()` into bounded chunks and scatters them across
    /// `scatter_conc` workers into `store.vec`, returning `(shard_rows, bucket_ids, total)`.
    async fn run_scatter_stage<S: BulkSource>(
        self: &Arc<Self>,
        source: Arc<S>,
        shard: Arc<ShardPlan>,
        exact_items: Option<u64>,
        scatter_conc: usize,
        chunk_rows: usize,
    ) -> Result<(Vec<u64>, Vec<u64>, u64)> {
        let total_shards = shard.total_shards as usize;
        let id_buckets = shard.id_bucket_count() as usize;

        fn accumulate_scatter_counts(
            shard_rows: &mut [u64],
            bucket_ids: &mut [u64],
            total: &mut u64,
            add_shards: impl IntoIterator<Item = u64>,
            add_buckets: impl IntoIterator<Item = u64>,
            add_total: u64,
        ) -> Result<()> {
            for (acc, c) in shard_rows.iter_mut().zip(add_shards) {
                *acc = acc.checked_add(c).ok_or_else(Error::corruption)?;
            }
            for (acc, c) in bucket_ids.iter_mut().zip(add_buckets) {
                *acc = acc.checked_add(c).ok_or_else(Error::corruption)?;
            }
            *total = total
                .checked_add(add_total)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            Ok(())
        }

        fn ingest_and_put_chunk<B: Backend>(
            ctx: &PipelineContext<B>,
            shard: &ShardPlan,
            chunk: Vec<Record>,
            shard_rows: &mut [u64],
            bucket_ids: &mut [u64],
            total: &mut u64,
            check: &(dyn Fn() -> Result<()> + Sync),
        ) -> Result<()> {
            let seg = ingest_records(
                chunk.into_iter().map(Ok),
                &ctx.manifest,
                &ctx.kernel,
                shard,
                ctx.hard_limits,
                check,
            )?;
            accumulate_scatter_counts(
                shard_rows,
                bucket_ids,
                total,
                seg.rows_by_shard.iter().map(|r| r.rows.len() as u64),
                seg.bucket_counts,
                seg.record_count,
            )?;
            ctx.store.put_scatter_shards(
                &ctx.manifest,
                seg.rows_by_shard,
                seg.wave1_var_bytes,
                check,
            )
        }

        if scatter_conc <= 1 {
            let ctx = Arc::clone(self);
            let res = self
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let mut shard_rows = vec![0_u64; total_shards];
                    let mut bucket_ids = vec![0_u64; id_buckets];
                    let mut total = 0_u64;
                    let mut iter = bounded_source(source.records(), exact_items);
                    loop {
                        check()?;
                        let chunk = read_record_chunk(&mut iter, chunk_rows)?;
                        if chunk.is_empty() {
                            break;
                        }
                        ingest_and_put_chunk(
                            &ctx,
                            &shard,
                            chunk,
                            &mut shard_rows,
                            &mut bucket_ids,
                            &mut total,
                            &check,
                        )?;
                    }
                    ctx.store.finish_scatter()?;
                    Ok((shard_rows, bucket_ids, total))
                })
                .await?;
            return Ok(res);
        }

        if scatter_conc > 1 {
            let source_c = Arc::clone(&source);
            let parallel_splits = self.spawn_cpu(move |_| Ok(source_c.splits())).await?;
            if let Some(splits) = parallel_splits
                && splits.len() >= 2
            {
                let shard_c = Arc::clone(&shard);
                let states = run_parallel_splits(
                    self,
                    splits,
                    exact_items,
                    scatter_conc,
                    chunk_rows,
                    move || (vec![0_u64; total_shards], vec![0_u64; id_buckets], 0_u64),
                    move |ctx, (s_rows, b_ids, tot), chunk, check| {
                        ingest_and_put_chunk(ctx, &shard_c, chunk, s_rows, b_ids, tot, check)
                    },
                )
                .await?;
                let mut shard_rows = vec![0_u64; total_shards];
                let mut bucket_ids = vec![0_u64; id_buckets];
                let mut total = 0_u64;
                for (r, b, n) in states {
                    accumulate_scatter_counts(
                        &mut shard_rows,
                        &mut bucket_ids,
                        &mut total,
                        r,
                        b,
                        n,
                    )?;
                }
                let ctx = Arc::clone(self);
                self.spawn_cpu(move |_| ctx.store.finish_scatter()).await?;
                return Ok((shard_rows, bucket_ids, total));
            }
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<Record>>(scatter_conc);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let mut workers = tokio::task::JoinSet::<Result<(Vec<u64>, Vec<u64>, u64)>>::new();
        for _ in 0..scatter_conc {
            let (ctx, shard, rx) = (Arc::clone(self), Arc::clone(&shard), Arc::clone(&rx));
            workers.spawn(async move {
                let mut state = (vec![0_u64; total_shards], vec![0_u64; id_buckets], 0_u64);
                // `let ... else` drops the receiver guard before the body runs, so workers
                // ingest concurrently instead of serializing behind the lock.
                let res: Result<()> = async {
                    loop {
                        let Some(chunk) = rx.lock().await.recv().await else {
                            return Ok(());
                        };
                        let (ctx_c, shard_c) = (Arc::clone(&ctx), Arc::clone(&shard));
                        let (mut s_rows, mut b_ids, mut tot) = std::mem::take(&mut state);
                        state = ctx
                            .spawn_cpu(move |ctrl| {
                                let check = || crate::runtime::check_control(ctrl);
                                ingest_and_put_chunk(
                                    &ctx_c,
                                    &shard_c,
                                    chunk,
                                    &mut s_rows,
                                    &mut b_ids,
                                    &mut tot,
                                    &check,
                                )?;
                                Ok((s_rows, b_ids, tot))
                            })
                            .await?;
                    }
                }
                .await;
                if res.is_err() {
                    // Fail the producer's next send so a data-dependent error stops the
                    // source read instead of surfacing only after the whole source.
                    rx.lock().await.close();
                }
                res.map(|()| state)
            });
        }

        let producer = self
            .spawn_cpu(move |ctrl| {
                let mut iter = bounded_source(source.records(), exact_items);
                loop {
                    crate::runtime::check_control(ctrl)?;
                    let chunk = read_record_chunk(&mut iter, chunk_rows)?;
                    if chunk.is_empty() {
                        return Ok(());
                    }
                    if tx.blocking_send(chunk).is_err() {
                        // A worker exited early; its error is surfaced when joining `workers`.
                        return Ok(());
                    }
                }
            })
            .await;

        let mut shard_rows = vec![0_u64; total_shards];
        let mut bucket_ids = vec![0_u64; id_buckets];
        let mut total = 0_u64;
        let mut worker_err: Option<Error> = None;
        while let Some(res) = workers.join_next().await {
            match res.map_err(|e| Error::with_source(ErrorKind::Other, e)) {
                Ok(Ok((r, b, n))) => {
                    accumulate_scatter_counts(
                        &mut shard_rows,
                        &mut bucket_ids,
                        &mut total,
                        r,
                        b,
                        n,
                    )?;
                }
                Ok(Err(e)) | Err(e) => {
                    if worker_err.is_none() {
                        worker_err = Some(e);
                    }
                }
            }
        }
        producer?;
        if let Some(err) = worker_err {
            return Err(err);
        }
        let ctx = Arc::clone(self);
        self.spawn_cpu(move |_| ctx.store.finish_scatter()).await?;
        Ok((shard_rows, bucket_ids, total))
    }
}

impl<B: Backend> EmitContext<B> {
    fn unit_context(&self, parallelism: usize) -> UnitContext<'_> {
        UnitContext {
            manifest: &self.ctx.manifest,
            kernel: &self.ctx.kernel,
            map: &self.map,
            heavy_trees: &self.heavy_trees,
            hard_limits: self.ctx.hard_limits,
            parallelism,
        }
    }

    /// Runs one wave over `lanes` commit lanes and turns its `(unit, attempt, tally)` outputs into receipts.
    async fn run_wave_pipeline<F, Fut>(
        env: &StageEnv<B>,
        lanes: usize,
        body: F,
    ) -> Result<Vec<UnitReceipt>>
    where
        F: FnOnce(ChunkCommitSender<B>) -> Fut,
        Fut: std::future::Future<Output = Result<Vec<(u32, UnitAttempt, UnitTally)>>>,
    {
        let (pipeline, sender) = ChunkCommitPipeline::new(env, lanes);
        let res = body(sender).await;
        let outputs = pipeline.finish(res).await?;
        Ok(outputs
            .into_iter()
            .map(|(unit, attempt, tally)| tally.into_receipt(env.fence, unit, attempt))
            .collect())
    }

    /// Drives a concurrent batch of Build Units through `prepare -> begin_unit_attempt -> emit`.
    async fn run_unit_wave_batch<Item, Prep, PrepareFn, EmitFn>(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        items: Vec<(u32, Item)>,
        concurrency: usize,
        sender: &ChunkCommitSender<B>,
        prepare: PrepareFn,
        emit_fn: EmitFn,
    ) -> Result<Vec<(u32, UnitAttempt, UnitTally)>>
    where
        Item: Clone + Send + Sync + 'static,
        Prep: Send + 'static,
        PrepareFn: Fn(&Self, Item, &(dyn Fn() -> Result<()> + Sync)) -> Result<Prep>
            + Send
            + Sync
            + 'static,
        EmitFn: Fn(
                &Self,
                Prep,
                &UnitChunkSender<B>,
                &(dyn Fn() -> Result<()> + Sync),
            ) -> Result<UnitTally>
            + Send
            + Sync
            + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let items = Arc::new(items);
        let prepare = Arc::new(prepare);
        let emit_fn = Arc::new(emit_fn);
        let emit = Arc::clone(self);
        let env = env.clone();
        let sender = sender.clone();
        drive_local_stage(
            &self.ctx.control,
            items.len() as u32,
            concurrency,
            move |i, stage_control| {
                let emit = Arc::clone(&emit);
                let env = env.clone();
                let sender = sender.clone();
                let prepare = Arc::clone(&prepare);
                let emit_fn = Arc::clone(&emit_fn);
                let (unit, item) = items[i as usize].clone();
                async move {
                    let emit_c = Arc::clone(&emit);
                    let sender_check = sender.clone();
                    let prepared = emit
                        .ctx
                        .spawn_cpu_with(&stage_control, move |ctrl| {
                            let check = || {
                                crate::runtime::check_control(ctrl)?;
                                sender_check.ensure_open()
                            };
                            prepare(&emit_c, item, &check)
                        })
                        .await?;
                    crate::runtime::check_control(&stage_control)?;
                    sender.ensure_open()?;
                    let attempt = env
                        .begin_unit_attempt(&emit.map, &emit.heavy_trees, unit)
                        .await?;
                    crate::runtime::check_control(&stage_control)?;
                    let unit_sender = sender.for_unit(unit, attempt);
                    let emit_c = Arc::clone(&emit);
                    let tally = emit
                        .ctx
                        .spawn_cpu_with(&stage_control, move |ctrl| {
                            let check = || crate::runtime::check_control(ctrl);
                            emit_fn(&emit_c, prepared, &unit_sender, &check)
                        })
                        .await?;
                    Ok((unit, attempt, tally))
                }
            },
        )
        .await
    }

    /// Wave 0: builds and emits every non-empty destination Coarse Shard over uniform
    /// resident or spill `vec` batches while keeping one commit pipeline hot across batches.
    async fn run_emit_shards(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        size: WaveSize,
    ) -> Result<Vec<UnitReceipt>> {
        let shard_units = self
            .map
            .units()
            .iter()
            .filter(|u| matches!(u.kind, UnitKind::EmitShard { .. }))
            .count();
        if shard_units == 0 {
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
        let eff_conc = size.units.min(shard_units).max(1);
        let intra_shard_parallelism = (self.ctx.limits.parallelism / eff_conc).max(1);
        let receipts = Self::run_wave_pipeline(env, size.lanes, |sender| async move {
            let mut all_tallies = Vec::with_capacity(shard_units);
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
                let batch_units: Vec<(u32, u32)> = batch
                    .range()
                    .filter_map(|s| Some((self.map.unit_for_shard(s)?, s)))
                    .collect();
                if batch_units.is_empty() {
                    continue;
                }
                let batch = Arc::new(batch);
                let tallies = self
                    .run_unit_wave_batch(
                        env,
                        batch_units,
                        eff_conc,
                        &sender,
                        move |this, shard, check| {
                            let rows = batch.take_rows(
                                &this.ctx.store,
                                shard,
                                &this.ctx.manifest,
                                check,
                            )?;
                            this.unit_context(intra_shard_parallelism)
                                .prepare_shard(shard, rows, check)
                        },
                        move |this, prepared, unit_sender, check| {
                            let shard = prepared.shard;
                            let out = this.unit_context(intra_shard_parallelism).emit_shard(
                                prepared,
                                unit_sender,
                                check,
                            )?;
                            if let Some((tree, entries)) = out.upper {
                                this.ctx.store.put_shard_upper(
                                    tree,
                                    shard,
                                    this.ctx.manifest.config().dimension(),
                                    entries,
                                    check,
                                )?;
                            }
                            this.ctx.store.put_shard_locations(out.locations, check)?;
                            Ok(out.tally)
                        },
                    )
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        })
        .await?;
        let ctx_c = Arc::clone(&self.ctx);
        self.ctx
            .spawn_cpu(move |_| ctx_c.store.finish_emit_shards())
            .await?;
        Ok(receipts)
    }

    /// Wave 1a: emits `TreeManifest`, `ROOT`, and upper internal levels for every
    /// multi-shard heavy tree through one shared commit pipeline.
    async fn run_tree_tops(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        lanes: usize,
    ) -> Result<Vec<UnitReceipt>> {
        let items: Vec<(u32, u32)> = self
            .map
            .units()
            .iter()
            .filter_map(|u| match u.kind {
                UnitKind::EmitTreeTop { tree } => Some((u.id, tree)),
                _ => None,
            })
            .collect();
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let parallelism = self.ctx.limits.parallelism;
        Self::run_wave_pipeline(env, lanes, |sender| async move {
            self.run_unit_wave_batch(
                env,
                items,
                1,
                &sender,
                move |this, tree, check| {
                    let entry = this.map.heavy_tree(tree)?;
                    let dim = this.ctx.manifest.config().dimension();
                    let mut uppers = Vec::with_capacity(entry.active_shards.len());
                    for &s in &entry.active_shards {
                        check()?;
                        uppers.push((s, this.ctx.store.take_shard_upper(tree, s, dim)?));
                    }
                    this.unit_context(parallelism)
                        .prepare_tree_top(tree, uppers, check)
                },
                move |this, prepared, unit_sender, check| {
                    this.unit_context(parallelism)
                        .emit_tree_top(&prepared, unit_sender, check)
                },
            )
            .await
        })
        .await
    }

    /// Wave 1b: scatters `source.records()` into `store.rec` (after `vec` is freed) and runs
    /// all `EmitRecords` units over uniform resident or lockstep spill batches.
    async fn run_records<S: BulkSource>(
        self: &Arc<Self>,
        env: &StageEnv<B>,
        source: Arc<S>,
        total_items: u64,
        size: WaveSize,
    ) -> Result<Vec<UnitReceipt>> {
        let record_units = self
            .map
            .units()
            .iter()
            .filter(|u| matches!(u.kind, UnitKind::EmitRecords { .. }))
            .count();
        if record_units == 0 {
            return Ok(Vec::new());
        }
        let (ctx_c, map_c) = (Arc::clone(&self.ctx), Arc::clone(&self.map));
        let limits = self.ctx.current_limits();
        let staging_budget = limits.effective_mem / 8;
        let (scatter_conc, chunk_rows) = limits.scatter_chunking(staging_budget);
        let id_buckets = self.ctx.id_buckets;
        self.ctx
            .spawn_cpu(move |_| {
                ctx_c
                    .store
                    .begin_record_scatter(id_buckets, map_c.bucket_ids(), staging_budget)
            })
            .await?;

        let seen = if self.ctx.store.is_in_memory() || scatter_conc <= 1 {
            let (ctx_c, map_c) = (Arc::clone(&self.ctx), Arc::clone(&self.map));
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    let mut iter = bounded_source(source.records(), Some(total_items));
                    let mut frame_buf = crate::storage::values::wire::Encoder::raw();
                    let mut total = 0_u64;
                    loop {
                        check()?;
                        let chunk = read_record_chunk(&mut iter, chunk_rows)?;
                        if chunk.is_empty() {
                            break;
                        }
                        let added = ctx_c.store.append_record_chunk(
                            &ctx_c.manifest,
                            &map_c,
                            chunk,
                            &mut frame_buf,
                            &check,
                        )?;
                        total = total
                            .checked_add(added)
                            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                    }
                    Ok(total)
                })
                .await?
        } else {
            let source_c = Arc::clone(&source);
            let parallel_splits = self.ctx.spawn_cpu(move |_| Ok(source_c.splits())).await?;
            if let Some(splits) = parallel_splits
                && splits.len() >= 2
            {
                let map_c = Arc::clone(&self.map);
                let states = run_parallel_splits(
                    &self.ctx,
                    splits,
                    Some(total_items),
                    scatter_conc,
                    chunk_rows,
                    || (0_u64, crate::storage::values::wire::Encoder::raw()),
                    move |ctx, (tot, frame_buf), chunk, check| {
                        let added = ctx.store.append_record_chunk(
                            &ctx.manifest,
                            &map_c,
                            chunk,
                            frame_buf,
                            check,
                        )?;
                        *tot = tot
                            .checked_add(added)
                            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                        Ok(())
                    },
                )
                .await?;
                let mut total = 0_u64;
                for (n, _) in states {
                    total = total
                        .checked_add(n)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                }
                total
            } else {
                let (tx, rx) = tokio::sync::mpsc::channel::<Vec<Record>>(scatter_conc);
                let rx = Arc::new(tokio::sync::Mutex::new(rx));
                let mut workers = tokio::task::JoinSet::<Result<u64>>::new();
                for _ in 0..scatter_conc {
                    let (ctx, map, rx) = (
                        Arc::clone(&self.ctx),
                        Arc::clone(&self.map),
                        Arc::clone(&rx),
                    );
                    workers.spawn(async move {
                        let mut total = 0_u64;
                        let mut frame_buf = Some(crate::storage::values::wire::Encoder::raw());
                        let res: Result<()> = async {
                            loop {
                                let Some(chunk) = rx.lock().await.recv().await else {
                                    return Ok(());
                                };
                                let (ctx_c, map_c) = (Arc::clone(&ctx), Arc::clone(&map));
                                let mut buf = frame_buf.take().ok_or_else(Error::corruption)?;
                                let (added, returned_buf) = ctx
                                    .spawn_cpu(move |ctrl| {
                                        let check = || crate::runtime::check_control(ctrl);
                                        let added = ctx_c.store.append_record_chunk(
                                            &ctx_c.manifest,
                                            &map_c,
                                            chunk,
                                            &mut buf,
                                            &check,
                                        )?;
                                        Ok((added, buf))
                                    })
                                    .await?;
                                frame_buf = Some(returned_buf);
                                total = total
                                    .checked_add(added)
                                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                            }
                        }
                        .await;
                        if res.is_err() {
                            rx.lock().await.close();
                        }
                        res.map(|()| total)
                    });
                }

                let producer = self
                    .ctx
                    .spawn_cpu(move |ctrl| {
                        let mut iter = bounded_source(source.records(), Some(total_items));
                        loop {
                            crate::runtime::check_control(ctrl)?;
                            let chunk = read_record_chunk(&mut iter, chunk_rows)?;
                            if chunk.is_empty() {
                                return Ok(());
                            }
                            if tx.blocking_send(chunk).is_err() {
                                return Ok(());
                            }
                        }
                    })
                    .await;

                let mut total = 0_u64;
                let mut worker_err: Option<Error> = None;
                while let Some(res) = workers.join_next().await {
                    match res.map_err(|e| Error::with_source(ErrorKind::Other, e)) {
                        Ok(Ok(n)) => {
                            total = total
                                .checked_add(n)
                                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                        }
                        Ok(Err(e)) | Err(e) => {
                            if worker_err.is_none() {
                                worker_err = Some(e);
                            }
                        }
                    }
                }
                producer?;
                if let Some(err) = worker_err {
                    return Err(err);
                }
                total
            }
        };
        if seen != total_items {
            return Err(Error::invalid_argument());
        }
        let ctx_c = Arc::clone(&self.ctx);
        self.ctx
            .spawn_cpu(move |ctrl| {
                let check = || crate::runtime::check_control(ctrl);
                ctx_c.store.finish_record_scatter(&check)
            })
            .await?;

        let ctx_c = Arc::clone(&self.ctx);
        let cursor = Arc::new(Mutex::new(
            self.ctx
                .spawn_cpu(move |ctrl| {
                    let check = || crate::runtime::check_control(ctrl);
                    ctx_c.store.open_record_batches(ctx_c.id_buckets, &check)
                })
                .await?,
        ));
        let eff_conc = size.units.min(record_units).max(1);
        let slab_budget = limits.record_slab_bytes() / eff_conc;
        Self::run_wave_pipeline(env, size.lanes, |sender| async move {
            let mut all_tallies = Vec::with_capacity(record_units);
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
                // Buckets without a unit are empty in the Shard Map; a Pass 3 record
                // landing there leaves a non-empty bucket short of its locations, which
                // that bucket's lockstep join rejects as `InvalidArgument`.
                let batch_units: Vec<(u32, u32)> = batch
                    .range()
                    .filter_map(|b| Some((self.map.records_unit(b)?, b)))
                    .collect();
                let batch_prep = Arc::new(batch);
                let batch_emit = Arc::clone(&batch_prep);
                let tallies = self
                    .run_unit_wave_batch(
                        env,
                        batch_units,
                        eff_conc,
                        &sender,
                        move |this, bucket, check| {
                            let mut locs = BucketLocations::default();
                            batch_prep.take_locations(
                                &this.ctx.store,
                                bucket,
                                &this.ctx.manifest,
                                &mut locs,
                                check,
                            )?;
                            verify_bucket_locations(bucket, &this.map, &mut locs)?;
                            Ok((bucket, locs))
                        },
                        move |this, (bucket, locs), unit_sender, check| {
                            let source = match batch_emit.take_records(
                                &this.ctx.store,
                                bucket,
                                slab_budget,
                                check,
                            )? {
                                BucketRecords::InMemory(recs) => {
                                    SortedRecordSource::Records(Box::new(recs.into_iter().map(Ok)))
                                }
                                BucketRecords::Spilled(spilled) => {
                                    SortedRecordSource::Spilled(spilled)
                                }
                            };
                            emit_records_verified(
                                &this.ctx.manifest,
                                this.ctx.hard_limits,
                                locs,
                                source,
                                unit_sender,
                                check,
                            )
                        },
                    )
                    .await?;
                all_tallies.extend(tallies);
            }
            Ok(all_tallies)
        })
        .await
    }
}

fn read_record_chunk(
    iter: &mut impl Iterator<Item = Result<Record>>,
    chunk_rows: usize,
) -> Result<Vec<Record>> {
    let mut chunk = Vec::with_capacity(chunk_rows.min(16_384));
    for item in iter.by_ref().take(chunk_rows) {
        chunk.push(item?);
    }
    Ok(chunk)
}

/// Decrements a shared exact-item budget across parallel split readers, failing closed with
/// `InvalidArgument` as soon as a split produces a record past Pass 1/2's exact count.
fn consume_exact_budget(remaining: Option<&AtomicU64>, count: usize) -> Result<()> {
    let Some(rem) = remaining else {
        return Ok(());
    };
    let n = count as u64;
    let mut cur = rem.load(Ordering::Relaxed);
    loop {
        if cur < n {
            return Err(Error::invalid_argument());
        }
        match rem.compare_exchange_weak(cur, cur - n, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(()),
            Err(observed) => cur = observed,
        }
    }
}

/// Drives up to `workers` concurrent split readers over `splits`, invoking `process_chunk`
/// with each worker's local accumulator state and returning all worker states on success.
async fn run_parallel_splits<B, State, Init, Work>(
    ctx: &Arc<PipelineContext<B>>,
    splits: Vec<Box<dyn Iterator<Item = Result<Record>> + Send>>,
    exact_items: Option<u64>,
    workers: usize,
    chunk_rows: usize,
    init_state: Init,
    process_chunk: Work,
) -> Result<Vec<State>>
where
    B: Backend,
    State: Send + 'static,
    Init: Fn() -> State + Send + Sync + 'static,
    Work: Fn(
            &PipelineContext<B>,
            &mut State,
            Vec<Record>,
            &(dyn Fn() -> Result<()> + Sync),
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
{
    let worker_count = workers.max(1).min(splits.len());
    let queue = Arc::new(Mutex::new(VecDeque::from(splits)));
    let remaining = exact_items.map(|n| Arc::new(AtomicU64::new(n)));
    let failed = Arc::new(AtomicBool::new(false));
    let first_err: Arc<Mutex<Option<Error>>> = Arc::new(Mutex::new(None));
    let init_state = Arc::new(init_state);
    let process_chunk = Arc::new(process_chunk);
    let mut tasks = tokio::task::JoinSet::<Result<State>>::new();
    for _ in 0..worker_count {
        let ctx = Arc::clone(ctx);
        let queue = Arc::clone(&queue);
        let remaining = remaining.clone();
        let failed = Arc::clone(&failed);
        let first_err = Arc::clone(&first_err);
        let init_state = Arc::clone(&init_state);
        let process_chunk = Arc::clone(&process_chunk);
        tasks.spawn(async move {
            let ctx_c = Arc::clone(&ctx);
            ctx.spawn_cpu(move |ctrl| {
                let check = || {
                    crate::runtime::check_control(ctrl)?;
                    if failed.load(Ordering::Acquire) {
                        return Err(Error::new(ErrorKind::Cancelled));
                    }
                    Ok(())
                };
                let mut state = init_state();
                let res: Result<State> = (|| {
                    loop {
                        if failed.load(Ordering::Acquire) {
                            return Ok(state);
                        }
                        let Some(mut split) = lock_mutex(&queue).pop_front() else {
                            return Ok(state);
                        };
                        loop {
                            if failed.load(Ordering::Acquire) {
                                return Ok(state);
                            }
                            crate::runtime::check_control(ctrl)?;
                            let chunk = read_record_chunk(&mut split, chunk_rows)?;
                            if chunk.is_empty() {
                                break;
                            }
                            consume_exact_budget(remaining.as_deref(), chunk.len())?;
                            process_chunk(&ctx_c, &mut state, chunk, &check)?;
                        }
                    }
                })();
                match res {
                    Ok(state) => Ok(state),
                    Err(err) => {
                        let mut slot = lock_mutex(&first_err);
                        if slot.is_none() {
                            *slot = Some(err);
                            failed.store(true, Ordering::Release);
                        }
                        Err(Error::new(ErrorKind::Cancelled))
                    }
                }
            })
            .await
        });
    }
    let mut states = Vec::with_capacity(worker_count);
    while let Some(res) = tasks.join_next().await {
        match res.map_err(|e| Error::with_source(ErrorKind::Other, e)) {
            Ok(Ok(state)) => states.push(state),
            Ok(Err(err)) | Err(err) => {
                let mut slot = lock_mutex(&first_err);
                if slot.is_none() {
                    *slot = Some(err);
                    failed.store(true, Ordering::Release);
                }
            }
        }
    }
    if let Some(err) = lock_mutex(&first_err).take() {
        return Err(err);
    }
    Ok(states)
}

/// Runs the local driver over a finite, immutable, re-iterable [`BulkSource`] through atomic
/// publication. Any spill directory is removed before returning.
pub(crate) async fn run_pipeline<B, S>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    source: Arc<S>,
    build_options: BulkBuildOptions,
    options: &BulkWorkerOptions,
) -> Result<(IndexManifest, BulkBuildReport)>
where
    B: Backend,
    S: BulkSource,
{
    let budget = effective_budget(
        bulk.backend().admission_budget(),
        options.max_txn_mutations,
        options.max_txn_bytes,
    )?;

    let plan_start = Instant::now();
    let (plan, shard, footprint, est_items, exact_items) = {
        let manifest = index.clone();
        let source_c = Arc::clone(&source);
        let memory_bytes = options.memory_bytes;
        let parallelism = options.parallelism.max(1);
        bulk.compute(move |control| {
            let check = || crate::runtime::check_control(control);
            let (shard, footprint, est_items, exact_items, scatter_units) = match source_c.sample()
            {
                Some((sample, estimated_items)) => {
                    if estimated_items == 0 {
                        return Err(Error::invalid_argument());
                    }
                    let (shard, footprint) = ShardPlan::build_from_sample(
                        sample,
                        Some(estimated_items),
                        &manifest,
                        build_options.sample_items,
                        memory_bytes,
                        parallelism,
                        FootprintMode::LocalDriver,
                        &check,
                    )?;
                    if footprint.seen == 0 {
                        return Err(Error::invalid_argument());
                    }
                    (
                        shard,
                        footprint,
                        estimated_items.max(footprint.seen),
                        None,
                        1_u32,
                    )
                }
                None => {
                    let (shard, footprint) = ShardPlan::build_from_sample(
                        source_c.records(),
                        None,
                        &manifest,
                        build_options.sample_items,
                        memory_bytes,
                        parallelism,
                        FootprintMode::LocalDriver,
                        &check,
                    )?;
                    let seen = footprint.seen;
                    (shard, footprint, seen, Some(seen), u32::from(seen > 0))
                }
            };
            let plan = BuildPlan::new(&manifest, build_options, scatter_units, shard)?;
            let shard = plan.bind(&manifest)?;
            Ok((Arc::new(plan), shard, footprint, est_items, exact_items))
        })
        .await?
    };
    let plan_elapsed = plan_start.elapsed();
    let plan_footprint = plan.footprint_bytes(&shard);
    let est_map_footprint = shard.est_shard_map_footprint_bytes();

    let limits = ConcurrencyLimits::new(
        index.config(),
        &shard,
        footprint,
        est_items,
        plan_footprint,
        build_options,
        options,
        budget,
    );
    let (scratch, spill_fallback) = if limits.in_memory {
        let fallback = exact_items.is_none().then(|| {
            let wave1_fixed = est_map_footprint as u64 + 4096;
            let [max_resident_vec_bytes, max_resident_rec_bytes] =
                limits.resident_wave_bytes([wave1_fixed + plan_footprint as u64, wave1_fixed]);
            SpillFallback {
                workspace: options.workspace.clone(),
                index_id: index.logical_index_id(),
                scratch_bytes: options.scratch_bytes,
                max_resident_rows: limits.max_resident_items(
                    shard.total_shards,
                    index.config().max_leaf_partition_entries(),
                    plan_footprint,
                    est_map_footprint,
                ),
                max_resident_vec_bytes,
                max_resident_rec_bytes,
                record_overhead_per_row: limits
                    .record_fixed_bytes
                    .saturating_add(LOCATION_ROW_BYTES),
            }
        });
        (None, fallback)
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
        (
            Some(bulk.blocking(move || ScratchDir::create(&root, id)).await?),
            None,
        )
    };

    let ctx = PipelineContext::new(
        bulk,
        index,
        &shard,
        scratch,
        spill_fallback,
        limits,
        options,
    )?;
    // Keep the outer `run_foreground` select from dropping `run_pipeline` while
    // a `ScratchDir` (or spill fallback) is live so synchronous cleanup always
    // finishes off Tokio before `complete()` returns.
    let _defer_drop = bulk.defer_cancellation_drop();
    let mut result = run_pipeline_body(
        bulk,
        Arc::clone(&ctx),
        index,
        exact_items,
        source,
        options,
        plan,
        shard,
        plan_footprint,
        plan_elapsed,
    )
    .await;
    let scratch = ctx.store.take_scratch_dir();
    drop(ctx);
    if let Some(scratch) = scratch {
        let removed = bulk.cleanup_blocking(move || scratch.remove_now()).await;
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
async fn run_pipeline_body<B, S>(
    bulk: &mut BulkContext<'_, B>,
    ctx: Arc<PipelineContext<B>>,
    index: &IndexManifest,
    exact_items: Option<u64>,
    source: Arc<S>,
    options: &BulkWorkerOptions,
    plan: Arc<BuildPlan>,
    shard: Arc<ShardPlan>,
    plan_footprint: usize,
    plan_elapsed: std::time::Duration,
) -> Result<(IndexManifest, BulkBuildReport)>
where
    B: Backend,
    S: BulkSource,
{
    let mut report = BulkBuildReport {
        plan: plan_elapsed,
        ..BulkBuildReport::default()
    };

    let ingest_start = Instant::now();
    let (rows, ids, total_items) = if exact_items == Some(0) {
        (Vec::new(), Vec::new(), 0_u64)
    } else {
        let (scatter_conc, chunk_rows) = ctx.current_limits().scatter_chunking(plan_footprint);
        let (rows, ids, total) = ctx
            .run_scatter_stage(
                Arc::clone(&source),
                Arc::clone(&shard),
                exact_items,
                scatter_conc,
                chunk_rows,
            )
            .await?;
        if let Some(expected) = exact_items
            && total != expected
        {
            return Err(Error::invalid_argument());
        }
        (rows, ids, total)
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
                    ids,
                )
            })
            .await?,
        )
    };
    // Release `BuildPlan` + `ShardPlan` before claiming an epoch or running Wave 0.
    drop(plan);
    drop(shard);
    report.ingest = ingest_start.elapsed();
    // Pass 2 may have promoted an underestimated caller-sample build from `InMemory` to
    // `Spilled`; reflect the actual mode in both reporting and Wave 0/1 concurrency.
    let limits = ctx.current_limits();
    report.in_memory_mode = limits.in_memory;

    let non_empty_shards = map.shard_rows().iter().filter(|&&n| n > 0).count();
    let max_shard_rows = map.shard_rows().iter().copied().max().unwrap_or(0);
    let max_bucket_ids = map.bucket_ids().iter().copied().max().unwrap_or(0);
    let map_footprint = map.memory_footprint_bytes();
    let [shard_wave, records_wave] = if limits.in_memory {
        limits.resident_sizes(
            total_items,
            ctx.store.counted_resident_bytes(),
            map.shard_rows().len() as u32,
            index.config().max_leaf_partition_entries(),
            map_footprint,
        )
    } else {
        [
            limits.emit_shards(max_shard_rows, non_empty_shards, map_footprint),
            limits.records_emit(max_bucket_ids, map_footprint),
        ]
    };

    let fence = bulk
        .run_commit_step(async |bulk| claim_epoch(bulk, index, &map).await)
        .await?;
    let env = StageEnv::new(bulk, index, fence, options)?;
    let emit = Arc::new(EmitContext {
        ctx: Arc::clone(&ctx),
        heavy_trees: map.bind(index)?,
        map: Arc::clone(&map),
    });

    let mut receipts = Vec::with_capacity(map.units().len());
    let construct_start = Instant::now();
    receipts.extend(emit.run_emit_shards(&env, shard_wave).await?);
    report.construct = construct_start.elapsed();

    let emit_start = Instant::now();
    receipts.extend(emit.run_tree_tops(&env, shard_wave.lanes).await?);
    receipts.extend(
        emit.run_records(&env, source, total_items, records_wave)
            .await?,
    );
    ctx.store.finish_units();
    drop(emit);
    drop(map);
    report.emit = emit_start.elapsed();

    let publish_start = Instant::now();
    let (active, totals) = bulk
        .run_commit_step(async |bulk| super::publish::publish_receipts(bulk, index, receipts).await)
        .await?;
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
    F: Fn(u32, OperationOptions) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<T>> + Send + 'static,
{
    let stage_token = match control.cancellation() {
        Some(parent) => parent.child_token(),
        None => CancellationToken::new(),
    };
    let _stage_drop = stage_token.clone().drop_guard();
    let stage_control = control.clone().with_cancellation(stage_token.clone());
    let first_err: Arc<Mutex<Option<Error>>> = Arc::new(Mutex::new(None));
    let work = Arc::new(work);
    let next_unit = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut tasks = tokio::task::JoinSet::<Result<Vec<(u32, T)>>>::new();
    for _ in 0..concurrency.max(1).min(unit_count as usize) {
        let (counter, stage_control, stage_token, first_err, work) = (
            Arc::clone(&next_unit),
            stage_control.clone(),
            stage_token.clone(),
            Arc::clone(&first_err),
            Arc::clone(&work),
        );
        tasks.spawn(async move {
            let mut local_done = Vec::new();
            let res: Result<()> = async {
                loop {
                    crate::runtime::check_control(&stage_control)?;
                    let u = counter.fetch_add(1, Ordering::Relaxed);
                    if u >= unit_count {
                        return Ok(());
                    }
                    local_done.push((u, work(u, stage_control.clone()).await?));
                }
            }
            .await;
            match res {
                Ok(()) => Ok(local_done),
                Err(err) => {
                    let mut slot = lock_mutex(&first_err);
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                    stage_token.cancel();
                    Err(Error::new(ErrorKind::Cancelled))
                }
            }
        });
    }
    let mut results = Vec::with_capacity(unit_count as usize);
    while let Some(res) = tasks.join_next().await {
        match res.map_err(|e| Error::with_source(ErrorKind::Other, e)) {
            Ok(Ok(done)) => results.extend(done),
            Ok(Err(err)) | Err(err) => {
                let mut slot = lock_mutex(&first_err);
                if slot.is_none() {
                    *slot = Some(err);
                }
                stage_token.cancel();
            }
        }
    }
    if let Some(err) = lock_mutex(&first_err).take() {
        return Err(err);
    }
    results.sort_unstable_by_key(|(u, _)| *u);
    Ok(results.into_iter().map(|(_, out)| out).collect())
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;

    /// A source longer than Pass 1's item count fails on the first surplus record without
    /// being read further; a source of exactly `total_items` passes through unchanged.
    #[test]
    fn bounded_source_stops_on_the_first_surplus_record() {
        let pulled = std::cell::Cell::new(0_u32);
        let records = (0..10_u32).map(|i| {
            pulled.set(pulled.get() + 1);
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![1.0],
                Vec::new(),
            )
        });
        let kinds: Vec<Option<ErrorKind>> = bounded_source(records, Some(3))
            .map(|item| item.err().map(|e| e.kind()))
            .collect();
        assert_eq!(kinds, [None, None, None, Some(ErrorKind::InvalidArgument)]);
        assert_eq!(pulled.get(), 4);

        let exact = (0..3_u32).map(|i| {
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![1.0],
                Vec::new(),
            )
        });
        assert!(bounded_source(exact, Some(3)).all(|item| item.is_ok()));

        // A failing surplus item reports the source's own error.
        let failing = (0..4_u32).map(|i| {
            if i == 3 {
                return Err(Error::new(ErrorKind::Backend));
            }
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![1.0],
                Vec::new(),
            )
        });
        let kinds: Vec<Option<ErrorKind>> = bounded_source(failing, Some(3))
            .map(|item| item.err().map(|e| e.kind()))
            .collect();
        assert_eq!(kinds, [None, None, None, Some(ErrorKind::Backend)]);

        // `None` passes all records through unbounded.
        let unbounded = (0..5_u32).map(|i| {
            Record::new(
                Bytes::copy_from_slice(&i.to_be_bytes()),
                vec![1.0],
                Vec::new(),
            )
        });
        assert_eq!(bounded_source(unbounded, None).count(), 5);
    }

    const MIB: usize = 1 << 20;

    /// Local-driver limits for `768`-dimensional spilled builds at `parallelism` 8 with the
    /// default transaction limits.
    fn limits(effective_mem: usize) -> ConcurrencyLimits {
        ConcurrencyLimits {
            dim: 768,
            mean_id_bytes: 16,
            mean_meta_bytes: 32,
            mean_record_bytes: 768 * 4 + 64,
            record_fixed_bytes: 160,
            min_leaf: 64,
            refinement_rounds: 4,
            commit: CommitSizing {
                chunk_bytes: 4 * MIB as u64 + 5_000 * 64,
                max_lanes: 8,
            },
            effective_mem,
            parallelism: 8,
            in_memory: false,
        }
    }

    #[test]
    fn spill_stage_concurrencies_scale_with_actual_shard_bucket_and_metadata_bytes() {
        let tight = limits(512 * MIB);
        assert_eq!(tight.emit_shards(152_588, 4_096, 0).units, 1);
        assert_eq!(tight.records_emit(600_000, 0).units, 1);
        // Streaming KV buffers are capped at four chunks instead of scaling linearly with
        // `max_shard_rows`: at 300k wide-metadata rows (`~338 MiB` rows + `~326 MiB` total
        // encoded KVs), a `4 MiB` chunk budget fits two concurrent shards (`~354 MiB` each)
        // and a one-lane commit pipeline in `768 MiB`, whereas a `64 MiB` budget (or linear
        // KV buffering) fits one.
        let wide_chunk = ConcurrencyLimits {
            dim: 4,
            mean_meta_bytes: 1_024,
            refinement_rounds: 0,
            commit: CommitSizing {
                chunk_bytes: 64 * MIB as u64,
                max_lanes: 1,
            },
            ..limits(768 * MIB)
        };
        let narrow_chunk = ConcurrencyLimits {
            commit: CommitSizing {
                chunk_bytes: 4 * MIB as u64,
                max_lanes: 1,
            },
            ..wide_chunk
        };
        assert_eq!(wide_chunk.emit_shards(300_000, 4_096, 0).units, 1);
        assert_eq!(narrow_chunk.emit_shards(300_000, 4_096, 0).units, 2);
        // Subtracting a large resident `ShardMap` footprint throttles shard concurrency.
        assert_eq!(narrow_chunk.emit_shards(300_000, 4_096, 256 * MIB).units, 1);

        let ample = limits(16 * 1024 * MIB);
        let full = WaveSize { units: 8, lanes: 8 };
        assert_eq!(ample.emit_shards(16_384, 4_096, 0), full);
        assert_eq!(ample.records_emit(16_384, 0), full);

        let (conc, chunk) = tight.scatter_chunking(64 * MIB);
        assert!((1..=8).contains(&conc));
        assert!((256..=SCATTER_CHUNK_ROWS).contains(&chunk));
    }

    /// Units and commit lanes of one wave fit the budget together: units leave the reserved
    /// lanes, and lanes fill what the units leave. A budget too small for one of each still
    /// runs one of each.
    #[test]
    fn spilled_units_and_commit_lanes_share_the_budget() {
        for mem in [64 * MIB, 512 * MIB, 4_096 * MIB] {
            for unit_mib in [1, 20, 200] {
                let limits = ConcurrencyLimits {
                    commit: CommitSizing {
                        max_lanes: 32,
                        ..limits(mem).commit
                    },
                    ..limits(mem)
                };
                let unit_bytes = (unit_mib * MIB) as u64;
                let WaveSize { units, lanes } = limits.spilled_wave(0, unit_bytes, 8);
                let used = |units: usize, lanes: usize| {
                    unit_bytes * units as u64 + limits.commit.pipeline_bytes(lanes)
                };
                let mem = mem as u64;
                assert!(used(units, lanes) <= mem || (units, lanes) == (1, 1));
                assert!(units == 8 || used(units + 1, limits.reserved_lanes()) > mem);
                assert!(lanes == 32 || used(units, lanes + 1) > mem);
            }
        }
        assert_eq!(
            limits(MIB).emit_shards(16_384, 4_096, 0),
            WaveSize { units: 1, lanes: 1 }
        );
    }

    /// `max_resident_items` is the exact upper boundary of `fits_in_memory`, and at that
    /// boundary each resident wave still fits beside what its lanes hold: the whole pipeline
    /// in Wave 0, only the staged copies in Wave 1.
    #[test]
    fn resident_waves_fit_beside_their_commit_lanes() {
        for (mem, plan_fp, map_fp) in [
            (256 * 1024, 4096, 1024),
            (64 * MIB, 1024 * 1024, 64 * 1024),
            (512 * MIB, 1024 * 1024, 64 * 1024),
            (4096, 8192, 1024),
        ] {
            let limits = limits(mem);
            let max_n = limits.max_resident_items(64, 512, plan_fp, map_fp);
            assert!(limits.fits_in_memory(max_n, 64, 512, plan_fp, map_fp));
            assert!(!limits.fits_in_memory(max_n + 1, 64, 512, plan_fp, map_fp));

            let sizes = limits.resident_sizes(max_n, [0; 2], 64, 512, map_fp);
            let waves = limits.resident_waves(64, 512, 0, map_fp);
            let held = [
                limits.commit.pipeline_bytes(sizes[0].lanes),
                limits.commit.staged_bytes(sizes[1].lanes),
            ];
            for (i, copies) in [(0, 2), (1, 1)] {
                assert!(sizes[i].lanes >= limits.reserved_lanes());
                let rows = waves[i].per_row * max_n;
                let held = held[i].min(copies * rows);
                assert!(rows == 0 || waves[i].fixed + rows + held <= mem as u64);
            }
        }

        // A build far below the budget runs every lane, unless Scatter counted more bytes
        // than its sample predicted.
        let limits = limits(512 * MIB);
        let lanes = |counted| {
            limits
                .resident_sizes(1_000, counted, 64, 512, 0)
                .map(|size| size.lanes)
        };
        assert_eq!(lanes([0; 2]), [8, 8]);
        let near_full = 500 * MIB as u64;
        assert_eq!(lanes([near_full, near_full]), [1, 2]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drive_local_stage_cancels_and_joins_sibling_blocking_tasks_on_error() {
        use std::sync::atomic::AtomicBool;
        use tokio::sync::Notify;

        let sibling_started = Arc::new(Notify::new());
        let sibling_exited = Arc::new(AtomicBool::new(false));
        let started_c = Arc::clone(&sibling_started);
        let exited_c = Arc::clone(&sibling_exited);

        let err = drive_local_stage(&OperationOptions::default(), 4, 2, move |u, ctrl| {
            let started = Arc::clone(&started_c);
            let exited = Arc::clone(&exited_c);
            async move {
                if u == 0 {
                    tokio::task::spawn_blocking(move || {
                        started.notify_one();
                        while crate::runtime::check_control(&ctrl).is_ok() {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        // Simulate finishing disk cleanup after noticing cancellation.
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        exited.store(true, Ordering::SeqCst);
                        Err::<u32, _>(Error::new(ErrorKind::Cancelled))
                    })
                    .await
                    .unwrap()
                } else {
                    started.notified().await;
                    Err(Error::invalid_argument())
                }
            }
        })
        .await
        .expect_err("unit 1 fails stage");

        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        assert!(
            sibling_exited.load(Ordering::SeqCst),
            "sibling blocking task must be joined before drive_local_stage returns"
        );
    }
}
