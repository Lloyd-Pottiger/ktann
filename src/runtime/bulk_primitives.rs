//! Public source-agnostic Bulk Build stage primitives for external engines.
//!
//! Each primitive decodes its Stage Artifacts into the typed inputs of the shared stage and
//! unit bodies ([`super::bulk_units`]), runs them over caller-provided record streams without
//! any POSIX snapshot mount, and encodes the outputs. Consumers order inputs by routing key,
//! keep one copy of byte-identical duplicates, reject two different artifacts with one key as
//! `Corruption`, and reject missing, foreign, or misrouted inputs as `InvalidArgument` before
//! any backend write.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::api::{BulkBuildOptions, BulkWorkerOptions, Error, PartitionKey, Record, Result};
use crate::bulk::artifact::{ArtifactKey, StageArtifact};
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::sharded::{
    ScratchWriter, ShardLocation, ShardRows, decode_shard_locations, decode_shard_slice,
    decode_shard_upper, ingest_records, write_shard_locations, write_shard_rows, write_shard_upper,
};
use crate::bulk::stage::{BuildPlan, ScatterSummary, ShardMap, ShardMapData, UnitKind};
use crate::bulk::{ShardPlan, UnitReceipt, WriterGrant, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::values::IndexManifest;

use super::bulk_units::{
    ChunkCommitPipeline, SortedRecordSource, StageEnv, UnitContext, UnitSink, UnitSource,
    emit_records_body, run_unit_body,
};
use super::{BulkContext, WriteFence, corrupt};

type Check<'a> = &'a (dyn Fn() -> Result<()> + Sync);

fn invalid() -> Error {
    Error::invalid_argument()
}

/// Collects artifacts by key, keeping one copy of exact duplicates.
fn dedup(artifacts: Vec<StageArtifact>) -> Result<BTreeMap<ArtifactKey, StageArtifact>> {
    let mut out = BTreeMap::new();
    for artifact in artifacts {
        match out.get(&artifact.key()) {
            Some(existing) if *existing != artifact => return Err(corrupt()),
            Some(_) => {}
            None => {
                out.insert(artifact.key(), artifact);
            }
        }
    }
    Ok(out)
}

/// Builds the deterministic Build Plan from a caller-provided record sample.
#[expect(
    clippy::too_many_arguments,
    reason = "binds manifest, expected items, sample stream, scatter count, options, and cancellation"
)]
pub(crate) fn plan_from_sample(
    manifest: &IndexManifest,
    expected_items: u64,
    sample: impl IntoIterator<Item = Result<Record>>,
    scatter_units: u32,
    build_options: BulkBuildOptions,
    memory_bytes: usize,
    parallelism: usize,
    check: Check<'_>,
) -> Result<BuildPlan> {
    build_options.validate()?;
    let (shard, _) = ShardPlan::build_from_sample(
        sample,
        expected_items,
        manifest,
        build_options.sample_items,
        memory_bytes,
        parallelism,
        check,
    )?;
    BuildPlan::new(
        manifest.logical_index_id().get(),
        expected_items,
        build_options,
        memory_bytes as u64,
        scatter_units,
        shard,
    )
}

/// Scatters one split (`unit`) of source records into `ScatterRows` and `ScatterSummary` artifacts.
pub(crate) fn scatter_records(
    manifest: &IndexManifest,
    expected_items: u64,
    plan: &BuildPlan,
    unit: u32,
    records: impl IntoIterator<Item = Result<Record>>,
    hard_limits: HardLimits,
    check: Check<'_>,
) -> Result<Vec<StageArtifact>> {
    if unit >= plan.scatter_units() {
        return Err(invalid());
    }
    let shard = plan.bind(manifest, expected_items)?;
    let kernel = manifest.vector_kernel()?;
    let seg = ingest_records(records, manifest, kernel, &shard, hard_limits, check)?;
    let digest = plan.digest();
    let summary = ScatterSummary::new(
        plan,
        &shard,
        unit,
        seg.rows_by_shard
            .iter()
            .map(|r| r.rows.len() as u64)
            .collect(),
        seg.bucket_counts,
    )?;
    let mut out = Vec::new();
    for (s, rows) in seg.rows_by_shard.iter().enumerate() {
        if !rows.rows.is_empty() {
            let key = ArtifactKey::ScatterRows {
                scatter: unit,
                shard: s as u32,
            };
            out.push(StageArtifact::build(digest, key, |w| {
                write_shard_rows(w, manifest, rows)
            })?);
        }
    }
    out.push(summary.to_artifact(plan)?);
    Ok(out)
}

/// Merges `ScatterSummary` artifacts into one summary artifact.
pub(crate) fn merge_summaries(plan: &BuildPlan, parts: &[StageArtifact]) -> Result<StageArtifact> {
    ScatterSummary::merge_all(plan, parts)?.to_artifact(plan)
}

/// Derives the Shard Map (and two-wave Build Unit schedule) from complete scatter summaries.
pub(crate) fn shard_map(
    manifest: &IndexManifest,
    expected_items: u64,
    plan: &BuildPlan,
    parts: &[StageArtifact],
) -> Result<ShardMap> {
    let shard = plan.bind(manifest, expected_items)?;
    let kernel = manifest.vector_kernel()?;
    if plan.scatter_units() == 0 && parts.is_empty() {
        return ShardMapData::build(plan, &shard, manifest, kernel, &[], Vec::new());
    }
    let summary = ScatterSummary::merge_all(plan, parts)?;
    summary.check_complete(plan)?;
    ShardMapData::build(
        plan,
        &shard,
        manifest,
        kernel,
        &summary.shard_rows,
        summary.bucket_ids,
    )
}

// ============================================================================
// Build Unit inputs decoded from artifacts
// ============================================================================

/// Typed inputs of one `EmitShard` or `EmitTreeTop` Build Unit, decoded and checked for
/// completeness before any backend write.
#[derive(Default)]
struct ArtifactInputs {
    shard_rows: Mutex<Option<ShardRows>>,
    shard_upper: Mutex<HashMap<u32, Vec<(PartitionKey, TrainedCentroid)>>>,
}

impl ArtifactInputs {
    fn decode(
        manifest: &IndexManifest,
        map: &ShardMap,
        unit: u32,
        kind: UnitKind,
        inputs: Vec<StageArtifact>,
    ) -> Result<Self> {
        let dim = manifest.config().dimension();
        let out = Self::default();
        let mut rows = matches!(kind, UnitKind::EmitShard { .. }).then(|| ShardRows::new(dim));
        let mut upper = HashMap::new();
        for (key, artifact) in dedup(inputs)? {
            if artifact.plan() != map.plan_digest() || !map.consumers(&key).contains(&unit) {
                return Err(invalid());
            }
            let payload = artifact.payload();
            match key {
                ArtifactKey::ScatterRows { .. } => {
                    let dst = rows.as_mut().ok_or_else(invalid)?;
                    decode_shard_slice(payload, manifest, dst)?;
                }
                ArtifactKey::ShardUpper { shard, .. } => {
                    upper.insert(shard, decode_shard_upper(payload, dim)?);
                }
                _ => return Err(invalid()),
            }
        }

        let complete = match kind {
            UnitKind::EmitShard { shard } => {
                let expected = map.shard_rows.get(shard as usize).copied();
                rows.as_ref()
                    .is_some_and(|r| expected == Some(r.rows.len() as u64) && !r.rows.is_empty())
            }
            UnitKind::EmitTreeTop { tree } => {
                let entry = map.heavy_tree(tree)?;
                entry.active_shards.len() > 1
                    && entry.active_shards.iter().all(|s| upper.contains_key(s))
            }
            UnitKind::EmitRecords { .. } => return Err(invalid()),
        };
        if !complete {
            return Err(invalid());
        }
        *lock_mutex(&out.shard_rows) = rows;
        *lock_mutex(&out.shard_upper) = upper;
        Ok(out)
    }
}

impl UnitSource for ArtifactInputs {
    fn take_shard_rows(&self, _shard: u32) -> Result<ShardRows> {
        lock_mutex(&self.shard_rows).take().ok_or_else(corrupt)
    }

    fn take_shard_upper(
        &self,
        _tree: u32,
        shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        lock_mutex(&self.shard_upper)
            .remove(&shard)
            .ok_or_else(corrupt)
    }
}

/// Decodes and validates `ShardLocations` artifacts for one `EmitRecords` unit before any write.
fn decode_record_locations(
    manifest: &IndexManifest,
    map: &ShardMap,
    unit: u32,
    bucket: u32,
    inputs: Vec<StageArtifact>,
) -> Result<Vec<ShardLocation>> {
    let mut locations = Vec::new();
    for (key, artifact) in dedup(inputs)? {
        if artifact.plan() != map.plan_digest() || !map.consumers(&key).contains(&unit) {
            return Err(invalid());
        }
        match key {
            ArtifactKey::ShardLocations { .. } => {
                decode_shard_locations(artifact.payload(), manifest, &mut locations)?;
            }
            _ => return Err(invalid()),
        }
    }
    let expected = map.bucket_ids.get(bucket as usize).copied();
    if expected != Some(locations.len() as u64) || locations.is_empty() {
        return Err(invalid());
    }
    Ok(locations)
}

/// Artifacts derived by one Wave 0 `EmitShard` unit, encoded as it produces them.
struct ArtifactOutputs {
    plan: [u8; 32],
    dim: usize,
    out: Mutex<Vec<StageArtifact>>,
}

impl ArtifactOutputs {
    fn push(
        &self,
        key: ArtifactKey,
        encode: impl FnOnce(&mut ScratchWriter) -> Result<()>,
    ) -> Result<()> {
        let artifact = StageArtifact::build(self.plan, key, encode)?;
        lock_mutex(&self.out).push(artifact);
        Ok(())
    }
}

impl UnitSink for ArtifactOutputs {
    fn put_shard_locations(&self, shard: u32, by_bucket: Vec<Vec<ShardLocation>>) -> Result<()> {
        for (bucket, locs) in by_bucket.into_iter().enumerate() {
            if !locs.is_empty() {
                self.push(
                    ArtifactKey::ShardLocations {
                        shard,
                        bucket: bucket as u32,
                    },
                    |w| write_shard_locations(w, &locs),
                )?;
            }
        }
        Ok(())
    }

    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()> {
        self.push(ArtifactKey::ShardUpper { tree, shard }, |w| {
            write_shard_upper(w, self.dim, &entries)
        })
    }
}

/// Runs one `EmitShard` or `EmitTreeTop` Build Unit under `grant`, returning its receipt and
/// derived artifacts. Inputs are validated before any backend write.
pub(crate) async fn run_unit<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    inputs: Vec<StageArtifact>,
    options: &BulkWorkerOptions,
) -> Result<(UnitReceipt, Vec<StageArtifact>)> {
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let spec = map.unit(unit)?;
    if matches!(spec.kind, UnitKind::EmitRecords { .. }) {
        return Err(invalid());
    }
    let heavy_trees = map.bind(index)?;
    let hard_limits = bulk.backend().hard_limits();
    let (manifest, map_c) = (index.clone(), map.clone());
    let inputs = Arc::new(
        bulk.compute(move |_| ArtifactInputs::decode(&manifest, &map_c, unit, spec.kind, inputs))
            .await?,
    );

    let fence = WriteFence::from(grant);
    let env = StageEnv::new(bulk, index, fence, options)?;
    env.check_fence().await?;

    let outputs = Arc::new(ArtifactOutputs {
        plan: map.plan_digest(),
        dim: index.config().dimension(),
        out: Mutex::new(Vec::new()),
    });
    let (pipeline, sender) = ChunkCommitPipeline::new(&env);
    let (manifest, map_c, outputs_c, inputs_c) = (
        index.clone(),
        map.clone(),
        Arc::clone(&outputs),
        Arc::clone(&inputs),
    );
    let (parallelism, graph_memory) = (options.parallelism, options.graph_memory_bytes);
    let body = env
        .spawn_cpu(move |ctrl| {
            let kernel: Arc<VectorKernel> = manifest.vector_kernel_arc()?;
            let graph_budget = GraphMemoryBudget::new(graph_memory);
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                map: &map_c,
                heavy_trees: &heavy_trees,
                hard_limits,
                parallelism,
                graph_budget: &graph_budget,
            };
            run_unit_body(
                &ctx,
                spec.kind,
                inputs_c.as_ref(),
                outputs_c.as_ref(),
                &sender,
                &|| crate::runtime::check_control(ctrl),
            )
        })
        .await;
    let tally = pipeline.finish(body).await?;
    let artifacts = std::mem::take(&mut *lock_mutex(&outputs.out));
    Ok((tally.into_receipt(fence, unit), artifacts))
}

/// Runs one Wave 1 `EmitRecords` Build Unit under `grant`, joining `locations`
/// (`ShardLocations` artifacts) against a strictly ascending Record-ID stream of `records`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds the job identity, grant, map, unit, locations, record stream, and worker options"
)]
pub(crate) async fn emit_records<B, I>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    locations: Vec<StageArtifact>,
    records: I,
    options: &BulkWorkerOptions,
) -> Result<UnitReceipt>
where
    B: Backend,
    I: IntoIterator<Item = Result<Record>> + Send + 'static,
{
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let UnitKind::EmitRecords { bucket } = map.unit(unit)?.kind else {
        return Err(invalid());
    };
    map.bind(index)?;
    let hard_limits = bulk.backend().hard_limits();
    let (manifest, map_c) = (index.clone(), map.clone());
    let locs = bulk
        .compute(move |_| decode_record_locations(&manifest, &map_c, unit, bucket, locations))
        .await?;

    let fence = WriteFence::from(grant);
    let env = StageEnv::new(bulk, index, fence, options)?;
    env.check_fence().await?;

    let (pipeline, sender) = ChunkCommitPipeline::new(&env);
    let (manifest, map_c, memory_share) = (index.clone(), map.clone(), options.memory_bytes);
    let body = env
        .spawn_cpu(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            emit_records_body(
                &manifest,
                &map_c,
                bucket,
                hard_limits,
                memory_share,
                locs,
                SortedRecordSource::Records(Box::new(records.into_iter())),
                &sender,
                &check,
            )
        })
        .await;
    let tally = pipeline.finish(body).await?;
    Ok(tally.into_receipt(fence, unit))
}
