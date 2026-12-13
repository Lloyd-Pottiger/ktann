//! Public Bulk Build stage primitives for external engines.
//!
//! Each primitive decodes its Stage Artifacts into the typed inputs of the shared stage and
//! unit bodies ([`super::bulk_units`]), runs them, and encodes the outputs. Consumers order
//! inputs by routing key, keep one copy of byte-identical duplicates, reject two different
//! artifacts with one key as `Corruption`, and reject missing, foreign, or misrouted inputs
//! as `InvalidArgument` before any backend write.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::api::{BulkWorkerOptions, Error, ErrorKind, PartitionKey, Result};
use crate::bulk::artifact::{ArtifactKey, StageArtifact};
use crate::bulk::graphs::GraphMemoryBudget;
use crate::bulk::sharded::{
    IdFrameEntry, ScratchWriter, ShardLocation, ShardRows, decode_id_entries,
    decode_shard_locations, decode_shard_slice, decode_shard_upper, ingest_segment_range,
    write_id_entries, write_shard_locations, write_shard_rows, write_shard_upper,
};
use crate::bulk::stage::{BuildPlan, ScatterSummary, ShardMap, ShardMapData, UnitKind};
use crate::bulk::{InputSnapshot, ShardPlan, UnitReceipt, WriterGrant, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, StageEnv, UnitContext, UnitSink, UnitSource, records_per_batch,
    run_unit_body,
};
use super::{BulkContext, WriteFence, corrupt};

type Check<'a> = &'a (dyn Fn() -> Result<()> + Sync);

fn invalid() -> Error {
    Error::invalid_argument()
}

/// Requires `snapshot` to be the reservation's immutable input.
fn check_snapshot(snapshot: &InputSnapshot, descriptor: &BuildDescriptor) -> Result<()> {
    if snapshot.manifest() == descriptor.input() {
        Ok(())
    } else {
        Err(invalid())
    }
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

/// Builds the deterministic Build Plan of one job (shared with the local driver).
pub(crate) fn build_plan(
    snapshot: &InputSnapshot,
    manifest: &IndexManifest,
    descriptor: &BuildDescriptor,
    memory_bytes: usize,
    parallelism: usize,
    check: Check<'_>,
) -> Result<BuildPlan> {
    check_snapshot(snapshot, descriptor)?;
    let shard = ShardPlan::build(
        snapshot,
        manifest,
        descriptor.options().sample_items,
        memory_bytes,
        parallelism,
        check,
    )?;
    BuildPlan::new(
        manifest.logical_index_id().get(),
        descriptor,
        memory_bytes as u64,
        u32::try_from(snapshot.segments().len())
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?,
        manifest.config().dimension(),
        shard,
    )
}

/// Scatters one scatter unit into keyed row, ID, and summary artifacts.
pub(crate) fn scatter(
    manifest: &IndexManifest,
    descriptor: &BuildDescriptor,
    plan: &BuildPlan,
    snapshot: &InputSnapshot,
    unit: u32,
    hard_limits: HardLimits,
    check: Check<'_>,
) -> Result<Vec<StageArtifact>> {
    check_snapshot(snapshot, descriptor)?;
    let shard = plan.bind(manifest, descriptor)?;
    let kernel = manifest.vector_kernel()?;
    let seg = ingest_segment_range(
        snapshot,
        plan.segment_range(unit)?,
        manifest,
        kernel,
        &shard,
        hard_limits,
        check,
    )?;
    let digest = plan.digest();
    let summary = ScatterSummary::new(
        plan,
        &shard,
        unit,
        seg.rows_by_shard
            .iter()
            .map(|r| r.rows.len() as u64)
            .collect(),
        seg.ids_by_bucket.iter().map(|b| b.len() as u64).collect(),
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
    for (b, ids) in seg.ids_by_bucket.iter().enumerate() {
        if !ids.is_empty() {
            let key = ArtifactKey::ScatterIds {
                scatter: unit,
                bucket: b as u32,
            };
            out.push(StageArtifact::build(digest, key, |w| {
                write_id_entries(w, ids)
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
    descriptor: &BuildDescriptor,
    plan: &BuildPlan,
    parts: &[StageArtifact],
) -> Result<ShardMap> {
    let shard = plan.bind(manifest, descriptor)?;
    let kernel = manifest.vector_kernel()?;
    if plan.scatter_units() == 0 && parts.is_empty() {
        // An empty input has no scatter units and no shards.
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

/// Typed inputs of one Build Unit, decoded and checked for completeness before any write.
#[derive(Default)]
struct ArtifactInputs {
    shard_rows: Mutex<Option<ShardRows>>,
    shard_upper: Mutex<HashMap<u32, Vec<(PartitionKey, TrainedCentroid)>>>,
    ids: Mutex<Vec<IdFrameEntry>>,
    locations: Mutex<Vec<ShardLocation>>,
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
        let (mut ids, mut locations) = (Vec::new(), Vec::new());
        // `dedup` returns a `BTreeMap`, so `ScatterRows` decode in canonical
        // `(scatter unit, source shard)` order.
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
                ArtifactKey::ScatterIds { .. } => decode_id_entries(payload, &mut ids)?,
                ArtifactKey::ShardLocations { .. } => {
                    decode_shard_locations(payload, manifest, &mut locations)?;
                }
                _ => return Err(invalid()),
            }
        }

        // Completeness: every input the unit reads must be present before any write.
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
            UnitKind::EmitRecords { bucket } => {
                let expected = map.bucket_ids.get(bucket as usize).copied();
                expected == Some(ids.len() as u64) && expected == Some(locations.len() as u64)
            }
        };
        if !complete {
            return Err(invalid());
        }
        *lock_mutex(&out.shard_rows) = rows;
        *lock_mutex(&out.shard_upper) = upper;
        *lock_mutex(&out.ids) = ids;
        *lock_mutex(&out.locations) = locations;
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

    fn bucket_ids(&self, _bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        out.append(&mut lock_mutex(&self.ids));
        Ok(())
    }

    fn bucket_locations(&self, _bucket: u32, out: &mut Vec<ShardLocation>) -> Result<()> {
        out.append(&mut lock_mutex(&self.locations));
        Ok(())
    }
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

/// Runs one Build Unit under `grant`, returning its receipt and derived artifacts.
///
/// Inputs are validated before the unit writes anything.
#[expect(
    clippy::too_many_arguments,
    reason = "binds the job identity, grant, map, unit, inputs, snapshot, and options"
)]
pub(crate) async fn run_unit<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    inputs: Vec<StageArtifact>,
    snapshot: InputSnapshot,
    options: &BulkWorkerOptions,
) -> Result<(UnitReceipt, Vec<StageArtifact>)> {
    options.validate()?;
    check_snapshot(&snapshot, descriptor)?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let spec = map.unit(unit)?;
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
    let (sample_items, refinement_rounds, parallelism) = (
        descriptor.options().sample_items,
        descriptor.refinement_rounds(),
        options.parallelism,
    );
    let graph_memory = options.graph_memory_bytes;
    let records_per_batch = records_per_batch(&snapshot, options.memory_bytes);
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
                sample_items,
                refinement_rounds,
                parallelism,
                graph_budget: &graph_budget,
                records_per_batch,
                snapshot: &snapshot,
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
