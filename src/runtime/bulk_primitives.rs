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
    IdFrameEntry, Level2Node, ScratchCursor, ScratchWriter, ShardLocation, ShardRows, ShardState,
    decode_id_entries, decode_shard_centers, decode_shard_locations, decode_shard_slice,
    decode_shard_state, encode_shard_centers, ingest_segment_range, shard_locations_by_bucket,
    write_id_entries, write_shard_body, write_shard_locations, write_shard_rows,
};
use crate::bulk::stage::{
    BuildPlan, ScatterSummary, ShardMap, ShardSummary, Summary, UnitKind, UnitPlan, UnitPlanData,
};
use crate::bulk::{InputSnapshot, ShardPlan, UnitReceipt, WriterGrant, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{BuildDescriptor, IndexManifest};

use super::bulk_units::{
    ChunkCommitPipeline, StageEnv, UnitContext, UnitSink, UnitSource, build_shard,
    records_per_batch, run_unit_body,
};
use super::{BulkContext, WriteFence, corrupt, record_failure};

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
    out.push(Summary::Scatter(summary).to_artifact(plan)?);
    Ok(out)
}

/// Merges summaries of one kind.
pub(crate) fn merge_summaries(plan: &BuildPlan, parts: &[StageArtifact]) -> Result<StageArtifact> {
    Summary::merge_all(plan, parts)?.to_artifact(plan)
}

/// Derives the Shard Map from complete scatter summaries.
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
        return ShardMap::build(plan, &shard, manifest, kernel, &[], Vec::new());
    }
    let Summary::Scatter(summary) = Summary::merge_all(plan, parts)? else {
        return Err(invalid());
    };
    summary.check_complete(plan)?;
    ShardMap::build(
        plan,
        &shard,
        manifest,
        kernel,
        &summary.shard_rows,
        summary.bucket_ids,
    )
}

/// Builds one destination shard from its routed scatter rows.
#[expect(
    clippy::too_many_arguments,
    reason = "binds the job identity, plan, map, shard, inputs, parallelism, and cancellation"
)]
pub(crate) fn leaves(
    manifest: &IndexManifest,
    descriptor: &BuildDescriptor,
    plan: &BuildPlan,
    map: &ShardMap,
    shard_id: u32,
    inputs: Vec<StageArtifact>,
    parallelism: usize,
    check: Check<'_>,
) -> Result<Vec<StageArtifact>> {
    let shard = plan.bind(manifest, descriptor)?;
    if map.plan_digest() != plan.digest()
        || map.shard_rows.get(shard_id as usize).copied().unwrap_or(0) == 0
    {
        return Err(invalid());
    }
    let inputs = dedup(inputs)?;
    let mut rows = ShardRows::new(manifest.config().dimension());
    // `BTreeMap` order is `(scatter unit, source shard)`, the canonical row order.
    for (key, artifact) in &inputs {
        check()?;
        plan.check_derived(artifact)?;
        if !matches!(key, ArtifactKey::ScatterRows { .. }) || map.route(key) != Some(shard_id) {
            return Err(invalid());
        }
        decode_shard_slice(artifact.payload(), manifest, &mut rows)?;
    }
    if rows.rows.len() as u64 != map.shard_rows[shard_id as usize] {
        return Err(invalid());
    }
    let kernel = manifest.vector_kernel()?;
    let (state, runs) = build_shard(
        manifest,
        kernel,
        descriptor.options().sample_items,
        descriptor.refinement_rounds(),
        parallelism,
        rows,
        check,
    )?;
    let digest = plan.digest();
    let mut out = Vec::new();
    for (b, locs) in shard_locations_by_bucket(&shard, &state)?
        .iter()
        .enumerate()
    {
        if !locs.is_empty() {
            let key = ArtifactKey::ShardLocations {
                shard: shard_id,
                bucket: b as u32,
            };
            out.push(StageArtifact::build(digest, key, |w| {
                write_shard_locations(w, locs)
            })?);
        }
    }
    // `ShardState` embeds the centers it decodes against; the rows follow in place.
    let centers = encode_shard_centers(manifest, &state)?;
    out.push(StageArtifact::build(
        digest,
        ArtifactKey::ShardState { shard: shard_id },
        |w| {
            w.sized(&centers)?;
            write_shard_body(w, manifest, &state)
        },
    )?);
    out.push(StageArtifact::build(
        digest,
        ArtifactKey::ShardCenters { shard: shard_id },
        |w| {
            w.raw(&centers);
            Ok(())
        },
    )?);
    let summary = ShardSummary::new(shard.total_shards, shard_id, &runs)?;
    out.push(Summary::Shard(summary).to_artifact(plan)?);
    Ok(out)
}

/// Derives the Unit Plan from complete shard summaries.
pub(crate) fn unit_plan(
    manifest: &IndexManifest,
    descriptor: &BuildDescriptor,
    plan: &BuildPlan,
    map: &ShardMap,
    parts: &[StageArtifact],
    parallelism: usize,
    check: Check<'_>,
) -> Result<UnitPlan> {
    let shard = plan.bind(manifest, descriptor)?;
    if map.plan_digest() != plan.digest() {
        return Err(invalid());
    }
    let runs = if shard.total_shards == 0 {
        Vec::new()
    } else {
        let Summary::Shard(summary) = Summary::merge_all(plan, parts)? else {
            return Err(invalid());
        };
        summary.into_runs(map, manifest)?
    };
    UnitPlanData::build(
        plan,
        &shard,
        map,
        &runs,
        manifest,
        manifest.vector_kernel()?,
        descriptor.options().sample_items,
        parallelism,
        check,
    )
}

// ============================================================================
// Build Unit inputs decoded from artifacts
// ============================================================================

/// Typed inputs of one unit, decoded and checked for completeness before any write.
#[derive(Default)]
struct ArtifactInputs {
    ids: Mutex<Vec<IdFrameEntry>>,
    locations: Mutex<Vec<(u32, Vec<ShardLocation>)>>,
    /// Each unit reads every input once, so the accessors move inputs out instead of cloning.
    centers: Mutex<HashMap<u32, Vec<(TreeKey, TrainedCentroid)>>>,
    state: Mutex<Option<ShardState>>,
    parents: Mutex<Option<Vec<Option<PartitionKey>>>>,
    level2: Mutex<HashMap<u32, Vec<Level2Node>>>,
    level2_parents: Option<Arc<HashMap<PartitionKey, PartitionKey>>>,
}

impl ArtifactInputs {
    fn decode(
        manifest: &IndexManifest,
        units: &UnitPlan,
        unit: u32,
        kind: UnitKind,
        inputs: Vec<StageArtifact>,
    ) -> Result<Self> {
        let dim = manifest.config().dimension();
        let mut out = Self::default();
        let (mut ids, mut locations) = (Vec::new(), Vec::new());
        let (mut centers, mut level2) = (HashMap::new(), HashMap::new());
        for (key, artifact) in dedup(inputs)? {
            if artifact.plan() != units.plan_digest() || !units.consumers(&key).contains(&unit) {
                return Err(invalid());
            }
            let payload = artifact.payload();
            match key {
                ArtifactKey::ScatterIds { .. } => decode_id_entries(payload, &mut ids)?,
                ArtifactKey::ShardLocations { shard, .. } => {
                    locations.push((shard, decode_shard_locations(payload)?));
                }
                ArtifactKey::ShardCenters { shard } => {
                    centers.insert(shard, decode_shard_centers(payload, manifest)?);
                }
                ArtifactKey::ShardState { .. } => {
                    let mut r = ScratchCursor::new(payload);
                    let centers = r.sized(payload.len())?;
                    *lock_mutex(&out.state) = Some(decode_shard_state(
                        centers,
                        Some(r.take(r.remaining())?),
                        manifest,
                    )?);
                }
                ArtifactKey::LeafParents { .. } => {
                    *lock_mutex(&out.parents) = Some(decode_leaf_parents(payload)?);
                }
                ArtifactKey::Level2 { group, .. } => {
                    level2.insert(group, decode_level2(payload, dim)?);
                }
                ArtifactKey::Level2Parents { .. } => {
                    out.level2_parents = Some(Arc::new(decode_level2_parents(payload)?));
                }
                _ => return Err(invalid()),
            }
        }

        // Completeness: every input the unit reads must be present.
        let has_centers = |shards: &[u32]| shards.iter().all(|s| centers.contains_key(s));
        let complete = match kind {
            UnitKind::Records { bucket } => {
                let expected = units.bucket_ids.get(bucket as usize).copied();
                let found: usize = locations.iter().map(|(_, l)| l.len()).sum();
                expected == Some(ids.len() as u64) && expected == Some(found as u64)
            }
            UnitKind::HeavyTree { tree } => {
                has_centers(&units.heavy_of(tree).ok_or_else(corrupt)?.shards)
            }
            UnitKind::Level2Plan { tree, group } => {
                let heavy = units.heavy_of(tree).ok_or_else(corrupt)?;
                has_centers(&heavy.groups.get(group as usize).ok_or_else(corrupt)?.shards)
            }
            UnitKind::LightTrees { shard } => has_centers(&[shard]),
            UnitKind::TreeTop { tree } => {
                let groups = units.heavy_of(tree).ok_or_else(corrupt)?.groups.len();
                level2.len() == groups
            }
            UnitKind::Leaves { .. } => {
                lock_mutex(&out.state).is_some() && lock_mutex(&out.parents).is_some()
            }
            UnitKind::Level2Emit { tree, group } => {
                let heavy = units.heavy_of(tree).ok_or_else(corrupt)?;
                has_centers(&heavy.groups.get(group as usize).ok_or_else(corrupt)?.shards)
                    && level2.contains_key(&group)
                    && out.level2_parents.is_some()
            }
        };
        if !complete {
            return Err(invalid());
        }
        locations.sort_unstable_by_key(|(s, _)| *s);
        *lock_mutex(&out.ids) = ids;
        *lock_mutex(&out.locations) = locations;
        *lock_mutex(&out.centers) = centers;
        *lock_mutex(&out.level2) = level2;
        Ok(out)
    }
}

impl UnitSource for ArtifactInputs {
    fn bucket_ids(&self, _bucket: u32, out: &mut Vec<IdFrameEntry>) -> Result<()> {
        out.append(&mut lock_mutex(&self.ids));
        Ok(())
    }

    fn bucket_locations(
        &self,
        _bucket: u32,
        visit: &mut dyn FnMut(u32, Vec<ShardLocation>) -> Result<()>,
    ) -> Result<()> {
        for (shard, locs) in std::mem::take(&mut *lock_mutex(&self.locations)) {
            visit(shard, locs)?;
        }
        Ok(())
    }

    fn shard_centers(&self, shard: u32) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
        lock_mutex(&self.centers).remove(&shard).ok_or_else(corrupt)
    }

    fn take_shard_state(&self, _shard: u32) -> Result<ShardState> {
        lock_mutex(&self.state).take().ok_or_else(corrupt)
    }

    fn take_leaf_parents(&self, _shard: u32) -> Result<Vec<Option<PartitionKey>>> {
        lock_mutex(&self.parents).take().ok_or_else(corrupt)
    }

    fn level2(&self, _tree: u32, group: u32) -> Result<Vec<Level2Node>> {
        lock_mutex(&self.level2).remove(&group).ok_or_else(corrupt)
    }

    fn level2_parents(&self, _tree: u32) -> Result<Arc<HashMap<PartitionKey, PartitionKey>>> {
        self.level2_parents.clone().ok_or_else(corrupt)
    }
}

/// Artifacts derived by one unit, encoded as it produces them.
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
    fn put_leaf_parents(&self, shard: u32, parents: Vec<Option<PartitionKey>>) -> Result<()> {
        self.push(ArtifactKey::LeafParents { shard }, |w| {
            w.len_u32(parents.len())?;
            for p in parents {
                w.u64(p.map_or(0, PartitionKey::get));
            }
            Ok(())
        })
    }

    fn put_level2(&self, tree: u32, group: u32, nodes: Vec<Level2Node>) -> Result<()> {
        self.push(ArtifactKey::Level2 { tree, group }, |w| {
            w.len_u32(nodes.len())?;
            for node in &nodes {
                w.u64(node.partition.get());
                w.centroid(self.dim, &node.centroid)?;
                w.len_u32(node.children.len())?;
                for child in &node.children {
                    w.u64(child.get());
                }
            }
            Ok(())
        })
    }

    fn put_level2_parents(
        &self,
        tree: u32,
        parents: HashMap<PartitionKey, PartitionKey>,
    ) -> Result<()> {
        let mut sorted: Vec<_> = parents.into_iter().collect();
        sorted.sort_unstable();
        self.push(ArtifactKey::Level2Parents { tree }, |w| {
            w.len_u32(sorted.len())?;
            for (child, parent) in sorted {
                w.u64(child.get());
                w.u64(parent.get());
            }
            Ok(())
        })
    }
}

fn pk(raw: u64) -> Result<PartitionKey> {
    PartitionKey::new(raw).map_err(|_| corrupt())
}

fn decode_leaf_parents(payload: &[u8]) -> Result<Vec<Option<PartitionKey>>> {
    let mut r = ScratchCursor::new(payload);
    let n = r.count(8)?;
    let out = (0..n)
        .map(|_| Ok(PartitionKey::new(r.u64()?).ok()))
        .collect::<Result<_>>()?;
    r.finish()?;
    Ok(out)
}

fn decode_level2(payload: &[u8], dim: usize) -> Result<Vec<Level2Node>> {
    let mut r = ScratchCursor::new(payload);
    let n = r.count(12 + dim * 4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let partition = pk(r.u64()?)?;
        let centroid = r.centroid(dim)?;
        let m = r.count(8)?;
        let children = (0..m).map(|_| pk(r.u64()?)).collect::<Result<_>>()?;
        out.push(Level2Node {
            partition,
            centroid,
            children,
        });
    }
    r.finish()?;
    Ok(out)
}

fn decode_level2_parents(payload: &[u8]) -> Result<HashMap<PartitionKey, PartitionKey>> {
    let mut r = ScratchCursor::new(payload);
    let n = r.count(16)?;
    let mut out = HashMap::with_capacity(n);
    let mut prev = 0_u64;
    for _ in 0..n {
        // Canonical bodies list children strictly ascending.
        let child = r.u64()?;
        if child <= prev {
            return Err(corrupt());
        }
        prev = child;
        out.insert(pk(child)?, pk(r.u64()?)?);
    }
    r.finish()?;
    Ok(out)
}

/// Runs one Build Unit under `grant`, returning its receipt and derived artifacts.
///
/// Inputs are validated before the unit writes anything. A terminal failure raised once the
/// unit runs is recorded in `BuildState` under the grant's epoch.
#[expect(
    clippy::too_many_arguments,
    reason = "binds the job identity, grant, plan, unit, inputs, snapshot, and options"
)]
pub(crate) async fn run_unit<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    grant: WriterGrant,
    units: UnitPlan,
    unit: u32,
    inputs: Vec<StageArtifact>,
    snapshot: InputSnapshot,
    options: &BulkWorkerOptions,
) -> Result<(UnitReceipt, Vec<StageArtifact>)> {
    options.validate()?;
    check_snapshot(&snapshot, descriptor)?;
    if units.digest() != grant.unit_plan() {
        return Err(invalid());
    }
    let spec = units.unit(unit)?;
    let trees = units.bind(index)?;
    let hard_limits = bulk.backend().hard_limits();
    let (manifest, units_c) = (index.clone(), units.clone());
    let inputs = Arc::new(
        bulk.compute(move |_| ArtifactInputs::decode(&manifest, &units_c, unit, spec.kind, inputs))
            .await?,
    );

    let fence = WriteFence::from(grant);
    let env = StageEnv::new(bulk, index, fence, options)?;
    env.check_fence().await?;

    let outputs = Arc::new(ArtifactOutputs {
        plan: units.plan_digest(),
        dim: index.config().dimension(),
        out: Mutex::new(Vec::new()),
    });
    let (pipeline, sender) = ChunkCommitPipeline::new(&env);
    let (manifest, units_c, outputs_c, inputs_c) = (
        index.clone(),
        units.clone(),
        Arc::clone(&outputs),
        Arc::clone(&inputs),
    );
    let (sample_items, parallelism) = (descriptor.options().sample_items, options.parallelism);
    let graph_memory = options.graph_memory_bytes;
    let records_per_batch = records_per_batch(&snapshot, options.memory_bytes);
    let body = env
        .spawn_cpu(move |ctrl| {
            let kernel: Arc<VectorKernel> = manifest.vector_kernel_arc()?;
            let graph_budget = GraphMemoryBudget::new(graph_memory);
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                units: &units_c,
                trees: &trees,
                hard_limits,
                sample_items,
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
    let tally = match pipeline.finish(body).await {
        Ok(tally) => tally,
        Err(error) => {
            record_failure(bulk, index, fence, error.kind()).await;
            return Err(error);
        }
    };
    let artifacts = std::mem::take(&mut *lock_mutex(&outputs.out));
    Ok((tally.into_receipt(fence, unit), artifacts))
}
