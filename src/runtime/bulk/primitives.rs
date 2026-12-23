//! Public Build Unit emission primitives (`emit_shard`, `emit_tree_top`, `emit_records`).
//!
//! Pure stages (`plan_from_sample`, `plan_coarse`, `route_plan_sample`,
//! `train_plan_bucket`, `finish_plan`, `scatter_records`, `merge_summaries`,
//! `shard_map`) run synchronously on [`BuildSpec`](crate::bulk::BuildSpec) with
//! zero backend dependency. Each emission primitive here decodes its plain row
//! shuffle or [`ShardUpper`] inputs into the shared unit bodies
//! ([`super::units`]), validates counts, ownership, and uniqueness before
//! touching `UnitAttempt`, and streams fenced serving KVs into the `Building`
//! index.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{BulkWorkerOptions, Error, OperationOptions, Record, Result, ShardOutput};
use crate::bulk::sharded::{
    BucketLocations, ShardRows, decode_shard_locations, decode_shard_slice,
    encode_shard_locations_by_bucket, verify_bucket_locations,
};
use crate::bulk::stage::{ShardMap, ShardUpper, UnitKind};
use crate::bulk::{UnitReceipt, WriterGrant};
use crate::search::numeric::VectorKernel;
use crate::storage::backend::Backend;
use crate::storage::values::{IndexManifest, UnitAttempt};

use super::BulkContext;
use super::units::{
    ChunkCommitPipeline, CommitSizing, ShardUpperEntries, SortedRecordSource, StageEnv,
    UnitChunkSender, UnitContext, emit_records_verified,
};

// ============================================================================
// Build Unit primitives
// ============================================================================

/// Validates worker options, Shard Map binding, and the requested unit's kind,
/// then constructs a [`StageEnv`] and checks the writer fence.
async fn preflight_unit<B: Backend, T>(
    bulk: &BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: &ShardMap,
    unit: u32,
    options: &BulkWorkerOptions,
    extract_kind: impl FnOnce(UnitKind) -> Option<T>,
) -> Result<(StageEnv<B>, T)> {
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(Error::invalid_argument());
    }
    let target = extract_kind(map.unit(unit)?.kind).ok_or_else(Error::invalid_argument)?;
    let env = StageEnv::new(bulk, index, grant, options)?;
    env.check_fence().await?;
    Ok((env, target))
}

/// Claims a fresh `UnitAttempt` for `unit` and runs `emit` on a compute worker
/// streaming into a bounded [`ChunkCommitPipeline`]. The plan sizes a unit's shard or
/// Record-ID bucket for a quarter of `memory_bytes`, so the pipeline takes up to half.
async fn run_unit_pipeline<B, T>(
    env: &StageEnv<B>,
    map: &ShardMap,
    heavy_trees: &[crate::storage::keys::TreeKey],
    unit: u32,
    options: &BulkWorkerOptions,
    emit: impl FnOnce(&OperationOptions, &UnitChunkSender<B>) -> Result<T> + Send + 'static,
) -> Result<(UnitAttempt, T)>
where
    B: Backend,
    T: Send + 'static,
{
    let attempt = env.begin_unit_attempt(map, heavy_trees, unit).await?;
    let lanes =
        CommitSizing::new(options, env.budget).lanes_within(options.memory_bytes as u64 / 2);
    let (pipeline, sender) = ChunkCommitPipeline::new(env, lanes);
    let unit_sender = sender.for_unit(unit, attempt);
    let body = env
        .admission
        .run(sender.stop().control(), move |ctrl| {
            emit(ctrl, &unit_sender)
        })
        .await;
    drop(sender);
    let output = pipeline.finish(body).await?;
    Ok((attempt, output))
}

/// Validates, deduplicates, and decodes the [`ShardUpper`] set for one multi-shard heavy tree
/// in `active_shards` order.
fn decode_tree_uppers(
    map: &ShardMap,
    tree: u32,
    dim: usize,
    uppers: Vec<ShardUpper>,
) -> Result<Vec<(u32, ShardUpperEntries)>> {
    let entry = map.heavy_tree(tree)?;
    if entry.active_shards.len() <= 1 {
        return Err(Error::invalid_argument());
    }
    let mut deduped: BTreeMap<u32, ShardUpper> = BTreeMap::new();
    for upper in uppers {
        if upper.plan() != map.plan_digest() || upper.tree() != tree {
            return Err(Error::invalid_argument());
        }
        match deduped.get(&upper.shard()) {
            Some(existing) if *existing != upper => return Err(Error::corruption()),
            Some(_) => {}
            None => {
                deduped.insert(upper.shard(), upper);
            }
        }
    }
    if deduped.len() != entry.active_shards.len() {
        return Err(Error::invalid_argument());
    }
    let mut decoded = Vec::with_capacity(entry.active_shards.len());
    for &shard in &entry.active_shards {
        let upper = deduped.remove(&shard).ok_or_else(Error::invalid_argument)?;
        decoded.push((shard, upper.decode_entries(dim)?));
    }
    Ok(decoded)
}

fn decode_checked_chunks<I>(
    chunks: I,
    check: &dyn Fn() -> Result<()>,
    mut decode_chunk: impl FnMut(&Bytes) -> Result<()>,
) -> Result<()>
where
    I: IntoIterator<Item = Result<Bytes>>,
{
    for (idx, chunk) in chunks.into_iter().enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        decode_chunk(&chunk?)?;
    }
    Ok(())
}

/// Runs one Wave 0 `EmitShard` Build Unit under `grant` over plain concatenable row chunks,
/// checking the writer fence before decoding and validating row count and ownership before
/// bumping `UnitAttempt` or writing.
pub(crate) async fn emit_shard<B, I>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    rows: I,
    options: &BulkWorkerOptions,
) -> Result<ShardOutput>
where
    B: Backend,
    I: IntoIterator<Item = Result<Bytes>> + Send + 'static,
{
    let plan = map.plan_digest();
    let dim = index.config().dimension();
    let (attempt, (tally, locations, upper)) = run_context_unit(
        bulk,
        index,
        grant,
        map,
        unit,
        options,
        |kind| match kind {
            UnitKind::EmitShard { shard } => Some(shard),
            _ => None,
        },
        move |shard, ctx, check| {
            let expected = ctx
                .map
                .shard_rows()
                .get(shard as usize)
                .copied()
                .filter(|&n| n > 0)
                .ok_or_else(Error::invalid_argument)?;
            let mut decoded = ShardRows::new(ctx.manifest.config().dimension());
            decode_checked_chunks(rows, check, |chunk| {
                decode_shard_slice(chunk, ctx.manifest, &mut decoded, Some(expected), check)
            })?;
            if decoded.rows.len() as u64 != expected {
                return Err(Error::invalid_argument());
            }
            Ok((shard, ctx.prepare_shard(shard, decoded, check)?))
        },
        move |(shard, prepared), ctx, unit_sender, check| {
            let out = ctx.emit_shard(prepared, unit_sender, check)?;
            let locations = encode_shard_locations_by_bucket(&out.locations)?;
            let upper = out
                .upper
                .map(|(tree, entries)| ShardUpper::new(plan, tree, shard, dim, &entries))
                .transpose()?;
            Ok((out.tally, locations, upper))
        },
    )
    .await?;
    Ok(ShardOutput {
        receipt: tally.into_receipt(grant, unit, attempt),
        locations,
        upper,
    })
}

/// Runs one Wave 1 `EmitTreeTop` Build Unit under `grant` over its [`ShardUpper`] inputs,
/// checking the writer fence before decoding and validating plan binding, duplicate equality,
/// and exact active-shard coverage before bumping `UnitAttempt` or writing.
pub(crate) async fn emit_tree_top<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    uppers: Vec<ShardUpper>,
    options: &BulkWorkerOptions,
) -> Result<UnitReceipt> {
    let (attempt, tally) = run_context_unit(
        bulk,
        index,
        grant,
        map,
        unit,
        options,
        |kind| match kind {
            UnitKind::EmitTreeTop { tree } => Some(tree),
            _ => None,
        },
        move |tree, ctx, check| {
            let decoded =
                decode_tree_uppers(ctx.map, tree, ctx.manifest.config().dimension(), uppers)?;
            ctx.prepare_tree_top(tree, decoded, check)
        },
        move |prepared, ctx, unit_sender, check| ctx.emit_tree_top(&prepared, unit_sender, check),
    )
    .await?;
    Ok(tally.into_receipt(grant, unit, attempt))
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared prepare-and-emit driver for EmitShard and EmitTreeTop units"
)]
async fn run_context_unit<B, K, P, R>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    options: &BulkWorkerOptions,
    match_kind: impl FnOnce(UnitKind) -> Option<K>,
    prepare: impl FnOnce(K, &UnitContext<'_>, &(dyn Fn() -> Result<()> + Sync)) -> Result<P>
    + Send
    + 'static,
    emit: impl FnOnce(
        P,
        &UnitContext<'_>,
        &UnitChunkSender<B>,
        &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<R>
    + Send
    + 'static,
) -> Result<(UnitAttempt, R)>
where
    B: Backend,
    K: Send + 'static,
    P: Send + 'static,
    R: Send + 'static,
{
    let (env, key) = preflight_unit(bulk, index, grant, &map, unit, options, match_kind).await?;
    let hard_limits = bulk.backend().hard_limits();
    let parallelism = options.parallelism;
    let (manifest, map_c) = (index.clone(), map.clone());
    let (heavy_trees, kernel, prepared) = env
        .spawn_cpu(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            let heavy_trees = map_c.bind(&manifest)?;
            let kernel: Arc<VectorKernel> = manifest.vector_kernel_arc()?;
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                map: &map_c,
                heavy_trees: &heavy_trees,
                hard_limits,
                parallelism,
            };
            let prepared = prepare(key, &ctx, &check)?;
            Ok((heavy_trees, kernel, prepared))
        })
        .await?;

    let (manifest, map_c, heavy_c) = (index.clone(), map.clone(), Arc::clone(&heavy_trees));
    run_unit_pipeline(
        &env,
        &map,
        &heavy_trees,
        unit,
        options,
        move |ctrl, unit_sender| {
            let check = || crate::runtime::check_control(ctrl);
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                map: &map_c,
                heavy_trees: &heavy_c,
                hard_limits,
                parallelism,
            };
            emit(prepared, &ctx, unit_sender, &check)
        },
    )
    .await
}

/// Runs one Wave 1 `EmitRecords` Build Unit under `grant`, checking the writer fence before
/// decoding and joining plain concatenable `locations` chunks against a strictly ascending
/// Record-ID stream of `records`.
#[expect(
    clippy::too_many_arguments,
    reason = "binds the job identity, grant, map, unit, locations, record stream, and worker options"
)]
pub(crate) async fn emit_records<B, L, R>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    locations: L,
    records: R,
    options: &BulkWorkerOptions,
) -> Result<UnitReceipt>
where
    B: Backend,
    L: IntoIterator<Item = Result<Bytes>> + Send + 'static,
    R: IntoIterator<Item = Result<Record>> + Send + 'static,
{
    let (env, bucket) =
        preflight_unit(bulk, index, grant, &map, unit, options, |kind| match kind {
            UnitKind::EmitRecords { bucket } => Some(bucket),
            _ => None,
        })
        .await?;

    let hard_limits = bulk.backend().hard_limits();
    let (manifest, map_c) = (index.clone(), map.clone());
    let (heavy_trees, locs) = env
        .spawn_cpu(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            let heavy_trees = map_c.bind(&manifest)?;
            let expected = map_c
                .bucket_ids()
                .get(bucket as usize)
                .copied()
                .filter(|&n| n > 0)
                .ok_or_else(Error::invalid_argument)?;
            let mut locs = BucketLocations::default();
            decode_checked_chunks(locations, &check, |chunk| {
                decode_shard_locations(chunk, &manifest, &mut locs, Some(expected), &check)
            })?;
            if locs.len() as u64 != expected {
                return Err(Error::invalid_argument());
            }
            // Global Record-ID uniqueness and bucket ownership are verified before claiming `UnitAttempt`.
            verify_bucket_locations(bucket, &map_c, &mut locs)?;
            Ok((heavy_trees, locs))
        })
        .await?;

    let manifest = index.clone();
    let (attempt, tally) = run_unit_pipeline(
        &env,
        &map,
        &heavy_trees,
        unit,
        options,
        move |ctrl, unit_sender| {
            let check = || crate::runtime::check_control(ctrl);
            emit_records_verified(
                &manifest,
                hard_limits,
                locs,
                SortedRecordSource::Records(Box::new(records.into_iter())),
                unit_sender,
                &check,
            )
        },
    )
    .await?;
    Ok(tally.into_receipt(grant, unit, attempt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        BulkBuildOptions, ErrorKind, IndexConfig, LogicalIndexId, Metric, PartitionKey,
    };
    use crate::bulk::plan::{HeavyTreePlan, PackedI8Centers, ShardPlan};
    use crate::bulk::stage::{BuildPlan, ShardMapData};
    use crate::search::numeric::TrainedCentroid;
    use crate::storage::keys::TreeKey;
    use crate::storage::values::IndexLifecycle;

    #[test]
    fn decode_tree_uppers_dedups_and_rejects_conflicts_and_mismatches() {
        let cfg = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_internal_partition_entries(2, 4)
            .unwrap();
        let manifest = IndexManifest::new(
            IndexLifecycle::Building,
            LogicalIndexId::new(1).unwrap(),
            cfg,
            [9_u8; 32],
        )
        .unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let shard_plan = ShardPlan {
            heavy_trees: vec![HeavyTreePlan {
                tree_key: TreeKey::encode(&[], &[]).unwrap(),
                shard_start: 0,
                shard_count: 2,
                centers: PackedI8Centers::from_flat_f32(2, &[0.0, 0.0, 10.0, 0.0]).unwrap(),
                shard_offsets: Vec::new(),
                super_centers: PackedI8Centers::empty(2),
                super_children: Vec::new(),
            }],
            total_shards: 2,
            ..ShardPlan::default()
        };
        let plan =
            BuildPlan::new(&manifest, BulkBuildOptions::new(), 1, shard_plan.clone()).unwrap();
        let map =
            ShardMapData::build(&plan, &shard_plan, &manifest, kernel, &[3, 3], vec![6]).unwrap();

        let c0 = TrainedCentroid::new(vec![0.0, 0.0], 0.0).unwrap();
        let c1 = TrainedCentroid::new(vec![10.0, 0.0], 0.0).unwrap();
        let c1_alt = TrainedCentroid::new(vec![11.0, 0.0], 0.0).unwrap();
        let u0 = ShardUpper::new(
            map.plan_digest(),
            0,
            0,
            2,
            &[(PartitionKey::new(2).unwrap(), c0)],
        )
        .unwrap();
        let u1 = ShardUpper::new(
            map.plan_digest(),
            0,
            1,
            2,
            &[(PartitionKey::new(3).unwrap(), c1)],
        )
        .unwrap();
        let u1_conflict = ShardUpper::new(
            map.plan_digest(),
            0,
            1,
            2,
            &[(PartitionKey::new(3).unwrap(), c1_alt)],
        )
        .unwrap();
        let foreign_plan = ShardUpper::new(
            [0x55; 32],
            0,
            0,
            2,
            &[(
                PartitionKey::new(2).unwrap(),
                TrainedCentroid::new(vec![0.0, 0.0], 0.0).unwrap(),
            )],
        )
        .unwrap();
        let wrong_tree = ShardUpper::new(
            map.plan_digest(),
            1,
            0,
            2,
            &[(
                PartitionKey::new(2).unwrap(),
                TrainedCentroid::new(vec![0.0, 0.0], 0.0).unwrap(),
            )],
        )
        .unwrap();

        // Exact duplicate collapses cleanly.
        let ok = decode_tree_uppers(&map, 0, 2, vec![u0.clone(), u1.clone(), u0.clone()]).unwrap();
        assert_eq!(ok.len(), 2);

        // Conflicting `ShardUpper` for the same `(tree, shard)` fails as `Corruption`.
        assert_eq!(
            decode_tree_uppers(&map, 0, 2, vec![u0.clone(), u1, u1_conflict])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        // Missing active shard, wrong plan, or wrong tree fail as `InvalidArgument`.
        assert_eq!(
            decode_tree_uppers(&map, 0, 2, vec![u0.clone()])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            decode_tree_uppers(&map, 0, 2, vec![foreign_plan, u0.clone()])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            decode_tree_uppers(&map, 0, 2, vec![wrong_tree, u0])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
