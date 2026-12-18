//! Public Build Unit emission primitives (`emit_shard`, `emit_tree_top`, `emit_records`).
//!
//! Pure stages (`plan_from_sample`, `scatter_records`, `merge_summaries`, `shard_map`) run
//! synchronously on [`BuildSpec`](crate::bulk::BuildSpec) with zero backend dependency.
//! Each emission primitive here decodes its plain row shuffle or [`ShardUpper`] inputs into
//! the shared unit bodies ([`super::bulk_units`]), validates counts, ownership, and
//! uniqueness before touching `UnitAttempt`, and streams fenced serving KVs into the
//! `Building` index.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use bytes::Bytes;

use crate::api::{BulkWorkerOptions, Error, PartitionKey, Record, Result, ShardOutput};
use crate::bulk::sharded::{
    BucketLocations, ShardRows, decode_shard_locations, decode_shard_slice,
    encode_shard_locations_by_bucket, verify_bucket_locations,
};
use crate::bulk::stage::{ShardMap, ShardUpper, UnitKind};
use crate::bulk::{UnitReceipt, WriterGrant, lock_mutex};
use crate::search::numeric::{TrainedCentroid, VectorKernel};
use crate::storage::backend::Backend;
use crate::storage::values::IndexManifest;

use super::bulk_units::{
    ChunkCommitPipeline, SortedRecordSource, StageEnv, UnitContext, UnitSink, UnitSource,
    emit_prepared_unit, emit_records_verified, prepare_unit_body,
};
use super::{BulkContext, WriteFence, corrupt};

fn invalid() -> Error {
    Error::invalid_argument()
}

// ============================================================================
// Typed Build Unit sources and sinks
// ============================================================================

/// Single-shard row source decoded from plain concatenable `ScatterRows` byte chunks.
struct ShardRowsSource(Mutex<Option<ShardRows>>);

impl UnitSource for ShardRowsSource {
    fn take_shard_rows(&self, _shard: u32) -> Result<ShardRows> {
        lock_mutex(&self.0).take().ok_or_else(corrupt)
    }

    fn take_shard_upper(
        &self,
        _tree: u32,
        _shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        Err(corrupt())
    }
}

/// Multi-shard heavy-tree upper centroid source decoded from deduplicated [`ShardUpper`] inputs.
struct ShardUpperSource(Mutex<HashMap<u32, Vec<(PartitionKey, TrainedCentroid)>>>);

impl UnitSource for ShardUpperSource {
    fn take_shard_rows(&self, _shard: u32) -> Result<ShardRows> {
        Err(corrupt())
    }

    fn take_shard_upper(
        &self,
        _tree: u32,
        shard: u32,
    ) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
        lock_mutex(&self.0).remove(&shard).ok_or_else(corrupt)
    }
}

/// Derived outputs captured from one Wave 0 `EmitShard` unit: plain single-allocation
/// per-bucket location slices and an optional [`ShardUpper`].
struct ShardUnitSink {
    plan: [u8; 32],
    dim: usize,
    locations: Mutex<Vec<(u32, Bytes)>>,
    upper: Mutex<Option<ShardUpper>>,
}

impl UnitSink for ShardUnitSink {
    fn put_shard_locations(&self, _shard: u32, by_bucket: Vec<BucketLocations>) -> Result<()> {
        let encoded = encode_shard_locations_by_bucket(&by_bucket)?;
        *lock_mutex(&self.locations) = encoded;
        Ok(())
    }

    fn put_shard_upper(
        &self,
        tree: u32,
        shard: u32,
        entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()> {
        let upper = ShardUpper::new(self.plan, tree, shard, self.dim, &entries)?;
        let mut slot = lock_mutex(&self.upper);
        if slot.is_some() {
            return Err(corrupt());
        }
        *slot = Some(upper);
        Ok(())
    }
}

/// Sink for Wave 1 `EmitTreeTop` units, which emit no derived outputs.
struct TreeTopUnitSink;

impl UnitSink for TreeTopUnitSink {
    fn put_shard_locations(&self, _shard: u32, _by_bucket: Vec<BucketLocations>) -> Result<()> {
        Err(corrupt())
    }

    fn put_shard_upper(
        &self,
        _tree: u32,
        _shard: u32,
        _entries: Vec<(PartitionKey, TrainedCentroid)>,
    ) -> Result<()> {
        Err(corrupt())
    }
}

// ============================================================================
// Build Unit primitives
// ============================================================================

/// Runs a validated Wave 0 (`EmitShard`) or Wave 1 (`EmitTreeTop`) unit through the shared
/// fence check, body preparation, `UnitAttempt` claim, and pipelined KV emission path.
#[expect(
    clippy::too_many_arguments,
    reason = "shares unit execution across emit_shard and emit_tree_top without boxing an extra struct"
)]
async fn run_prepared_unit<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    heavy_trees: Arc<Vec<crate::storage::keys::TreeKey>>,
    unit: u32,
    kind: UnitKind,
    source: Arc<dyn UnitSource + Send + Sync>,
    sink: Arc<dyn UnitSink + Send + Sync>,
    options: &BulkWorkerOptions,
) -> Result<UnitReceipt> {
    let hard_limits = bulk.backend().hard_limits();
    let fence = WriteFence::from(grant);
    let env = StageEnv::new(bulk, index, fence, options)?;
    env.check_fence().await?;

    let parallelism = options.parallelism;
    let (manifest, map_c, heavy_c) = (index.clone(), map.clone(), Arc::clone(&heavy_trees));
    let prepared = env
        .spawn_cpu(move |ctrl| {
            let kernel: Arc<VectorKernel> = manifest.vector_kernel_arc()?;
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                map: &map_c,
                heavy_trees: &heavy_c,
                hard_limits,
                parallelism,
            };
            prepare_unit_body(&ctx, kind, source.as_ref(), &|| {
                crate::runtime::check_control(ctrl)
            })
        })
        .await?;

    let attempt = env.begin_unit_attempt(&map, &heavy_trees, unit).await?;

    let (pipeline, sender) = ChunkCommitPipeline::new(&env);
    let unit_sender = sender.for_unit(unit, attempt);
    drop(sender);
    let (manifest, map_c) = (index.clone(), map.clone());
    let body = env
        .spawn_cpu(move |ctrl| {
            let kernel: Arc<VectorKernel> = manifest.vector_kernel_arc()?;
            let ctx = UnitContext {
                manifest: &manifest,
                kernel: &kernel,
                map: &map_c,
                heavy_trees: &heavy_trees,
                hard_limits,
                parallelism,
            };
            emit_prepared_unit(&ctx, prepared, sink.as_ref(), &unit_sender, &|| {
                crate::runtime::check_control(ctrl)
            })
        })
        .await;
    let tally = pipeline.finish(body).await?;
    Ok(tally.into_receipt(grant, unit, attempt))
}

/// Validates, deduplicates, and decodes the [`ShardUpper`] set for one multi-shard heavy tree.
fn decode_tree_uppers(
    map: &ShardMap,
    tree: u32,
    dim: usize,
    uppers: Vec<ShardUpper>,
) -> Result<HashMap<u32, Vec<(PartitionKey, TrainedCentroid)>>> {
    let entry = map.heavy_tree(tree)?;
    if entry.active_shards.len() <= 1 {
        return Err(invalid());
    }
    let mut deduped: BTreeMap<u32, ShardUpper> = BTreeMap::new();
    for upper in uppers {
        if upper.plan() != map.plan_digest() || upper.tree() != tree {
            return Err(invalid());
        }
        match deduped.get(&upper.shard()) {
            Some(existing) if *existing != upper => return Err(corrupt()),
            Some(_) => {}
            None => {
                deduped.insert(upper.shard(), upper);
            }
        }
    }
    if deduped.len() != entry.active_shards.len()
        || !entry.active_shards.iter().all(|s| deduped.contains_key(s))
    {
        return Err(invalid());
    }
    let mut decoded = HashMap::with_capacity(deduped.len());
    for (shard, upper) in deduped {
        decoded.insert(shard, upper.decode_entries(dim)?);
    }
    Ok(decoded)
}

/// Runs one Wave 0 `EmitShard` Build Unit under `grant` over plain concatenable row chunks,
/// validating decoded row count and ownership before bumping `UnitAttempt` or writing.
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
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let spec = map.unit(unit)?;
    let UnitKind::EmitShard { shard } = spec.kind else {
        return Err(invalid());
    };
    let (manifest, map_c) = (index.clone(), map.clone());
    let (heavy_trees, source) = bulk
        .compute(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            let heavy_trees = map_c.bind(&manifest)?;
            let expected = map_c
                .shard_rows()
                .get(shard as usize)
                .copied()
                .filter(|&n| n > 0)
                .ok_or_else(invalid)?;
            let mut decoded = ShardRows::new(manifest.config().dimension());
            for (idx, chunk) in rows.into_iter().enumerate() {
                if idx.is_multiple_of(256) {
                    check()?;
                }
                let chunk = chunk?;
                decode_shard_slice(&chunk, &manifest, &mut decoded, Some(expected), &check)?;
            }
            if decoded.rows.len() as u64 != expected {
                return Err(invalid());
            }
            Ok((
                heavy_trees,
                Arc::new(ShardRowsSource(Mutex::new(Some(decoded))))
                    as Arc<dyn UnitSource + Send + Sync>,
            ))
        })
        .await?;

    let sink = Arc::new(ShardUnitSink {
        plan: map.plan_digest(),
        dim: index.config().dimension(),
        locations: Mutex::new(Vec::new()),
        upper: Mutex::new(None),
    });
    let receipt = run_prepared_unit(
        bulk,
        index,
        grant,
        map,
        heavy_trees,
        unit,
        spec.kind,
        source,
        Arc::clone(&sink) as Arc<dyn UnitSink + Send + Sync>,
        options,
    )
    .await?;
    let locations = std::mem::take(&mut *lock_mutex(&sink.locations));
    let upper = lock_mutex(&sink.upper).take();
    Ok(ShardOutput {
        receipt,
        locations,
        upper,
    })
}

/// Runs one Wave 1 `EmitTreeTop` Build Unit under `grant` over its [`ShardUpper`] inputs,
/// validating plan binding, duplicate equality, and exact active-shard coverage before
/// bumping `UnitAttempt` or writing.
pub(crate) async fn emit_tree_top<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    grant: WriterGrant,
    map: ShardMap,
    unit: u32,
    uppers: Vec<ShardUpper>,
    options: &BulkWorkerOptions,
) -> Result<UnitReceipt> {
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let spec = map.unit(unit)?;
    let UnitKind::EmitTreeTop { tree } = spec.kind else {
        return Err(invalid());
    };
    let (manifest, map_c) = (index.clone(), map.clone());
    let (heavy_trees, source) = bulk
        .compute(move |_| {
            let heavy_trees = map_c.bind(&manifest)?;
            let decoded = decode_tree_uppers(&map_c, tree, manifest.config().dimension(), uppers)?;
            Ok((
                heavy_trees,
                Arc::new(ShardUpperSource(Mutex::new(decoded)))
                    as Arc<dyn UnitSource + Send + Sync>,
            ))
        })
        .await?;

    run_prepared_unit(
        bulk,
        index,
        grant,
        map,
        heavy_trees,
        unit,
        spec.kind,
        source,
        Arc::new(TreeTopUnitSink),
        options,
    )
    .await
}

/// Runs one Wave 1 `EmitRecords` Build Unit under `grant`, joining plain concatenable
/// `locations` chunks against a strictly ascending Record-ID stream of `records`.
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
    options.validate()?;
    if map.digest() != grant.shard_map() {
        return Err(invalid());
    }
    let UnitKind::EmitRecords { bucket } = map.unit(unit)?.kind else {
        return Err(invalid());
    };
    let hard_limits = bulk.backend().hard_limits();
    let (manifest, map_c) = (index.clone(), map.clone());
    let (heavy_trees, locs) = bulk
        .compute(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            let heavy_trees = map_c.bind(&manifest)?;
            let expected = map_c
                .bucket_ids()
                .get(bucket as usize)
                .copied()
                .filter(|&n| n > 0)
                .ok_or_else(invalid)?;
            let mut locs = BucketLocations::default();
            for (idx, chunk) in locations.into_iter().enumerate() {
                if idx.is_multiple_of(256) {
                    check()?;
                }
                let chunk = chunk?;
                decode_shard_locations(&chunk, &manifest, &mut locs, Some(expected), &check)?;
            }
            if locs.len() as u64 != expected {
                return Err(invalid());
            }
            // Global Record-ID uniqueness and bucket ownership are verified before claiming `UnitAttempt`.
            verify_bucket_locations(bucket, &map_c, &mut locs)?;
            Ok((heavy_trees, locs))
        })
        .await?;

    let fence = WriteFence::from(grant);
    let env = StageEnv::new(bulk, index, fence, options)?;
    let attempt = env.begin_unit_attempt(&map, &heavy_trees, unit).await?;

    let (pipeline, sender) = ChunkCommitPipeline::new(&env);
    let unit_sender = sender.for_unit(unit, attempt);
    drop(sender);
    let manifest = index.clone();
    let body = env
        .spawn_cpu(move |ctrl| {
            let check = || crate::runtime::check_control(ctrl);
            emit_records_verified(
                &manifest,
                hard_limits,
                locs,
                SortedRecordSource::Records(Box::new(records.into_iter())),
                &unit_sender,
                &check,
            )
        })
        .await;
    let tally = pipeline.finish(body).await?;
    Ok(tally.into_receipt(grant, unit, attempt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BulkBuildOptions, ErrorKind, IndexConfig, LogicalIndexId, Metric};
    use crate::bulk::plan::{HeavyTreePlan, PackedI8Centers, ShardPlan};
    use crate::bulk::stage::{BuildPlan, ShardMapData};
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
        let plan = BuildPlan::new(
            &manifest,
            BulkBuildOptions::new(),
            1 << 20,
            1,
            shard_plan.clone(),
        )
        .unwrap();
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
