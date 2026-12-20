//! Record-stream scatter ingestion, leaf construction, upper-tree planning and
//! encoding, bucket location verification, and shared stage/spill codecs.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use bytes::Bytes;
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::{
    BulkBuildOptions, DataType, Error, ErrorKind, MAX_RECORD_ID_BYTES, PartitionKey, Record,
    Result, TreeId,
};
use crate::runtime::lock_mutex;
use crate::search::numeric::{TrainedCentroid, VectorKernel, compare_finite};
use crate::storage::backend::{Backend, HardLimits};
use crate::storage::bulk_emit::{
    EmittedBatch, EncodedPartitionBatch, LeafTarget, TreeBatchEmitter, encode_internal_partition,
    validate_record_limits,
};
use crate::storage::keys::{MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{IndexManifest, MAX_VALUE_BYTES, source};

use super::clustering::{
    self, ClusteringProfile, DistScalar, dispatch_clustering_metric, max_abs_finite,
    train_centers_flat_with_profile,
};
use super::plan::{LightShardBounds, RouteScratch, SAMPLE_SEED, ShardPlan};
use super::refine::refine_tree_leaves_flat;
use super::stage::{HeavyTreeEntry, ShardMap};

const PARALLEL_PARTITION_MIN_ITEMS: usize = 1_024;

fn run_scoped_workers<R: Send>(
    workers: usize,
    count: usize,
    worker_loop: impl Fn() -> Vec<(usize, Result<R>)> + Sync,
) -> Result<Vec<R>> {
    let batches = std::thread::scope(|scope| -> Result<Vec<_>> {
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(&worker_loop)).collect();
        let mut all = Vec::with_capacity(workers);
        all.push(worker_loop());
        for handle in handles {
            all.push(handle.join().map_err(|_| Error::new(ErrorKind::Other))?);
        }
        Ok(all)
    })?;
    let mut ordered: Vec<Option<Result<R>>> = (0..count).map(|_| None).collect();
    for batch in batches {
        for (idx, res) in batch {
            ordered[idx] = Some(res);
        }
    }
    if let Some(err) = ordered.iter_mut().find_map(|slot| {
        slot.as_ref()
            .is_some_and(Result::is_err)
            .then(|| slot.take().and_then(Result::err))
            .flatten()
    }) {
        return Err(err);
    }
    ordered
        .into_iter()
        .map(|slot| slot.ok_or_else(|| Error::new(ErrorKind::Other))?)
        .collect()
}

/// Runs `f` over dynamically work-stolen immutable slice chunks using `workers`-bounded
/// scoped OS threads, returning chunk outputs in exact ascending input order.
pub(super) fn parallel_chunks<T, R, F>(items: &[T], workers: usize, f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &[T]) -> Result<R> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = workers.max(1).min(items.len());
    if workers == 1 {
        return Ok(vec![f(0, items)?]);
    }
    let chunk_size = items.len().div_ceil(workers.saturating_mul(8)).max(1);
    let num_chunks = items.len().div_ceil(chunk_size);
    let next_chunk = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);

    run_scoped_workers(workers.min(num_chunks), num_chunks, || {
        let mut local = Vec::new();
        while !failed.load(AtomicOrdering::Relaxed) {
            let chunk_idx = next_chunk.fetch_add(1, AtomicOrdering::Relaxed);
            if chunk_idx >= num_chunks {
                break;
            }
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(items.len());
            let res = f(start, &items[start..end]);
            if res.is_err() {
                failed.store(true, AtomicOrdering::Relaxed);
            }
            local.push((chunk_idx, res));
        }
        local
    })
}

/// Metadata for one compact routing row; its vector components live in `ShardRows::vectors`.
///
/// `fields` holds only the row's non-Tree-Key fields as canonical
/// [`source::encode_leaf_row_fields`] bytes (empty iff the schema has no non-Tree-Key fields),
/// validated where rows enter from scratch or artifacts, so leaf emission copies them into
/// `LeafEntry` values undecoded; the Record ID and Tree Key are never repeated inside it.
/// `record_fp` is the [`source::record_fingerprint`] of the source record (whose raw vector
/// the stored rotated vector no longer reveals); Wave 0 copies it into the row's
/// `ShardLocations` entry so `EmitRecords` can reject a record that differs from the one its
/// Leaf Entry was coded from.
#[derive(Clone)]
pub(crate) struct CompactMeta {
    pub tree_key: TreeKey,
    pub id: Bytes,
    pub fields: Bytes,
    pub record_fp: u64,
}

/// Contiguous column-style storage for one Coarse Shard's routing rows.
///
/// Invariant: `vectors` holds exactly `rows.len() * dim` components and row `i`'s vector is
/// `vectors[i * dim..(i + 1) * dim]`; rows are only appended, never reordered or removed.
#[derive(Clone)]
pub(crate) struct ShardRows {
    pub dim: usize,
    pub rows: Vec<CompactMeta>,
    pub vectors: Vec<f32>,
}

impl ShardRows {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            rows: Vec::new(),
            vectors: Vec::new(),
        }
    }

    pub(super) fn push_packed(&mut self, meta: CompactMeta, rot_vec: &[f32]) {
        self.vectors.extend_from_slice(rot_vec);
        self.rows.push(meta);
    }

    /// Returns the rotated vector of row `row_idx`.
    #[must_use]
    pub(crate) fn vector(&self, row_idx: usize) -> &[f32] {
        let start = row_idx * self.dim;
        &self.vectors[start..start + self.dim]
    }

    pub(crate) fn append(&mut self, other: Self) {
        if self.rows.is_empty() {
            *self = other;
            return;
        }
        self.vectors.extend_from_slice(&other.vectors);
        self.rows.extend(other.rows);
    }

    /// Resident heap bytes held by this chunk's rotated vectors and metadata.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> u64 {
        let vec_bytes = (self.vectors.len() as u64).saturating_mul(size_of::<f32>() as u64);
        let meta_fixed = (self.rows.len() as u64).saturating_mul(size_of::<CompactMeta>() as u64);
        let meta_var = self.rows.iter().fold(0_u64, |acc, r| {
            acc.saturating_add(r.tree_key.as_bytes().len() as u64)
                .saturating_add(r.id.len() as u64)
                .saturating_add(r.fields.len() as u64)
        });
        vec_bytes
            .saturating_add(meta_fixed)
            .saturating_add(meta_var)
    }
}

/// Output of scattering one record stream into compact routing shards and per-bucket ID counts.
pub(crate) struct ScatterIngest {
    pub rows_by_shard: Vec<ShardRows>,
    pub bucket_counts: Vec<u64>,
    pub record_count: u64,
    /// Sum of per-record variable Wave 1 resident bytes (`estimated_record_bytes + id.len()`).
    pub wave1_var_bytes: u64,
}

struct RouteCounts {
    shard_counts: Vec<u64>,
    bucket_counts: Vec<u64>,
    record_count: u64,
    wave1_var_bytes: u64,
}

/// Validates and routes one stream of source [`Record`]s, invoking
/// `on_routed(shard, meta, rot_vec)` for every routed row and returning its routed counts
/// and Wave 1 variable byte total.
fn route_records_stream(
    records: impl IntoIterator<Item = Result<Record>>,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    plan: &ShardPlan,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
    mut on_routed: impl FnMut(usize, CompactMeta, &[f32]) -> Result<()>,
) -> Result<RouteCounts> {
    let config = manifest.config();
    let dim = config.dimension();
    let num_shards = plan.total_shards as usize;
    let num_buckets = plan.id_bucket_count() as usize;
    let empty_tree_key = if config.tree_key_fields().is_empty() {
        Some(TreeKey::encode(&[], &[])?)
    } else {
        None
    };
    let empty_heavy_idx = empty_tree_key
        .as_ref()
        .and_then(|tk| plan.heavy_tree_index(tk));
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();

    let mut shard_counts = vec![0_u64; num_shards];
    let mut bucket_counts = vec![0_u64; num_buckets];
    let mut record_count = 0_u64;
    let mut wave1_var_bytes = 0_u64;
    let mut rot_vec = vec![0.0_f32; dim];
    let mut route_scratch = RouteScratch::new(dim)?;

    for item in records {
        if record_count.is_multiple_of(256) {
            check()?;
        }
        let mut record = item?;
        record.validate(dim, config.fields())?;

        let (tree_key, heavy_idx) = match &empty_tree_key {
            Some(tk) => (tk.clone(), empty_heavy_idx),
            None => {
                let tk = source::project_tree_key(manifest, record.fields())?;
                let h = plan.heavy_tree_index(&tk);
                (tk, h)
            }
        };
        let rec_bytes = validate_record_limits(manifest, hard_limits, &record, &tree_key)?;
        wave1_var_bytes = wave1_var_bytes
            .saturating_add(rec_bytes as u64)
            .saturating_add(record.id().len() as u64);

        let bucket = plan.id_bucket(record.id()) as usize;
        let count_slot = bucket_counts
            .get_mut(bucket)
            .ok_or_else(Error::corruption)?;
        *count_slot = count_slot
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

        let packed_fields = if has_leaf_fields {
            Bytes::from(source::encode_leaf_row_fields(manifest, record.fields())?)
        } else {
            Bytes::new()
        };

        let record_fp = source::record_fingerprint_and_widen_into(config, &record, &mut rot_vec)?;
        kernel.preprocess_validated_in_place(&mut rot_vec)?;
        let shard = match heavy_idx {
            Some(h_idx) => plan.route_heavy_one(
                kernel,
                h_idx,
                &rot_vec,
                record.id().as_ref(),
                &mut route_scratch,
            )?,
            None => plan.route_light_shard(&tree_key)?,
        } as usize;
        let shard_slot = shard_counts.get_mut(shard).ok_or_else(Error::corruption)?;
        *shard_slot = shard_slot
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        on_routed(
            shard,
            CompactMeta {
                tree_key,
                id: record.id().clone(),
                fields: packed_fields,
                record_fp,
            },
            &rot_vec,
        )?;
        record_count = record_count
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    }
    Ok(RouteCounts {
        shard_counts,
        bucket_counts,
        record_count,
        wave1_var_bytes,
    })
}

/// Validates and scatters one stream of source [`Record`]s into resident per-shard
/// [`ShardRows`] and Record-ID bucket counts for the local driver.
pub(crate) fn ingest_records(
    records: impl IntoIterator<Item = Result<Record>>,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    plan: &ShardPlan,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ScatterIngest> {
    let dim = manifest.config().dimension();
    let num_shards = plan.total_shards as usize;
    let mut rows_by_shard: Vec<ShardRows> = (0..num_shards).map(|_| ShardRows::new(dim)).collect();
    let counts = route_records_stream(
        records,
        manifest,
        kernel,
        plan,
        hard_limits,
        check,
        |shard, meta, rot_vec| {
            rows_by_shard[shard].push_packed(meta, rot_vec);
            Ok(())
        },
    )?;
    Ok(ScatterIngest {
        rows_by_shard,
        bucket_counts: counts.bucket_counts,
        record_count: counts.record_count,
        wave1_var_bytes: counts.wave1_var_bytes,
    })
}

/// Streams validated, self-delimiting routed row bytes to `emit_row(source_shard, bytes)`
/// in O(1) scratch memory, returning `(shard_counts, bucket_counts)`.
pub(crate) fn scatter_records_stream(
    records: impl IntoIterator<Item = Result<Record>>,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    plan: &ShardPlan,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
    mut emit_row: impl FnMut(u32, &[u8]) -> Result<()>,
) -> Result<(Vec<u64>, Vec<u64>)> {
    let dim = manifest.config().dimension();
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let mut row_buf = Encoder::with_capacity(dim.saturating_mul(4).saturating_add(128));
    let counts = route_records_stream(
        records,
        manifest,
        kernel,
        plan,
        hard_limits,
        check,
        |shard, meta, rot_vec| {
            row_buf.clear();
            write_compact_row(&mut row_buf, has_leaf_fields, &meta, rot_vec)?;
            emit_row(shard as u32, row_buf.as_bytes())
        },
    )?;
    Ok((counts.shard_counts, counts.bucket_counts))
}

/// Validates and sorts a bucket's `ShardLocations` in strict ascending Record-ID order,
/// rejecting misrouted buckets with `Corruption` and duplicate Record IDs with
/// `RecordAlreadyExists` before any backend write.
pub(crate) fn verify_bucket_locations(
    bucket: u32,
    map: &ShardMap,
    locs: &mut [ShardLocation],
) -> Result<()> {
    let expected = map.bucket_ids().get(bucket as usize).copied().unwrap_or(0);
    if expected == 0 || locs.len() as u64 != expected {
        return Err(Error::corruption());
    }
    locs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let (Some(first), Some(last)) = (locs.first(), locs.last()) else {
        return Err(Error::corruption());
    };
    // `locs` is sorted ascending by raw Record ID and `id_bucket` is monotone, so
    // validating the endpoints checks every row in O(log B) before duplicate detection.
    if map.id_bucket(&first.0) != bucket || map.id_bucket(&last.0) != bucket {
        return Err(Error::corruption());
    }
    if locs.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(Error::new(ErrorKind::RecordAlreadyExists));
    }
    Ok(())
}

/// One constructed Leaf Partition inside a Coarse Shard.
pub(crate) struct ShardLeaf {
    pub tree_key: TreeKey,
    pub centroid: TrainedCentroid,
    /// Indices into the owning `BuiltShard::rows`, strictly sorted by `Record ID`.
    pub members: Vec<usize>,
}

/// Transient in-memory leaf state of one Coarse Shard during single-pass `EmitShard`.
pub(crate) struct BuiltShard {
    pub rows: ShardRows,
    pub leaves: Vec<ShardLeaf>,
}

trait PartitionItem {
    fn sample_key(&self) -> Bytes;

    fn vec(&self) -> &[f32];

    fn cmp_tie(&self, other: &Self) -> Ordering;
}

#[derive(Clone, Copy)]
struct LeafMember<'a> {
    rows: &'a ShardRows,
    row_idx: usize,
}

impl PartitionItem for LeafMember<'_> {
    fn sample_key(&self) -> Bytes {
        self.rows.rows[self.row_idx].id.clone()
    }

    fn vec(&self) -> &[f32] {
        self.rows.vector(self.row_idx)
    }

    fn cmp_tie(&self, other: &Self) -> Ordering {
        self.rows.rows[self.row_idx]
            .id
            .cmp(&other.rows.rows[other.row_idx].id)
    }
}

impl PartitionItem for (PartitionKey, TrainedCentroid) {
    fn sample_key(&self) -> Bytes {
        Bytes::copy_from_slice(&self.0.get().to_be_bytes())
    }

    fn vec(&self) -> &[f32] {
        self.1.components()
    }

    fn cmp_tie(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

/// Recursive multi-center K-means partitioner shared by initial leaf construction and
/// bottom-up internal partition grouping.
///
/// Emits partitioned groups in exact deterministic cluster order `0..k`, parallelizing
/// independent child sub-partitions within `parallelism` while preserving bit-identical output.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive partitioner carries kernel, sample/capacity/thread bounds, slice, group builder, and cancellation check"
)]
fn partition_recursively<T, R, F>(
    kernel: &VectorKernel,
    sample_items: usize,
    min_cap: u64,
    max_cap: usize,
    parallelism: usize,
    items: &mut [(usize, T)],
    build_group: &F,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<R>>
where
    T: PartitionItem + Send + Sync,
    R: Send,
    F: Fn(&mut [(usize, T)]) -> Result<R> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if items.len() <= max_cap {
        items.sort_unstable_by(|a, b| a.1.cmp_tie(&b.1));
        return Ok(vec![build_group(items)?]);
    }

    check()?;
    let dim = kernel.dimension();
    let cap = sample_items.max(2);
    let mut sample_pairs: Vec<(Bytes, usize)> = if items.len() <= cap {
        items
            .iter()
            .enumerate()
            .map(|(pos, (_, it))| (it.sample_key(), pos))
            .collect()
    } else {
        let mut heap = BinaryHeap::with_capacity(cap + 1);
        for (pos, (_, it)) in items.iter().enumerate() {
            let id_bytes = it.sample_key();
            let cand = (xxh3_128_with_seed(&id_bytes, SAMPLE_SEED), id_bytes, pos);
            if heap.len() < cap {
                heap.push(cand);
            } else if let Some(mut max) = heap.peek_mut()
                && cand < *max
            {
                *max = cand;
            }
        }
        heap.into_iter()
            .map(|(_, id_bytes, pos)| (id_bytes, pos))
            .collect()
    };
    sample_pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let sample_len = sample_pairs.len();
    let mut sample_flat = Vec::with_capacity(sample_len.saturating_mul(dim));
    for (_, pos) in sample_pairs {
        sample_flat.extend_from_slice(items[pos].1.vec());
    }

    let desired = (items.len() as u64).div_ceil(max_cap as u64).min(8) as usize;
    let max_feasible_k = (items.len() / (min_cap.max(1) as usize)).max(2);
    let k = sample_len.min(desired).min(max_feasible_k).max(2);
    let centers = train_centers_flat_with_profile(
        kernel,
        &sample_flat,
        k,
        10,
        parallelism,
        ClusteringProfile::LeafSplit,
        check,
    )?;
    let centers_count = centers.len() / dim;

    let mut items_max_abs = 0.0_f32;
    for (_, it) in items.iter() {
        let m = max_abs_finite(it.vec());
        if m > items_max_abs {
            items_max_abs = m;
        }
    }
    let use_f32 = clustering::safe_for_f32_pair(kernel, items_max_abs, max_abs_finite(&centers));

    let mut counts = vec![0_usize; centers_count];
    if centers_count == 1 {
        for (label, _) in items.iter_mut() {
            *label = 0;
        }
        counts[0] = items.len();
    } else if centers_count > 1 {
        dispatch_clustering_metric!(kernel, use_f32, |dist| {
            assign_items_tiled_with(dim, &centers, items, &mut counts, dist);
        });
    }

    rebalance_by_margin(
        kernel,
        &centers,
        use_f32,
        items,
        &mut counts,
        min_cap as usize,
    );
    items.sort_unstable_by_key(|(label, _)| *label);

    let total_items = items.len();
    let mut child_slices: Vec<&mut [(usize, T)]> = Vec::with_capacity(counts.len());
    let mut rest = items;
    for count in counts {
        if count == 0 {
            continue;
        }
        let (child, tail) = rest.split_at_mut(count);
        child_slices.push(child);
        rest = tail;
    }

    let num_children = child_slices.len();
    if parallelism <= 1 || num_children <= 1 || total_items < PARALLEL_PARTITION_MIN_ITEMS {
        let mut out = Vec::new();
        for child in child_slices {
            out.extend(partition_recursively(
                kernel,
                sample_items,
                min_cap,
                max_cap,
                1,
                child,
                build_group,
                check,
            )?);
        }
        return Ok(out);
    }

    // Order children largest-first, assign each child its bounded thread budget (distributing
    // surplus threads round-robin when `parallelism > num_children`), and steal across
    // `parallelism.min(num_children)` scoped workers while reassembling in `0..num_children` order.
    let mut indexed: Vec<_> = child_slices
        .into_iter()
        .enumerate()
        .map(|(idx, slice)| (idx, slice, 1_usize))
        .collect();
    indexed.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    for i in 0..parallelism.saturating_sub(num_children) {
        indexed[i % num_children].2 += 1;
    }

    let queue = Mutex::new(VecDeque::from(indexed));
    let failed = AtomicBool::new(false);
    Ok(
        run_scoped_workers(parallelism.min(num_children), num_children, || {
            let mut local = Vec::new();
            while !failed.load(AtomicOrdering::Relaxed) {
                let Some((idx, child, budget)) = lock_mutex(&queue).pop_front() else {
                    break;
                };
                let res = partition_recursively(
                    kernel,
                    sample_items,
                    min_cap,
                    max_cap,
                    budget,
                    child,
                    build_group,
                    check,
                );
                if res.is_err() {
                    failed.store(true, AtomicOrdering::Relaxed);
                }
                local.push((idx, res));
            }
            local
        })?
        .into_iter()
        .flatten()
        .collect(),
    )
}

/// Tree Key ownership rule enforced by [`build_shard_leaves_with_parallelism`] before any
/// clustering work runs.
pub(crate) enum ShardTreeOwnership<'a> {
    /// Heavy shard (`HeavySingleShard` or `MultiShardHeavy`): every row must belong to one
    /// heavy Tree Key, skipping `BTreeMap` grouping completely.
    SingleHeavy(&'a TreeKey),
    /// Light shard: every distinct grouped Tree Key must lie inside `bounds` and must not
    /// collide with `heavy_in_bounds` (sorted ascending).
    Light {
        bounds: LightShardBounds<'a>,
        heavy_in_bounds: &'a [HeavyTreeEntry],
    },
}

/// Constructs and optionally refines leaves for one Coarse Shard with explicit
/// intra-shard parallelism, validating `ownership` before clustering.
///
/// When `options.refinement_rounds > 0`, runs flat intra-shard balanced Lloyd passes over
/// each Tree Key's leaves inside this shard (covering both heavy and light shards).
pub(crate) fn build_shard_leaves_with_parallelism(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    options: BulkBuildOptions,
    rows: ShardRows,
    ownership: ShardTreeOwnership<'_>,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<BuiltShard> {
    check()?;
    let config = manifest.config();
    let min_leaf = u64::from(config.min_leaf_partition_entries());
    let max_leaf = config.max_leaf_partition_entries() as usize;
    let sample_items = options.sample_items;
    let refinement_rounds = options.refinement_rounds;
    let mut leaves = Vec::new();
    {
        let rows_ref = &rows;
        let mut owner = if refinement_rounds > 0 {
            vec![u32::MAX; rows_ref.rows.len()]
        } else {
            Vec::new()
        };
        let is_single_heavy = matches!(ownership, ShardTreeOwnership::SingleHeavy(_));
        let mut build_one_tree =
            |tree_key: &TreeKey, mut tagged: Vec<(usize, LeafMember<'_>)>| -> Result<()> {
                check()?;
                // `partition_recursively` breaks every partition tie and orders every emitted leaf
                // canonically by Record ID. Duplicates here merely compare equal (no unbounded
                // work); leaf emission rejects a duplicate within one leaf and the Records units
                // reject duplicates across leaves, both with `RecordAlreadyExists` before
                // publication.
                let mut tree_leaves = partition_recursively(
                    kernel,
                    sample_items,
                    min_leaf,
                    max_leaf,
                    parallelism,
                    &mut tagged,
                    &|group| {
                        let members: Vec<usize> = group.iter().map(|&(_, m)| m.row_idx).collect();
                        let centroid = compute_leaf_centroid(kernel, rows_ref, &members)?;
                        Ok(ShardLeaf {
                            tree_key: tree_key.clone(),
                            centroid,
                            members,
                        })
                    },
                    check,
                )?;
                if refinement_rounds > 0 && tree_leaves.len() >= 2 {
                    // Single-heavy shards own one Tree Key so a single slab pass suffices;
                    // Light shards pack unrelated Tree Keys, so compute `max_abs` per tree
                    // to avoid cross-tree `f32` underflow or `f64` fallback coupling.
                    let tree_max_abs = if is_single_heavy {
                        max_abs_finite(&rows_ref.vectors)
                    } else {
                        let mut m = 0.0_f32;
                        for leaf in &tree_leaves {
                            for &row_idx in &leaf.members {
                                let v = max_abs_finite(rows_ref.vector(row_idx));
                                if v > m {
                                    m = v;
                                }
                            }
                        }
                        m
                    };
                    refine_tree_leaves_flat(
                        kernel,
                        rows_ref,
                        tree_max_abs,
                        &mut tree_leaves,
                        &mut owner,
                        min_leaf as usize,
                        max_leaf,
                        refinement_rounds,
                        parallelism,
                        check,
                    )?;
                }
                leaves.extend(tree_leaves);
                Ok(())
            };

        match ownership {
            ShardTreeOwnership::SingleHeavy(expected_tk) => {
                if rows_ref.rows.iter().any(|r| r.tree_key != *expected_tk) {
                    return Err(Error::corruption());
                }
                if !rows_ref.rows.is_empty() {
                    let tagged = (0..rows_ref.rows.len())
                        .map(|row_idx| {
                            (
                                0,
                                LeafMember {
                                    rows: rows_ref,
                                    row_idx,
                                },
                            )
                        })
                        .collect();
                    build_one_tree(expected_tk, tagged)?;
                }
            }
            ShardTreeOwnership::Light {
                bounds,
                heavy_in_bounds,
            } => {
                let mut by_tree: BTreeMap<&[u8], (&TreeKey, Vec<usize>)> = BTreeMap::new();
                for (idx, meta) in rows_ref.rows.iter().enumerate() {
                    by_tree
                        .entry(meta.tree_key.as_bytes())
                        .or_insert_with(|| (&meta.tree_key, Vec::new()))
                        .1
                        .push(idx);
                }
                if let (Some((&first, _)), Some((&last, _))) =
                    (by_tree.first_key_value(), by_tree.last_key_value())
                {
                    if !bounds.contains(first) || !bounds.contains(last) {
                        return Err(Error::corruption());
                    }
                    if !heavy_in_bounds.is_empty() {
                        let has_heavy = if heavy_in_bounds.len() <= by_tree.len() {
                            heavy_in_bounds
                                .iter()
                                .any(|h| by_tree.contains_key(h.tree_key.as_ref()))
                        } else {
                            by_tree.keys().any(|&tk| {
                                heavy_in_bounds
                                    .binary_search_by(|h| h.tree_key.as_ref().cmp(tk))
                                    .is_ok()
                            })
                        };
                        if has_heavy {
                            return Err(Error::corruption());
                        }
                    }
                }
                for (_, (tree_key, indices)) in by_tree {
                    let tagged = indices
                        .into_iter()
                        .map(|row_idx| {
                            (
                                0,
                                LeafMember {
                                    rows: rows_ref,
                                    row_idx,
                                },
                            )
                        })
                        .collect();
                    build_one_tree(tree_key, tagged)?;
                }
            }
        }
    }
    Ok(BuiltShard { rows, leaves })
}

/// Assigns every item in `items` to its nearest center in `centers`, tiling `ROW_TILE`
/// items inside the center loop so each center stays hot in L1d while keeping exact
/// ascending-index tie-breaking.
fn assign_items_tiled_with<T: PartitionItem, S: DistScalar>(
    dim: usize,
    centers: &[f32],
    items: &mut [(usize, T)],
    counts: &mut [usize],
    dist: impl Fn(&[f32], &[f32]) -> S,
) {
    const ROW_TILE: usize = 16;
    for strip in items.chunks_mut(ROW_TILE) {
        let mut best_d = [S::INFINITY; ROW_TILE];
        let mut best_idx = [0_usize; ROW_TILE];
        for (c, center) in centers.chunks_exact(dim).enumerate() {
            for (r, (_, item)) in strip.iter().enumerate() {
                let d = dist(item.vec(), center);
                if d.cmp_finite(best_d[r]).is_lt() {
                    best_d[r] = d;
                    best_idx[r] = c;
                }
            }
        }
        for (r, (label, _)) in strip.iter_mut().enumerate() {
            *label = best_idx[r];
            counts[best_idx[r]] += 1;
        }
    }
}

pub(super) fn compute_leaf_centroid(
    kernel: &VectorKernel,
    rows: &ShardRows,
    members: &[usize],
) -> Result<TrainedCentroid> {
    kernel.centroid_mean(members.iter().map(|&idx| rows.vector(idx)), 1)
}

fn migrate_boundary_points<T: PartitionItem>(
    kernel: &VectorKernel,
    centers: &[f32],
    use_f32: bool,
    items: &mut [(usize, T)],
    counts: &mut [usize],
    can_donate: impl Fn(usize, &[usize]) -> bool,
    can_receive: impl Fn(usize, &[usize]) -> bool,
) -> bool {
    let dim = kernel.dimension();
    let mut cands = dispatch_clustering_metric!(kernel, use_f32, |dist| {
        collect_rebalance_candidates_with(
            dim,
            centers,
            items,
            counts,
            &can_donate,
            &can_receive,
            dist,
        )
    });
    cands.sort_unstable_by(|a, b| {
        compare_finite(a.0, b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| items[a.2].1.cmp_tie(&items[b.2].1))
    });
    let mut moved = false;
    for (_, dst, pos) in cands {
        let src = items[pos].0;
        if can_donate(src, counts) && can_receive(dst, counts) {
            items[pos].0 = dst;
            counts[src] -= 1;
            counts[dst] += 1;
            moved = true;
        }
    }
    moved
}

fn collect_rebalance_candidates_with<T: PartitionItem, S: DistScalar>(
    dim: usize,
    centers: &[f32],
    items: &[(usize, T)],
    counts: &[usize],
    can_donate: &impl Fn(usize, &[usize]) -> bool,
    can_receive: &impl Fn(usize, &[usize]) -> bool,
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Vec<(f64, usize, usize)> {
    let k = centers.len() / dim;
    let mut cands = Vec::new();
    for (pos, (label, it)) in items.iter().enumerate() {
        let src = *label;
        if !can_donate(src, counts) {
            continue;
        }
        let vec = it.vec();
        let src_center = &centers[src * dim..(src + 1) * dim];
        let d_src = dist(vec, src_center);
        let mut best = (S::INFINITY, usize::MAX);
        for c in 0..k {
            if c == src || !can_receive(c, counts) {
                continue;
            }
            let center = &centers[c * dim..(c + 1) * dim];
            let d = dist(vec, center);
            let ord = d.cmp_finite(best.0);
            if ord.is_lt() || (ord.is_eq() && c < best.1) {
                best = (d, c);
            }
        }
        if best.1 != usize::MAX {
            cands.push((best.0.to_f64() - d_src.to_f64(), best.1, pos));
        }
    }
    cands
}

/// Rebalances cluster labels so every cluster satisfies `min <= counts[c] <= n - ceil(n / 4)`
/// by migrating boundary points in ascending relative distance margin (`d(x, c_alt) - d(x, c_cur)`).
fn rebalance_by_margin<T: PartitionItem>(
    kernel: &VectorKernel,
    centers: &[f32],
    use_f32: bool,
    items: &mut [(usize, T)],
    counts: &mut [usize],
    min: usize,
) {
    let n = items.len();
    let max = n - n.div_ceil(4);
    if counts.iter().all(|&c| c >= min && c <= max) {
        return;
    }
    while let Some(src) = counts.iter().position(|&c| c > max) {
        if !migrate_boundary_points(
            kernel,
            centers,
            use_f32,
            items,
            counts,
            |c, cts| c == src && cts[c] > max,
            |c, cts| cts[c] < max,
        ) {
            break;
        }
    }
    while counts.iter().any(|&c| c < min) {
        if !migrate_boundary_points(
            kernel,
            centers,
            use_f32,
            items,
            counts,
            |c, cts| cts[c] > min,
            |c, cts| cts[c] < min,
        ) {
            break;
        }
    }
    debug_assert_eq!(counts.iter().sum::<usize>(), n);
    debug_assert!(counts.iter().all(|&c| c >= min && c <= max));
}

/// One planned internal partition node with its exact advisory `parent_hint`.
pub(crate) struct InternalNodePlan {
    pub partition: PartitionKey,
    pub level: u32,
    pub parent_hint: Option<PartitionKey>,
    pub centroid: TrainedCentroid,
    pub children: Vec<(PartitionKey, TrainedCentroid)>,
}

/// Streams a slice of Leaf Partitions belonging to `tree_id` in ascending `partition_key`
/// order into `emitter`, flushing budget-sized sorted KV chunks to `flush`.
///
/// `target_for(i)` supplies `(partition_key, parent_hint)` for `leaves[i]`; level-2 routing
/// centroids are quantized only when `parent_hint.is_some()` (non-root leaves).
pub(crate) fn stream_leaf_slice<B: Backend>(
    emitter: &mut TreeBatchEmitter<'_, '_, B>,
    tree_id: TreeId,
    rows: &ShardRows,
    leaves: &[ShardLeaf],
    mut target_for: impl FnMut(usize) -> Result<(PartitionKey, Option<PartitionKey>)>,
    check: &(dyn Fn() -> Result<()> + Sync),
    flush: &mut impl FnMut(EmittedBatch<B::BulkRun>) -> Result<()>,
) -> Result<()> {
    for (i, leaf) in leaves.iter().enumerate() {
        check()?;
        let (partition_key, parent_hint) = target_for(i)?;
        let center = leaf.centroid.quantize_leaf_center()?;
        let routing = match parent_hint {
            Some(hint) => Some((hint, leaf.centroid.quantize_for_parent_level(2)?)),
            None => None,
        };
        let entries = leaf.members.iter().map(|&row_idx| {
            let row = &rows.rows[row_idx];
            (&row.id, rows.vector(row_idx), &row.fields)
        });
        emitter.push_leaf(
            LeafTarget {
                tree_id,
                partition_key,
                parent: routing.as_ref().map(|(hint, c)| (*hint, c)),
            },
            &center,
            entries,
            check,
            flush,
        )?;
    }
    Ok(())
}

/// Internal-partition capacity and training parameters shared by every upper-tree planner.
#[derive(Clone, Copy)]
pub(crate) struct UpperTreeParams {
    pub sample_items: usize,
    pub min_internal: u64,
    pub max_internal: usize,
    pub parallelism: usize,
}

impl UpperTreeParams {
    pub(crate) fn new(manifest: &IndexManifest, sample_items: usize, parallelism: usize) -> Self {
        let config = manifest.config();
        Self {
            sample_items,
            min_internal: u64::from(config.min_internal_partition_entries()),
            max_internal: config.max_internal_partition_entries() as usize,
            parallelism,
        }
    }
}

/// Groups `children` into level-`level` internal nodes by recursive balanced K-means, giving
/// the nodes Partition Keys after `*high_water` in emission order. Never emits a root.
fn group_level(
    kernel: &VectorKernel,
    params: UpperTreeParams,
    children: Vec<(PartitionKey, TrainedCentroid)>,
    level: u32,
    high_water: &mut u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<InternalNodePlan>> {
    let mut tagged: Vec<(usize, (PartitionKey, TrainedCentroid))> =
        children.into_iter().map(|item| (0, item)).collect();
    // `partition_recursively` leaves every emitted group contiguous in `tagged`, in emission
    // order, so groups report only their length and children move out without cloning.
    let groups = partition_recursively(
        kernel,
        params.sample_items,
        params.min_internal,
        params.max_internal,
        params.parallelism,
        &mut tagged,
        &|group| {
            let centroid =
                kernel.centroid_mean(group.iter().map(|(_, (_, c))| c.components()), 2)?;
            Ok((centroid, group.len()))
        },
        check,
    )?;
    let mut rest = tagged.into_iter().map(|(_, item)| item);
    let mut nodes = Vec::with_capacity(groups.len());
    for (centroid, len) in groups {
        *high_water = high_water
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let children: Vec<_> = rest.by_ref().take(len).collect();
        if children.len() != len {
            return Err(Error::corruption());
        }
        nodes.push(InternalNodePlan {
            partition: PartitionKey::new(*high_water)?,
            level,
            parent_hint: None,
            centroid,
            children,
        });
    }
    Ok(nodes)
}

/// Builds bottom-up internal levels from `level` until one root holds at most
/// `max_internal` children. Returned nodes have no `parent_hint` yet.
fn plan_levels(
    kernel: &VectorKernel,
    params: UpperTreeParams,
    mut children: Vec<(PartitionKey, TrainedCentroid)>,
    mut level: u32,
    high_water: &mut u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<InternalNodePlan>> {
    children.sort_unstable_by_key(|(pk, _)| *pk);
    let mut nodes = Vec::new();
    loop {
        check()?;
        if children.len() <= params.max_internal {
            let centroid = kernel.centroid_mean(children.iter().map(|(_, c)| c.components()), 2)?;
            nodes.push(InternalNodePlan {
                partition: PartitionKey::INITIAL_ROOT,
                level,
                parent_hint: None,
                centroid,
                children,
            });
            return Ok(nodes);
        }
        let level_nodes = group_level(kernel, params, children, level, high_water, check)?;
        // Node keys are allocated in ascending order, so the next level's input stays sorted.
        children = level_nodes
            .iter()
            .map(|node| (node.partition, node.centroid.clone()))
            .collect();
        nodes.extend(level_nodes);
        level = level
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    }
}

/// Sets every non-root internal node's exact `parent_hint` and sorts `nodes` ascending by
/// `PartitionKey` (`INITIAL_ROOT` first).
fn link_parents(nodes: &mut [InternalNodePlan], start_level: u32) -> Result<()> {
    if nodes.is_empty() {
        return Err(Error::corruption());
    }
    if nodes.len() == 1 {
        return if nodes[0].partition == PartitionKey::INITIAL_ROOT {
            Ok(())
        } else {
            Err(Error::corruption())
        };
    }
    let mut parents: HashMap<PartitionKey, PartitionKey> = HashMap::new();
    for node in nodes.iter().filter(|n| n.level > start_level) {
        for &(child_pk, _) in &node.children {
            parents.insert(child_pk, node.partition);
        }
    }
    for node in nodes.iter_mut() {
        if node.partition != PartitionKey::INITIAL_ROOT {
            node.parent_hint = Some(*parents.get(&node.partition).ok_or_else(Error::corruption)?);
        }
    }
    nodes.sort_unstable_by_key(|node| node.partition);
    if nodes[0].partition != PartitionKey::INITIAL_ROOT {
        return Err(Error::corruption());
    }
    Ok(())
}

/// Maps each leaf `PartitionKey` to its owning level-2 internal parent `PartitionKey`.
pub(crate) fn leaf_parent_map(nodes: &[InternalNodePlan]) -> HashMap<PartitionKey, PartitionKey> {
    let cap: usize = nodes
        .iter()
        .filter(|n| n.level == 2)
        .map(|n| n.children.len())
        .sum();
    let mut parents = HashMap::with_capacity(cap);
    for node in nodes.iter().filter(|n| n.level == 2) {
        for &(child_pk, _) in &node.children {
            parents.insert(child_pk, node.partition);
        }
    }
    parents
}

/// Plans shard-local level-2 internal nodes for one three-level heavy Wave 0 shard,
/// allocating Partition Keys after `high_water` strictly below `key_limit` and setting
/// each level-2 node's advisory `parent_hint` to `INITIAL_ROOT`.
pub(crate) fn plan_shard_level2(
    kernel: &VectorKernel,
    params: UpperTreeParams,
    leaves: Vec<(PartitionKey, TrainedCentroid)>,
    mut high_water: u64,
    key_limit: u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<InternalNodePlan>> {
    let mut nodes = group_level(kernel, params, leaves, 2, &mut high_water, check)?;
    if high_water >= key_limit {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    for node in &mut nodes {
        node.parent_hint = Some(PartitionKey::INITIAL_ROOT);
    }
    Ok(nodes)
}

/// Plans all internal levels (`start_level` through `INITIAL_ROOT`) of one tree, allocating
/// non-root Partition Keys after `high_water` and returning nodes sorted ascending by
/// `PartitionKey` (`INITIAL_ROOT` first) with exact `parent_hint`s on every non-root node.
pub(crate) fn plan_upper_levels(
    kernel: &VectorKernel,
    params: UpperTreeParams,
    children: Vec<(PartitionKey, TrainedCentroid)>,
    start_level: u32,
    mut high_water: u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<InternalNodePlan>> {
    check()?;
    let mut internal_nodes = plan_levels(
        kernel,
        params,
        children,
        start_level,
        &mut high_water,
        check,
    )?;
    link_parents(&mut internal_nodes, start_level)?;
    Ok(internal_nodes)
}

/// Encodes a slice of planned internal partitions into sorted KVs paired with their
/// [`PartitionEmitSummary`](crate::storage::bulk_emit::PartitionEmitSummary).
pub(crate) fn encode_upper_tree_nodes(
    manifest: &IndexManifest,
    tree_id: TreeId,
    internal_nodes: &[InternalNodePlan],
    hard_limits: HardLimits,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedPartitionBatch> {
    check()?;
    if internal_nodes.is_empty() {
        return Ok(EncodedPartitionBatch::default());
    }
    let workers = parallelism.max(1).min(internal_nodes.len());

    let node_results: Vec<EncodedPartitionBatch> =
        parallel_chunks(internal_nodes, workers, |_, chunk| {
            let mut batch = EncodedPartitionBatch::default();
            for node in chunk {
                check()?;
                let pk = node.partition;
                let parent_level = node.level.checked_add(1).ok_or_else(Error::corruption)?;
                let centroid = node.centroid.quantize_for_parent_level(parent_level)?;
                let children = node
                    .children
                    .iter()
                    .map(|(child_pk, child_centroid)| {
                        Ok((
                            *child_pk,
                            child_centroid.quantize_for_parent_level(node.level)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let enc = encode_internal_partition(
                    manifest,
                    tree_id,
                    pk,
                    node.level,
                    node.parent_hint,
                    &centroid,
                    children,
                    hard_limits,
                )?;
                batch.summary.merge_partitions(&enc.summary)?;
                batch.kvs.extend(enc.kvs);
            }
            Ok(batch)
        })?;

    let mut iter = node_results.into_iter();
    let Some(mut out) = iter.next() else {
        return Ok(EncodedPartitionBatch::default());
    };
    let extra_kvs: usize = iter.as_slice().iter().map(|b| b.kvs.len()).sum();
    out.kvs.reserve(extra_kvs);
    for part in iter {
        out.summary.merge_partitions(&part.summary)?;
        out.kvs.extend(part.kvs);
    }
    // `internal_nodes` is strictly ascending by `PartitionKey`, `parallel_chunks` preserves
    // chunk order, and within each node subkinds follow `Header(0) < ChildEntry(5, child ASC)`.
    debug_assert!(out.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(out)
}

// ============================================================================
// Shared Plain Shuffle & Spill Codecs
// ============================================================================

fn write_compact_row(
    w: &mut Encoder,
    has_leaf_fields: bool,
    row: &CompactMeta,
    vec: &[f32],
) -> Result<()> {
    if has_leaf_fields == row.fields.is_empty() {
        return Err(Error::corruption());
    }
    w.sized_u32_bytes(row.tree_key.as_bytes())?;
    w.sized_u32_bytes(&row.id)?;
    w.sized_u32_bytes(&row.fields)?;
    w.u64(row.record_fp);
    w.f32s_le(vec).map_err(|_| Error::corruption())
}

fn write_centroid(w: &mut Encoder, dim: usize, centroid: &TrainedCentroid) -> Result<()> {
    if centroid.components().len() != dim {
        return Err(Error::corruption());
    }
    w.f32s_le(centroid.components())
        .map_err(|_| Error::corruption())?;
    w.canonical_f64(centroid.dispersion())
        .map_err(|_| Error::corruption())
}

fn read_centroid(r: &mut Decoder<&[u8]>, dim: usize) -> Result<TrainedCentroid> {
    let components = r.canonical_f32s(dim)?;
    let dispersion = r.canonical_f64()?;
    TrainedCentroid::new(components, dispersion).map_err(|_| Error::corruption())
}

fn read_compact_row(
    r: &mut Decoder<&[u8]>,
    manifest: &IndexManifest,
    tree_types: &[DataType],
    dim: usize,
    vectors: &mut Vec<f32>,
) -> Result<CompactMeta> {
    let tree_key = TreeKey::from_encoded(tree_types, r.copy_sized_bytes(0, MAX_TREE_KEY_BYTES)?)?;
    let id = r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES)?;
    let fields = r.copy_sized_bytes(0, MAX_VALUE_BYTES)?;
    // Leaf emission copies these bytes into `LeafEntry` values without decoding them.
    if manifest.leaf_field_schemas().is_empty() {
        if !fields.is_empty() {
            return Err(Error::corruption());
        }
    } else {
        source::validate_leaf_row_fields(manifest, &fields)?;
    }
    let record_fp = r.u64()?;
    r.canonical_f32s_extend(dim, vectors)?;
    Ok(CompactMeta {
        tree_key,
        id,
        fields,
        record_fp,
    })
}

/// Encodes `shard` as concatenable self-delimiting compact row slices, invoking `emit`
/// whenever the reusable `buf` reaches `target_frame_bytes` (or at the end) so callers
/// bound peak encoding and spill-frame memory while remaining cooperatively cancellable.
pub(crate) fn write_shard_rows_chunked(
    buf: &mut Encoder,
    manifest: &IndexManifest,
    shard: &ShardRows,
    target_frame_bytes: usize,
    check: &dyn Fn() -> Result<()>,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    if shard.rows.is_empty() {
        return Ok(());
    }
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let flush_at = target_frame_bytes.max(1);
    buf.clear();
    for (row_idx, row) in shard.rows.iter().enumerate() {
        if row_idx.is_multiple_of(256) {
            check()?;
        }
        write_compact_row(buf, has_leaf_fields, row, shard.vector(row_idx))?;
        if buf.len() >= flush_at {
            emit(buf.as_bytes())?;
            buf.clear();
        }
    }
    if !buf.as_bytes().is_empty() {
        emit(buf.as_bytes())?;
        buf.clear();
    }
    Ok(())
}

/// Decodes zero or more concatenated self-delimiting compact rows into `dst`.
///
/// When `max_rows` is `Some(limit)`, returns `InvalidArgument` immediately before decoding
/// any row past `limit` (bounding memory on misrouted or runaway external streams). Checks
/// `check()` every 256 decoded rows so large concatenated chunks remain cooperatively
/// cancellable.
pub(crate) fn decode_shard_slice(
    raw: &[u8],
    manifest: &IndexManifest,
    dst: &mut ShardRows,
    max_rows: Option<u64>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if raw.is_empty() {
        return Ok(());
    }
    let mut r = Decoder::unbounded(raw);
    let dim = manifest.config().dimension();
    // Three `u32` length prefixes, at least 1 Record ID byte, `u64` fingerprint, and `dim` floats.
    let min_row_bytes = dim
        .checked_mul(4)
        .and_then(|b| b.checked_add(21))
        .ok_or_else(Error::corruption)?;
    let mut est_rows = (raw.len() / min_row_bytes).min(65_536);
    if let Some(limit) = max_rows {
        let rem = limit.saturating_sub(dst.rows.len() as u64);
        est_rows = est_rows.min(usize::try_from(rem).unwrap_or(usize::MAX));
    }
    let (types, type_count) = manifest.tree_key_types();
    dst.rows.reserve(est_rows);
    dst.vectors.reserve(est_rows.saturating_mul(dim));
    let mut decoded_here = 0_usize;
    while r.remaining() > 0 {
        if decoded_here.is_multiple_of(256) {
            check()?;
        }
        if max_rows.is_some_and(|limit| dst.rows.len() as u64 >= limit) {
            return Err(Error::invalid_argument());
        }
        let meta = read_compact_row(
            &mut r,
            manifest,
            &types[..type_count],
            dim,
            &mut dst.vectors,
        )?;
        dst.rows.push(meta);
        decoded_here += 1;
    }
    Ok(())
}

/// Writes one heavy shard's `ShardUpper` entries: `(PartitionKey, TrainedCentroid)` pairs
/// (leaves for a 2-level heavy tree, or shard-local level-2 nodes for a 3+-level heavy tree).
pub(crate) fn write_shard_upper(
    w: &mut Encoder,
    dim: usize,
    entries: &[(PartitionKey, TrainedCentroid)],
) -> Result<()> {
    w.len_u32(entries.len())?;
    for (pk, centroid) in entries {
        w.u64(pk.get());
        write_centroid(w, dim, centroid)?;
    }
    Ok(())
}

/// Decodes one `ShardUpper` payload written by [`write_shard_upper`].
pub(crate) fn decode_shard_upper(
    payload: &[u8],
    dim: usize,
) -> Result<Vec<(PartitionKey, TrainedCentroid)>> {
    let mut r = Decoder::unbounded(payload);
    // Per entry: partition key (8), centroid components (`dim * 4`), dispersion (8).
    let n = r.count(16 + dim * 4)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let pk = r.partition_key()?;
        let centroid = read_centroid(&mut r, dim)?;
        out.push((pk, centroid));
    }
    r.finish()?;
    Ok(out)
}

/// One Record ID's final leaf location emitted in Wave 0 (`EmitShard`):
/// `(id, tree_id, leaf_pk, record_fp)`, where `record_fp` is the routed row's
/// [`source::record_fingerprint`] (covering its Tree Key) that `EmitRecords` compares
/// against the written record.
pub(crate) type ShardLocation = (Bytes, TreeId, PartitionKey, u64);

/// One Record-ID bucket's final leaf locations.
pub(crate) type BucketLocations = Vec<ShardLocation>;

/// Transposes a built shard's leaf membership into per-Record-ID-bucket final locations.
pub(crate) fn shard_locations_by_bucket(
    map: &ShardMap,
    built: &BuiltShard,
    leaf_locs: &[(TreeId, PartitionKey)],
) -> Result<Vec<BucketLocations>> {
    if built.leaves.len() != leaf_locs.len() {
        return Err(Error::corruption());
    }
    let mut by_bucket: Vec<BucketLocations> = (0..map.id_buckets() as usize)
        .map(|_| BucketLocations::default())
        .collect();
    for (leaf, &(tree_id, pk)) in built.leaves.iter().zip(leaf_locs) {
        for &row_idx in &leaf.members {
            let row = built.rows.rows.get(row_idx).ok_or_else(Error::corruption)?;
            by_bucket
                .get_mut(map.id_bucket(&row.id) as usize)
                .ok_or_else(Error::corruption)?
                .push((row.id.clone(), tree_id, pk, row.record_fp));
        }
    }
    Ok(by_bucket)
}

/// Writes one bucket's shard locations as concatenable self-delimiting
/// `(id, tree_id, partition_key, record_fp)` rows.
pub(crate) fn write_shard_locations(w: &mut Encoder, batch: &BucketLocations) -> Result<()> {
    for (id, tree_id, pk, record_fp) in batch {
        w.sized_u32_bytes(id)?;
        w.u64(tree_id.get());
        w.u64(pk.get());
        w.u64(*record_fp);
    }
    Ok(())
}

/// Encodes all non-empty per-bucket location slices into one contiguous [`Bytes`] buffer
/// and returns zero-copy `(bucket, raw_locations)` slices sorted ascending by bucket.
pub(crate) fn encode_shard_locations_by_bucket(
    by_bucket: &[BucketLocations],
) -> Result<Vec<(u32, Bytes)>> {
    let mut total_bytes = 0_usize;
    let mut non_empty = 0_usize;
    for locs in by_bucket {
        if !locs.is_empty() {
            non_empty += 1;
            for (id, ..) in locs {
                total_bytes = total_bytes
                    .checked_add(id.len())
                    .and_then(|n| n.checked_add(28))
                    .ok_or_else(Error::corruption)?;
            }
        }
    }
    if non_empty == 0 {
        return Ok(Vec::new());
    }
    let mut w = Encoder::with_capacity(total_bytes);
    let mut spans = Vec::with_capacity(non_empty);
    for (bucket, locs) in by_bucket.iter().enumerate() {
        if !locs.is_empty() {
            let start = w.len();
            write_shard_locations(&mut w, locs)?;
            spans.push((bucket as u32, start, w.len()));
        }
    }
    let buf = Bytes::from(w.into_bytes());
    Ok(spans
        .into_iter()
        .map(|(bucket, start, end)| (bucket, buf.slice(start..end)))
        .collect())
}

/// Decodes zero or more concatenated self-delimiting location rows written by
/// [`write_shard_locations`], appending into `out`.
///
/// When `max_locs` is `Some(limit)`, returns `InvalidArgument` immediately before decoding
/// any location past `limit`. Checks `check()` every 256 decoded rows.
pub(crate) fn decode_shard_locations(
    raw: &[u8],
    manifest: &IndexManifest,
    out: &mut BucketLocations,
    max_locs: Option<u64>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if raw.is_empty() {
        return Ok(());
    }
    let mut r = Decoder::unbounded(raw);
    // Per location entry: id length (4) + at least 1 id byte + tree_id (8) + partition key (8)
    // + record fingerprint (8).
    let mut est = (raw.len() / 29).min(65_536);
    if let Some(limit) = max_locs {
        let rem = limit.saturating_sub(out.len() as u64);
        est = est.min(usize::try_from(rem).unwrap_or(usize::MAX));
    }
    out.reserve(est);
    let mut decoded_here = 0_usize;
    while r.remaining() > 0 {
        if decoded_here.is_multiple_of(256) {
            check()?;
        }
        if max_locs.is_some_and(|limit| out.len() as u64 >= limit) {
            return Err(Error::invalid_argument());
        }
        let id = r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES)?;
        let tree_id = r.tree_id()?;
        if !manifest.allows_tree_id(tree_id) {
            return Err(Error::corruption());
        }
        let pk = r.partition_key()?;
        out.push((id, tree_id, pk, r.u64()?));
        decoded_here += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{FieldSchema, IndexConfig, Metric, Value};
    use crate::storage::values::IndexLifecycle;

    fn test_manifest(config: IndexConfig, seed: u8) -> IndexManifest {
        crate::storage::test_support::test_manifest(1, config, [seed; 32])
            .with_lifecycle(IndexLifecycle::Building)
    }

    fn write_shard_rows(
        w: &mut Encoder,
        manifest: &IndexManifest,
        shard: &ShardRows,
    ) -> Result<()> {
        if shard.rows.is_empty() {
            return Ok(());
        }
        let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
        for (row_idx, row) in shard.rows.iter().enumerate() {
            write_compact_row(w, has_leaf_fields, row, shard.vector(row_idx))?;
        }
        Ok(())
    }

    #[derive(Clone)]
    struct TestPoint(Bytes, [f32; 2]);

    impl PartitionItem for TestPoint {
        fn sample_key(&self) -> Bytes {
            self.0.clone()
        }

        fn vec(&self) -> &[f32] {
            &self.1
        }

        fn cmp_tie(&self, other: &Self) -> Ordering {
            self.0.cmp(&other.0)
        }
    }

    #[test]
    fn margin_rebalance_migrates_boundary_points_and_preserves_bounds() {
        let kernel = VectorKernel::new(2, Metric::L2, [1; 32]).unwrap();
        let centers = vec![0.0_f32, 0.0, 10.0_f32, 0.0];
        let base: Vec<TestPoint> = [
            (&b"a_b1"[..], 4.8_f32),
            (b"b_b2", 4.5),
            (b"c_mid", 2.0),
            (b"d_mid", 1.5),
            (b"w_core", 0.2),
            (b"x_core", 0.1),
            (b"y_core", 0.05),
            (b"z_core", 0.0),
        ]
        .into_iter()
        .map(|(id, x)| TestPoint(Bytes::from_static(id), [x, 0.0]))
        .collect();
        let run = |pts: Vec<TestPoint>| {
            let mut items: Vec<_> = pts.into_iter().map(|p| (0, p)).collect();
            let mut counts = vec![items.len(), 0];
            rebalance_by_margin(&kernel, &centers, true, &mut items, &mut counts, 2);
            assert_eq!(counts, vec![6, 2]);
            let mut moved: Vec<Bytes> = items
                .into_iter()
                .filter_map(|(l, p)| (l == 1).then_some(p.0))
                .collect();
            moved.sort();
            moved
        };
        let moved = run(base.clone());
        assert_eq!(
            moved,
            vec![Bytes::from_static(b"a_b1"), Bytes::from_static(b"b_b2")]
        );
        let mut rev = base;
        rev.reverse();
        assert_eq!(run(rev), moved);

        for k in 2..=6_usize {
            let (min, n) = (2_usize, k * 4 + 1);
            let max = n - n.div_ceil(4);
            let kc: Vec<f32> = (0..k).flat_map(|c| [(c * 10) as f32, 0.0]).collect();
            let mut items: Vec<_> = (0..n)
                .map(|i| {
                    (
                        0,
                        TestPoint(
                            Bytes::copy_from_slice(&(i as u32).to_be_bytes()),
                            [((i % 5) as f32) * 0.5, (i as f32) * 0.01],
                        ),
                    )
                })
                .collect();
            let mut counts = vec![0; k];
            counts[0] = n;
            rebalance_by_margin(&kernel, &kc, true, &mut items, &mut counts, min);
            assert_eq!(counts.iter().sum::<usize>(), n);
            assert!(counts.iter().all(|&c| c >= min && c <= max));
        }
    }

    #[test]
    fn parallel_partition_chunks_and_codecs_are_deterministic_and_fail_closed() {
        let config = IndexConfig::new(8, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tag", DataType::String).unwrap()])
            .unwrap()
            .with_leaf_partition_entries(8, 24)
            .unwrap();
        let manifest = test_manifest(config.clone(), 13);
        let kernel = manifest.vector_kernel().unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let n = 1_400_usize;
        assert!(n >= PARALLEL_PARTITION_MIN_ITEMS);
        let mut rows = ShardRows::new(8);
        for i in 0..n {
            let id = Bytes::copy_from_slice(&(i as u32).to_be_bytes());
            let fields = [Value::string(format!("t{}", i % 7)).unwrap()];
            let packed = Bytes::from(source::encode_leaf_row_fields(&manifest, &fields).unwrap());
            let raw: Vec<f32> = (0..8)
                .map(|d| ((i * 17 + d * 31) % 97) as f32 / 10.0)
                .collect();
            let meta = CompactMeta {
                tree_key: tk.clone(),
                id,
                fields: packed,
                record_fp: 0,
            };
            rows.push_packed(meta, &kernel.preprocess(&raw).unwrap());
        }
        let mut last_seq = None;
        for rounds in [0_u8, 2] {
            let opts = BulkBuildOptions::new()
                .with_sample_items(256)
                .unwrap()
                .with_refinement_rounds(rounds)
                .unwrap();
            let any_light = || ShardTreeOwnership::Light {
                bounds: LightShardBounds { lo: None, hi: None },
                heavy_in_bounds: &[],
            };
            let seq = build_shard_leaves_with_parallelism(
                &manifest,
                kernel,
                opts,
                rows.clone(),
                any_light(),
                1,
                &|| Ok(()),
            )
            .unwrap();
            assert_eq!(seq.leaves.iter().map(|l| l.members.len()).sum::<usize>(), n);
            assert!(seq.leaves.iter().all(|l| {
                (8..=24).contains(&l.members.len())
                    && l.members
                        .windows(2)
                        .all(|w| seq.rows.rows[w[0]].id < seq.rows.rows[w[1]].id)
            }));
            for p in [2, 4] {
                let par = build_shard_leaves_with_parallelism(
                    &manifest,
                    kernel,
                    opts,
                    rows.clone(),
                    any_light(),
                    p,
                    &|| Ok(()),
                )
                .unwrap();
                assert_eq!(seq.leaves.len(), par.leaves.len());
                assert!(
                    seq.leaves
                        .iter()
                        .zip(&par.leaves)
                        .all(|(a, b)| a.members == b.members && a.centroid == b.centroid)
                );
            }
            last_seq = Some(seq);
        }
        let seq = last_seq.unwrap();

        // Row fields are validated where rows are decoded, since leaf emission copies them
        // into `LeafEntry` values undecoded.
        let mut slice = Encoder::raw();
        write_shard_rows(&mut slice, &manifest, &seq.rows).unwrap();
        let mut decoded = ShardRows::new(8);
        decode_shard_slice(slice.as_bytes(), &manifest, &mut decoded, None, &|| Ok(())).unwrap();
        assert_eq!(decoded.rows.len(), n);
        // Truncated, mistyped, mistagged, and trailing-byte leaf fields.
        for bad_fields in [
            &b"\x0a\x04"[..],
            &b"\x0a\x02"[..],
            &b"\x04\x04\x00\x00\x00\x00"[..],
            &b"\x0a\x04\x00\x00\x00\x00\xff"[..],
        ] {
            let mut bad = seq.rows.clone();
            bad.rows[0].fields = Bytes::from_static(bad_fields);
            let mut w = Encoder::raw();
            write_shard_rows(&mut w, &manifest, &bad).unwrap();
            assert_eq!(
                decode_shard_slice(
                    w.as_bytes(),
                    &manifest,
                    &mut ShardRows::new(8),
                    None,
                    &|| Ok(()),
                )
                .unwrap_err()
                .kind(),
                ErrorKind::Corruption
            );
        }

        let items: Vec<usize> = (0..100).collect();
        let mapped: Vec<usize> = parallel_chunks(&items, 4, |base, c| {
            Ok(c.iter()
                .enumerate()
                .map(|(o, &v)| {
                    assert_eq!(v, base + o);
                    v * 2
                })
                .collect::<Vec<_>>())
        })
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(mapped, (0..100).map(|v| v * 2).collect::<Vec<_>>());
        assert_eq!(
            parallel_chunks(&items, 4, |_, c| if c.contains(&37) {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                Ok(c.len())
            })
            .unwrap_err()
            .kind(),
            ErrorKind::Cancelled
        );

        let m2 = test_manifest(IndexConfig::new(2, Metric::Cosine).unwrap(), 7);
        let entries = vec![(
            PartitionKey::new(2).unwrap(),
            TrainedCentroid::new(vec![1.0, 0.0], 0.125).unwrap(),
        )];
        let mut w = Encoder::raw();
        write_shard_upper(&mut w, 2, &entries).unwrap();
        let upper_raw = w.into_bytes();
        assert_eq!(decode_shard_upper(&upper_raw, 2).unwrap(), entries);
        for (offset, patch) in [
            (
                upper_raw.len() - 12,
                (-0.0_f32).to_bits().to_le_bytes().to_vec(),
            ),
            (
                upper_raw.len() - 12,
                f32::NAN.to_bits().to_le_bytes().to_vec(),
            ),
            (
                upper_raw.len() - 8,
                1.5_f64.to_bits().to_be_bytes().to_vec(),
            ),
        ] {
            let mut bad_u = upper_raw.clone();
            bad_u[offset..offset + patch.len()].copy_from_slice(&patch);
            assert_eq!(
                decode_shard_upper(&bad_u, 2).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        let batch = vec![(
            Bytes::from_static(b"r1"),
            TreeId::INITIAL,
            PartitionKey::new(42).unwrap(),
            7,
        )];
        let mut lw = Encoder::raw();
        write_shard_locations(&mut lw, &batch).unwrap();
        let mut decoded = BucketLocations::default();
        decode_shard_locations(lw.as_bytes(), &m2, &mut decoded, None, &|| Ok(())).unwrap();
        assert_eq!(decoded, batch);
    }

    /// Metadata of one field-less test row with Record ID `id`.
    fn row_meta(tree_key: &TreeKey, id: u32) -> CompactMeta {
        CompactMeta {
            tree_key: tree_key.clone(),
            id: Bytes::copy_from_slice(&id.to_be_bytes()),
            fields: Bytes::new(),
            record_fp: 0,
        }
    }

    #[test]
    fn plain_row_and_location_codecs_concatenate_arbitrarily_and_reject_truncation() {
        let cfg = IndexConfig::new(2, Metric::L2).unwrap();
        let manifest = test_manifest(cfg, 9);
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let mut r1 = ShardRows::new(2);
        r1.push_packed(row_meta(&tk, 1), &[1.0, 2.0]);
        let mut r2 = ShardRows::new(2);
        r2.push_packed(row_meta(&tk, 2), &[3.0, 4.0]);
        r2.push_packed(row_meta(&tk, 3), &[5.0, 6.0]);

        let mut w1 = Encoder::raw();
        write_shard_rows(&mut w1, &manifest, &r1).unwrap();
        let mut w2 = Encoder::raw();
        write_shard_rows(&mut w2, &manifest, &r2).unwrap();
        let mut concat = w1.into_bytes();
        concat.extend_from_slice(w2.as_bytes());

        let mut decoded = ShardRows::new(2);
        decode_shard_slice(&[], &manifest, &mut decoded, None, &|| Ok(())).unwrap();
        decode_shard_slice(&concat, &manifest, &mut decoded, Some(3), &|| Ok(())).unwrap();
        assert_eq!(decoded.rows.len(), 3);
        assert_eq!(decoded.vectors, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Exceeding `max_rows` fails fast with `InvalidArgument` without decoding past limit.
        let mut bounded = ShardRows::new(2);
        assert_eq!(
            decode_shard_slice(&concat, &manifest, &mut bounded, Some(2), &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(bounded.rows.len(), 2);
        assert_eq!(
            decode_shard_slice(
                &concat[..concat.len() - 1],
                &manifest,
                &mut ShardRows::new(2),
                None,
                &|| Ok(()),
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );

        let b0 = vec![(
            Bytes::from_static(b"a"),
            TreeId::INITIAL,
            PartitionKey::new(2).unwrap(),
            11,
        )];
        let b2 = vec![
            (
                Bytes::from_static(b"b"),
                TreeId::INITIAL,
                PartitionKey::new(3).unwrap(),
                22,
            ),
            (
                Bytes::from_static(b"c"),
                TreeId::INITIAL,
                PartitionKey::new(4).unwrap(),
                33,
            ),
        ];
        let encoded =
            encode_shard_locations_by_bucket(&[b0.clone(), Vec::new(), b2.clone()]).unwrap();
        assert_eq!(encoded.len(), 2);
        assert_eq!(encoded[0].0, 0);
        assert_eq!(encoded[1].0, 2);

        let mut concat_locs = encoded[0].1.to_vec();
        concat_locs.extend_from_slice(&encoded[1].1);
        let mut decoded_locs = BucketLocations::default();
        decode_shard_locations(&[], &manifest, &mut decoded_locs, None, &|| Ok(())).unwrap();
        decode_shard_locations(&concat_locs, &manifest, &mut decoded_locs, Some(3), &|| {
            Ok(())
        })
        .unwrap();
        let mut expected_locs = b0;
        expected_locs.extend(b2);
        assert_eq!(decoded_locs, expected_locs);
        let mut bounded_locs = BucketLocations::default();
        assert_eq!(
            decode_shard_locations(&concat_locs, &manifest, &mut bounded_locs, Some(2), &|| Ok(
                ()
            ),)
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(bounded_locs.len(), 2);
        assert_eq!(
            decode_shard_locations(
                &concat_locs[..concat_locs.len() - 1],
                &manifest,
                &mut BucketLocations::default(),
                None,
                &|| Ok(()),
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn light_shard_refinement_computes_max_abs_per_tree() {
        use crate::api::FieldId;

        let config = IndexConfig::new(4, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap()
            .with_leaf_partition_entries(2, 4)
            .unwrap();
        let manifest = test_manifest(config, 19);
        let kernel = manifest.vector_kernel().unwrap();
        let opts = BulkBuildOptions::new()
            .with_sample_items(64)
            .unwrap()
            .with_refinement_rounds(4)
            .unwrap();
        let any_light = || ShardTreeOwnership::Light {
            bounds: LightShardBounds { lo: None, hi: None },
            heavy_in_bounds: &[],
        };

        let tk_tiny =
            TreeKey::encode(&[DataType::String], &[Value::string("a_tiny").unwrap()]).unwrap();
        let tk_unit =
            TreeKey::encode(&[DataType::String], &[Value::string("b_unit").unwrap()]).unwrap();
        let tk_huge =
            TreeKey::encode(&[DataType::String], &[Value::string("c_huge").unwrap()]).unwrap();

        // Tiny symmetric tree (`~1e-20`): paired +/- vectors whose cluster centroids can cancel
        // toward zero while individual components underflow `f32` squaring if mixed with `~1.0`.
        let tiny_vecs: [[f32; 4]; 12] = [
            [1.0e-20, 0.0, 0.0, 0.0],
            [-1.0e-20, 0.0, 0.0, 0.0],
            [0.0, 1.0e-20, 0.0, 0.0],
            [0.0, -1.0e-20, 0.0, 0.0],
            [0.0, 0.0, 1.0e-20, 0.0],
            [0.0, 0.0, -1.0e-20, 0.0],
            [0.0, 0.0, 0.0, 1.0e-20],
            [0.0, 0.0, 0.0, -1.0e-20],
            [1.5e-20, 0.5e-20, 0.0, 0.0],
            [-1.5e-20, -0.5e-20, 0.0, 0.0],
            [0.5e-20, -1.5e-20, 0.0, 0.0],
            [-0.5e-20, 1.5e-20, 0.0, 0.0],
        ];
        let unit_vecs: [[f32; 4]; 12] = [
            [1.0, 0.1, 0.0, 0.0],
            [1.1, -0.1, 0.2, 0.0],
            [-1.0, 0.2, 0.0, 0.1],
            [-0.9, -0.2, 0.1, 0.0],
            [0.1, 1.0, 0.0, -0.1],
            [-0.1, 1.2, 0.1, 0.0],
            [0.0, -1.0, 0.2, 0.1],
            [0.2, -1.1, -0.1, 0.0],
            [0.0, 0.1, 1.0, 0.2],
            [0.1, 0.0, 1.1, -0.2],
            [0.0, -0.1, -1.0, 0.1],
            [-0.1, 0.1, -1.2, 0.0],
        ];
        let huge_vecs: [[f32; 4]; 4] = [
            [1.0e17, 0.0, 0.0, 0.0],
            [-1.0e17, 0.0, 0.0, 0.0],
            [0.0, 1.0e17, 0.0, 0.0],
            [0.0, -1.0e17, 0.0, 0.0],
        ];

        let push_tree = |rows: &mut ShardRows, tk: &TreeKey, base_id: u32, vecs: &[[f32; 4]]| {
            for (i, v) in vecs.iter().enumerate() {
                rows.push_packed(
                    row_meta(tk, base_id + i as u32),
                    &kernel.preprocess(v).unwrap(),
                );
            }
        };
        let extract_tree = |built: &BuiltShard, tk: &TreeKey| -> Vec<(Vec<Bytes>, Vec<u32>)> {
            built
                .leaves
                .iter()
                .filter(|l| l.tree_key == *tk)
                .map(|l| {
                    let ids = l
                        .members
                        .iter()
                        .map(|&idx| built.rows.rows[idx].id.clone())
                        .collect();
                    let bits = l
                        .centroid
                        .components()
                        .iter()
                        .map(|c| c.to_bits())
                        .collect();
                    (ids, bits)
                })
                .collect()
        };

        // 1. Tiny symmetric tree (`~1e-20`) alone vs paired with `~1.0` tree in a Light shard.
        let mut tiny_alone = ShardRows::new(4);
        push_tree(&mut tiny_alone, &tk_tiny, 100, &tiny_vecs);
        let built_tiny_alone = build_shard_leaves_with_parallelism(
            &manifest,
            kernel,
            opts,
            tiny_alone,
            any_light(),
            1,
            &|| Ok(()),
        )
        .unwrap();
        let tiny_expected = extract_tree(&built_tiny_alone, &tk_tiny);
        assert!(tiny_expected.len() >= 2);

        let mut tiny_with_unit = ShardRows::new(4);
        push_tree(&mut tiny_with_unit, &tk_tiny, 100, &tiny_vecs);
        push_tree(&mut tiny_with_unit, &tk_unit, 200, &unit_vecs);
        let built_tiny_with_unit = build_shard_leaves_with_parallelism(
            &manifest,
            kernel,
            opts,
            tiny_with_unit,
            any_light(),
            1,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(extract_tree(&built_tiny_with_unit, &tk_tiny), tiny_expected);

        // 2. Unit-scale tree (`~1.0`) alone vs paired with extreme-scale (`~1e17`) tree.
        let mut unit_alone = ShardRows::new(4);
        push_tree(&mut unit_alone, &tk_unit, 200, &unit_vecs);
        let built_unit_alone = build_shard_leaves_with_parallelism(
            &manifest,
            kernel,
            opts,
            unit_alone,
            any_light(),
            1,
            &|| Ok(()),
        )
        .unwrap();
        let unit_expected = extract_tree(&built_unit_alone, &tk_unit);
        assert!(unit_expected.len() >= 2);

        let mut unit_with_huge = ShardRows::new(4);
        push_tree(&mut unit_with_huge, &tk_unit, 200, &unit_vecs);
        push_tree(&mut unit_with_huge, &tk_huge, 300, &huge_vecs);
        let built_unit_with_huge = build_shard_leaves_with_parallelism(
            &manifest,
            kernel,
            opts,
            unit_with_huge,
            any_light(),
            1,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(extract_tree(&built_unit_with_huge, &tk_unit), unit_expected);
    }

    #[test]
    fn verify_bucket_locations_checks_bucket_bounds_before_duplicates() {
        use super::super::plan::LightPool;
        use super::super::stage::{BuildPlan, ShardMapData};

        let cfg = IndexConfig::new(2, Metric::L2).unwrap();
        let manifest = test_manifest(cfg, 29);
        let kernel = manifest.vector_kernel().unwrap();
        let shard_plan = ShardPlan {
            id_bounds: vec![Bytes::from_static(b"m")],
            heavy_trees: Vec::new(),
            light_pool: Some(LightPool::new(0, Vec::new()).unwrap()),
            total_shards: 1,
        };
        let plan =
            BuildPlan::new(&manifest, BulkBuildOptions::new(), 1, shard_plan.clone()).unwrap();
        let map =
            ShardMapData::build(&plan, &shard_plan, &manifest, kernel, &[2], vec![2, 0]).unwrap();

        let pk = PartitionKey::new(2).unwrap();
        // Misrouted chunk carrying a duplicate ID in bucket 1's key range fails as `Corruption`,
        // not `RecordAlreadyExists`.
        let mut misrouted_dup = vec![
            (Bytes::from_static(b"z1"), TreeId::INITIAL, pk, 1),
            (Bytes::from_static(b"z1"), TreeId::INITIAL, pk, 1),
        ];
        assert_eq!(
            verify_bucket_locations(0, &map, &mut misrouted_dup)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Mixed valid + misrouted duplicate also fails as `Corruption`.
        let mut mixed_misrouted = vec![
            (Bytes::from_static(b"a1"), TreeId::INITIAL, pk, 1),
            (Bytes::from_static(b"z1"), TreeId::INITIAL, pk, 2),
        ];
        assert_eq!(
            verify_bucket_locations(0, &map, &mut mixed_misrouted)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Properly routed duplicate fails as `RecordAlreadyExists`.
        let mut routed_dup = vec![
            (Bytes::from_static(b"a1"), TreeId::INITIAL, pk, 1),
            (Bytes::from_static(b"a1"), TreeId::INITIAL, pk, 2),
        ];
        assert_eq!(
            verify_bucket_locations(0, &map, &mut routed_dup)
                .unwrap_err()
                .kind(),
            ErrorKind::RecordAlreadyExists
        );

        // Distinct properly routed locations succeed sorted ascending.
        let mut ok_locs = vec![
            (Bytes::from_static(b"b1"), TreeId::INITIAL, pk, 2),
            (Bytes::from_static(b"a1"), TreeId::INITIAL, pk, 1),
        ];
        verify_bucket_locations(0, &map, &mut ok_locs).unwrap();
        assert_eq!(ok_locs[0].0.as_ref(), b"a1");
        assert_eq!(ok_locs[1].0.as_ref(), b"b1");
    }
}
