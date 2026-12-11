//! Sharded segment ingestion, leaf construction, intra-shard flat balanced Lloyd,
//! direct serving KV encoding, and checksummed scratch codecs.
//!
//! Executes Scatter, Leaves (including underfull shard remapping, recursive
//! balanced leaf building, and Stage 3 intra-shard flat balanced Lloyd
//! refinement), and direct sorted serving KV emission (`Records` with global
//! Record-ID verification, `Trees`, `Leaves`) across either resident memory or
//! bounded disk-scratch streams.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{DataType, Error, ErrorKind, MAX_RECORD_ID_BYTES, PartitionKey, Result, Value};
use crate::search::cache::InternalBody;
use crate::search::numeric::{TrainedCentroid, VectorKernel, compare_finite};
use crate::search::rabitq::ValidatedRaBitQ;
use crate::storage::backend::HardLimits;
use crate::storage::keys::{self, LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafCounter, LeafEntry, LeafHeader,
    MAX_VALUE_BYTES, PartitionCentroid, PartitionHeader, PartitionSynopsis, PartitionTransition,
    PersistentValue, RecordLocation, StoredHeader, TreeManifest, ValueCodec,
    child_entries_digest_u128, eligible_for_persisted_graph, source,
};

use super::clustering::{self, DistScalar, dispatch_clustering_metric, max_abs_finite};
use super::digest::LtHash;
use super::files::{SegmentFileReader, corrupt, io_error, read_at_exact, write_scratch_file};
use super::graphs::{GraphMemoryBudget, build_internal_graph};
use super::input::InputSnapshot;
use super::lock_mutex;
use super::plan::{
    ClusteringProfile, MAX_TOTAL_SHARDS, SAMPLE_SEED, ShardPlan, train_centers_flat,
    train_centers_flat_with_profile,
};

pub(crate) const INDEX_ENTRY_BYTES: u64 = 32; // `(offset: u64, len: u64, xxh3_64: u64, count: u64)`
const PARALLEL_PARTITION_MIN_ITEMS: usize = 1_024;
const ROUTE_BATCH_ROWS: usize = 64;
const FLAT_LLOYD_EXACT_ALL_MAX_LEAVES: usize = 64;
const FLAT_LLOYD_EXACT_NBR_MAX_LEAVES: usize = 4_096;
const FLAT_LLOYD_K_NBR: usize = 48;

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
pub(crate) fn parallel_chunks<T, R, F>(items: &[T], workers: usize, f: F) -> Result<Vec<R>>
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

#[derive(Default)]
struct QuotaState {
    committed: u64,
    reserved: u64,
    peak: u64,
    written: u64,
    files: HashMap<PathBuf, u64>,
}

impl QuotaState {
    fn live_bytes(&self) -> Result<u64> {
        self.committed
            .checked_add(self.reserved)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }
}

/// Tracks simultaneous and cumulative spill-scratch bytes against `scratch_bytes`,
/// reserving each file's bytes before writing and updating live totals in `O(1)` on
/// writes, overwrites, and removals.
///
/// Scratch files live in one process-private directory that no other attempt reads, so
/// they are written in place without temporary renames or `fsync`; per-slice `xxh3_64`
/// checksums still detect local media corruption when read back.
pub(crate) struct ScratchQuota {
    limit: u64,
    state: Mutex<QuotaState>,
}

impl ScratchQuota {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            limit,
            state: Mutex::new(QuotaState::default()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, QuotaState> {
        lock_mutex(&self.state)
    }

    pub(crate) fn ensure_headroom(
        &self,
        total_new_bytes: u64,
        overwritten_paths: &[&Path],
    ) -> Result<()> {
        let st = self.lock_state();
        let credit: u64 = overwritten_paths
            .iter()
            .filter_map(|p| st.files.get(*p).copied())
            .sum();
        let fits = st
            .live_bytes()?
            .saturating_sub(credit)
            .checked_add(total_new_bytes)
            .is_some_and(|n| n <= self.limit);
        if !fits {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    }

    /// Writes `path` (replacing any earlier file) through `write_fn`, which must produce
    /// exactly `expected_bytes`, and returns the written length.
    pub(crate) fn write_exact(
        &self,
        path: &Path,
        expected_bytes: u64,
        check: &dyn Fn() -> Result<()>,
        write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<u64> {
        check()?;
        {
            let mut st = self.lock_state();
            let credit = st.files.get(path).copied().unwrap_or(0);
            let projected = st
                .live_bytes()?
                .saturating_sub(credit)
                .checked_add(expected_bytes)
                .filter(|&n| n <= self.limit)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            st.reserved = st
                .reserved
                .checked_add(expected_bytes)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            st.peak = st.peak.max(projected);
        }
        let written = write_scratch_file(path, write_fn);
        let mut st = self.lock_state();
        st.reserved = st.reserved.saturating_sub(expected_bytes);
        let prev = st.files.remove(path).unwrap_or(0);
        st.committed = st.committed.saturating_sub(prev);
        let actual = written?;
        if actual != expected_bytes {
            return Err(corrupt());
        }
        st.files.insert(path.to_path_buf(), actual);
        st.committed = st.committed.saturating_add(actual);
        if let Ok(live) = st.live_bytes() {
            st.peak = st.peak.max(live);
        }
        st.written = st.written.saturating_add(actual);
        Ok(actual)
    }

    pub(crate) fn release_path(&self, path: &Path) {
        let mut st = self.lock_state();
        if let Some(prev) = st.files.remove(path) {
            st.committed = st.committed.saturating_sub(prev);
        }
    }

    pub(crate) fn peak(&self) -> u64 {
        self.lock_state().peak
    }

    pub(crate) fn written(&self) -> u64 {
        self.lock_state().written
    }
}

/// Metadata for one compact routing row; its vector components live in `ShardRows::vectors`.
///
/// `fields` holds only the row's non-Tree-Key fields as canonical
/// [`source::encode_leaf_row_fields`] bytes (empty iff the schema has no non-Tree-Key fields),
/// deferring typed `Value` decoding until leaf emission; the Record ID and Tree Key are never
/// repeated inside it.
#[derive(Clone)]
pub(crate) struct CompactMeta {
    pub tree_key: TreeKey,
    pub id: Bytes,
    pub fields: Bytes,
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

    pub(crate) fn push_packed(
        &mut self,
        tree_key: TreeKey,
        id: Bytes,
        fields: Bytes,
        rot_vec: &[f32],
    ) {
        self.vectors.extend_from_slice(rot_vec);
        self.rows.push(CompactMeta {
            tree_key,
            id,
            fields,
        });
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
}

/// Exact byte location of one canonical record frame inside an immutable `InputSnapshot` segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SourceFrameRef {
    pub seg_idx: u32,
    pub frame_offset: u64,
    pub body_len: u32,
}

/// Verified Record-ID bucket entry pairing a Record ID with its immutable source frame span.
pub(crate) type IdFrameEntry = (Bytes, SourceFrameRef);

/// Output of ingesting one `InputSnapshot` segment range into compact routing shards and ID buckets.
pub(crate) struct SegmentIngest {
    pub records: u64,
    pub ids_by_bucket: Vec<Vec<IdFrameEntry>>,
    pub rows_by_shard: Vec<ShardRows>,
}

/// Decodes a contiguous range of input segments into one scatter run (`ceil(segments / segs_per_run)`
/// runs total, bounded by per-run working memory).
pub(crate) fn ingest_segment_range(
    snapshot: &InputSnapshot,
    seg_range: std::ops::Range<usize>,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    plan: &ShardPlan,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<SegmentIngest> {
    let config = manifest.config();
    let dim = config.dimension();
    let index_id = manifest.logical_index_id();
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

    let mut rows_by_shard: Vec<ShardRows> = (0..num_shards).map(|_| ShardRows::new(dim)).collect();
    let mut ids_by_bucket = vec![Vec::new(); num_buckets];
    let mut records = 0_u64;
    let mut vec_buf = vec![0.0_f32; dim];

    let mut batch_meta: Vec<(TreeKey, Bytes, Bytes, Option<usize>)> =
        Vec::with_capacity(ROUTE_BATCH_ROWS);
    let mut batch_vecs: Vec<f32> = Vec::with_capacity(ROUTE_BATCH_ROWS.saturating_mul(dim));
    let mut batch_shards = [0_u32; ROUTE_BATCH_ROWS];
    let mut sub_vecs: Vec<f32> = Vec::new();
    let mut sub_pos: Vec<usize> = Vec::new();
    let mut sub_shards: Vec<u32> = Vec::new();

    let flush_batch = |batch_meta: &mut Vec<(TreeKey, Bytes, Bytes, Option<usize>)>,
                       batch_vecs: &mut Vec<f32>,
                       batch_shards: &mut [u32; ROUTE_BATCH_ROWS],
                       sub_vecs: &mut Vec<f32>,
                       sub_pos: &mut Vec<usize>,
                       sub_shards: &mut Vec<u32>,
                       rows_by_shard: &mut [ShardRows]| {
        let n = batch_meta.len();
        if n == 0 {
            return;
        }
        let first_heavy = batch_meta[0].3;
        if batch_meta.iter().all(|m| m.3 == first_heavy) {
            if let Some(h_idx) = first_heavy {
                plan.route_heavy_batch(kernel, h_idx, batch_vecs, &mut batch_shards[..n]);
            } else {
                for (i, (tk, _, _, _)) in batch_meta.iter().enumerate() {
                    batch_shards[i] = plan.route_light_shard(tk);
                }
            }
        } else {
            let mut routed = [false; ROUTE_BATCH_ROWS];
            for (i, (tk, _, _, heavy_idx)) in batch_meta.iter().enumerate() {
                if heavy_idx.is_none() {
                    batch_shards[i] = plan.route_light_shard(tk);
                    routed[i] = true;
                }
            }
            for i in 0..n {
                if routed[i] {
                    continue;
                }
                let Some(h_idx) = batch_meta[i].3 else {
                    continue;
                };
                sub_vecs.clear();
                sub_pos.clear();
                for j in i..n {
                    if !routed[j] && batch_meta[j].3 == Some(h_idx) {
                        routed[j] = true;
                        sub_pos.push(j);
                        sub_vecs.extend_from_slice(&batch_vecs[j * dim..(j + 1) * dim]);
                    }
                }
                sub_shards.resize(sub_pos.len(), 0);
                plan.route_heavy_batch(kernel, h_idx, sub_vecs, sub_shards);
                for (&pos, &s) in sub_pos.iter().zip(sub_shards.iter()) {
                    batch_shards[pos] = s;
                }
            }
        }
        for (i, (tree_key, id, packed_fields, _)) in batch_meta.drain(..).enumerate() {
            let shard = batch_shards[i] as usize;
            rows_by_shard[shard].push_packed(
                tree_key,
                id,
                packed_fields,
                &batch_vecs[i * dim..(i + 1) * dim],
            );
        }
        batch_vecs.clear();
    };

    for seg_idx in seg_range {
        let seg_u32 = u32::try_from(seg_idx).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut reader = snapshot.encoded_segment(seg_idx)?;
        while let Some(frame) = reader.next_frame_with_span() {
            if records.is_multiple_of(256) {
                check()?;
            }
            let (frame_offset, body_len, frame_bytes) = frame?;
            let (id, fields, payload_len) =
                source::decode_into_buf(config, frame_bytes, &mut vec_buf)?;

            let check_limit =
                |val_len: usize, key_fn: fn(_, &Bytes) -> Result<Vec<u8>>| -> Result<()> {
                    let worst_key_len = 16 + id.len() * 2;
                    if val_len > hard_limits.max_value_bytes
                        || (worst_key_len > hard_limits.max_key_bytes
                            && key_fn(index_id, &id)?.len() > hard_limits.max_key_bytes)
                    {
                        return Err(Error::new(ErrorKind::LimitExceeded));
                    }
                    Ok(())
                };
            let rec_val_len = (body_len as usize).saturating_sub(payload_len.map_or(1, |p| 5 + p));
            check_limit(rec_val_len, keys::record_key)?;
            if let Some(plen) = payload_len {
                check_limit(plen.saturating_add(5), keys::payload_key)?;
            }

            let (tree_key, heavy_idx) = match &empty_tree_key {
                Some(tk) => (tk.clone(), empty_heavy_idx),
                None => {
                    let tk = source::project_tree_key(manifest, &fields)?;
                    let h = plan.heavy_tree_index(&tk);
                    (tk, h)
                }
            };

            ids_by_bucket[plan.id_bucket(&id) as usize].push((
                id.clone(),
                SourceFrameRef {
                    seg_idx: seg_u32,
                    frame_offset,
                    body_len,
                },
            ));

            let packed_fields = if has_leaf_fields {
                Bytes::from(source::encode_leaf_row_fields(manifest, &fields)?)
            } else {
                Bytes::new()
            };

            let vec_start = batch_vecs.len();
            batch_vecs.resize(vec_start + dim, 0.0);
            kernel.preprocess_into(&vec_buf, &mut batch_vecs[vec_start..vec_start + dim])?;
            batch_meta.push((tree_key, id, packed_fields, heavy_idx));
            if batch_meta.len() == ROUTE_BATCH_ROWS {
                flush_batch(
                    &mut batch_meta,
                    &mut batch_vecs,
                    &mut batch_shards,
                    &mut sub_vecs,
                    &mut sub_pos,
                    &mut sub_shards,
                    &mut rows_by_shard,
                );
            }
            records = records
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
    }
    flush_batch(
        &mut batch_meta,
        &mut batch_vecs,
        &mut batch_shards,
        &mut sub_vecs,
        &mut sub_pos,
        &mut sub_shards,
        &mut rows_by_shard,
    );
    Ok(SegmentIngest {
        records,
        ids_by_bucket,
        rows_by_shard,
    })
}

/// Checks strict global Record ID uniqueness within one disjoint ID-range bucket.
pub(crate) fn verify_id_bucket(mut ids: Vec<IdFrameEntry>) -> Result<Vec<IdFrameEntry>> {
    ids.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if ids.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(Error::new(ErrorKind::RecordAlreadyExists));
    }
    Ok(ids)
}

/// Remaps any underfull heavy-tree coarse shards (`0 < count < min_leaf`) into
/// their nearest sibling shard so every non-root shard satisfies `[min_leaf, ..]`.
pub(crate) fn compute_shard_remap(
    kernel: &VectorKernel,
    plan: &ShardPlan,
    counts: &[u64],
    min_leaf: u64,
    max_leaf: u64,
) -> Vec<u32> {
    let mut remap: Vec<u32> = (0..plan.total_shards).collect();
    for heavy in &plan.heavy_trees {
        let start = heavy.shard_start as usize;
        let end = start + heavy.shard_count as usize;
        let mut active: Vec<u64> = counts[start..end].to_vec();
        let tree_total: u64 = active.iter().sum();
        if tree_total == 0 {
            continue;
        }
        if tree_total <= max_leaf {
            let target = active.iter().position(|&c| c > 0).unwrap_or(0);
            for local in 0..heavy.shard_count as usize {
                remap[start + local] = (start + target) as u32;
            }
            continue;
        }
        while let Some(under) = active.iter().position(|&c| c > 0 && c < min_leaf) {
            let origin = heavy.center(under);
            let best_target = (0..active.len())
                .filter(|&other| other != under && active[other] > 0)
                .min_by(|&a, &b| {
                    let da = kernel.placement_distance_f64(heavy.center(a), origin);
                    let db = kernel.placement_distance_f64(heavy.center(b), origin);
                    da.total_cmp(&db).then_with(|| a.cmp(&b))
                });
            let Some(target) = best_target else {
                break;
            };
            active[target] += active[under];
            active[under] = 0;
            let dst_global = (start + target) as u32;
            let src_global = (start + under) as u32;
            for entry in &mut remap[start..end] {
                if *entry == src_global {
                    *entry = dst_global;
                }
            }
        }
    }
    remap
}

/// One constructed Leaf Partition inside a Coarse Shard.
pub(crate) struct ShardLeaf {
    pub tree_key: TreeKey,
    pub centroid: TrainedCentroid,
    /// Indices into the owning `ShardState::rows`, strictly sorted by `Record ID`.
    pub members: Vec<usize>,
}

/// Complete leaf state of one Coarse Shard.
pub(crate) struct ShardState {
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
    for (label, it) in items.iter_mut() {
        *label = clustering::nearest_center_flat(kernel, it.vec(), &centers, use_f32);
        counts[*label] += 1;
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

/// Constructs and optionally refines leaves for one Coarse Shard with explicit
/// intra-shard parallelism.
///
/// When `refinement_rounds > 0`, runs flat intra-shard balanced Lloyd passes over
/// each Tree Key's leaves inside this shard (covering both heavy and light shards).
pub(crate) fn build_shard_leaves_with_parallelism(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    sample_items: usize,
    rows: ShardRows,
    refinement_rounds: u8,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ShardState> {
    check()?;
    let config = manifest.config();

    let mut by_tree: BTreeMap<&[u8], (&TreeKey, Vec<usize>)> = BTreeMap::new();
    for (idx, meta) in rows.rows.iter().enumerate() {
        by_tree
            .entry(meta.tree_key.as_bytes())
            .or_insert_with(|| (&meta.tree_key, Vec::new()))
            .1
            .push(idx);
    }

    let min_leaf = u64::from(config.min_leaf_partition_entries());
    let max_leaf = config.max_leaf_partition_entries() as usize;
    let mut leaves = Vec::new();
    {
        let rows_ref = &rows;
        let mut owner = if refinement_rounds > 0 {
            vec![u32::MAX; rows_ref.rows.len()]
        } else {
            Vec::new()
        };
        let rows_max_abs = if refinement_rounds > 0 {
            max_abs_finite(&rows_ref.vectors)
        } else {
            0.0
        };
        for (_, (tree_key, indices)) in by_tree {
            check()?;
            // `partition_recursively` breaks every partition tie and orders every emitted leaf
            // canonically by Record ID. Record IDs are verified globally unique only later, in
            // `STAGE_EMIT_RECORDS`; duplicates here merely compare equal (no panic, no unbounded
            // work) and the build then fails with `RecordAlreadyExists` before `Loaded`.
            let mut tagged: Vec<(usize, LeafMember<'_>)> = indices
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
                refine_tree_leaves_flat(
                    kernel,
                    rows_ref,
                    rows_max_abs,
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
        }
    }
    Ok(ShardState { rows, leaves })
}

pub(crate) fn compute_leaf_centroid(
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
    let k = centers.len() / dim;
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (pos, (label, it)) in items.iter().enumerate() {
        let src = *label;
        if !can_donate(src, counts) {
            continue;
        }
        let vec = it.vec();
        let src_center = &centers[src * dim..(src + 1) * dim];
        let d_src = if use_f32 {
            f64::from(clustering::placement_distance_f32(kernel, vec, src_center))
        } else {
            kernel.placement_distance_f64(src_center, vec)
        };
        let mut best = (f64::INFINITY, usize::MAX);
        for c in 0..k {
            if c == src || !can_receive(c, counts) {
                continue;
            }
            let center = &centers[c * dim..(c + 1) * dim];
            let d = if use_f32 {
                f64::from(clustering::placement_distance_f32(kernel, vec, center))
            } else {
                kernel.placement_distance_f64(center, vec)
            };
            let ord = compare_finite(d, best.0);
            if ord.is_lt() || (ord.is_eq() && c < best.1) {
                best = (d, c);
            }
        }
        if best.1 != usize::MAX {
            cands.push((best.0 - d_src, best.1, pos));
        }
    }
    cands.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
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

/// Candidate intra-shard relocation with exact `f64`-verified primary gain `g1`
/// and optional fallback target `d2` (also verified to have positive exact gain).
#[derive(Clone, Copy)]
struct LocalMove {
    g1: f64,
    row_idx: u32,
    src: u32,
    d1: u32,
    d2: u32,
}

/// Capacity-blocked move recorded in Pass 1 for capacity-neutral 2-way mutual swaps in Pass 2.
#[derive(Clone, Copy)]
struct BlockedMove {
    gain: f64,
    pair_lo: u32,
    pair_hi: u32,
    row_idx: u32,
    forward: bool,
}

/// Intra-shard leaf candidate neighborhoods for Stage 3 flat balanced Lloyd.
enum IntraShardNeighbors {
    /// `L_s <= 64`: every leaf scores all other `L_s - 1` leaves.
    All(usize),
    /// `L_s > 64`: flat `L_s * k_nbr` neighbor leaf ordinals (`u32::MAX` for unused slots).
    Lists { k_nbr: usize, flat: Vec<u32> },
}

impl IntraShardNeighbors {
    fn fill_for_leaf(&self, src: usize, out: &mut Vec<u32>) {
        out.clear();
        match self {
            Self::All(n) => {
                out.reserve(n.saturating_sub(1));
                for idx in 0..*n {
                    if idx != src {
                        out.push(idx as u32);
                    }
                }
            }
            Self::Lists { k_nbr, flat } => {
                let slice = &flat[src * k_nbr..(src + 1) * k_nbr];
                out.extend(slice.iter().copied().filter(|&n| n != u32::MAX));
            }
        }
    }

    fn any_dirty(&self, src: usize, prev_dirty: &[bool]) -> bool {
        match self {
            Self::All(_) => prev_dirty.iter().any(|&d| d),
            Self::Lists { k_nbr, flat } => flat[src * k_nbr..(src + 1) * k_nbr]
                .iter()
                .any(|&n| n != u32::MAX && prev_dirty[n as usize]),
        }
    }
}

#[inline]
fn retain_top_k<S: DistScalar>(
    list: &mut [(S, u32); FLAT_LLOYD_K_NBR],
    k_nbr: usize,
    d: S,
    target: u32,
) {
    let last = k_nbr - 1;
    let worst = list[last];
    if d.cmp_finite(worst.0)
        .then_with(|| target.cmp(&worst.1))
        .is_ge()
    {
        return;
    }
    let pos = list[..k_nbr].partition_point(|&(prev_d, prev_t)| {
        prev_d
            .cmp_finite(d)
            .then_with(|| prev_t.cmp(&target))
            .is_lt()
    });
    list.copy_within(pos..last, pos + 1);
    list[pos] = (d, target);
}

/// Discovers intra-shard neighbor leaves:
/// - `L_s <= 64`: score all other leaves directly.
/// - `64 < L_s <= 4,096`: exact cache-blocked eight-chain `f32` pairwise top-48 (`f64` fallback if out of range).
/// - `L_s > 4,096`: two-level coarse bucketing + eight-chain `f32` scoring.
fn compute_intra_shard_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let num_leaves = flat_centers.len() / dim;
    if num_leaves <= FLAT_LLOYD_EXACT_ALL_MAX_LEAVES {
        return Ok(IntraShardNeighbors::All(num_leaves));
    }
    if num_leaves <= FLAT_LLOYD_EXACT_NBR_MAX_LEAVES {
        return exact_top_k_neighbors(kernel, flat_centers, use_f32, parallelism, check);
    }
    bucketed_top_k_neighbors(kernel, flat_centers, use_f32, parallelism, check)
}

fn exact_top_k_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let n = flat_centers.len() / dim;
    let k_nbr = FLAT_LLOYD_K_NBR.min(n - 1);

    if parallelism <= 1 {
        let flat = dispatch_clustering_metric!(kernel, use_f32, |dist| {
            exact_top_k_neighbors_with(dim, flat_centers, k_nbr, check, dist)?
        });
        return Ok(IntraShardNeighbors::Lists { k_nbr, flat });
    }

    // Parallel row-chunked asymmetric pass (bit-identical to symmetric upper-triangle because
    // both `f32` and `f64` kernels are bitwise symmetric in their two operands).
    let leaf_ids: Vec<u32> = (0..n as u32).collect();
    let flat = parallel_chunks(&leaf_ids, parallelism, |base, chunk| {
        let mut out = vec![u32::MAX; chunk.len() * k_nbr];
        score_rows_against_candidates(
            kernel,
            &flat_centers[base * dim..(base + chunk.len()) * dim],
            chunk,
            flat_centers,
            &leaf_ids,
            k_nbr,
            use_f32,
            &mut out,
            check,
        )?;
        Ok(out)
    })?
    .concat();
    Ok(IntraShardNeighbors::Lists { k_nbr, flat })
}

fn exact_top_k_neighbors_with<S: DistScalar>(
    dim: usize,
    flat_centers: &[f32],
    k_nbr: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Result<Vec<u32>> {
    const TILE: usize = 32;
    let n = flat_centers.len() / dim;
    let mut top = vec![[(S::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; n];
    for r_start in (0..n).step_by(TILE) {
        let r_end = (r_start + TILE).min(n);
        for c_start in (r_start..n).step_by(TILE) {
            check()?;
            let c_end = (c_start + TILE).min(n);
            for i in r_start..r_end {
                let ci = &flat_centers[i * dim..(i + 1) * dim];
                let j_start = (i + 1).max(c_start);
                for j in j_start..c_end {
                    let d = dist(ci, &flat_centers[j * dim..(j + 1) * dim]);
                    retain_top_k(&mut top[i], k_nbr, d, j as u32);
                    retain_top_k(&mut top[j], k_nbr, d, i as u32);
                }
            }
        }
    }
    let mut flat = vec![u32::MAX; n * k_nbr];
    for (i, list) in top.iter().enumerate() {
        for (slot, &(_, idx)) in list[..k_nbr].iter().enumerate() {
            flat[i * k_nbr + slot] = idx;
        }
    }
    Ok(flat)
}

#[expect(
    clippy::too_many_arguments,
    reason = "top-k scorer binds kernel, source/candidate matrices and IDs, neighbor cap, f32 dispatch flag, output buffer, and cancellation"
)]
fn score_rows_against_candidates(
    kernel: &VectorKernel,
    src_flat: &[f32],
    src_ids: &[u32],
    cand_flat: &[f32],
    cand_ids: &[u32],
    k_nbr: usize,
    use_f32: bool,
    out_flat: &mut [u32],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let dim = kernel.dimension();
    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        score_rows_against_candidates_with(
            dim,
            (src_flat, src_ids),
            (cand_flat, cand_ids),
            k_nbr,
            out_flat,
            check,
            dist,
        )
    })
}

fn score_rows_against_candidates_with<S: DistScalar>(
    dim: usize,
    src: (&[f32], &[u32]),
    cand: (&[f32], &[u32]),
    k_nbr: usize,
    out_flat: &mut [u32],
    check: &(dyn Fn() -> Result<()> + Sync),
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> Result<()> {
    const ROW_TILE: usize = 8;
    const COL_TILE: usize = 32;
    let (src_flat, src_ids) = src;
    let (cand_flat, cand_ids) = cand;
    let n_src = src_ids.len();
    let n_cand = cand_ids.len();
    for r_start in (0..n_src).step_by(ROW_TILE) {
        check()?;
        let r_end = (r_start + ROW_TILE).min(n_src);
        let strip = r_end - r_start;
        let mut top = [[(S::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; ROW_TILE];
        for c_start in (0..n_cand).step_by(COL_TILE) {
            let c_end = (c_start + COL_TILE).min(n_cand);
            for local_r in 0..strip {
                let id = src_ids[r_start + local_r];
                let row = &src_flat[(r_start + local_r) * dim..(r_start + local_r + 1) * dim];
                let row_top = &mut top[local_r];
                for c in c_start..c_end {
                    let cid = cand_ids[c];
                    if cid != id {
                        let d = dist(row, &cand_flat[c * dim..(c + 1) * dim]);
                        retain_top_k(row_top, k_nbr, d, cid);
                    }
                }
            }
        }
        for (local_r, row_top) in top[..strip].iter().enumerate() {
            let base = (r_start + local_r) * k_nbr;
            for (slot, &(_, idx)) in row_top[..k_nbr].iter().enumerate() {
                out_flat[base + slot] = idx;
            }
        }
    }
    Ok(())
}

/// Two-level coarse bucketing for shards with `L_s > 4,096` leaves.
fn bucketed_top_k_neighbors(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    use_f32: bool,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<IntraShardNeighbors> {
    let dim = kernel.dimension();
    let n = flat_centers.len() / dim;
    let k_nbr = FLAT_LLOYD_K_NBR.min(n - 1);
    let num_buckets = (n as f64).sqrt().ceil().clamp(64.0, 256.0) as usize;
    let sample_n = (num_buckets * 16).min(n);
    let stride = (n / sample_n.max(1)).max(1);
    let mut sample_vecs = Vec::with_capacity(n.div_ceil(stride).saturating_mul(dim));
    for i in (0..n).step_by(stride) {
        sample_vecs.extend_from_slice(&flat_centers[i * dim..(i + 1) * dim]);
    }
    let coarse = train_centers_flat(kernel, &sample_vecs, num_buckets, 4, parallelism, check)?;
    let coarse_k = coarse.len() / dim;
    let use_f32_coarse = clustering::safe_for_f32_pair(
        kernel,
        max_abs_finite(flat_centers),
        max_abs_finite(&coarse),
    );
    let mut bucket_of = vec![0_usize; n];
    clustering::nearest_centers_flat(
        kernel,
        flat_centers,
        &coarse,
        use_f32_coarse,
        &mut bucket_of,
    );

    let mut raw_buckets: Vec<Vec<u32>> = vec![Vec::new(); coarse_k];
    for (leaf_idx, &b) in bucket_of.iter().enumerate() {
        raw_buckets[b].push(leaf_idx as u32);
    }
    let mut buckets: Vec<Vec<u32>> = Vec::with_capacity(coarse_k);
    let mut bucket_centers = Vec::with_capacity(coarse.len());
    for (b_idx, list) in raw_buckets.into_iter().enumerate() {
        if !list.is_empty() {
            buckets.push(list);
            bucket_centers.extend_from_slice(&coarse[b_idx * dim..(b_idx + 1) * dim]);
        }
    }

    let b_count = buckets.len();
    let target_cands = (k_nbr * 12).max(512).min(n);
    let bucket_ids: Vec<usize> = (0..b_count).collect();
    let bucket_outputs = parallel_chunks(&bucket_ids, parallelism, |_, chunk| {
        let mut results = Vec::new();
        let mut ranked_buckets: Vec<(f64, usize)> = Vec::with_capacity(b_count);
        let mut cand_ids: Vec<u32> = Vec::with_capacity(target_cands + 256);
        let mut cand_mat: Vec<f32> = Vec::new();
        let mut out_buf: Vec<u32> = Vec::new();

        for &g in chunk {
            check()?;
            let origin = &bucket_centers[g * dim..(g + 1) * dim];
            ranked_buckets.clear();
            for h in 0..b_count {
                if h == g {
                    continue;
                }
                let hc = &bucket_centers[h * dim..(h + 1) * dim];
                let d = if use_f32_coarse {
                    f64::from(clustering::placement_distance_f32(kernel, origin, hc))
                } else {
                    kernel.placement_distance_validated(hc, origin)
                };
                ranked_buckets.push((d, h));
            }
            ranked_buckets
                .sort_unstable_by(|a, b| compare_finite(a.0, b.0).then_with(|| a.1.cmp(&b.1)));

            cand_ids.clear();
            cand_ids.extend_from_slice(&buckets[g]);
            for &(_, h) in &ranked_buckets {
                if cand_ids.len() >= target_cands {
                    break;
                }
                cand_ids.extend_from_slice(&buckets[h]);
            }

            cand_mat.clear();
            cand_mat.reserve(cand_ids.len().saturating_mul(dim));
            for &cid in &cand_ids {
                cand_mat
                    .extend_from_slice(&flat_centers[cid as usize * dim..(cid as usize + 1) * dim]);
            }

            // `cand_ids` starts with this bucket's own leaves, so the source matrix is the
            // matching prefix of `cand_mat`.
            let src_ids = &buckets[g];
            out_buf.resize(src_ids.len() * k_nbr, u32::MAX);
            score_rows_against_candidates(
                kernel,
                &cand_mat[..src_ids.len() * dim],
                src_ids,
                &cand_mat,
                &cand_ids,
                k_nbr,
                use_f32,
                &mut out_buf,
                check,
            )?;
            for (local_i, &sid) in src_ids.iter().enumerate() {
                let mut row_nbrs = [u32::MAX; FLAT_LLOYD_K_NBR];
                row_nbrs[..k_nbr].copy_from_slice(&out_buf[local_i * k_nbr..(local_i + 1) * k_nbr]);
                results.push((sid, row_nbrs));
            }
        }
        Ok(results)
    })?;

    let mut flat = vec![u32::MAX; n * k_nbr];
    for batch in bucket_outputs {
        for (sid, row_nbrs) in batch {
            let base = sid as usize * k_nbr;
            flat[base..base + k_nbr].copy_from_slice(&row_nbrs[..k_nbr]);
        }
    }
    Ok(IntraShardNeighbors::Lists { k_nbr, flat })
}

#[inline]
fn find_top2_improving<S: DistScalar>(
    dim: usize,
    vec: &[f32],
    packed_centers: &[f32],
    nbr_buf: &[u32],
    dist: impl Fn(&[f32], &[f32]) -> S,
) -> (S, S, u32, S, u32) {
    let c_src = &packed_centers[..dim];
    let d_src = dist(vec, c_src);
    let mut b1_d = d_src;
    let mut b1_l = u32::MAX;
    let mut b2_d = d_src;
    let mut b2_l = u32::MAX;
    for (j, &nbr) in nbr_buf.iter().enumerate() {
        let c = &packed_centers[(1 + j) * dim..(2 + j) * dim];
        let d = dist(vec, c);
        if !d.cmp_finite(d_src).is_lt() {
            continue;
        }
        let ord1 = d.cmp_finite(b1_d);
        if ord1.is_lt() || (ord1.is_eq() && nbr < b1_l) {
            b2_d = b1_d;
            b2_l = b1_l;
            b1_d = d;
            b1_l = nbr;
        } else {
            let ord2 = d.cmp_finite(b2_d);
            if ord2.is_lt() || (ord2.is_eq() && nbr < b2_l) {
                b2_d = d;
                b2_l = nbr;
            }
        }
    }
    (d_src, b1_d, b1_l, b2_d, b2_l)
}

#[expect(
    clippy::too_many_arguments,
    reason = "exact f64 mover verification binds kernel, flat centers, dimension, source leaf/row, vector slice, top-2 candidate ordinals, and output vector"
)]
fn push_verified_move(
    kernel: &VectorKernel,
    flat_centers: &[f32],
    dim: usize,
    src: u32,
    row_idx: u32,
    vec: &[f32],
    d1: u32,
    d2: u32,
    out: &mut Vec<LocalMove>,
) {
    let src_c = &flat_centers[src as usize * dim..(src as usize + 1) * dim];
    let d1_c = &flat_centers[d1 as usize * dim..(d1 as usize + 1) * dim];
    let d_src = kernel.placement_distance_f64(vec, src_c);
    let dist1 = kernel.placement_distance_f64(vec, d1_c);
    let mut g1 = d_src - dist1;
    let mut target1 = d1;
    let mut g2 = 0.0_f64;
    let mut target2 = u32::MAX;
    if d2 != u32::MAX {
        let d2_c = &flat_centers[d2 as usize * dim..(d2 as usize + 1) * dim];
        let dist2 = kernel.placement_distance_f64(vec, d2_c);
        let cand_g2 = d_src - dist2;
        if cand_g2 > 0.0 {
            g2 = cand_g2;
            target2 = d2;
        }
    }
    if g1 <= 0.0 {
        if target2 != u32::MAX {
            g1 = g2;
            target1 = target2;
            target2 = u32::MAX;
        } else {
            return;
        }
    } else if target2 != u32::MAX && (g2 > g1 || (g2 == g1 && target2 < target1)) {
        g1 = g2;
        std::mem::swap(&mut target1, &mut target2);
    }
    out.push(LocalMove {
        g1,
        row_idx,
        src,
        d1: target1,
        d2: target2,
    });
}

/// Scores every member of `src` against packed `[src_center, nbr_centers...]`
/// using ADR 0031's eight-chain `f32` kernel (with direct `f64` fallback when
/// `!use_f32`), keeping top-2 strictly improving targets verified in exact `f64`.
#[expect(
    clippy::too_many_arguments,
    reason = "per-leaf scorer binds kernel, rows, flat centers, leaf slice, neighbor buffers, f32 dispatch flag, and move output"
)]
fn score_leaf_members(
    kernel: &VectorKernel,
    rows: &ShardRows,
    flat_centers: &[f32],
    src: usize,
    members: &[usize],
    neighbors: &IntraShardNeighbors,
    use_f32: bool,
    nbr_buf: &mut Vec<u32>,
    packed_centers: &mut Vec<f32>,
    out: &mut Vec<LocalMove>,
) {
    if members.is_empty() {
        return;
    }
    neighbors.fill_for_leaf(src, nbr_buf);
    let k_cand = nbr_buf.len();
    if k_cand == 0 {
        return;
    }
    let dim = kernel.dimension();
    packed_centers.clear();
    packed_centers.reserve((1 + k_cand).saturating_mul(dim));
    packed_centers.extend_from_slice(&flat_centers[src * dim..(src + 1) * dim]);
    for &nbr in nbr_buf.iter() {
        let base = nbr as usize * dim;
        packed_centers.extend_from_slice(&flat_centers[base..base + dim]);
    }

    dispatch_clustering_metric!(kernel, use_f32, |dist| {
        for &row_idx in members {
            let vec = rows.vector(row_idx);
            let (d_src, b1_d, b1_l, b2_d, b2_l) =
                find_top2_improving(dim, vec, packed_centers, nbr_buf, dist);
            if b1_l == u32::MAX {
                continue;
            }
            if use_f32 {
                push_verified_move(
                    kernel,
                    flat_centers,
                    dim,
                    src as u32,
                    row_idx as u32,
                    vec,
                    b1_l,
                    b2_l,
                    out,
                );
            } else {
                let d_src_f64 = d_src.to_f64();
                let g1 = d_src_f64 - b1_d.to_f64();
                if g1 > 0.0 {
                    let d2 = if b2_l != u32::MAX && d_src_f64 - b2_d.to_f64() > 0.0 {
                        b2_l
                    } else {
                        u32::MAX
                    };
                    out.push(LocalMove {
                        g1,
                        row_idx: row_idx as u32,
                        src: src as u32,
                        d1: b1_l,
                        d2,
                    });
                }
            }
        }
    });
}

/// Runs flat intra-shard balanced Lloyd passes over one Tree Key's leaves inside a Coarse Shard.
///
/// Each round discovers intra-shard neighbors via eight-chain `f32`, scores active leaves using the
/// shared eight-chain `f32` kernel with exact `f64`-verified move gains, applies capacity-safe
/// Pass 1 (with top-2 fallback) plus capacity-neutral Pass 2 mutual swaps, updates `owner[row_idx]`
/// in place, recomputes dirty `f64` centroids, skips clean leaves in `round >= 1`, and stops early
/// once moved fraction falls below `0.1%`.
#[expect(
    clippy::too_many_arguments,
    reason = "intra-shard balanced Lloyd binds kernel, shard rows, precomputed max_abs, mutable leaves and owner array, occupancy bounds, round cap, parallelism, and cancellation"
)]
fn refine_tree_leaves_flat(
    kernel: &VectorKernel,
    rows: &ShardRows,
    rows_max_abs: f32,
    leaves: &mut [ShardLeaf],
    owner: &mut [u32],
    min_leaf: usize,
    max_leaf: usize,
    rounds: u8,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    let num_leaves = leaves.len();
    if rounds == 0 || num_leaves < 2 {
        return Ok(());
    }
    let dim = kernel.dimension();
    let mut total_records = 0_usize;
    let mut counts = Vec::with_capacity(num_leaves);
    let mut flat_centers = Vec::with_capacity(num_leaves.saturating_mul(dim));
    for (l, leaf) in leaves.iter().enumerate() {
        counts.push(leaf.members.len());
        total_records += leaf.members.len();
        flat_centers.extend_from_slice(leaf.centroid.components());
        for &row_idx in &leaf.members {
            owner[row_idx] = l as u32;
        }
    }
    if total_records == 0 {
        return Ok(());
    }

    let mut prev_dirty = vec![true; num_leaves];
    let mut dirty = vec![false; num_leaves];
    let mut dirty_slot = vec![usize::MAX; num_leaves];
    let mut blocked: Vec<BlockedMove> = Vec::new();
    let mut active_leaves: Vec<usize> = Vec::with_capacity(num_leaves);

    for round in 0..rounds {
        check()?;
        let use_f32 =
            clustering::safe_for_f32_pair(kernel, rows_max_abs, max_abs_finite(&flat_centers));
        let neighbors =
            compute_intra_shard_neighbors(kernel, &flat_centers, use_f32, parallelism, check)?;

        active_leaves.clear();
        if round == 0 {
            active_leaves.extend(0..num_leaves);
        } else {
            for src in 0..num_leaves {
                if prev_dirty[src] || neighbors.any_dirty(src, &prev_dirty) {
                    active_leaves.push(src);
                }
            }
        }
        if active_leaves.is_empty() {
            break;
        }

        let score_chunk = |chunk: &[usize]| -> Result<Vec<LocalMove>> {
            let mut local_moves = Vec::new();
            let mut nbr_buf = Vec::new();
            let mut packed = Vec::new();
            for &src in chunk {
                check()?;
                score_leaf_members(
                    kernel,
                    rows,
                    &flat_centers,
                    src,
                    &leaves[src].members,
                    &neighbors,
                    use_f32,
                    &mut nbr_buf,
                    &mut packed,
                    &mut local_moves,
                );
            }
            Ok(local_moves)
        };
        let mut moves: Vec<LocalMove> = if parallelism > 1 && active_leaves.len() >= 4 {
            parallel_chunks(&active_leaves, parallelism, |_, chunk| score_chunk(chunk))?.concat()
        } else {
            score_chunk(&active_leaves)?
        };
        drop(neighbors);

        if moves.is_empty() {
            break;
        }

        moves.sort_unstable_by(|a, b| {
            b.g1.total_cmp(&a.g1).then_with(|| {
                rows.rows[a.row_idx as usize]
                    .id
                    .cmp(&rows.rows[b.row_idx as usize].id)
            })
        });

        dirty.fill(false);
        blocked.clear();
        let mut total_moved = 0_usize;

        // Pass 1: capacity-safe greedy moves (try `d1`, fall back to `d2`).
        for m in moves {
            let src = m.src as usize;
            let d1 = m.d1 as usize;
            if counts[src] > min_leaf && counts[d1] < max_leaf {
                counts[src] -= 1;
                counts[d1] += 1;
                owner[m.row_idx as usize] = m.d1;
                dirty[src] = true;
                dirty[d1] = true;
                total_moved += 1;
                continue;
            }
            if m.d2 != u32::MAX {
                let d2 = m.d2 as usize;
                if counts[src] > min_leaf && counts[d2] < max_leaf {
                    counts[src] -= 1;
                    counts[d2] += 1;
                    owner[m.row_idx as usize] = m.d2;
                    dirty[src] = true;
                    dirty[d2] = true;
                    total_moved += 1;
                    continue;
                }
            }
            let (pair_lo, pair_hi, forward) = if m.src < m.d1 {
                (m.src, m.d1, true)
            } else {
                (m.d1, m.src, false)
            };
            blocked.push(BlockedMove {
                gain: m.g1,
                pair_lo,
                pair_hi,
                row_idx: m.row_idx,
                forward,
            });
        }

        // Pass 2: capacity-neutral 2-way mutual swaps `u <-> v` with `g_a + g_b > 0`.
        if blocked.len() >= 2 {
            blocked.sort_unstable_by(|a, b| {
                a.pair_lo
                    .cmp(&b.pair_lo)
                    .then_with(|| a.pair_hi.cmp(&b.pair_hi))
                    .then_with(|| a.forward.cmp(&b.forward))
                    .then_with(|| b.gain.total_cmp(&a.gain))
                    .then_with(|| {
                        rows.rows[a.row_idx as usize]
                            .id
                            .cmp(&rows.rows[b.row_idx as usize].id)
                    })
            });
            let mut pos = 0_usize;
            while pos < blocked.len() {
                let lo = blocked[pos].pair_lo;
                let hi = blocked[pos].pair_hi;
                let mut end = pos + 1;
                while end < blocked.len()
                    && blocked[end].pair_lo == lo
                    && blocked[end].pair_hi == hi
                {
                    end += 1;
                }
                let group = &blocked[pos..end];
                let split = group.partition_point(|b| !b.forward);
                let (hi_to_lo, lo_to_hi) = group.split_at(split);
                for (a, b) in hi_to_lo.iter().zip(lo_to_hi.iter()) {
                    if a.gain + b.gain > 0.0 {
                        owner[a.row_idx as usize] = lo;
                        owner[b.row_idx as usize] = hi;
                        dirty[lo as usize] = true;
                        dirty[hi as usize] = true;
                        total_moved += 2;
                    }
                }
                pos = end;
            }
        }

        if total_moved == 0 {
            break;
        }

        // Rebuild only dirty leaves from in-place `owner[row_idx]` and recompute `f64` centroids.
        let mut dirty_leaves = Vec::new();
        for (l, &is_dirty) in dirty.iter().enumerate() {
            if is_dirty {
                dirty_slot[l] = dirty_leaves.len();
                dirty_leaves.push(l);
            }
        }
        let mut next_members: Vec<Vec<usize>> = dirty_leaves
            .iter()
            .map(|&l| Vec::with_capacity(counts[l]))
            .collect();
        for &l in &dirty_leaves {
            for &row_idx in &leaves[l].members {
                let dst = owner[row_idx] as usize;
                next_members[dirty_slot[dst]].push(row_idx);
            }
        }
        for (idx, (&l, mut members)) in dirty_leaves.iter().zip(next_members).enumerate() {
            if idx.is_multiple_of(32) {
                check()?;
            }
            debug_assert_eq!(members.len(), counts[l]);
            members.sort_unstable_by(|&a, &b| rows.rows[a].id.cmp(&rows.rows[b].id));
            let centroid = compute_leaf_centroid(kernel, rows, &members)?;
            flat_centers[l * dim..(l + 1) * dim].copy_from_slice(centroid.components());
            leaves[l].centroid = centroid;
            leaves[l].members = members;
        }
        std::mem::swap(&mut prev_dirty, &mut dirty);

        if total_moved.saturating_mul(1_000) < total_records {
            break;
        }
    }

    debug_assert_eq!(
        leaves.iter().map(|l| l.members.len()).sum::<usize>(),
        total_records
    );
    Ok(())
}

/// Summary of one unique Tree Key across all final leaves of a Bulk Build.
#[derive(Clone)]
pub(crate) struct TreePlanEntry {
    pub tree_key: TreeKey,
    pub total_leaves: u64,
}

/// Global leaf PartitionKey assignment for one shard's leaves.
#[derive(Clone, Copy)]
pub(crate) struct AssignedLeafKey {
    pub tree_id: u32,
    pub partition_key: PartitionKey,
    pub is_single_leaf_root: bool,
}

/// Finalized leaf-key assignment and per-tree leaf totals across all Coarse Shards.
#[derive(Clone)]
pub(crate) struct LeafPlan {
    pub scatter_records: u64,
    pub assigned: Vec<Vec<AssignedLeafKey>>,
    pub trees: Vec<TreePlanEntry>,
}

impl LeafPlan {
    /// Returns the `tree_id` of `tree_key`, if any leaf belongs to it.
    pub(crate) fn tree_id(&self, tree_key: &TreeKey) -> Option<u32> {
        self.trees
            .binary_search_by(|t| t.tree_key.as_bytes().cmp(tree_key.as_bytes()))
            .ok()
            .and_then(|idx| u32::try_from(idx).ok())
    }
}

/// Encoded Record-group KV batch together with its location membership `LtHash` digest.
pub(crate) type EncodedLocationBatch = (Vec<(Bytes, Bytes)>, LtHash);

/// One planned internal partition node with its exact advisory `parent_hint`.
pub(crate) struct InternalNodePlan {
    pub partition: PartitionKey,
    pub level: u32,
    pub parent_hint: Option<PartitionKey>,
    pub centroid: TrainedCentroid,
    pub children: Vec<(PartitionKey, TrainedCentroid)>,
}

type EncodedNodeBatch = (Vec<(Bytes, Bytes)>, LtHash, LtHash);

/// Assigns deterministic per-tree PartitionKeys across per-shard `TreeKey` iterators (`1` if
/// single-leaf root, else `2 ..= 1 + total_leaves` per tree, in shard order). `trees` is
/// sorted by Tree Key bytes and indexed by `AssignedLeafKey::tree_id`.
pub(crate) fn assign_leaf_partition_keys<'a, S, I>(
    shards: &'a [S],
    leaves_of: impl Fn(&'a S) -> I,
) -> Result<(Vec<Vec<AssignedLeafKey>>, Vec<TreePlanEntry>)>
where
    I: IntoIterator<Item = &'a TreeKey>,
{
    let mut tree_leaf_totals: BTreeMap<&'a [u8], (&'a TreeKey, u64)> = BTreeMap::new();
    for shard in shards {
        for tk in leaves_of(shard) {
            let entry = tree_leaf_totals
                .entry(tk.as_bytes())
                .or_insert_with(|| (tk, 0));
            entry.1 = entry
                .1
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
    }

    let mut trees = Vec::with_capacity(tree_leaf_totals.len());
    let mut tree_state: BTreeMap<&'a [u8], (u32, u64, u64)> = BTreeMap::new();
    for (idx, (raw, (tk, total))) in tree_leaf_totals.into_iter().enumerate() {
        let tree_id = u32::try_from(idx).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let cursor = if total == 1 { 1 } else { 2 };
        trees.push(TreePlanEntry {
            tree_key: tk.clone(),
            total_leaves: total,
        });
        tree_state.insert(raw, (tree_id, total, cursor));
    }

    let mut assigned = Vec::with_capacity(shards.len());
    for shard in shards {
        let mut shard_keys = Vec::new();
        for tk in leaves_of(shard) {
            let (tree_id, total, cursor) = tree_state.get_mut(tk.as_bytes()).expect("tree cursor");
            let pk = PartitionKey::new(*cursor)?;
            *cursor = cursor
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            shard_keys.push(AssignedLeafKey {
                tree_id: *tree_id,
                partition_key: pk,
                is_single_leaf_root: *total == 1,
            });
        }
        assigned.push(shard_keys);
    }
    Ok((assigned, trees))
}

/// Encoded outputs from one Coarse Shard's final leaves.
pub(crate) struct EncodedLeafShard {
    pub records: u64,
    pub kvs: Vec<(Bytes, Bytes)>,
    pub membership_lthash: LtHash,
    pub edge_def_lthash: LtHash,
}

/// Encodes all Leaf Partitions of one Coarse Shard into canonical KV bytes, expanding
/// `PartitionSynopsis` inline and computing homomorphic membership and centroid digests. Steady-state Bulk Build leaves do not persist `LogicalKey::Centroid`.
pub(crate) fn encode_leaf_shard(
    manifest: &IndexManifest,
    shard: &ShardState,
    assigned: &[AssignedLeafKey],
    parent_hints: &[Option<PartitionKey>],
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedLeafShard> {
    if shard.leaves.len() != assigned.len() || assigned.len() != parent_hints.len() {
        return Err(corrupt());
    }
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let has_synopsis = manifest.has_synopsis();
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut records = 0_u64;
    let mut acc = KvAccumulator::default();
    let mut membership_lthash = LtHash::ZERO;
    let mut edge_def_lthash = LtHash::ZERO;

    for ((leaf, &ak), &parent_hint) in shard.leaves.iter().zip(assigned).zip(parent_hints) {
        check()?;
        let (pk, tk) = (ak.partition_key, &leaf.tree_key);
        let count =
            u32::try_from(leaf.members.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        records += u64::from(count);

        let mut synopsis = has_synopsis.then(|| PartitionSynopsis::empty(manifest));
        // The leaf's routing model; every Leaf Entry code is relative to its quantized code.
        let routing = leaf.centroid.quantize()?;
        let center = routing.code().clone();
        let mut leaf_entry_kvs = Vec::with_capacity(leaf.members.len());
        for &row_idx in &leaf.members {
            let row = &shard.rows.rows[row_idx];
            let leaf_fields = if has_leaf_fields {
                source::decode_leaf_row_fields(manifest, row.fields.clone())?
            } else if row.fields.is_empty() {
                Box::<[Value]>::default()
            } else {
                return Err(corrupt());
            };
            if let Some(syn) = synopsis.as_mut() {
                syn.expand_validated(manifest, &leaf_fields);
            }
            let rabitq = ValidatedRaBitQ::encode(shard.rows.vector(row_idx), &center)?;
            let rabitq_len = rabitq.as_bytes().len();
            let kv = encode_kv(
                codec,
                hard_limits,
                LogicalKey::LeafEntry {
                    index: index_id,
                    tree_key: tk.clone(),
                    partition: pk,
                    id: row.id.clone(),
                },
                PersistentValue::LeafEntry(LeafEntry::new_validated(leaf_fields, rabitq)),
            )?;
            let fields_bytes = LeafEntry::encoded_fields_slice(&kv.1, rabitq_len)?;
            membership_lthash.add_assign(LtHash::from_membership(
                tk.as_bytes(),
                pk,
                &row.id,
                fields_bytes,
            ));
            leaf_entry_kvs.push(kv);
        }

        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::Header {
                index: index_id,
                tree_key: tk.clone(),
                partition: pk,
            },
            PersistentValue::PartitionHeader(StoredHeader::Leaf(LeafHeader::new(
                parent_hint,
                PartitionTransition::Ready,
            )?)),
        )?;
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::LeafCounter {
                index: index_id,
                tree_key: tk.clone(),
                partition: pk,
            },
            PersistentValue::LeafCounter(LeafCounter::new(u64::from(count), 1)),
        )?;
        if let Some(synopsis) = synopsis {
            acc.push_encoded(
                codec,
                hard_limits,
                LogicalKey::Synopsis {
                    index: index_id,
                    tree_key: tk.clone(),
                    partition: pk,
                },
                PersistentValue::PartitionSynopsis(synopsis),
            )?;
        }
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::LeafCenter {
                index: index_id,
                tree_key: tk.clone(),
                partition: pk,
            },
            PersistentValue::LeafCenter(LeafCenterValue::new(center)),
        )?;

        if !ak.is_single_leaf_root {
            // Preserve exact 512-bit tree-closure (`edge_def_lthash == edge_ref_lthash`)
            // without persisting steady-state `LogicalKey::Centroid`.
            let encoded_centroid = codec.encode(&PersistentValue::PartitionCentroid(routing))?;
            edge_def_lthash.add_assign(LtHash::from_edge(
                tk.as_bytes(),
                pk,
                PartitionCentroid::encoded_payload_slice(&encoded_centroid)?,
            ));
        }

        for kv in leaf_entry_kvs {
            acc.push(kv);
        }
    }

    // Leaves are emitted in ascending `(tree_key, partition_key)` order, each leaf's subkinds
    // follow `Header < LeafCounter < Synopsis < LeafCenter < LeafEntry` key order, and
    // `leaf.members` is strictly sorted by Record ID.
    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(EncodedLeafShard {
        records,
        kvs: acc.kvs,
        membership_lthash,
        edge_def_lthash,
    })
}

/// Encodes all `Record`, `Payload`, and `RecordLocation` entries in one disjoint Record-ID
/// bucket in strict ascending `[index, 0x01, escaped_id, subkind]` key order.
///
/// `id_refs` (already checked by [`verify_id_bucket`]) and `locations` must both be sorted by
/// Record ID and pair up one-to-one; any mismatch or non-ascending ID is `Corruption`.
pub(crate) fn encode_record_group_bucket(
    manifest: &IndexManifest,
    seg_reader: &mut SegmentFileReader,
    id_refs: Vec<IdFrameEntry>,
    locations: Vec<(Bytes, TreeKey, PartitionKey)>,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedLocationBatch> {
    if id_refs.len() != locations.len()
        || id_refs.windows(2).any(|w| w[0].0 >= w[1].0)
        || id_refs
            .iter()
            .zip(&locations)
            .any(|((id_a, _), (id_b, _, _))| id_a != id_b)
    {
        return Err(corrupt());
    }

    let n = locations.len();
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut location_lthash = LtHash::ZERO;

    let mut read_order: Vec<(usize, SourceFrameRef)> = id_refs
        .into_iter()
        .enumerate()
        .map(|(rank, (_, fref))| (rank, fref))
        .collect();
    read_order.sort_unstable_by(|a, b| {
        a.1.seg_idx
            .cmp(&b.1.seg_idx)
            .then_with(|| a.1.frame_offset.cmp(&b.1.frame_offset))
    });

    let mut rec_slots: Vec<Option<(Bytes, Option<Bytes>)>> = vec![None; n];
    for (idx, (rank, fref)) in read_order.into_iter().enumerate() {
        if idx.is_multiple_of(512) {
            check()?;
        }
        let raw = seg_reader.read_frame(fref.seg_idx, fref.frame_offset, fref.body_len)?;
        let (actual_id, actual_tk, fields_bytes, rec_val, pay_val) =
            source::split_serving_bytes(manifest, raw)?;
        let (expected_id, expected_tk, leaf_pk) = &locations[rank];
        if actual_id != *expected_id || &actual_tk != expected_tk {
            return Err(corrupt());
        }
        location_lthash.add_assign(LtHash::from_membership(
            expected_tk.as_bytes(),
            *leaf_pk,
            expected_id,
            &fields_bytes,
        ));
        rec_slots[rank] = Some((rec_val, pay_val));
    }

    let mut acc = KvAccumulator {
        kvs: Vec::with_capacity(n * 3),
    };
    for (rank, (id, tree_key, leaf)) in locations.into_iter().enumerate() {
        if rank.is_multiple_of(512) {
            check()?;
        }
        let (rec_val, pay_val) = rec_slots[rank].take().ok_or_else(corrupt)?;
        acc.push_raw_checked(hard_limits, keys::record_key(index_id, &id)?, rec_val)?;
        acc.push_encoded(
            codec,
            hard_limits,
            LogicalKey::Location {
                index: index_id,
                id: id.clone(),
            },
            PersistentValue::RecordLocation(RecordLocation::new(tree_key, leaf)),
        )?;
        if let Some(pay_bytes) = pay_val {
            acc.push_raw_checked(hard_limits, keys::payload_key(index_id, &id)?, pay_bytes)?;
        }
    }
    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok((acc.kvs, location_lthash))
}

/// Encoded upper-tree output (`TreeManifest` + internal partitions + local HNSW graphs).
pub(crate) struct EncodedUpperTree {
    pub partitions: u64,
    pub kvs: Vec<(Bytes, Bytes)>,
    pub edge_def_lthash: LtHash,
    pub edge_ref_lthash: LtHash,
}

/// Planned upper-tree `TreeManifest` KV, bottom-up internal partitions sorted
/// by `PartitionKey`, and optional per-leaf parent map for 3+-level trees.
pub(crate) struct UpperTreePlan {
    pub tree_manifest_kv: (Bytes, Bytes),
    pub internal_nodes: Vec<InternalNodePlan>,
    /// For 3+-level trees (`total_leaves > max_internal`), exact parent
    /// `PartitionKey` raw value for each leaf `2..=1+total_leaves` indexed by
    /// `(leaf_pk.get() - 2) as usize`. Empty for 1-level and 2-level trees.
    pub leaf_parents: Vec<u64>,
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

/// Encodes one Tree Manifest whose largest allocated Partition Key is `high_water`.
fn encode_tree_manifest_kv(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    hard_limits: HardLimits,
    high_water: u64,
) -> Result<(Bytes, Bytes)> {
    encode_kv(
        ValueCodec::for_index(manifest),
        hard_limits,
        LogicalKey::TreeManifest {
            index: manifest.logical_index_id(),
            tree_key: tree_key.clone(),
        },
        PersistentValue::TreeManifest(TreeManifest::new(PartitionKey::new(high_water)?)),
    )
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
            return Err(corrupt());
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
                partition: PartitionKey::ROOT,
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

/// Sets every non-root node's exact `parent_hint`, sorts `nodes` by Partition Key, and
/// returns the parent of each child of the lowest planned level.
fn link_parents(nodes: &mut [InternalNodePlan]) -> Result<HashMap<PartitionKey, PartitionKey>> {
    let mut parents: HashMap<PartitionKey, PartitionKey> = HashMap::new();
    for node in nodes.iter() {
        for &(child_pk, _) in &node.children {
            parents.insert(child_pk, node.partition);
        }
    }
    for node in nodes.iter_mut() {
        if node.partition != PartitionKey::ROOT {
            node.parent_hint = Some(*parents.get(&node.partition).ok_or_else(corrupt)?);
        }
    }
    nodes.sort_unstable_by_key(|node| node.partition);
    let first_level = nodes.iter().map(|n| n.level).min().ok_or_else(corrupt)?;
    parents.retain(|_, parent| {
        nodes
            .binary_search_by_key(parent, |n| n.partition)
            .is_ok_and(|i| nodes[i].level == first_level)
    });
    Ok(parents)
}

/// Plans internal levels (`level >= 2`) over all of one tree's leaves held in memory and
/// encodes its `TreeManifest`.
#[expect(
    clippy::too_many_arguments,
    reason = "upper-tree planner binds manifest, kernel, tree key, leaf count or high water, children, capacity parameters, limits, and cancellation"
)]
pub(crate) fn plan_upper_tree_with_parallelism(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    total_leaves: u64,
    children: Vec<(PartitionKey, TrainedCentroid)>,
    params: UpperTreeParams,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<UpperTreePlan> {
    check()?;
    if total_leaves == 1 {
        return Ok(UpperTreePlan {
            tree_manifest_kv: encode_tree_manifest_kv(manifest, tree_key, hard_limits, 1)?,
            internal_nodes: Vec::new(),
            leaf_parents: Vec::new(),
        });
    }
    let mut high_water = 1 + total_leaves;
    let mut internal_nodes = plan_levels(kernel, params, children, 2, &mut high_water, check)?;
    let leaf_parent_map = link_parents(&mut internal_nodes)?;
    // Two-level trees need no map: every leaf's parent is the root.
    let leaf_parents = if total_leaves as usize > params.max_internal {
        leaf_parent_vec(total_leaves, &leaf_parent_map)?
    } else {
        Vec::new()
    };
    Ok(UpperTreePlan {
        tree_manifest_kv: encode_tree_manifest_kv(manifest, tree_key, hard_limits, high_water)?,
        internal_nodes,
        leaf_parents,
    })
}

/// Dense per-leaf parent array indexed by `leaf_pk - 2` for leaves `2..=1 + total_leaves`.
fn leaf_parent_vec(
    total_leaves: u64,
    parents: &HashMap<PartitionKey, PartitionKey>,
) -> Result<Vec<u64>> {
    let mut out = vec![0_u64; usize::try_from(total_leaves).map_err(|_| corrupt())?];
    for (leaf, parent) in parents {
        let slot = usize::try_from(leaf.get().checked_sub(2).ok_or_else(corrupt)?)
            .map_err(|_| corrupt())?;
        *out.get_mut(slot).ok_or_else(corrupt)? = parent.get();
    }
    if out.contains(&0) {
        return Err(corrupt());
    }
    Ok(out)
}

/// One level-2 node of a shard-grouped upper tree, kept without its children's centroids
/// until it is encoded.
pub(crate) struct Level2Node {
    pub partition: PartitionKey,
    pub centroid: TrainedCentroid,
    pub children: Vec<PartitionKey>,
}

/// Plans the level-2 nodes over one shard group's leaves, allocating their Partition Keys
/// after `*high_water`.
pub(crate) fn plan_level2_group(
    kernel: &VectorKernel,
    params: UpperTreeParams,
    mut leaves: Vec<(PartitionKey, TrainedCentroid)>,
    high_water: &mut u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Level2Node>> {
    leaves.sort_unstable_by_key(|(pk, _)| *pk);
    Ok(group_level(kernel, params, leaves, 2, high_water, check)?
        .into_iter()
        .map(|node| Level2Node {
            partition: node.partition,
            centroid: node.centroid,
            children: node.children.into_iter().map(|(pk, _)| pk).collect(),
        })
        .collect())
}

/// Levels `>= 3` of a shard-grouped upper tree planned over its level-2 node centroids.
pub(crate) struct GroupedUpperPlan {
    pub tree_manifest_kv: (Bytes, Bytes),
    /// Nodes of levels `>= 3` sorted by Partition Key, with exact `parent_hint`s.
    pub upper_nodes: Vec<InternalNodePlan>,
    /// Exact parent of every level-2 node.
    pub level2_parents: HashMap<PartitionKey, PartitionKey>,
}

/// Plans the levels above a shard-grouped tree's level-2 nodes and encodes its `TreeManifest`.
#[expect(
    clippy::too_many_arguments,
    reason = "upper-tree planner binds manifest, kernel, tree key, leaf count or high water, children, capacity parameters, limits, and cancellation"
)]
pub(crate) fn plan_grouped_upper_levels(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    level2: Vec<(PartitionKey, TrainedCentroid)>,
    mut high_water: u64,
    params: UpperTreeParams,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<GroupedUpperPlan> {
    let level2_count = level2.len();
    let mut upper_nodes = plan_levels(kernel, params, level2, 3, &mut high_water, check)?;
    let level2_parents = link_parents(&mut upper_nodes)?;
    if level2_parents.len() != level2_count {
        return Err(corrupt());
    }
    Ok(GroupedUpperPlan {
        tree_manifest_kv: encode_tree_manifest_kv(manifest, tree_key, hard_limits, high_water)?,
        upper_nodes,
        level2_parents,
    })
}

/// One Coarse Shard of a heavy tree, clustered by its coarse center to form shard groups.
#[derive(Clone, Copy)]
struct ShardCenterItem<'a> {
    shard: u32,
    center: &'a [f32],
}

impl PartitionItem for ShardCenterItem<'_> {
    fn sample_key(&self) -> Bytes {
        Bytes::copy_from_slice(&self.shard.to_be_bytes())
    }

    fn vec(&self) -> &[f32] {
        self.center
    }

    fn cmp_tie(&self, other: &Self) -> Ordering {
        self.shard.cmp(&other.shard)
    }
}

/// Partitions a heavy tree's Coarse Shards into spatially coherent groups of at most
/// `max_shards` shards by recursive balanced K-means over their coarse centers, so each
/// group's leaves can form level-2 nodes within a bounded memory budget.
pub(crate) fn group_tree_shards(
    kernel: &VectorKernel,
    sample_items: usize,
    shards: &[(u32, &[f32])],
    max_shards: usize,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<Vec<u32>>> {
    let mut tagged: Vec<(usize, ShardCenterItem<'_>)> = shards
        .iter()
        .map(|&(shard, center)| (0, ShardCenterItem { shard, center }))
        .collect();
    partition_recursively(
        kernel,
        sample_items,
        1,
        max_shards.max(1),
        parallelism,
        &mut tagged,
        &|group| Ok(group.iter().map(|(_, item)| item.shard).collect()),
        check,
    )
}

/// Encodes a slice of planned internal partitions and builds their partition-local HNSW graphs.
#[expect(
    clippy::too_many_arguments,
    reason = "internal node encoder binds manifest, kernel, tree key, planned nodes, graph budget, limits, parallelism, and cancellation"
)]
pub(crate) fn encode_upper_tree_nodes(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    internal_nodes: &[InternalNodePlan],
    graph_budget: &GraphMemoryBudget,
    hard_limits: HardLimits,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedUpperTree> {
    check()?;
    if internal_nodes.is_empty() {
        return Ok(EncodedUpperTree {
            partitions: 0,
            kvs: Vec::new(),
            edge_def_lthash: LtHash::ZERO,
            edge_ref_lthash: LtHash::ZERO,
        });
    }
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let workers = parallelism.max(1).min(internal_nodes.len());

    let node_results: Vec<EncodedNodeBatch> =
        parallel_chunks(internal_nodes, workers, |_, chunk| {
            let mut acc = KvAccumulator::default();
            let mut def_lt = LtHash::ZERO;
            let mut ref_lt = LtHash::ZERO;

            for node in chunk {
                check()?;
                let pk = node.partition;
                let node_level = node.level;
                let count = u32::try_from(node.children.len())
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
                let children = node
                    .children
                    .iter()
                    .map(|(child_pk, child_centroid)| Ok((*child_pk, child_centroid.quantize()?)))
                    .collect::<Result<Vec<_>>>()?;
                let graph = manifest
                    .config()
                    .local_graph()
                    .filter(|_| eligible_for_persisted_graph(node_level, count));
                // A graph node's SoA body already folds the children's digest; other nodes
                // fold it directly.
                let body = graph
                    .map(|_| {
                        InternalBody::try_from_centroids(
                            &children,
                            manifest.config().dimension(),
                            check,
                        )
                    })
                    .transpose()?;
                let child_digest = match &body {
                    Some(body) => body.child_digest(),
                    None => child_entries_digest_u128(
                        children.iter().map(|(child_pk, model)| (*child_pk, model)),
                    )
                    .to_be_bytes(),
                };
                let has_graph = graph.is_some();
                let (graph_epoch, graph_edits) = if has_graph {
                    (1_u64, u64::from(count))
                } else {
                    (0_u64, 0_u64)
                };
                let header = PartitionHeader::new_internal(
                    node_level,
                    count,
                    1,
                    node.parent_hint,
                    PartitionTransition::Ready,
                    u64::from(count),
                    graph_epoch,
                    graph_edits,
                    child_digest,
                )?;
                acc.push_encoded(
                    codec,
                    hard_limits,
                    LogicalKey::Header {
                        index: index_id,
                        tree_key: tree_key.clone(),
                        partition: pk,
                    },
                    PersistentValue::PartitionHeader(StoredHeader::Internal(header)),
                )?;
                if pk != PartitionKey::ROOT {
                    // Preserve exact 512-bit tree-closure (`edge_def_lthash == edge_ref_lthash`)
                    // without persisting steady-state `LogicalKey::Centroid`.
                    let encoded_centroid = codec.encode(&PersistentValue::PartitionCentroid(
                        node.centroid.quantize()?,
                    ))?;
                    def_lt.add_assign(LtHash::from_edge(
                        tree_key.as_bytes(),
                        pk,
                        PartitionCentroid::encoded_payload_slice(&encoded_centroid)?,
                    ));
                }

                for (child_pk, child_centroid) in children {
                    let ce_kv = encode_kv(
                        codec,
                        hard_limits,
                        LogicalKey::ChildEntry {
                            index: index_id,
                            tree_key: tree_key.clone(),
                            partition: pk,
                            child: child_pk,
                        },
                        PersistentValue::ChildEntry(ChildEntry::from_centroid(child_centroid)),
                    )?;
                    ref_lt.add_assign(LtHash::from_edge(
                        tree_key.as_bytes(),
                        child_pk,
                        ChildEntry::encoded_centroid_slice(
                            &ce_kv.1,
                            manifest.config().dimension(),
                        )?,
                    ));
                    acc.push(ce_kv);
                }

                if let (Some(local_graph), Some(body)) = (graph, body) {
                    build_internal_graph(
                        manifest,
                        kernel,
                        local_graph,
                        tree_key,
                        pk,
                        header,
                        &body,
                        graph_budget,
                        hard_limits,
                        check,
                        |gkv| acc.push(gkv),
                    )?;
                }
            }
            Ok((acc.kvs, def_lt, ref_lt))
        })?;

    let mut edge_def_lthash = LtHash::ZERO;
    let mut edge_ref_lthash = LtHash::ZERO;
    let mut kvs = Vec::new();

    for (part_kvs, def_lt, ref_lt) in node_results {
        edge_def_lthash.add_assign(def_lt);
        edge_ref_lthash.add_assign(ref_lt);
        kvs.extend(part_kvs);
    }
    // `internal_nodes` is strictly ascending by `PartitionKey`, `parallel_chunks` preserves
    // chunk order, and within each node subkinds follow
    // `Header(0) < ChildEntry(5, child ASC) < GraphDescriptor(6) < GraphChunk(7, chunk ASC)`.
    debug_assert!(kvs.windows(2).all(|w| w[0].0 < w[1].0));

    Ok(EncodedUpperTree {
        partitions: internal_nodes.len() as u64,
        kvs,
        edge_def_lthash,
        edge_ref_lthash,
    })
}

/// Ordered serving KV output buffer with hard-limit-checked push helpers.
#[derive(Default)]
struct KvAccumulator {
    kvs: Vec<(Bytes, Bytes)>,
}

impl KvAccumulator {
    fn push(&mut self, kv: (Bytes, Bytes)) {
        self.kvs.push(kv);
    }

    fn push_raw_checked(&mut self, limits: HardLimits, key: Vec<u8>, val: Bytes) -> Result<()> {
        if key.len() > limits.max_key_bytes || val.len() > limits.max_value_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        self.push((Bytes::from(key), val));
        Ok(())
    }

    fn push_encoded(
        &mut self,
        codec: ValueCodec<'_>,
        limits: HardLimits,
        key: LogicalKey,
        value: PersistentValue,
    ) -> Result<()> {
        self.push(encode_kv(codec, limits, key, value)?);
        Ok(())
    }
}

pub(crate) fn encode_kv(
    codec: ValueCodec<'_>,
    limits: HardLimits,
    key: LogicalKey,
    value: PersistentValue,
) -> Result<(Bytes, Bytes)> {
    let k = keys::encode_key(&key)?;
    let v = codec.encode_for_key(&key, &value)?;
    if k.len() > limits.max_key_bytes || v.len() > limits.max_value_bytes {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    Ok((Bytes::from(k), Bytes::from(v)))
}

// ============================================================================
// Checksummed Disk Containers & Shared StageStore Byte/Slice Codecs
// ============================================================================

/// Big-endian encoder for ephemeral Bulk Build scratch files.
pub(crate) struct ScratchWriter {
    buf: Vec<u8>,
}

impl ScratchWriter {
    pub(crate) fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn len_u32(&mut self, len: usize) -> Result<u32> {
        let len = u32::try_from(len).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.u32(len);
        Ok(len)
    }

    pub(crate) fn sized(&mut self, bytes: &[u8]) -> Result<()> {
        self.len_u32(bytes.len())?;
        self.raw(bytes);
        Ok(())
    }

    pub(crate) fn f32s(&mut self, values: &[f32]) -> Result<()> {
        for &v in values {
            if !v.is_finite() {
                return Err(corrupt());
            }
            let bits = if v == 0.0 { 0_u32 } else { v.to_bits() };
            self.u32(bits);
        }
        Ok(())
    }

    pub(crate) fn canonical_f64(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(corrupt());
        }
        let bits = if value == 0.0 { 0_u64 } else { value.to_bits() };
        self.u64(bits);
        Ok(())
    }

    fn compact_row(&mut self, has_leaf_fields: bool, row: &CompactMeta, vec: &[f32]) -> Result<()> {
        if has_leaf_fields == row.fields.is_empty() {
            return Err(corrupt());
        }
        self.sized(row.tree_key.as_bytes())?;
        self.sized(&row.id)?;
        self.sized(&row.fields)?;
        self.f32s(vec)
    }

    fn id_frame_ref(&mut self, id: &Bytes, fref: SourceFrameRef) -> Result<()> {
        self.sized(id)?;
        self.u32(fref.seg_idx);
        self.u64(fref.frame_offset);
        self.u32(fref.body_len);
        Ok(())
    }

    fn centroid(&mut self, dim: usize, centroid: &TrainedCentroid) -> Result<()> {
        if centroid.components().len() != dim {
            return Err(corrupt());
        }
        self.f32s(centroid.components())?;
        self.canonical_f64(centroid.dispersion())
    }
}

/// Zero-copy big-endian cursor over verified scratch buffers.
pub(crate) struct ScratchCursor<'a> {
    buf: &'a [u8],
}

impl<'a> ScratchCursor<'a> {
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub(crate) fn check_min_items(&self, count: usize, min_item_bytes: usize) -> Result<()> {
        if (count as u64).saturating_mul(min_item_bytes as u64) > (self.buf.len() as u64) {
            return Err(corrupt());
        }
        Ok(())
    }

    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.buf.len() < len {
            return Err(corrupt());
        }
        let (head, tail) = self.buf.split_at(len);
        self.buf = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| corrupt())
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.array()?))
    }

    pub(crate) fn canonical_f64(&mut self) -> Result<f64> {
        let bits = self.u64()?;
        let val = f64::from_bits(bits);
        if !val.is_finite() || bits == (-0.0_f64).to_bits() {
            return Err(corrupt());
        }
        Ok(val)
    }

    pub(crate) fn bytes(&mut self, min_len: usize, max_len: usize) -> Result<Bytes> {
        let len = self.u32()? as usize;
        if len < min_len || len > max_len {
            return Err(corrupt());
        }
        Ok(Bytes::copy_from_slice(self.take(len)?))
    }

    pub(crate) fn tree_key(&mut self, tree_types: &[DataType]) -> Result<TreeKey> {
        TreeKey::from_encoded(tree_types, self.bytes(0, MAX_TREE_KEY_BYTES)?)
    }

    pub(crate) fn f32s_into(&mut self, dst: &mut [f32]) -> Result<()> {
        let raw = self.take(dst.len().checked_mul(4).ok_or_else(corrupt)?)?;
        for (slot, chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
            let bits = u32::from_be_bytes(*chunk);
            let val = f32::from_bits(bits);
            if !val.is_finite() || bits == 0x8000_0000 {
                return Err(corrupt());
            }
            *slot = val;
        }
        Ok(())
    }

    pub(crate) fn f32s(&mut self, dim: usize) -> Result<Box<[f32]>> {
        let mut dst = vec![0.0_f32; dim];
        self.f32s_into(&mut dst)?;
        Ok(dst.into_boxed_slice())
    }

    fn centroid(&mut self, dim: usize) -> Result<TrainedCentroid> {
        let components = self.f32s(dim)?;
        let dispersion = self.canonical_f64()?;
        TrainedCentroid::new(components, dispersion).map_err(|_| corrupt())
    }

    fn compact_row(
        &mut self,
        has_leaf_fields: bool,
        tree_types: &[DataType],
        vec_buf: &mut [f32],
    ) -> Result<(TreeKey, Bytes, Bytes)> {
        let tree_key = self.tree_key(tree_types)?;
        let id = self.bytes(1, MAX_RECORD_ID_BYTES)?;
        let fields = self.bytes(0, MAX_VALUE_BYTES)?;
        if has_leaf_fields == fields.is_empty() {
            return Err(corrupt());
        }
        self.f32s_into(vec_buf)?;
        Ok((tree_key, id, fields))
    }

    fn id_frame_ref(&mut self) -> Result<IdFrameEntry> {
        Ok((
            self.bytes(1, MAX_RECORD_ID_BYTES)?,
            SourceFrameRef {
                seg_idx: self.u32()?,
                frame_offset: self.u64()?,
                body_len: self.u32()?,
            },
        ))
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.buf.is_empty() {
            Ok(())
        } else {
            Err(corrupt())
        }
    }
}

/// Writes `body` followed by an 8-byte big-endian `xxh3_64` trailer.
pub(crate) fn write_checksummed_bytes(
    path: &Path,
    body: &[u8],
    quota: &ScratchQuota,
    check: &dyn Fn() -> Result<()>,
) -> Result<u64> {
    let checksum = xxh3_64(body);
    let total_len = (body.len() as u64)
        .checked_add(8)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    quota.write_exact(path, total_len, check, |w| {
        w.write_all(body).map_err(io_error)?;
        w.write_all(&checksum.to_be_bytes()).map_err(io_error)
    })
}

/// Reads an entire scratch file and verifies its trailing 8-byte `xxh3_64` trailer.
pub(crate) fn read_checksummed_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut raw = fs::read(path).map_err(io_error)?;
    if raw.len() < 8 {
        return Err(corrupt());
    }
    let body_len = raw.len() - 8;
    let expected = ScratchCursor::new(&raw[body_len..]).u64()?;
    if xxh3_64(&raw[..body_len]) != expected {
        return Err(corrupt());
    }
    raw.truncate(body_len);
    Ok(raw)
}

/// Writes `[count: u32][(offset: u64, len: u64, xxh3_64: u64, item_count: u64); count][bodies...]`.
pub(crate) fn write_indexed_slices(
    path: &Path,
    slices: &[Vec<u8>],
    item_counts: Option<&[u64]>,
    quota: &ScratchQuota,
    check: &dyn Fn() -> Result<()>,
) -> Result<u64> {
    if item_counts.is_some_and(|c| c.len() != slices.len()) {
        return Err(Error::invalid_argument());
    }
    let count = u32::try_from(slices.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let header_bytes = 4_u64
        .checked_add((slices.len() as u64).saturating_mul(INDEX_ENTRY_BYTES))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let body_bytes = slices
        .iter()
        .try_fold(0_u64, |acc, s| acc.checked_add(s.len() as u64))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let total_bytes = header_bytes
        .checked_add(body_bytes)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;

    quota.write_exact(path, total_bytes, check, |w| {
        w.write_all(&count.to_be_bytes()).map_err(io_error)?;
        let mut cursor = header_bytes;
        for (idx, slice) in slices.iter().enumerate() {
            let len = slice.len() as u64;
            let csum = if len == 0 { 0_u64 } else { xxh3_64(slice) };
            let items = item_counts.map_or(0, |c| c[idx]);
            for b in [
                cursor.to_be_bytes(),
                len.to_be_bytes(),
                csum.to_be_bytes(),
                items.to_be_bytes(),
            ] {
                w.write_all(&b).map_err(io_error)?;
            }
            cursor += len;
        }
        for slice in slices {
            if !slice.is_empty() {
                w.write_all(slice).map_err(io_error)?;
            }
        }
        Ok(())
    })
}

/// One parsed `(offset, len, xxh3_64, item_count)` index entry of an indexed scratch file.
struct IndexedSliceEntry {
    offset: u64,
    len: u64,
    checksum: u64,
    items: u64,
}

/// An open indexed scratch file whose slice count and index table fit inside the file.
struct IndexedFile {
    file: File,
    len: u64,
    count: usize,
}

impl IndexedFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(io_error)?;
        let len = file.metadata().map_err(io_error)?.len();
        if len < 4 {
            return Err(corrupt());
        }
        let mut count_b = [0_u8; 4];
        read_at_exact(&file, &mut count_b, 0)?;
        let count = u32::from_be_bytes(count_b) as usize;
        if count > MAX_TOTAL_SHARDS || Self::body_offset(count) > len {
            return Err(corrupt());
        }
        Ok(Self { file, len, count })
    }

    /// First byte after the index table; `count <= MAX_TOTAL_SHARDS` keeps this in range.
    fn body_offset(count: usize) -> u64 {
        4 + count as u64 * INDEX_ENTRY_BYTES
    }

    /// Parses index entries `first..first + n`, rejecting bodies outside the file.
    fn entries(&self, first: usize, n: usize) -> Result<Vec<IndexedSliceEntry>> {
        let mut table = vec![0_u8; n * INDEX_ENTRY_BYTES as usize];
        read_at_exact(&self.file, &mut table, Self::body_offset(first))?;
        let body_min_offset = Self::body_offset(self.count);
        let mut r = ScratchCursor::new(&table);
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let (offset, len, checksum, items) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?);
            if (len == 0 && checksum != 0)
                || (len > 0
                    && (offset < body_min_offset
                        || offset.checked_add(len).is_none_or(|end| end > self.len)))
            {
                return Err(corrupt());
            }
            entries.push(IndexedSliceEntry {
                offset,
                len,
                checksum,
                items,
            });
        }
        r.finish()?;
        Ok(entries)
    }
}

/// Bounded LRU of open indexed scratch files written by [`write_indexed_slices`].
///
/// All-to-all stages read one slice from each of many files per unit, so reopening a file
/// (`open`, `fstat`, count read) on every slice read dominates small-slice reads. The cache
/// keeps only the open `File` with its validated length and slice count: every read still
/// preads and validates its own 32-byte index entry and `xxh3_64`-verified body, so no
/// index table is held or reread. Scratch writers publish by rename, so a cached handle
/// always refers to one complete file version. Holders must [`forget`](Self::forget) a
/// path when reclaiming it so an unlinked file stops pinning disk space. At most
/// `capacity` files stay open; the least recently used is closed first.
pub(crate) struct IndexedFiles {
    capacity: usize,
    /// Open files with their last-use tick, plus the monotonic use counter.
    state: Mutex<(OpenIndexedFiles, u64)>,
}

/// Open indexed files keyed by path, each with its last-use tick.
type OpenIndexedFiles = HashMap<PathBuf, (Arc<IndexedFile>, u64)>;

impl IndexedFiles {
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            state: Mutex::new((HashMap::with_capacity(capacity), 0)),
        }
    }

    /// Reads and checksum-verifies slice `slice_idx` of `path`, reading only that slice's
    /// index entry and body.
    pub(crate) fn read_slice(&self, path: &Path, slice_idx: usize) -> Result<Option<Vec<u8>>> {
        let file = self.get_or_open(path)?;
        if slice_idx >= file.count {
            return Err(corrupt());
        }
        let entry = file.entries(slice_idx, 1)?.pop().ok_or_else(corrupt)?;
        if entry.len == 0 {
            return Ok(None);
        }
        let mut buf = vec![0_u8; usize::try_from(entry.len).map_err(|_| corrupt())?];
        read_at_exact(&file.file, &mut buf, entry.offset)?;
        if xxh3_64(&buf) != entry.checksum {
            return Err(corrupt());
        }
        Ok(Some(buf))
    }

    /// Closes the cached handle of `path`, if any.
    pub(crate) fn forget(&self, path: &Path) {
        lock_mutex(&self.state).0.remove(path);
    }

    fn get_or_open(&self, path: &Path) -> Result<Arc<IndexedFile>> {
        {
            let mut st = lock_mutex(&self.state);
            st.1 += 1;
            let tick = st.1;
            if let Some((file, last_use)) = st.0.get_mut(path) {
                *last_use = tick;
                return Ok(Arc::clone(file));
            }
        }
        // Open outside the lock so misses do not serialize readers on file-system I/O.
        let file = Arc::new(IndexedFile::open(path)?);
        let mut st = lock_mutex(&self.state);
        st.1 += 1;
        let tick = st.1;
        if let Some((existing, last_use)) = st.0.get_mut(path) {
            *last_use = tick;
            return Ok(Arc::clone(existing));
        }
        if st.0.len() >= self.capacity
            && let Some(lru) =
                st.0.iter()
                    .min_by_key(|(_, (_, last_use))| *last_use)
                    .map(|(p, _)| p.clone())
        {
            st.0.remove(&lru);
        }
        st.0.insert(path.to_path_buf(), (Arc::clone(&file), tick));
        Ok(file)
    }
}

/// Returns the per-slice item counts of an indexed scratch file with exactly
/// `expected_slices` slices, reading its whole index table once.
pub(crate) fn read_indexed_counts(path: &Path, expected_slices: usize) -> Result<Vec<u64>> {
    let file = IndexedFile::open(path)?;
    if file.count != expected_slices {
        return Err(corrupt());
    }
    file.entries(0, file.count)?
        .into_iter()
        .map(|e| {
            if (e.len == 0) != (e.items == 0) {
                Err(corrupt())
            } else {
                Ok(e.items)
            }
        })
        .collect()
}

fn encode_id_entries(items: &[IdFrameEntry]) -> Result<Vec<u8>> {
    let mut w = ScratchWriter::with_capacity(items.len() * 28);
    for &(ref id, fref) in items {
        w.id_frame_ref(id, fref)?;
    }
    Ok(w.into_bytes())
}

pub(crate) fn encode_id_buckets(buckets: &[Vec<IdFrameEntry>]) -> Result<Vec<Vec<u8>>> {
    buckets.iter().map(|b| encode_id_entries(b)).collect()
}

pub(crate) fn decode_id_entries(raw: &[u8], out: &mut Vec<IdFrameEntry>) -> Result<()> {
    let mut r = ScratchCursor::new(raw);
    while !r.is_empty() {
        out.push(r.id_frame_ref()?);
    }
    r.finish()
}

fn row_codec_params(manifest: &IndexManifest, extra_bytes: usize) -> Result<(bool, usize, usize)> {
    let config = manifest.config();
    let dim = config.dimension();
    let min_bytes = dim
        .checked_mul(4)
        .and_then(|b| b.checked_add(extra_bytes))
        .ok_or_else(corrupt)?;
    Ok((!manifest.leaf_field_schemas().is_empty(), dim, min_bytes))
}

/// Encodes each scatter shard's rows as one `vec-*` slice body (empty for an empty shard)
/// and returns the bodies with their row counts.
pub(crate) fn encode_shard_slices(
    manifest: &IndexManifest,
    shards: &[ShardRows],
) -> Result<(Vec<Vec<u8>>, Vec<u64>)> {
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let mut raw_slices = Vec::with_capacity(shards.len());
    let mut counts = Vec::with_capacity(shards.len());
    for shard in shards {
        let mut w = ScratchWriter::new();
        if !shard.rows.is_empty() {
            w.len_u32(shard.rows.len())?;
            for (row_idx, row) in shard.rows.iter().enumerate() {
                w.compact_row(has_leaf_fields, row, shard.vector(row_idx))?;
            }
        }
        counts.push(shard.rows.len() as u64);
        raw_slices.push(w.into_bytes());
    }
    Ok((raw_slices, counts))
}

fn decode_rows_from_cursor(
    r: &mut ScratchCursor<'_>,
    manifest: &IndexManifest,
    dst: &mut ShardRows,
) -> Result<()> {
    let rows = r.u32()? as usize;
    if rows == 0 {
        return Ok(());
    }
    let (has_leaf_fields, dim, min_row_bytes) = row_codec_params(manifest, 12)?;
    let (types, type_count) = manifest.tree_key_types();
    r.check_min_items(rows, min_row_bytes)?;
    dst.rows.reserve(rows.min(65_536));
    dst.vectors.reserve(rows.min(65_536).saturating_mul(dim));
    let mut vec_f32 = vec![0.0_f32; dim];
    for _ in 0..rows {
        let (tree_key, id, fields) =
            r.compact_row(has_leaf_fields, &types[..type_count], &mut vec_f32)?;
        dst.push_packed(tree_key, id, fields, &vec_f32);
    }
    Ok(())
}

pub(crate) fn decode_shard_slice(
    raw: &[u8],
    manifest: &IndexManifest,
    dst: &mut ShardRows,
) -> Result<()> {
    let mut r = ScratchCursor::new(raw);
    decode_rows_from_cursor(&mut r, manifest, dst)?;
    r.finish()
}

/// Encodes a built shard as its `centers-*` body plus, when it has leaves, its `shard-*` body.
pub(crate) fn encode_shard_state(
    manifest: &IndexManifest,
    state: &ShardState,
) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    let has_leaf_fields = !manifest.leaf_field_schemas().is_empty();
    let dim = manifest.config().dimension();
    let mut centers_w = ScratchWriter::new();
    centers_w.len_u32(state.leaves.len())?;
    for leaf in &state.leaves {
        centers_w.sized(leaf.tree_key.as_bytes())?;
        centers_w.centroid(dim, &leaf.centroid)?;
    }
    let centers_buf = centers_w.into_bytes();
    if state.leaves.is_empty() {
        return Ok((centers_buf, None));
    }

    let mut shard_w = ScratchWriter::new();
    shard_w.len_u32(state.rows.rows.len())?;
    for (row_idx, row) in state.rows.rows.iter().enumerate() {
        shard_w.compact_row(has_leaf_fields, row, state.rows.vector(row_idx))?;
    }
    shard_w.len_u32(state.leaves.len())?;
    for leaf in &state.leaves {
        shard_w.len_u32(leaf.members.len())?;
        for &row_idx in &leaf.members {
            shard_w.len_u32(row_idx)?;
        }
    }
    Ok((centers_buf, Some(shard_w.into_bytes())))
}

/// One Record ID's place in a built shard: `(record_id, shard-local leaf index)`.
pub(crate) type ShardLocation = (Bytes, u32);

/// Transposes a built shard's leaf membership into per-Record-ID-bucket location lists,
/// the shared source of `STAGE_EMIT_RECORDS` locations in both resident and workspace stores.
pub(crate) fn shard_locations_by_bucket(
    plan: &ShardPlan,
    state: &ShardState,
) -> Result<Vec<Vec<ShardLocation>>> {
    let mut by_bucket = vec![Vec::new(); plan.id_bucket_count() as usize];
    for (local_l, leaf) in state.leaves.iter().enumerate() {
        let local_l = u32::try_from(local_l).map_err(|_| corrupt())?;
        for &row_idx in &leaf.members {
            let id = &state.rows.rows.get(row_idx).ok_or_else(corrupt)?.id;
            by_bucket
                .get_mut(plan.id_bucket(id) as usize)
                .ok_or_else(corrupt)?
                .push((id.clone(), local_l));
        }
    }
    Ok(by_bucket)
}

/// Encodes one bucket's shard locations as a `loc-*` slice body.
pub(crate) fn encode_shard_locations(locs: &[ShardLocation]) -> Result<Vec<u8>> {
    let mut w = ScratchWriter::new();
    for (id, local_l) in locs {
        w.sized(id)?;
        w.u32(*local_l);
    }
    Ok(w.into_bytes())
}

pub(crate) fn decode_shard_locations(raw: &[u8]) -> Result<Vec<ShardLocation>> {
    let mut r = ScratchCursor::new(raw);
    let mut out = Vec::new();
    while !r.is_empty() {
        out.push((r.bytes(1, MAX_RECORD_ID_BYTES)?, r.u32()?));
    }
    r.finish()?;
    Ok(out)
}

/// Decodes a `centers-*` body, one `(Tree Key, ..)` per leaf in shard-local leaf order.
///
/// `entry` consumes each leaf's centroid bytes that follow its Tree Key; trailing bytes and
/// counts the body cannot hold fail closed as `Corruption`.
fn decode_shard_centers_with<T>(
    raw: &[u8],
    manifest: &IndexManifest,
    mut entry: impl FnMut(&mut ScratchCursor<'_>, TreeKey) -> Result<T>,
) -> Result<Vec<T>> {
    let mut r = ScratchCursor::new(raw);
    let count = r.u32()? as usize;
    // Per leaf: Tree Key length prefix (4), centroid components, and dispersion (8).
    let (_, _, min_entry_bytes) = row_codec_params(manifest, 12)?;
    r.check_min_items(count, min_entry_bytes)?;
    let (types, type_count) = manifest.tree_key_types();
    let mut out = Vec::with_capacity(count.min(65_536));
    for _ in 0..count {
        let tree_key = r.tree_key(&types[..type_count])?;
        out.push(entry(&mut r, tree_key)?);
    }
    r.finish()?;
    Ok(out)
}

/// Decodes a `centers-*` body into each leaf's Tree Key and trained centroid.
pub(crate) fn decode_shard_centers(
    raw: &[u8],
    manifest: &IndexManifest,
) -> Result<Vec<(TreeKey, TrainedCentroid)>> {
    let dim = manifest.config().dimension();
    decode_shard_centers_with(raw, manifest, |r, tree_key| {
        Ok((tree_key, r.centroid(dim)?))
    })
}

pub(crate) fn decode_shard_state(
    centers_raw: &[u8],
    shard_raw: Option<&[u8]>,
    manifest: &IndexManifest,
) -> Result<ShardState> {
    let centers = decode_shard_centers(centers_raw, manifest)?;
    let mut rows = ShardRows::new(manifest.config().dimension());
    if centers.is_empty() {
        return Ok(ShardState {
            rows,
            leaves: Vec::new(),
        });
    }
    let mut r = ScratchCursor::new(shard_raw.ok_or_else(corrupt)?);
    decode_rows_from_cursor(&mut r, manifest, &mut rows)?;
    if r.u32()? as usize != centers.len() {
        return Err(corrupt());
    }
    let mut leaves = Vec::with_capacity(centers.len());
    let mut seen_members = 0_usize;
    for (tree_key, centroid) in centers {
        let m_count = r.u32()? as usize;
        seen_members = seen_members.checked_add(m_count).ok_or_else(corrupt)?;
        if seen_members > rows.rows.len() {
            return Err(corrupt());
        }
        let mut members = Vec::with_capacity(m_count);
        for _ in 0..m_count {
            let row_idx = r.u32()? as usize;
            if row_idx >= rows.rows.len() {
                return Err(corrupt());
            }
            members.push(row_idx);
        }
        leaves.push(ShardLeaf {
            tree_key,
            centroid,
            members,
        });
    }
    r.finish()?;
    Ok(ShardState { rows, leaves })
}

/// Resolves shard-local locations to `(record_id, tree_key, partition_key)` through the
/// shard's assigned leaf keys, failing closed on out-of-range leaf or tree indices.
pub(crate) fn resolve_shard_locations(
    locs: Vec<ShardLocation>,
    shard_assigned: &[AssignedLeafKey],
    trees: &[TreePlanEntry],
    out: &mut Vec<(Bytes, TreeKey, PartitionKey)>,
) -> Result<()> {
    out.reserve(locs.len());
    for (id, local_l) in locs {
        let ak = shard_assigned.get(local_l as usize).ok_or_else(corrupt)?;
        let tk = &trees.get(ak.tree_id as usize).ok_or_else(corrupt)?.tree_key;
        out.push((id, tk.clone(), ak.partition_key));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{FieldSchema, IndexConfig, Metric};

    fn test_manifest(config: IndexConfig, seed: u8, _blooms: usize) -> IndexManifest {
        IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [seed; 32],
        )
        .unwrap()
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
        let manifest = test_manifest(config.clone(), 13, 1);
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
            rows.push_packed(tk.clone(), id, packed, &kernel.preprocess(&raw).unwrap());
        }
        let mut last_seq = None;
        for rounds in [0_u8, 2] {
            let seq = build_shard_leaves_with_parallelism(
                &manifest,
                kernel,
                256,
                rows.clone(),
                rounds,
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
                    256,
                    rows.clone(),
                    rounds,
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

        let (assigned, _) = assign_leaf_partition_keys(&[seq.leaves.as_slice()], |l| {
            l.iter().map(|leaf| &leaf.tree_key)
        })
        .unwrap();
        let mut bad = seq;
        bad.rows.rows[0].fields = Bytes::from_static(b"\x04bad");
        let limits = HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        };
        let parent_hints: Vec<Option<PartitionKey>> = assigned[0]
            .iter()
            .map(|ak| (!ak.is_single_leaf_root).then_some(PartitionKey::ROOT))
            .collect();
        assert_eq!(
            encode_leaf_shard(
                &manifest,
                &bad,
                &assigned[0],
                &parent_hints,
                limits,
                &|| Ok(())
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Corruption
        );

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

        let m2 = test_manifest(IndexConfig::new(2, Metric::Cosine).unwrap(), 7, 0);
        let mut r2 = ShardRows::new(2);
        r2.push_packed(
            tk.clone(),
            Bytes::from_static(b"r1"),
            Bytes::new(),
            &[1.0, 0.0],
        );
        let st = ShardState {
            rows: r2,
            leaves: vec![ShardLeaf {
                tree_key: tk,
                centroid: TrainedCentroid::new(vec![1.0, 0.0], 0.125).unwrap(),
                members: vec![0],
            }],
        };
        let (centers_raw, _) = encode_shard_state(&m2, &st).unwrap();
        for (offset, patch) in [
            (
                centers_raw.len() - 12,
                (-0.0_f32).to_bits().to_be_bytes().to_vec(),
            ),
            (
                centers_raw.len() - 8,
                1.5_f64.to_bits().to_be_bytes().to_vec(),
            ),
        ] {
            let mut bad_c = centers_raw.clone();
            bad_c[offset..offset + patch.len()].copy_from_slice(&patch);
            assert_eq!(
                decode_shard_centers(&bad_c, &m2).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn flat_lloyd_handles_mutual_swaps_top2_fallback_and_exact_neighbors() {
        let tk = TreeKey::encode(&[], &[]).unwrap();

        // 1. Capacity-neutral Pass 2 mutual swap unlocks pinned `[min == max]` leaves.
        let kernel1 = VectorKernel::new(1, Metric::L2, [2; 32]).unwrap();
        let mut rows = ShardRows::new(1);
        for (id, x) in [(0_u32, 0.0_f32), (1, 1.0), (2, 9.0), (3, 10.0)] {
            rows.push_packed(
                tk.clone(),
                Bytes::copy_from_slice(&id.to_be_bytes()),
                Bytes::new(),
                &[x],
            );
        }
        let mut leaves = vec![
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![4.5], 0.0).unwrap(),
                members: vec![0, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![5.5], 0.0).unwrap(),
                members: vec![1, 3],
            },
        ];
        let mut owner = vec![u32::MAX; rows.rows.len()];
        refine_tree_leaves_flat(
            &kernel1,
            &rows,
            max_abs_finite(&rows.vectors),
            &mut leaves,
            &mut owner,
            2,
            2,
            2,
            1,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(leaves[0].members, vec![0, 1]);
        assert_eq!(leaves[1].members, vec![2, 3]);
        assert_eq!(leaves[0].centroid.components(), &[0.5]);
        assert_eq!(leaves[1].centroid.components(), &[9.5]);

        // 2. Pass 1 top-2 fallback moves to `d2` when `d1` is full, and `f64` fallback works
        //    on extreme magnitudes (`1e20`) exceeding `safe_for_f32`.
        let scale = 1.0e20_f32;
        let mut rows_big = ShardRows::new(1);
        for (id, x) in [
            (0_u32, 0.0_f32),
            (1, 0.1 * scale),
            (2, 4.9 * scale),
            (3, 5.0 * scale),
            (4, 5.1 * scale),
            (5, 3.0 * scale),
        ] {
            rows_big.push_packed(
                tk.clone(),
                Bytes::copy_from_slice(&id.to_be_bytes()),
                Bytes::new(),
                &[x],
            );
        }
        let mut leaves_big = vec![
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![0.0], 0.0).unwrap(),
                members: vec![0, 1, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: TrainedCentroid::new(vec![5.0 * scale], 0.0).unwrap(),
                members: vec![3, 4], // Full at `max_leaf = 2`.
            },
            ShardLeaf {
                tree_key: tk,
                centroid: TrainedCentroid::new(vec![3.0 * scale], 0.0).unwrap(),
                members: vec![5], // Open fallback target (`d2`).
            },
        ];
        let mut owner_big = vec![u32::MAX; rows_big.rows.len()];
        refine_tree_leaves_flat(
            &kernel1,
            &rows_big,
            max_abs_finite(&rows_big.vectors),
            &mut leaves_big,
            &mut owner_big,
            1,
            2,
            1,
            1,
            &|| Ok(()),
        )
        .unwrap();
        // Row 2 (`4.9 * scale`) wants leaf 1 (`d1`, full) and falls back to leaf 2 (`d2`).
        assert_eq!(leaves_big[0].members, vec![0, 1]);
        assert_eq!(leaves_big[1].members, vec![3, 4]);
        assert_eq!(leaves_big[2].members, vec![2, 5]);

        // 3. Exact top-48 intra-shard neighbor discovery (`L_s = 80 > 64`) matches exhaustive
        //    ranking and is bit-identical across sequential and parallel execution.
        let dim = 12;
        let n_leaves = 80;
        let kernel12 = VectorKernel::new(dim, Metric::Cosine, [5; 32]).unwrap();
        let mut flat_centers = Vec::with_capacity(n_leaves * dim);
        for i in 0..n_leaves {
            let raw: Vec<f32> = (0..dim)
                .map(|d| (((i * 23 + d * 17) % 31) as f32) - 15.0 + 0.25)
                .collect();
            flat_centers.extend_from_slice(&kernel12.preprocess(&raw).unwrap());
        }
        let seq_nbrs =
            exact_top_k_neighbors(&kernel12, &flat_centers, true, 1, &|| Ok(())).unwrap();
        let par_nbrs =
            exact_top_k_neighbors(&kernel12, &flat_centers, true, 4, &|| Ok(())).unwrap();
        let (
            IntraShardNeighbors::Lists {
                k_nbr: ks,
                flat: fs,
            },
            IntraShardNeighbors::Lists {
                k_nbr: kp,
                flat: fp,
            },
        ) = (seq_nbrs, par_nbrs)
        else {
            panic!("expected Lists");
        };
        assert_eq!((ks, kp), (FLAT_LLOYD_K_NBR, FLAT_LLOYD_K_NBR));
        assert_eq!(fs, fp);
        for src in 0..n_leaves {
            let c_src = &flat_centers[src * dim..(src + 1) * dim];
            let mut expected: Vec<(f32, u32)> = (0..n_leaves)
                .filter(|&j| j != src)
                .map(|j| {
                    let cj = &flat_centers[j * dim..(j + 1) * dim];
                    (
                        clustering::placement_distance_f32(&kernel12, c_src, cj),
                        j as u32,
                    )
                })
                .collect();
            expected.sort_by(|a, b| compare_finite(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
            expected.truncate(FLAT_LLOYD_K_NBR);
            let exp_ids: Vec<u32> = expected.into_iter().map(|(_, j)| j).collect();
            assert_eq!(&fs[src * ks..(src + 1) * ks], exp_ids.as_slice());
        }

        // 4. Verify 2-level bucketed neighbor discovery (`L_s > 4,096` path) directly.
        let bucketed =
            bucketed_top_k_neighbors(&kernel12, &flat_centers, true, 2, &|| Ok(())).unwrap();
        let IntraShardNeighbors::Lists {
            k_nbr: kb,
            flat: fb,
        } = bucketed
        else {
            panic!("expected Lists");
        };
        assert_eq!(kb, FLAT_LLOYD_K_NBR);
        assert_eq!(fb, fs);
    }

    #[test]
    fn indexed_files_read_single_entries_evict_lru_and_validate_checksums() {
        let dir = tempfile::tempdir().unwrap();
        let quota = ScratchQuota::new(1024 * 1024);
        let ok = || Ok(());
        let (p0, p1) = (dir.path().join("i0"), dir.path().join("i1"));
        write_indexed_slices(
            &p0,
            &[b"alpha".to_vec(), Vec::new(), b"gamma".to_vec()],
            Some(&[1, 0, 3]),
            &quota,
            &ok,
        )
        .unwrap();
        write_indexed_slices(&p1, &[b"three".to_vec()], Some(&[7]), &quota, &ok).unwrap();

        assert_eq!(read_indexed_counts(&p0, 3).unwrap(), vec![1, 0, 3]);
        assert_eq!(
            read_indexed_counts(&p0, 2).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        // Capacity 1: opening `p1` closes `p0`, which reopens transparently on its next read.
        let files = IndexedFiles::new(1);
        assert_eq!(files.read_slice(&p0, 0).unwrap(), Some(b"alpha".to_vec()));
        assert_eq!(files.read_slice(&p0, 1).unwrap(), None);
        assert_eq!(
            files.read_slice(&p0, 3).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(files.read_slice(&p1, 0).unwrap(), Some(b"three".to_vec()));
        assert!(!lock_mutex(&files.state).0.contains_key(&p0));
        assert_eq!(files.read_slice(&p0, 2).unwrap(), Some(b"gamma".to_vec()));
        assert_eq!(lock_mutex(&files.state).0.len(), 1);

        // A tampered body fails its checksum.
        let mut raw = fs::read(&p1).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        fs::write(&p1, &raw).unwrap();
        assert_eq!(
            files.read_slice(&p1, 0).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        // An index entry pointing past the end of the reopened file fails closed.
        raw.truncate(raw.len() - 1);
        fs::write(&p1, &raw).unwrap();
        files.forget(&p1);
        assert_eq!(
            files.read_slice(&p1, 0).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }
}
