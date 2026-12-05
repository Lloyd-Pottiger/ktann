//! Sharded segment ingestion, leaf construction, intra-shard flat balanced Lloyd,
//! direct serving KV encoding, and checksummed scratch codecs.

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
use crate::maintenance::routing::kernel_for;
use crate::search::numeric::{VectorKernel, compare_finite};
use crate::search::rabitq::RaBitQ;
use crate::storage::backend::HardLimits;
use crate::storage::keys::{self, LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafEntry, MAX_VALUE_BYTES, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation,
    TreeManifest, ValueCodec, source,
};

use super::clustering::{self, compare_finite_f32, max_abs_finite};

use super::digest::LtHash;
use super::files::{
    SegmentFileReader, corrupt, io_error, make_temp_path, read_at_exact, sync_parent_dir,
    write_temp_file_with_sync,
};
use super::graphs::{GraphMemoryBudget, build_internal_graph};
use super::input::InputSnapshot;
use super::plan::{
    CenterSeeding, MAX_TOTAL_SHARDS, SAMPLE_SEED, ShardPlan, train_centers_flat,
    train_centers_flat_with_seeding,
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

/// Tracks in-process simultaneous and cumulative workspace scratch bytes against
/// `scratch_bytes`, reserving temporary-file bytes before writing and updating
/// live totals in `O(1)` on writes, overwrites/truncations, and removals.
pub(crate) struct ScratchQuota {
    limit: u64,
    fsync: bool,
    state: Mutex<QuotaState>,
}

impl ScratchQuota {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            limit,
            fsync: true,
            state: Mutex::new(QuotaState::default()),
        }
    }

    /// Controls whether scratch writes invoke `sync_all` and `sync_parent_dir`.
    ///
    /// Defaults to `true` (required when collaborative peers share a workspace across
    /// processes/hosts). Single-worker builds wipe prior epoch files on restart and can
    /// disable scratch `fsync` to eliminate per-file filesystem sync stalls.
    #[must_use]
    pub(crate) fn with_fsync(mut self, enabled: bool) -> Self {
        self.fsync = enabled;
        self
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, QuotaState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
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

    pub(crate) fn write_exact(
        &self,
        path: &Path,
        expected_bytes: u64,
        check: &dyn Fn() -> Result<()>,
        write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<u64> {
        self.write_exact_inner(path, expected_bytes, false, check, write_fn)?
            .ok_or_else(corrupt)
    }

    fn write_exact_inner(
        &self,
        path: &Path,
        expected_bytes: u64,
        create_if_absent: bool,
        check: &dyn Fn() -> Result<()>,
        write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<Option<u64>> {
        check()?;
        let temp_path = make_temp_path(path)?;
        {
            let mut st = self.lock_state();
            let credit = if create_if_absent {
                0
            } else {
                st.files.get(path).copied().unwrap_or(0)
            };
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

        let actual = match write_temp_file_with_sync(&temp_path, self.fsync, write_fn) {
            Ok(bytes) => bytes,
            Err(err) => {
                self.lock_state().reserved -= expected_bytes;
                return Err(err);
            }
        };

        let publish_res = {
            let mut st = self.lock_state();
            let res = check().and_then(|()| {
                if create_if_absent {
                    match fs::hard_link(&temp_path, path) {
                        Ok(()) => Ok(true),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
                        Err(e) => Err(io_error(e)),
                    }
                } else {
                    fs::rename(&temp_path, path)
                        .map_err(io_error)
                        .map(|()| true)
                }
            });
            st.reserved = st.reserved.saturating_sub(expected_bytes);
            if matches!(res, Ok(true)) {
                let prev = st.files.insert(path.to_path_buf(), actual).unwrap_or(0);
                st.committed = st.committed.saturating_sub(prev).saturating_add(actual);
                if let Ok(live) = st.live_bytes() {
                    st.peak = st.peak.max(live);
                }
                st.written = st.written.saturating_add(actual);
            }
            res
        };
        if create_if_absent || !matches!(publish_res, Ok(true)) {
            let _ = fs::remove_file(&temp_path);
        }
        match publish_res? {
            true => {
                if self.fsync {
                    sync_parent_dir(path)?;
                }
                Ok(Some(actual))
            }
            false => Ok(None),
        }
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
/// Filter fields are stored as packed canonical `source::encode_row_meta` bytes when the schema
/// declares fields (and empty `Bytes` when `config.fields().is_empty()`), deferring typed
/// `Value` decoding until leaf emission.
#[derive(Clone)]
pub(crate) struct CompactMeta {
    pub tree_key: TreeKey,
    pub id: Bytes,
    pub fields: Bytes,
    pub vec_slot: usize,
}

/// Contiguous column-style storage for one Coarse Shard's routing rows.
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
        let vec_slot = self.vectors.len() / self.dim;
        self.vectors.extend_from_slice(rot_vec);
        self.rows.push(CompactMeta {
            tree_key,
            id,
            fields,
            vec_slot,
        });
    }

    #[must_use]
    pub(crate) fn vector(&self, vec_slot: usize) -> &[f32] {
        let start = vec_slot * self.dim;
        &self.vectors[start..start + self.dim]
    }

    pub(crate) fn append(&mut self, mut other: Self) {
        if other.rows.is_empty() {
            return;
        }
        if self.rows.is_empty() {
            *self = other;
            return;
        }
        let slot_offset = self.vectors.len() / self.dim;
        self.vectors.extend_from_slice(&other.vectors);
        self.rows.reserve(other.rows.len());
        for row in other.rows.drain(..) {
            self.rows.push(CompactMeta {
                tree_key: row.tree_key,
                id: row.id,
                fields: row.fields,
                vec_slot: row.vec_slot + slot_offset,
            });
        }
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
    plan: &ShardPlan,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<SegmentIngest> {
    let config = manifest.config();
    let dim = config.dimension();
    let index_id = manifest.logical_index_id();
    let kernel = kernel_for(manifest)?;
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
        if n == 1 {
            let (tree_key, id, packed_fields, heavy_idx) =
                batch_meta.pop().expect("single buffered row");
            let shard = match heavy_idx {
                Some(h_idx) => {
                    let mut out = [0_u32; 1];
                    plan.route_heavy_batch(&kernel, h_idx, &batch_vecs[..dim], &mut out);
                    out[0]
                }
                None => plan.route_light_shard(&tree_key),
            } as usize;
            rows_by_shard[shard].push_packed(tree_key, id, packed_fields, &batch_vecs[..dim]);
            batch_vecs.clear();
            return;
        }
        let first_heavy = batch_meta[0].3;
        if batch_meta.iter().all(|m| m.3 == first_heavy) {
            if let Some(h_idx) = first_heavy {
                plan.route_heavy_batch(&kernel, h_idx, batch_vecs, &mut batch_shards[..n]);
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
                plan.route_heavy_batch(&kernel, h_idx, sub_vecs, sub_shards);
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

            let packed_fields = if config.fields().is_empty() {
                Bytes::new()
            } else {
                Bytes::from(source::encode_row_meta(config, &id, &fields)?)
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
                    let da = kernel.placement_distances_validated([heavy.center(a)], origin)[0];
                    let db = kernel.placement_distances_validated([heavy.center(b)], origin)[0];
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
#[derive(Clone)]
pub(crate) struct ShardLeaf {
    pub tree_key: TreeKey,
    pub centroid: PartitionCentroid,
    /// Indices into the owning `ShardState::rows`, strictly sorted by `Record ID`.
    pub members: Vec<usize>,
}

/// Complete leaf state of one Coarse Shard.
#[derive(Clone)]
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
        self.rows.vector(self.rows.rows[self.row_idx].vec_slot)
    }

    fn cmp_tie(&self, other: &Self) -> Ordering {
        self.rows.rows[self.row_idx]
            .id
            .cmp(&other.rows.rows[other.row_idx].id)
    }
}

impl PartitionItem for (PartitionKey, PartitionCentroid) {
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
            } else if heap.peek().is_some_and(|max| &cand < max) {
                heap.pop();
                heap.push(cand);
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
    let centers = train_centers_flat_with_seeding(
        kernel,
        &sample_flat,
        k,
        10,
        parallelism,
        CenterSeeding::FarthestFirst,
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
    let (chunks, tail) = items.as_chunks_mut::<4>();
    for chunk in chunks {
        let vecs = [
            chunk[0].1.vec(),
            chunk[1].1.vec(),
            chunk[2].1.vec(),
            chunk[3].1.vec(),
        ];
        let labels = clustering::nearest_centers_rows_4(kernel, vecs, &centers, use_f32);
        for (slot, label) in chunk.iter_mut().zip(labels) {
            slot.0 = label;
            counts[label] += 1;
        }
    }
    for (label, it) in tail {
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
                let Some((idx, child, budget)) =
                    queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
                else {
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
    sample_items: usize,
    rows: ShardRows,
    refinement_rounds: u8,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ShardState> {
    check()?;
    let config = manifest.config();
    let kernel = kernel_for(manifest)?;

    let mut by_tree: BTreeMap<Bytes, (TreeKey, Vec<usize>)> = BTreeMap::new();
    for (idx, meta) in rows.rows.iter().enumerate() {
        by_tree
            .entry(Bytes::copy_from_slice(meta.tree_key.as_bytes()))
            .or_insert_with(|| (meta.tree_key.clone(), Vec::new()))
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
            // Global `STAGE_DEDUP` already guarantees unique Record IDs across all segments and
            // Tree Keys before `STAGE_LEAVES`, and `partition_recursively` breaks every partition
            // tie and orders every emitted leaf canonically by Record ID.
            debug_assert!(
                {
                    let mut seen = std::collections::HashSet::with_capacity(indices.len());
                    indices.iter().all(|&i| seen.insert(&rows_ref.rows[i].id))
                },
                "STAGE_DEDUP must guarantee unique Record IDs before STAGE_LEAVES"
            );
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
                &kernel,
                sample_items,
                min_leaf,
                max_leaf,
                parallelism,
                &mut tagged,
                &|group| {
                    let members: Vec<usize> = group.iter().map(|&(_, m)| m.row_idx).collect();
                    let centroid = compute_leaf_centroid(&kernel, rows_ref, &members)?;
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
                    &kernel,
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
) -> Result<PartitionCentroid> {
    kernel.centroid_mean(
        members
            .iter()
            .map(|&idx| rows.vector(rows.rows[idx].vec_slot)),
        1,
    )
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
            kernel.placement_distances_validated([src_center], vec)[0]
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
                kernel.placement_distances_validated([center], vec)[0]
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
fn retain_top_k_f32(list: &mut [(f32, u32); FLAT_LLOYD_K_NBR], k_nbr: usize, d: f32, target: u32) {
    let last = k_nbr - 1;
    let worst = list[last];
    if compare_finite_f32(d, worst.0)
        .then_with(|| target.cmp(&worst.1))
        .is_ge()
    {
        return;
    }
    let pos = list[..k_nbr].partition_point(|&(prev_d, prev_t)| {
        compare_finite_f32(prev_d, d)
            .then_with(|| prev_t.cmp(&target))
            .is_lt()
    });
    list.copy_within(pos..last, pos + 1);
    list[pos] = (d, target);
}

#[inline]
fn retain_top_k_f64(list: &mut [(f64, u32); FLAT_LLOYD_K_NBR], k_nbr: usize, d: f64, target: u32) {
    let last = k_nbr - 1;
    let worst = list[last];
    if compare_finite(d, worst.0)
        .then_with(|| target.cmp(&worst.1))
        .is_ge()
    {
        return;
    }
    let pos = list[..k_nbr].partition_point(|&(prev_d, prev_t)| {
        compare_finite(prev_d, d)
            .then_with(|| prev_t.cmp(&target))
            .is_lt()
    });
    list.copy_within(pos..last, pos + 1);
    list[pos] = (d, target);
}

/// Discovers intra-shard neighbor leaves without native HNSW:
/// - `L_s <= 64`: score all other leaves directly.
/// - `64 < L_s <= 4,096`: exact tiled `f32` pairwise top-48 (`f64` fallback if out of range).
/// - `L_s > 4,096`: pure-Rust 2-level coarse bucketing + tiled `f32` scoring.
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
        const TILE: usize = 32;
        let mut flat = vec![u32::MAX; n * k_nbr];
        if use_f32 {
            let mut top = vec![[(f32::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; n];
            for r_start in (0..n).step_by(TILE) {
                let r_end = (r_start + TILE).min(n);
                for c_start in (r_start..n).step_by(TILE) {
                    check()?;
                    let c_end = (c_start + TILE).min(n);
                    if c_start == r_start {
                        // Diagonal block: score each upper-triangle pair `(i < j)` once.
                        for i in r_start..r_end {
                            let ci = &flat_centers[i * dim..(i + 1) * dim];
                            let mut j = i + 1;
                            while j + 1 < c_end {
                                let pair = clustering::placement_distances_1x2_f32(
                                    kernel,
                                    ci,
                                    [
                                        &flat_centers[j * dim..(j + 1) * dim],
                                        &flat_centers[(j + 1) * dim..(j + 2) * dim],
                                    ],
                                );
                                retain_top_k_f32(&mut top[i], k_nbr, pair[0], j as u32);
                                retain_top_k_f32(&mut top[j], k_nbr, pair[0], i as u32);
                                retain_top_k_f32(&mut top[i], k_nbr, pair[1], (j + 1) as u32);
                                retain_top_k_f32(&mut top[j + 1], k_nbr, pair[1], i as u32);
                                j += 2;
                            }
                            if j < c_end {
                                let d = clustering::placement_distance_f32(
                                    kernel,
                                    ci,
                                    &flat_centers[j * dim..(j + 1) * dim],
                                );
                                retain_top_k_f32(&mut top[i], k_nbr, d, j as u32);
                                retain_top_k_f32(&mut top[j], k_nbr, d, i as u32);
                            }
                        }
                    } else {
                        // Off-diagonal block (`c_start >= r_end`): every `(i, j)` has `i < j`.
                        let mut i = r_start;
                        while i + 4 <= r_end {
                            let rows = [
                                &flat_centers[i * dim..(i + 1) * dim],
                                &flat_centers[(i + 1) * dim..(i + 2) * dim],
                                &flat_centers[(i + 2) * dim..(i + 3) * dim],
                                &flat_centers[(i + 3) * dim..(i + 4) * dim],
                            ];
                            let mut j = c_start;
                            while j + 1 < c_end {
                                let d = clustering::placement_distances_4x2_f32(
                                    kernel,
                                    rows,
                                    [
                                        &flat_centers[j * dim..(j + 1) * dim],
                                        &flat_centers[(j + 1) * dim..(j + 2) * dim],
                                    ],
                                );
                                for (lane, &[d0, d1]) in d.iter().enumerate() {
                                    let row_id = i + lane;
                                    retain_top_k_f32(&mut top[row_id], k_nbr, d0, j as u32);
                                    retain_top_k_f32(&mut top[j], k_nbr, d0, row_id as u32);
                                    retain_top_k_f32(&mut top[row_id], k_nbr, d1, (j + 1) as u32);
                                    retain_top_k_f32(&mut top[j + 1], k_nbr, d1, row_id as u32);
                                }
                                j += 2;
                            }
                            if j < c_end {
                                let d = clustering::placement_distances_4x1_f32(
                                    kernel,
                                    rows,
                                    &flat_centers[j * dim..(j + 1) * dim],
                                );
                                for (lane, &dist) in d.iter().enumerate() {
                                    let row_id = i + lane;
                                    retain_top_k_f32(&mut top[row_id], k_nbr, dist, j as u32);
                                    retain_top_k_f32(&mut top[j], k_nbr, dist, row_id as u32);
                                }
                            }
                            i += 4;
                        }
                        while i < r_end {
                            let ci = &flat_centers[i * dim..(i + 1) * dim];
                            let mut j = c_start;
                            while j + 1 < c_end {
                                let pair = clustering::placement_distances_1x2_f32(
                                    kernel,
                                    ci,
                                    [
                                        &flat_centers[j * dim..(j + 1) * dim],
                                        &flat_centers[(j + 1) * dim..(j + 2) * dim],
                                    ],
                                );
                                retain_top_k_f32(&mut top[i], k_nbr, pair[0], j as u32);
                                retain_top_k_f32(&mut top[j], k_nbr, pair[0], i as u32);
                                retain_top_k_f32(&mut top[i], k_nbr, pair[1], (j + 1) as u32);
                                retain_top_k_f32(&mut top[j + 1], k_nbr, pair[1], i as u32);
                                j += 2;
                            }
                            if j < c_end {
                                let d = clustering::placement_distance_f32(
                                    kernel,
                                    ci,
                                    &flat_centers[j * dim..(j + 1) * dim],
                                );
                                retain_top_k_f32(&mut top[i], k_nbr, d, j as u32);
                                retain_top_k_f32(&mut top[j], k_nbr, d, i as u32);
                            }
                            i += 1;
                        }
                    }
                }
            }
            for (i, list) in top.iter().enumerate() {
                for (slot, &(_, idx)) in list[..k_nbr].iter().enumerate() {
                    flat[i * k_nbr + slot] = idx;
                }
            }
        } else {
            let mut top = vec![[(f64::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; n];
            for r_start in (0..n).step_by(TILE) {
                let r_end = (r_start + TILE).min(n);
                for c_start in (r_start..n).step_by(TILE) {
                    check()?;
                    let c_end = (c_start + TILE).min(n);
                    for i in r_start..r_end {
                        let ci = &flat_centers[i * dim..(i + 1) * dim];
                        let j_start = (i + 1).max(c_start);
                        for j in j_start..c_end {
                            let d = kernel.placement_distances_validated(
                                [ci],
                                &flat_centers[j * dim..(j + 1) * dim],
                            )[0];
                            retain_top_k_f64(&mut top[i], k_nbr, d, j as u32);
                            retain_top_k_f64(&mut top[j], k_nbr, d, i as u32);
                        }
                    }
                }
            }
            for (i, list) in top.iter().enumerate() {
                for (slot, &(_, idx)) in list[..k_nbr].iter().enumerate() {
                    flat[i * k_nbr + slot] = idx;
                }
            }
        }
        return Ok(IntraShardNeighbors::Lists { k_nbr, flat });
    }

    // Parallel row-chunked asymmetric pass (bit-identical to symmetric upper-triangle because
    // both `f32` and `f64` kernels are bitwise symmetric in their two operands).
    let leaf_ids: Vec<u32> = (0..n as u32).collect();
    let chunks = parallel_chunks(&leaf_ids, parallelism, |base, chunk| {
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
    })?;
    let mut flat = Vec::with_capacity(n * k_nbr);
    for chunk in chunks {
        flat.extend_from_slice(&chunk);
    }
    Ok(IntraShardNeighbors::Lists { k_nbr, flat })
}

#[expect(
    clippy::too_many_arguments,
    reason = "tiled top-k scorer binds kernel, source/candidate matrices and IDs, neighbor cap, f32 dispatch flag, output buffer, and cancellation"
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
    let n_src = src_ids.len();
    let n_cand = cand_ids.len();
    const COL_TILE: usize = 32;

    if use_f32 {
        let mut r = 0_usize;
        while r + 4 <= n_src {
            if r.is_multiple_of(32) {
                check()?;
            }
            let ids = [src_ids[r], src_ids[r + 1], src_ids[r + 2], src_ids[r + 3]];
            let rows = [
                &src_flat[r * dim..(r + 1) * dim],
                &src_flat[(r + 1) * dim..(r + 2) * dim],
                &src_flat[(r + 2) * dim..(r + 3) * dim],
                &src_flat[(r + 3) * dim..(r + 4) * dim],
            ];
            let mut top = [[(f32::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR]; 4];
            for c_start in (0..n_cand).step_by(COL_TILE) {
                let c_end = (c_start + COL_TILE).min(n_cand);
                let mut c = c_start;
                while c + 1 < c_end {
                    let d = clustering::placement_distances_4x2_f32(
                        kernel,
                        rows,
                        [
                            &cand_flat[c * dim..(c + 1) * dim],
                            &cand_flat[(c + 1) * dim..(c + 2) * dim],
                        ],
                    );
                    let cid0 = cand_ids[c];
                    let cid1 = cand_ids[c + 1];
                    for lane in 0..4 {
                        if cid0 != ids[lane] {
                            retain_top_k_f32(&mut top[lane], k_nbr, d[lane][0], cid0);
                        }
                        if cid1 != ids[lane] {
                            retain_top_k_f32(&mut top[lane], k_nbr, d[lane][1], cid1);
                        }
                    }
                    c += 2;
                }
                if c < c_end {
                    let d = clustering::placement_distances_4x1_f32(
                        kernel,
                        rows,
                        &cand_flat[c * dim..(c + 1) * dim],
                    );
                    let cid = cand_ids[c];
                    for lane in 0..4 {
                        if cid != ids[lane] {
                            retain_top_k_f32(&mut top[lane], k_nbr, d[lane], cid);
                        }
                    }
                }
            }
            for (lane, row_top) in top.iter().enumerate() {
                let base = (r + lane) * k_nbr;
                for (slot, &(_, idx)) in row_top[..k_nbr].iter().enumerate() {
                    out_flat[base + slot] = idx;
                }
            }
            r += 4;
        }
        while r < n_src {
            check()?;
            let id = src_ids[r];
            let row = &src_flat[r * dim..(r + 1) * dim];
            let mut top = [(f32::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR];
            let mut c = 0_usize;
            while c + 1 < n_cand {
                let d = clustering::placement_distances_1x2_f32(
                    kernel,
                    row,
                    [
                        &cand_flat[c * dim..(c + 1) * dim],
                        &cand_flat[(c + 1) * dim..(c + 2) * dim],
                    ],
                );
                if cand_ids[c] != id {
                    retain_top_k_f32(&mut top, k_nbr, d[0], cand_ids[c]);
                }
                if cand_ids[c + 1] != id {
                    retain_top_k_f32(&mut top, k_nbr, d[1], cand_ids[c + 1]);
                }
                c += 2;
            }
            if c < n_cand && cand_ids[c] != id {
                let d = clustering::placement_distance_f32(
                    kernel,
                    row,
                    &cand_flat[c * dim..(c + 1) * dim],
                );
                retain_top_k_f32(&mut top, k_nbr, d, cand_ids[c]);
            }
            let base = r * k_nbr;
            for (slot, &(_, idx)) in top[..k_nbr].iter().enumerate() {
                out_flat[base + slot] = idx;
            }
            r += 1;
        }
    } else {
        for r in 0..n_src {
            if r.is_multiple_of(32) {
                check()?;
            }
            let id = src_ids[r];
            let row = &src_flat[r * dim..(r + 1) * dim];
            let mut top = [(f64::INFINITY, u32::MAX); FLAT_LLOYD_K_NBR];
            for (c, &cid) in cand_ids.iter().enumerate() {
                if cid == id {
                    continue;
                }
                let d = kernel
                    .placement_distances_validated([&cand_flat[c * dim..(c + 1) * dim]], row)[0];
                retain_top_k_f64(&mut top, k_nbr, d, cid);
            }
            let base = r * k_nbr;
            for (slot, &(_, idx)) in top[..k_nbr].iter().enumerate() {
                out_flat[base + slot] = idx;
            }
        }
    }
    Ok(())
}

/// Pure-Rust 2-level coarse bucketing for shards with `L_s > 4,096` leaves (zero HNSW).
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
        let mut src_mat: Vec<f32> = Vec::new();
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
                    kernel.placement_distances_validated([hc], origin)[0]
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

            let src_ids = &buckets[g];
            src_mat.clear();
            src_mat.reserve(src_ids.len().saturating_mul(dim));
            for &sid in src_ids {
                src_mat
                    .extend_from_slice(&flat_centers[sid as usize * dim..(sid as usize + 1) * dim]);
            }

            out_buf.resize(src_ids.len() * k_nbr, u32::MAX);
            score_rows_against_candidates(
                kernel,
                &src_mat,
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

#[inline(always)]
fn update_top2_f32(
    d_src: f32,
    cand_d: f32,
    cand_leaf: u32,
    best1_d: &mut f32,
    best1_leaf: &mut u32,
    best2_d: &mut f32,
    best2_leaf: &mut u32,
) {
    if cand_d >= d_src {
        return;
    }
    if cand_d < *best1_d || (cand_d == *best1_d && cand_leaf < *best1_leaf) {
        *best2_d = *best1_d;
        *best2_leaf = *best1_leaf;
        *best1_d = cand_d;
        *best1_leaf = cand_leaf;
    } else if cand_d < *best2_d || (cand_d == *best2_d && cand_leaf < *best2_leaf) {
        *best2_d = cand_d;
        *best2_leaf = cand_leaf;
    }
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
    let d_src = kernel.placement_distances_validated([vec], src_c)[0];
    let dist1 = kernel.placement_distances_validated([vec], d1_c)[0];
    let mut g1 = d_src - dist1;
    let mut target1 = d1;
    let mut g2 = 0.0_f64;
    let mut target2 = u32::MAX;
    if d2 != u32::MAX {
        let d2_c = &flat_centers[d2 as usize * dim..(d2 as usize + 1) * dim];
        let dist2 = kernel.placement_distances_validated([vec], d2_c)[0];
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

/// Scores every member of `src` against packed `[src_center, nbr_centers...]` in `4x2` `f32`
/// tiles, keeping top-2 strictly improving targets verified in exact `f64`.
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
    let c_src = &packed_centers[..dim];

    if use_f32 {
        let c_nbr0 = &packed_centers[dim..2 * dim];
        let (m_chunks, m_tail) = members.as_chunks::<4>();
        for chunk in m_chunks {
            let vecs = [
                rows.vector(rows.rows[chunk[0]].vec_slot),
                rows.vector(rows.rows[chunk[1]].vec_slot),
                rows.vector(rows.rows[chunk[2]].vec_slot),
                rows.vector(rows.rows[chunk[3]].vec_slot),
            ];
            let first = clustering::placement_distances_4x2_f32(kernel, vecs, [c_src, c_nbr0]);
            let mut d_src = [0.0_f32; 4];
            let mut b1_d = [0.0_f32; 4];
            let mut b1_l = [u32::MAX; 4];
            let mut b2_d = [0.0_f32; 4];
            let mut b2_l = [u32::MAX; 4];
            let nbr0 = nbr_buf[0];
            for lane in 0..4 {
                d_src[lane] = first[lane][0];
                b1_d[lane] = d_src[lane];
                b2_d[lane] = d_src[lane];
                update_top2_f32(
                    d_src[lane],
                    first[lane][1],
                    nbr0,
                    &mut b1_d[lane],
                    &mut b1_l[lane],
                    &mut b2_d[lane],
                    &mut b2_l[lane],
                );
            }

            let mut j = 1_usize;
            while j + 1 < k_cand {
                let c_a = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                let c_b = &packed_centers[(2 + j) * dim..(3 + j) * dim];
                let pair = clustering::placement_distances_4x2_f32(kernel, vecs, [c_a, c_b]);
                let na = nbr_buf[j];
                let nb = nbr_buf[j + 1];
                for lane in 0..4 {
                    update_top2_f32(
                        d_src[lane],
                        pair[lane][0],
                        na,
                        &mut b1_d[lane],
                        &mut b1_l[lane],
                        &mut b2_d[lane],
                        &mut b2_l[lane],
                    );
                    update_top2_f32(
                        d_src[lane],
                        pair[lane][1],
                        nb,
                        &mut b1_d[lane],
                        &mut b1_l[lane],
                        &mut b2_d[lane],
                        &mut b2_l[lane],
                    );
                }
                j += 2;
            }
            if j < k_cand {
                let c_last = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                let last = clustering::placement_distances_4x1_f32(kernel, vecs, c_last);
                let nl = nbr_buf[j];
                for lane in 0..4 {
                    update_top2_f32(
                        d_src[lane],
                        last[lane],
                        nl,
                        &mut b1_d[lane],
                        &mut b1_l[lane],
                        &mut b2_d[lane],
                        &mut b2_l[lane],
                    );
                }
            }
            for lane in 0..4 {
                if b1_l[lane] != u32::MAX {
                    push_verified_move(
                        kernel,
                        flat_centers,
                        dim,
                        src as u32,
                        chunk[lane] as u32,
                        vecs[lane],
                        b1_l[lane],
                        b2_l[lane],
                        out,
                    );
                }
            }
        }
        for &row_idx in m_tail {
            let vec = rows.vector(rows.rows[row_idx].vec_slot);
            let first = clustering::placement_distances_1x2_f32(kernel, vec, [c_src, c_nbr0]);
            let d_src = first[0];
            let mut b1_d = d_src;
            let mut b1_l = u32::MAX;
            let mut b2_d = d_src;
            let mut b2_l = u32::MAX;
            update_top2_f32(
                d_src, first[1], nbr_buf[0], &mut b1_d, &mut b1_l, &mut b2_d, &mut b2_l,
            );
            let mut j = 1_usize;
            while j + 1 < k_cand {
                let c_a = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                let c_b = &packed_centers[(2 + j) * dim..(3 + j) * dim];
                let pair = clustering::placement_distances_1x2_f32(kernel, vec, [c_a, c_b]);
                update_top2_f32(
                    d_src, pair[0], nbr_buf[j], &mut b1_d, &mut b1_l, &mut b2_d, &mut b2_l,
                );
                update_top2_f32(
                    d_src,
                    pair[1],
                    nbr_buf[j + 1],
                    &mut b1_d,
                    &mut b1_l,
                    &mut b2_d,
                    &mut b2_l,
                );
                j += 2;
            }
            if j < k_cand {
                let c_last = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                let d_last = clustering::placement_distance_f32(kernel, vec, c_last);
                update_top2_f32(
                    d_src, d_last, nbr_buf[j], &mut b1_d, &mut b1_l, &mut b2_d, &mut b2_l,
                );
            }
            if b1_l != u32::MAX {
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
            }
        }
    } else {
        for &row_idx in members {
            let vec = rows.vector(rows.rows[row_idx].vec_slot);
            let d_src = kernel.placement_distances_validated([vec], c_src)[0];
            let mut b1 = (d_src, u32::MAX);
            let mut b2 = (d_src, u32::MAX);
            for (j, &nbr) in nbr_buf.iter().enumerate() {
                let c = &packed_centers[(1 + j) * dim..(2 + j) * dim];
                let d = kernel.placement_distances_validated([vec], c)[0];
                if !compare_finite(d, d_src).is_lt() {
                    continue;
                }
                let ord1 = compare_finite(d, b1.0);
                if ord1.is_lt() || (ord1.is_eq() && nbr < b1.1) {
                    b2 = b1;
                    b1 = (d, nbr);
                } else {
                    let ord2 = compare_finite(d, b2.0);
                    if ord2.is_lt() || (ord2.is_eq() && nbr < b2.1) {
                        b2 = (d, nbr);
                    }
                }
            }
            if b1.1 != u32::MAX {
                let g1 = d_src - b1.0;
                if g1 > 0.0 {
                    let d2 = if b2.1 != u32::MAX && d_src - b2.0 > 0.0 {
                        b2.1
                    } else {
                        u32::MAX
                    };
                    out.push(LocalMove {
                        g1,
                        row_idx: row_idx as u32,
                        src: src as u32,
                        d1: b1.1,
                        d2,
                    });
                }
            }
        }
    }
}

/// Runs flat intra-shard balanced Lloyd passes over one Tree Key's leaves inside a Coarse Shard.
///
/// Each round discovers intra-shard neighbors via tiled `f32`, scores active leaves in `4x2`
/// `f32` tiles with exact `f64` gain verification, applies capacity-safe Pass 1 (with top-2
/// fallback) plus capacity-neutral Pass 2 mutual swaps, updates `owner[row_idx]` in place,
/// recomputes dirty `f64` centroids, skips clean leaves in `round >= 1`, and stops early once
/// moved fraction falls below `0.1%`.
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

        let mut moves: Vec<LocalMove> = if parallelism > 1 && active_leaves.len() >= 4 {
            let batches = parallel_chunks(&active_leaves, parallelism, |_, chunk| {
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
            })?;
            let total_cap: usize = batches.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total_cap);
            for batch in batches {
                merged.extend_from_slice(&batch);
            }
            merged
        } else {
            let mut local_moves = Vec::new();
            let mut nbr_buf = Vec::new();
            let mut packed = Vec::new();
            for &src in &active_leaves {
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
            local_moves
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
    pub tree_bucket: u32,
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
    pub tree_buckets: u32,
    pub assigned: Vec<Vec<AssignedLeafKey>>,
    pub trees: Vec<TreePlanEntry>,
}

/// Encoded RecordLocation KV batch together with its KV and membership `LtHash` digests.
pub(crate) type EncodedLocationBatch = (Vec<(Bytes, Bytes)>, LtHash, LtHash);

pub(crate) type InternalNodePlan = (
    PartitionKey,
    u32,
    PartitionCentroid,
    Vec<(PartitionKey, PartitionCentroid)>,
);

type EncodedNodeBatch = (Vec<(Bytes, Bytes)>, LtHash, LtHash, LtHash);

/// Assigns deterministic per-tree PartitionKeys across per-shard `TreeKey` iterators (`1` if
/// single-leaf root, else `2 ..= 1 + total_leaves` per tree) and sizes `tree_buckets` from the
/// actual distinct tree count (`1..=64`) with deterministic round-robin assignment so every
/// bucket is populated whenever at least one tree exists.
pub(crate) fn assign_leaf_partition_keys<'a, S, I>(
    shards: &'a [S],
    leaves_of: impl Fn(&'a S) -> I,
) -> Result<(Vec<Vec<AssignedLeafKey>>, Vec<TreePlanEntry>, u32)>
where
    I: IntoIterator<Item = &'a TreeKey>,
{
    let mut tree_leaf_totals: BTreeMap<Bytes, (TreeKey, u64)> = BTreeMap::new();
    for shard in shards {
        for tk in leaves_of(shard) {
            let entry = tree_leaf_totals
                .entry(Bytes::copy_from_slice(tk.as_bytes()))
                .or_insert_with(|| (tk.clone(), 0));
            entry.1 = entry
                .1
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
    }

    let tree_buckets = tree_leaf_totals.len().clamp(1, 64) as u32;
    let mut trees = Vec::with_capacity(tree_leaf_totals.len());
    let mut tree_state: BTreeMap<Bytes, (u32, u64, u64)> = BTreeMap::new();
    for (idx, (raw, (tk, total))) in tree_leaf_totals.into_iter().enumerate() {
        let tree_id = u32::try_from(idx).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let cursor = if total == 1 { 1 } else { 2 };
        trees.push(TreePlanEntry {
            tree_bucket: (idx % tree_buckets as usize) as u32,
            tree_key: tk,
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
    Ok((assigned, trees, tree_buckets))
}

/// Encoded outputs from one Coarse Shard's final leaves.
pub(crate) struct EncodedLeafShard {
    pub records: u64,
    pub kvs: Vec<(Bytes, Bytes)>,
    pub kv_lthash: LtHash,
    pub membership_lthash: LtHash,
    pub edge_def_lthash: LtHash,
}

/// Encodes all Leaf Partitions of one Coarse Shard into canonical KV bytes, expanding
/// `PartitionSynopsis` inline and computing homomorphic membership, centroid, and optional
/// KV digests.
pub(crate) fn encode_leaf_shard(
    manifest: &IndexManifest,
    shard: &ShardState,
    assigned: &[AssignedLeafKey],
    hard_limits: HardLimits,
    compute_kv_lthash: bool,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedLeafShard> {
    if shard.leaves.len() != assigned.len() {
        return Err(corrupt());
    }
    let config = manifest.config();
    let has_fields = !config.fields().is_empty();
    let has_synopsis = manifest.has_synopsis();
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut records = 0_u64;
    let mut acc = KvAccumulator::new(compute_kv_lthash);
    let mut membership_lthash = LtHash::ZERO;
    let mut edge_def_lthash = LtHash::ZERO;

    for (leaf, &ak) in shard.leaves.iter().zip(assigned) {
        check()?;
        let (pk, tk) = (ak.partition_key, &leaf.tree_key);
        let count =
            u32::try_from(leaf.members.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        records += u64::from(count);

        let mut synopsis = has_synopsis.then(|| PartitionSynopsis::empty(manifest));
        let mut leaf_entry_kvs = Vec::with_capacity(leaf.members.len());
        for &row_idx in &leaf.members {
            let row = &shard.rows.rows[row_idx];
            let leaf_fields = if has_fields {
                if row.fields.is_empty() {
                    return Err(corrupt());
                }
                let (decoded_id, decoded_fields) =
                    source::decode_row_meta(config, row.fields.clone())?;
                if decoded_id != row.id {
                    return Err(corrupt());
                }
                manifest
                    .project_leaf_fields(&decoded_fields)
                    .map_err(|_| corrupt())?
            } else if row.fields.is_empty() {
                Box::<[Value]>::default()
            } else {
                return Err(corrupt());
            };
            if let Some(syn) = synopsis.as_mut() {
                syn.expand(manifest, &leaf_fields)?;
            }
            let rabitq = RaBitQ::quantize_validated(shard.rows.vector(row.vec_slot))?;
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
                PersistentValue::LeafEntry(LeafEntry::new_validated(
                    row.id.clone(),
                    leaf_fields,
                    rabitq,
                )),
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
            PersistentValue::PartitionHeader(PartitionHeader::new(
                1,
                count,
                1,
                PartitionState::Ready,
            )?),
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
            LogicalKey::State {
                index: index_id,
                tree_key: tk.clone(),
                partition: pk,
            },
            PersistentValue::PartitionState(PartitionTransition::Ready {
                started_at_unix_millis: 0,
            }),
        )?;

        if !ak.is_single_leaf_root {
            let centroid_kv = encode_kv(
                codec,
                hard_limits,
                LogicalKey::Centroid {
                    index: index_id,
                    tree_key: tk.clone(),
                    partition: pk,
                },
                PersistentValue::PartitionCentroid(leaf.centroid.clone()),
            )?;
            edge_def_lthash.add_assign(LtHash::from_edge(
                tk.as_bytes(),
                pk,
                PartitionCentroid::encoded_payload_slice(&centroid_kv.1)?,
            ));
            acc.push(centroid_kv);
        }

        for kv in leaf_entry_kvs {
            acc.push(kv);
        }
    }

    // Leaves are emitted in ascending `(tree_key, partition_key)` order, subkinds follow
    // `Header(0) < Synopsis(1) < State(2) < Centroid(3) < LeafEntry(4)`, and `leaf.members`
    // is strictly sorted by `Record ID`.
    debug_assert!(acc.kvs.windows(2).all(|w| w[0].0 < w[1].0));
    Ok(EncodedLeafShard {
        records,
        kvs: acc.kvs,
        kv_lthash: acc.kv_lthash,
        membership_lthash,
        edge_def_lthash,
    })
}

/// Encodes all `Record`, `Payload`, and `RecordLocation` entries in one disjoint Record-ID
/// bucket in strict ascending `[index, 0x01, escaped_id, subkind]` key order.
pub(crate) fn encode_record_group_bucket(
    manifest: &IndexManifest,
    seg_reader: &mut SegmentFileReader,
    mut id_refs: Vec<IdFrameEntry>,
    mut locations: Vec<(Bytes, TreeKey, PartitionKey)>,
    hard_limits: HardLimits,
    compute_kv_lthash: bool,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedLocationBatch> {
    if id_refs.len() != locations.len() {
        return Err(corrupt());
    }
    if !id_refs.windows(2).all(|w| w[0].0 < w[1].0) {
        id_refs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if id_refs.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error::new(ErrorKind::RecordAlreadyExists));
        }
    }
    locations.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if locations.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(corrupt());
    }
    for ((id_a, _), (id_b, _, _)) in id_refs.iter().zip(locations.iter()) {
        if id_a != id_b {
            return Err(corrupt());
        }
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
        kv_lthash: LtHash::ZERO,
        compute_kv_lthash,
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
    Ok((acc.kvs, acc.kv_lthash, location_lthash))
}

/// Encoded upper-tree output (`TreeManifest` + internal partitions + local HNSW graphs).
pub(crate) struct EncodedUpperTree {
    pub partitions: u64,
    pub kvs: Vec<(Bytes, Bytes)>,
    pub kv_lthash: LtHash,
    pub edge_def_lthash: LtHash,
    pub edge_ref_lthash: LtHash,
}

/// Planned upper-tree `TreeManifest` KV and bottom-up internal partitions sorted by `PartitionKey`.
pub(crate) struct UpperTreePlan {
    pub tree_manifest_kv: (Bytes, Bytes),
    pub internal_nodes: Vec<InternalNodePlan>,
}

/// Plans internal levels (`level >= 2`) and encodes `TreeManifest` for one tree with
/// explicit partitioning parallelism.
#[expect(
    clippy::too_many_arguments,
    reason = "upper-tree planner binds manifest, tree key, leaf count, children, sampling, limits, parallelism, and cancellation"
)]
pub(crate) fn plan_upper_tree_with_parallelism(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    total_leaves: u64,
    mut children: Vec<(PartitionKey, PartitionCentroid)>,
    sample_items: usize,
    hard_limits: HardLimits,
    parallelism: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<UpperTreePlan> {
    check()?;
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);

    if total_leaves == 1 {
        let tree_manifest_kv = encode_kv(
            codec,
            hard_limits,
            LogicalKey::TreeManifest {
                index: index_id,
                tree_key: tree_key.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(PartitionKey::new(1)?)),
        )?;
        return Ok(UpperTreePlan {
            tree_manifest_kv,
            internal_nodes: Vec::new(),
        });
    }

    let config = manifest.config();
    let kernel = kernel_for(manifest)?;
    let max_internal = config.max_internal_partition_entries() as usize;
    let min_internal = u64::from(config.min_internal_partition_entries());

    children.sort_unstable_by_key(|(pk, _)| *pk);
    let mut high_water = 1 + total_leaves;
    let mut level = 2_u32;
    let mut internal_nodes: Vec<InternalNodePlan> = Vec::new();

    loop {
        check()?;
        if children.len() <= max_internal {
            let centroid = kernel.centroid_mean(children.iter().map(|(_, c)| c.components()), 2)?;
            internal_nodes.push((PartitionKey::new(1)?, level, centroid, children));
            break;
        }
        let mut tagged: Vec<(usize, (PartitionKey, PartitionCentroid))> =
            children.into_iter().map(|item| (0, item)).collect();
        let groups = partition_recursively(
            &kernel,
            sample_items,
            min_internal,
            max_internal,
            parallelism,
            &mut tagged,
            &|group| {
                let owned: Vec<_> = group.iter().map(|(_, item)| item.clone()).collect();
                let centroid =
                    kernel.centroid_mean(owned.iter().map(|(_, c)| c.components()), 2)?;
                Ok((centroid, owned))
            },
            check,
        )?;
        let mut next_level_children = Vec::with_capacity(groups.len());
        for (centroid, owned) in groups {
            high_water = high_water
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let pk = PartitionKey::new(high_water)?;
            next_level_children.push((pk, centroid.clone()));
            internal_nodes.push((pk, level, centroid, owned));
        }
        next_level_children.sort_unstable_by_key(|(pk, _)| *pk);
        children = next_level_children;
        level = level
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    }
    internal_nodes.sort_unstable_by_key(|(pk, ..)| *pk);
    let tree_manifest_kv = encode_kv(
        codec,
        hard_limits,
        LogicalKey::TreeManifest {
            index: index_id,
            tree_key: tree_key.clone(),
        },
        PersistentValue::TreeManifest(TreeManifest::new(PartitionKey::new(high_water)?)),
    )?;
    Ok(UpperTreePlan {
        tree_manifest_kv,
        internal_nodes,
    })
}

/// Encodes a slice of planned internal partitions and builds their partition-local HNSW graphs.
#[expect(
    clippy::too_many_arguments,
    reason = "internal node encoder binds manifest, tree key, planned nodes, graph budget, limits, parallelism, KV digest mode, and cancellation"
)]
pub(crate) fn encode_upper_tree_nodes(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    internal_nodes: &[InternalNodePlan],
    graph_budget: &GraphMemoryBudget,
    hard_limits: HardLimits,
    parallelism: usize,
    compute_kv_lthash: bool,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<EncodedUpperTree> {
    check()?;
    if internal_nodes.is_empty() {
        return Ok(EncodedUpperTree {
            partitions: 0,
            kvs: Vec::new(),
            kv_lthash: LtHash::ZERO,
            edge_def_lthash: LtHash::ZERO,
            edge_ref_lthash: LtHash::ZERO,
        });
    }
    let index_id = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let kernel = kernel_for(manifest)?;
    let workers = parallelism.max(1).min(internal_nodes.len());

    let node_results: Vec<EncodedNodeBatch> =
        parallel_chunks(internal_nodes, workers, |_, chunk| {
            let mut acc = KvAccumulator::new(compute_kv_lthash);
            let mut def_lt = LtHash::ZERO;
            let mut ref_lt = LtHash::ZERO;

            for (pk, node_level, centroid, node_children) in chunk {
                check()?;
                let count = u32::try_from(node_children.len())
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
                let header = PartitionHeader::new(*node_level, count, 1, PartitionState::Ready)?;
                acc.push_encoded(
                    codec,
                    hard_limits,
                    LogicalKey::Header {
                        index: index_id,
                        tree_key: tree_key.clone(),
                        partition: *pk,
                    },
                    PersistentValue::PartitionHeader(header),
                )?;
                acc.push_encoded(
                    codec,
                    hard_limits,
                    LogicalKey::State {
                        index: index_id,
                        tree_key: tree_key.clone(),
                        partition: *pk,
                    },
                    PersistentValue::PartitionState(PartitionTransition::Ready {
                        started_at_unix_millis: 0,
                    }),
                )?;
                if pk.get() != 1 {
                    let c_kv = encode_kv(
                        codec,
                        hard_limits,
                        LogicalKey::Centroid {
                            index: index_id,
                            tree_key: tree_key.clone(),
                            partition: *pk,
                        },
                        PersistentValue::PartitionCentroid(centroid.clone()),
                    )?;
                    def_lt.add_assign(LtHash::from_edge(
                        tree_key.as_bytes(),
                        *pk,
                        PartitionCentroid::encoded_payload_slice(&c_kv.1)?,
                    ));
                    acc.push(c_kv);
                }

                let mut typed_children = Vec::with_capacity(node_children.len());
                for (child_pk, child_centroid) in node_children {
                    let ce = ChildEntry::from_centroid(*child_pk, child_centroid.clone());
                    let ce_kv = encode_kv(
                        codec,
                        hard_limits,
                        LogicalKey::ChildEntry {
                            index: index_id,
                            tree_key: tree_key.clone(),
                            partition: *pk,
                            child: *child_pk,
                        },
                        PersistentValue::ChildEntry(ce.clone()),
                    )?;
                    ref_lt.add_assign(LtHash::from_edge(
                        tree_key.as_bytes(),
                        *child_pk,
                        ChildEntry::encoded_centroid_slice(&ce_kv.1)?,
                    ));
                    acc.push(ce_kv);
                    typed_children.push(ce);
                }

                build_internal_graph(
                    manifest,
                    &kernel,
                    tree_key,
                    *pk,
                    header,
                    &typed_children,
                    graph_budget,
                    hard_limits,
                    check,
                    |gkv| acc.push(gkv),
                )?;
            }
            Ok((acc.kvs, acc.kv_lthash, def_lt, ref_lt))
        })?;

    let mut kv_lthash = LtHash::ZERO;
    let mut edge_def_lthash = LtHash::ZERO;
    let mut edge_ref_lthash = LtHash::ZERO;
    let mut kvs = Vec::new();

    for (part_kvs, kv_lt, def_lt, ref_lt) in node_results {
        kv_lthash.add_assign(kv_lt);
        edge_def_lthash.add_assign(def_lt);
        edge_ref_lthash.add_assign(ref_lt);
        kvs.extend(part_kvs);
    }
    // `internal_nodes` is strictly ascending by `PartitionKey`, `parallel_chunks` preserves
    // chunk order, and within each node subkinds follow
    // `Header(0) < State(2) < Centroid(3) < ChildEntry(5, child ASC) < GraphDescriptor(6) < GraphChunk(7, chunk ASC)`.
    debug_assert!(kvs.windows(2).all(|w| w[0].0 < w[1].0));

    Ok(EncodedUpperTree {
        partitions: internal_nodes.len() as u64,
        kvs,
        kv_lthash,
        edge_def_lthash,
        edge_ref_lthash,
    })
}

struct KvAccumulator {
    kvs: Vec<(Bytes, Bytes)>,
    kv_lthash: LtHash,
    compute_kv_lthash: bool,
}

impl KvAccumulator {
    fn new(compute_kv_lthash: bool) -> Self {
        Self {
            kvs: Vec::new(),
            kv_lthash: LtHash::ZERO,
            compute_kv_lthash,
        }
    }

    fn push(&mut self, kv: (Bytes, Bytes)) {
        if self.compute_kv_lthash {
            self.kv_lthash.add_assign(LtHash::from_kv(&kv.0, &kv.1));
        }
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

    fn compact_row(&mut self, has_fields: bool, row: &CompactMeta, vec: &[f32]) -> Result<()> {
        if has_fields == row.fields.is_empty() {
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

    fn centroid(&mut self, dim: usize, centroid: &PartitionCentroid) -> Result<()> {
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

    pub(crate) fn expect_magic(&mut self, magic: &[u8]) -> Result<()> {
        if self.take(magic.len())? != magic {
            return Err(corrupt());
        }
        Ok(())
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

    fn centroid(&mut self, dim: usize) -> Result<PartitionCentroid> {
        let components = self.f32s(dim)?;
        let dispersion = self.canonical_f64()?;
        PartitionCentroid::with_dispersion(components, dispersion).map_err(|_| corrupt())
    }

    fn compact_row(
        &mut self,
        has_fields: bool,
        tree_types: &[DataType],
        vec_buf: &mut [f32],
    ) -> Result<(TreeKey, Bytes, Bytes)> {
        let tree_key = self.tree_key(tree_types)?;
        let id = self.bytes(1, MAX_RECORD_ID_BYTES)?;
        let fields = self.bytes(0, MAX_VALUE_BYTES)?;
        if has_fields == fields.is_empty() {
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

/// Writes `body` followed by an 8-byte big-endian `xxh3_64` trailer, returning `Ok(None)`
/// when `create_if_absent` is true and a peer already published `path`.
pub(crate) fn write_checksummed_bytes(
    path: &Path,
    body: &[u8],
    create_if_absent: bool,
    quota: &ScratchQuota,
    check: &dyn Fn() -> Result<()>,
) -> Result<Option<u64>> {
    let checksum = xxh3_64(body);
    let total_len = (body.len() as u64)
        .checked_add(8)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    quota.write_exact_inner(path, total_len, create_if_absent, check, |w| {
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

#[derive(Clone, Copy)]
struct IndexedSliceEntry {
    offset: u64,
    len: u64,
    checksum: u64,
    items: u64,
}

type CachedIndexedFile = (File, Vec<IndexedSliceEntry>);
type IndexedCacheMap = HashMap<PathBuf, (Arc<CachedIndexedFile>, u64)>;

/// Bounded thread-safe LRU cache of open indexed-slice scratch files and parsed header tables.
pub(crate) struct IndexedFileCache {
    capacity: usize,
    state: Mutex<(IndexedCacheMap, u64)>,
}

impl IndexedFileCache {
    #[must_use]
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            state: Mutex::new((HashMap::with_capacity(capacity), 0)),
        }
    }

    /// Reads and checksum-verifies `slice_idx` from `path`, caching the open `File` and header table.
    pub(crate) fn read_slice(
        &self,
        path: &Path,
        slice_idx: usize,
        max_slices: usize,
    ) -> Result<Option<Vec<u8>>> {
        let cached = self.get_or_open(path, max_slices)?;
        if cached.1.len() > max_slices || slice_idx >= cached.1.len() {
            return Err(corrupt());
        }
        let entry = cached.1[slice_idx];
        if entry.len == 0 {
            return Ok(None);
        }
        let mut buf = vec![0_u8; usize::try_from(entry.len).map_err(|_| corrupt())?];
        read_at_exact(&cached.0, &mut buf, entry.offset)?;
        if xxh3_64(&buf) != entry.checksum {
            return Err(corrupt());
        }
        Ok(Some(buf))
    }

    /// Returns per-slice item counts from the cached header table of `path`.
    pub(crate) fn read_counts(&self, path: &Path, expected_slices: usize) -> Result<Vec<u64>> {
        if expected_slices > MAX_TOTAL_SHARDS {
            return Err(corrupt());
        }
        let cached = self.get_or_open(path, expected_slices)?;
        if cached.1.len() != expected_slices {
            return Err(corrupt());
        }
        cached
            .1
            .iter()
            .map(|e| {
                if (e.len == 0) != (e.items == 0) {
                    Err(corrupt())
                } else {
                    Ok(e.items)
                }
            })
            .collect()
    }

    pub(crate) fn invalidate(&self, path: &Path) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .remove(path);
    }

    pub(crate) fn clear(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .clear();
    }

    fn get_or_open(&self, path: &Path, max_slices: usize) -> Result<Arc<CachedIndexedFile>> {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.0.contains_key(path) {
                st.1 = st.1.wrapping_add(1);
                let tick = st.1;
                let entry = st.0.get_mut(path).expect("checked entry");
                entry.1 = tick;
                return Ok(Arc::clone(&entry.0));
            }
        }
        // Open and validate the header table outside the lock so misses do not serialize on I/O.
        let opened = Arc::new(open_and_parse_indexed_file(path, max_slices)?);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.wrapping_add(1);
        let tick = st.1;
        if let Some(existing) = st.0.get_mut(path) {
            existing.1 = tick;
            return Ok(Arc::clone(&existing.0));
        }
        if st.0.len() >= self.capacity
            && let Some(lru) =
                st.0.iter()
                    .min_by_key(|(_, (_, t))| *t)
                    .map(|(k, _)| k.clone())
        {
            st.0.remove(&lru);
        }
        st.0.insert(path.to_path_buf(), (Arc::clone(&opened), tick));
        Ok(opened)
    }
}

fn open_and_parse_indexed_file(path: &Path, max_slices: usize) -> Result<CachedIndexedFile> {
    let file = File::open(path).map_err(io_error)?;
    let file_len = file.metadata().map_err(io_error)?.len();
    if file_len < 4 {
        return Err(corrupt());
    }
    let mut count_b = [0_u8; 4];
    read_at_exact(&file, &mut count_b, 0)?;
    let count = u32::from_be_bytes(count_b) as usize;
    let table_bytes = (count as u64)
        .checked_mul(INDEX_ENTRY_BYTES)
        .ok_or_else(corrupt)?;
    let body_min_offset = 4_u64.checked_add(table_bytes).ok_or_else(corrupt)?;
    if count > max_slices.max(MAX_TOTAL_SHARDS) || body_min_offset > file_len {
        return Err(corrupt());
    }
    let mut table = vec![0_u8; table_bytes as usize];
    read_at_exact(&file, &mut table, 4)?;
    let mut r = ScratchCursor::new(&table);
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let (offset, len, checksum, items) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?);
        if (len == 0 && checksum != 0)
            || (len > 0
                && (offset < body_min_offset
                    || offset.checked_add(len).is_none_or(|end| end > file_len)))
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
    Ok((file, entries))
}

pub(crate) fn encode_id_entries(items: &[IdFrameEntry]) -> Result<Vec<u8>> {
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
    Ok((!config.fields().is_empty(), dim, min_bytes))
}

fn encode_counted_slices<T>(
    items: &[T],
    count_of: impl Fn(&T) -> usize,
    mut encode: impl FnMut(&T, &mut ScratchWriter) -> Result<()>,
) -> Result<(Vec<Vec<u8>>, Vec<u64>)> {
    let _ = u32::try_from(items.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let mut raw_slices = Vec::with_capacity(items.len());
    let mut counts = Vec::with_capacity(items.len());
    for item in items {
        let mut w = ScratchWriter::new();
        let n = count_of(item);
        let count = if n == 0 {
            0
        } else {
            let c = w.len_u32(n)?;
            encode(item, &mut w)?;
            c
        };
        counts.push(u64::from(count));
        raw_slices.push(w.into_bytes());
    }
    Ok((raw_slices, counts))
}

pub(crate) fn encode_shard_slices(
    manifest: &IndexManifest,
    shards: &[ShardRows],
) -> Result<(Vec<Vec<u8>>, Vec<u64>)> {
    let has_fields = !manifest.config().fields().is_empty();
    encode_counted_slices(
        shards,
        |s| s.rows.len(),
        |shard, w| {
            for row in &shard.rows {
                w.compact_row(has_fields, row, shard.vector(row.vec_slot))?;
            }
            Ok(())
        },
    )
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
    let (has_fields, dim, min_row_bytes) = row_codec_params(manifest, 12)?;
    let (types, type_count) = manifest.tree_key_types();
    r.check_min_items(rows, min_row_bytes)?;
    dst.rows.reserve(rows.min(65_536));
    dst.vectors.reserve(rows.min(65_536).saturating_mul(dim));
    let mut vec_f32 = vec![0.0_f32; dim];
    for _ in 0..rows {
        let (tree_key, id, fields) =
            r.compact_row(has_fields, &types[..type_count], &mut vec_f32)?;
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

pub(crate) type EncodedShardState = (Vec<u8>, Option<(Vec<u8>, Vec<Vec<u8>>)>);

pub(crate) fn encode_shard_state(
    manifest: &IndexManifest,
    plan: &ShardPlan,
    state: &ShardState,
) -> Result<EncodedShardState> {
    let config = manifest.config();
    let has_fields = !config.fields().is_empty();
    let dim = config.dimension();
    let mut centers_w = ScratchWriter::new();
    centers_w.len_u32(state.leaves.len())?;
    for leaf in &state.leaves {
        centers_w.sized(leaf.tree_key.as_bytes())?;
        centers_w.len_u32(leaf.members.len())?;
        centers_w.centroid(dim, &leaf.centroid)?;
    }
    let centers_buf = centers_w.into_bytes();
    if state.leaves.is_empty() {
        return Ok((centers_buf, None));
    }

    let mut shard_w = ScratchWriter::new();
    shard_w.len_u32(state.rows.rows.len())?;
    for row in &state.rows.rows {
        shard_w.compact_row(has_fields, row, state.rows.vector(row.vec_slot))?;
    }
    shard_w.len_u32(state.leaves.len())?;
    let mut loc_writers: Vec<ScratchWriter> = (0..plan.id_bucket_count() as usize)
        .map(|_| ScratchWriter::new())
        .collect();
    for (local_l, leaf) in state.leaves.iter().enumerate() {
        shard_w.len_u32(leaf.members.len())?;
        for &row_idx in &leaf.members {
            shard_w.len_u32(row_idx)?;
            let id = &state.rows.rows[row_idx].id;
            let dst = &mut loc_writers[plan.id_bucket(id) as usize];
            dst.sized(id)?;
            dst.u32(local_l as u32);
        }
    }
    let loc_slices = loc_writers
        .into_iter()
        .map(ScratchWriter::into_bytes)
        .collect();
    Ok((centers_buf, Some((shard_w.into_bytes(), loc_slices))))
}

pub(crate) fn decode_shard_centers(
    raw: &[u8],
    manifest: &IndexManifest,
) -> Result<Vec<(TreeKey, usize, PartitionCentroid)>> {
    let mut r = ScratchCursor::new(raw);
    let count = r.u32()? as usize;
    let (_, dim, min_entry_bytes) = row_codec_params(manifest, 16)?;
    r.check_min_items(count, min_entry_bytes)?;
    let (types, type_count) = manifest.tree_key_types();
    let mut out = Vec::with_capacity(count.min(65_536));
    for _ in 0..count {
        out.push((
            r.tree_key(&types[..type_count])?,
            r.u32()? as usize,
            r.centroid(dim)?,
        ));
    }
    r.finish()?;
    Ok(out)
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
    for (tree_key, expected_count, centroid) in centers {
        let m_count = r.u32()? as usize;
        seen_members = seen_members.checked_add(m_count).ok_or_else(corrupt)?;
        if m_count != expected_count || seen_members > rows.rows.len() {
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

pub(crate) fn decode_locations_slice(
    raw: &[u8],
    shard_assigned: &[AssignedLeafKey],
    trees: &[TreePlanEntry],
    out: &mut Vec<(Bytes, TreeKey, PartitionKey)>,
) -> Result<()> {
    let mut r = ScratchCursor::new(raw);
    while !r.is_empty() {
        let id = r.bytes(1, MAX_RECORD_ID_BYTES)?;
        let ak = shard_assigned.get(r.u32()? as usize).ok_or_else(corrupt)?;
        let tk = &trees.get(ak.tree_id as usize).ok_or_else(corrupt)?.tree_key;
        out.push((id, tk.clone(), ak.partition_key));
    }
    r.finish()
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
        let kernel = kernel_for(&manifest).unwrap();
        let tk = TreeKey::encode(&[], &[]).unwrap();
        let n = 1_400_usize;
        assert!(n >= PARALLEL_PARTITION_MIN_ITEMS);
        let mut rows = ShardRows::new(8);
        for i in 0..n {
            let id = Bytes::copy_from_slice(&(i as u32).to_be_bytes());
            let fields = [Value::string(format!("t{}", i % 7)).unwrap()];
            let packed = Bytes::from(source::encode_row_meta(&config, &id, &fields).unwrap());
            let raw: Vec<f32> = (0..8)
                .map(|d| ((i * 17 + d * 31) % 97) as f32 / 10.0)
                .collect();
            rows.push_packed(tk.clone(), id, packed, &kernel.preprocess(&raw).unwrap());
        }
        let mut last_seq = None;
        for rounds in [0_u8, 2] {
            let seq = build_shard_leaves_with_parallelism(
                &manifest,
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

        let (assigned, _, _) = assign_leaf_partition_keys(&[seq.leaves.as_slice()], |l| {
            l.iter().map(|leaf| &leaf.tree_key)
        })
        .unwrap();
        let mut bad = seq;
        bad.rows.rows[0].fields = Bytes::from_static(b"\x04bad");
        let limits = HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        };
        assert_eq!(
            encode_leaf_shard(&manifest, &bad, &assigned[0], limits, true, &|| Ok(()))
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
                centroid: PartitionCentroid::with_dispersion(vec![1.0, 0.0], 0.125).unwrap(),
                members: vec![0],
            }],
        };
        let plan = ShardPlan {
            id_bounds: Vec::new(),
            heavy_trees: Vec::new(),
            light_shard_start: 0,
            light_shard_count: 1,
            total_shards: 1,
            target_shard_rows: 16,
        };
        let (centers_raw, _) = encode_shard_state(&m2, &plan, &st).unwrap();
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
                centroid: PartitionCentroid::new(vec![4.5]),
                members: vec![0, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: PartitionCentroid::new(vec![5.5]),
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
                centroid: PartitionCentroid::new(vec![0.0]),
                members: vec![0, 1, 2],
            },
            ShardLeaf {
                tree_key: tk.clone(),
                centroid: PartitionCentroid::new(vec![5.0 * scale]),
                members: vec![3, 4], // Full at `max_leaf = 2`.
            },
            ShardLeaf {
                tree_key: tk,
                centroid: PartitionCentroid::new(vec![3.0 * scale]),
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
            expected.sort_by(|a, b| compare_finite_f32(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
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
    fn indexed_file_cache_evicts_lru_and_validates_checksums() {
        let dir = tempfile::tempdir().unwrap();
        let quota = ScratchQuota::new(1024 * 1024).with_fsync(false);
        let ok = || Ok(());
        let (p0, p1, p2) = (
            dir.path().join("i0"),
            dir.path().join("i1"),
            dir.path().join("i2"),
        );
        write_indexed_slices(
            &p0,
            &[b"alpha".to_vec(), Vec::new(), b"gamma".to_vec()],
            Some(&[1, 0, 3]),
            &quota,
            &ok,
        )
        .unwrap();
        write_indexed_slices(&p1, &[b"one".to_vec(), b"two".to_vec()], None, &quota, &ok).unwrap();
        write_indexed_slices(&p2, &[b"three".to_vec()], Some(&[7]), &quota, &ok).unwrap();

        let cache = IndexedFileCache::new(2);
        assert_eq!(cache.read_counts(&p0, 3).unwrap(), vec![1, 0, 3]);
        assert_eq!(
            cache.read_slice(&p0, 0, MAX_TOTAL_SHARDS).unwrap(),
            Some(b"alpha".to_vec())
        );
        assert_eq!(cache.read_slice(&p0, 1, MAX_TOTAL_SHARDS).unwrap(), None);
        assert_eq!(
            cache.read_slice(&p1, 1, MAX_TOTAL_SHARDS).unwrap(),
            Some(b"two".to_vec())
        );
        // Touch p0 so p1 becomes LRU victim when opening p2.
        assert_eq!(
            cache.read_slice(&p0, 2, MAX_TOTAL_SHARDS).unwrap(),
            Some(b"gamma".to_vec())
        );
        assert_eq!(
            cache.read_slice(&p2, 0, MAX_TOTAL_SHARDS).unwrap(),
            Some(b"three".to_vec())
        );
        let st = cache.state.lock().unwrap();
        assert!(
            st.0.len() == 2
                && st.0.contains_key(&p0)
                && !st.0.contains_key(&p1)
                && st.0.contains_key(&p2)
        );
        drop(st);
        let mut raw = fs::read(&p2).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        fs::write(&p2, &raw).unwrap();
        cache.invalidate(&p2);
        assert_eq!(
            cache
                .read_slice(&p2, 0, MAX_TOTAL_SHARDS)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
