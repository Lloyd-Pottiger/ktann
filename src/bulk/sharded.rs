//! Sharded segment ingestion, leaf construction, bounded halo refinement,
//! direct serving KV encoding, and checksummed scratch codecs.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{DataType, Error, ErrorKind, MAX_RECORD_ID_BYTES, PartitionKey, Result, Value};
use crate::maintenance::routing::kernel_for;
use crate::refinement::{
    LeafCenter, LeafNeighbors, RefineLeaf, accept_moves, best_move, candidate_scratch_bytes,
    leaf_neighbors, mean, refine_leaves,
};
use crate::search::numeric::VectorKernel;
use crate::search::rabitq::RaBitQ7;
use crate::storage::backend::HardLimits;
use crate::storage::keys::{self, LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafEntry, MAX_VALUE_BYTES, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue, RecordLocation,
    TreeManifest, ValueCodec, source,
};

use super::digest::LtHash;
use super::files::{
    SegmentFileReader, corrupt, io_error, make_temp_path, read_at_exact, sync_parent_dir,
    write_temp_file_with_sync,
};
use super::graphs::{GraphMemoryBudget, build_internal_graph};
use super::input::InputSnapshot;
use super::plan::{MAX_TOTAL_SHARDS, SAMPLE_SEED, ShardPlan, nearest_center, train_centers};

pub(crate) const MAX_HALO_LEAVES_CAP: usize = 32_768;
pub(crate) const INDEX_ENTRY_BYTES: u64 = 32; // `(offset: u64, len: u64, xxh3_64: u64, count: u64)`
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

    let mut rows_by_shard: Vec<ShardRows> = (0..num_shards).map(|_| ShardRows::new(dim)).collect();
    let mut ids_by_bucket = vec![Vec::new(); num_buckets];
    let mut records = 0_u64;
    let mut vec_buf = vec![0.0_f32; dim];
    let mut rot_buf = vec![0.0_f32; dim];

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

            let tree_key = match &empty_tree_key {
                Some(tk) => tk.clone(),
                None => source::project_tree_key(manifest, &fields)?,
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

            kernel.preprocess_into(&vec_buf, &mut rot_buf)?;
            let shard = plan.route_shard(&kernel, &tree_key, &rot_buf) as usize;
            rows_by_shard[shard].push_packed(tree_key, id, packed_fields, &rot_buf);
            records = records
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
    }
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
            let origin = &heavy.centers[under];
            let best_target = (0..active.len())
                .filter(|&other| other != under && active[other] > 0)
                .min_by(|&a, &b| {
                    let da = kernel.routing_distances_validated([&heavy.centers[a]], origin)[0];
                    let db = kernel.routing_distances_validated([&heavy.centers[b]], origin)[0];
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

impl LeafCenter for ShardLeaf {
    fn center(&self) -> &[f32] {
        self.centroid.components()
    }
}

impl RefineLeaf for ShardLeaf {
    fn members(&self) -> &[usize] {
        &self.members
    }

    fn set_refined(&mut self, centroid: PartitionCentroid, members: Vec<usize>) {
        self.centroid = centroid;
        self.members = members;
    }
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
    let cap = sample_items.max(2);
    let sample: Vec<(Bytes, Box<[f32]>)> = if items.len() <= cap {
        items
            .iter()
            .map(|(_, it)| (it.sample_key(), Box::from(it.vec())))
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
            .map(|(_, id_bytes, pos)| (id_bytes, Box::from(items[pos].1.vec())))
            .collect()
    };

    let desired = (items.len() as u64).div_ceil(max_cap as u64).min(8) as usize;
    let max_feasible_k = (items.len() / (min_cap.max(1) as usize)).max(2);
    let k = sample.len().min(desired).min(max_feasible_k).max(2);
    let centers = train_centers(kernel, sample, k, 10, parallelism, check)?;

    let mut counts = vec![0_usize; centers.len()];
    for (label, it) in items.iter_mut() {
        *label = nearest_center(kernel, it.vec(), &centers);
        counts[*label] += 1;
    }

    rebalance_by_margin(kernel, &centers, items, &mut counts, min_cap as usize);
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

/// Constructs initial leaves for one Coarse Shard with explicit intra-shard parallelism.
pub(crate) fn build_shard_leaves_with_parallelism(
    manifest: &IndexManifest,
    sample_items: usize,
    rows: ShardRows,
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
        for (_, (tree_key, indices)) in by_tree {
            check()?;
            // Global `STAGE_DEDUP` already guarantees unique Record IDs across all segments and
            // Tree Keys before `STAGE_LEAVES`, and `partition_recursively` breaks every partition
            // tie and orders every emitted leaf canonically by Record ID.
            debug_assert!(
                {
                    let mut seen = HashSet::with_capacity(indices.len());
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
            let tree_leaves = partition_recursively(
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
    mean(
        kernel,
        members
            .iter()
            .map(|&idx| rows.vector(rows.rows[idx].vec_slot)),
        1,
    )
}

fn migrate_boundary_points<T: PartitionItem>(
    kernel: &VectorKernel,
    centers: &[Box<[f32]>],
    items: &mut [(usize, T)],
    counts: &mut [usize],
    can_donate: impl Fn(usize, &[usize]) -> bool,
    can_receive: impl Fn(usize, &[usize]) -> bool,
) -> bool {
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (pos, (label, it)) in items.iter().enumerate() {
        let src = *label;
        if !can_donate(src, counts) {
            continue;
        }
        let vec = it.vec();
        let d_src = kernel.routing_distances_validated([&centers[src]], vec)[0];
        let mut best = (f64::INFINITY, usize::MAX);
        for (c, center) in centers.iter().enumerate() {
            if c == src || !can_receive(c, counts) {
                continue;
            }
            let d = kernel.routing_distances_validated([center], vec)[0];
            let ord = d.total_cmp(&best.0);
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
    centers: &[Box<[f32]>],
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

#[derive(Clone)]
struct CentroidRef {
    centroid: PartitionCentroid,
}

impl LeafCenter for CentroidRef {
    fn center(&self) -> &[f32] {
        self.centroid.components()
    }
}

/// One positive-gain move proposal emitted during parallel halo scoring.
#[derive(Clone)]
pub(crate) struct MoveProposal {
    pub gain: f64,
    pub id: Bytes,
    pub src_shard: u32,
    pub src_local_leaf: u32,
    pub src_row_idx: u32,
    pub dst_shard: u32,
    pub dst_local_leaf: u32,
}

/// Per-leaf byte reservation during refinement candidate scoring.
pub(crate) const fn refinement_per_leaf_bytes(dim: usize) -> usize {
    dim.saturating_mul(4)
        .saturating_add(64)
        .saturating_add(std::mem::size_of::<LeafNeighbors>())
}

/// Total working bytes required to score a halo neighborhood of `leaves` leaves.
pub(crate) fn halo_needed_bytes(leaves: usize, per_leaf: usize) -> Option<usize> {
    leaves
        .checked_mul(per_leaf)?
        .checked_add(candidate_scratch_bytes(leaves, 1).ok()?)
}

/// Deterministically derives the layout-binding `max_halo_leaves` cap from dimension
/// and planner `worker_memory_bytes` so persisted `plan.bin` fixes halo admission across
/// collaborative peers regardless of each worker's local `memory_bytes`.
pub(crate) fn compute_max_halo_leaves(dim: usize, worker_memory_bytes: usize) -> usize {
    let per_leaf = refinement_per_leaf_bytes(dim);
    let halo_unit_budget = (worker_memory_bytes / 2)
        .max(per_leaf.saturating_mul(2))
        .min(worker_memory_bytes);
    let upper = (halo_unit_budget / per_leaf.max(1)).clamp(1, MAX_HALO_LEAVES_CAP);
    let mut lo = 1_usize;
    let mut hi = upper;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if halo_needed_bytes(mid, per_leaf).is_some_and(|b| b <= halo_unit_budget) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Refines one light-tree Coarse Shard independently.
pub(crate) fn refine_single_light_shard(
    manifest: &IndexManifest,
    shard: &mut ShardState,
    rounds: u8,
    memory_budget_bytes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    if rounds == 0 || shard.leaves.is_empty() {
        return Ok(());
    }
    let config = manifest.config();
    let dim = config.dimension();
    let per_leaf = refinement_per_leaf_bytes(dim);
    if memory_budget_bytes < per_leaf.saturating_mul(2) {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let kernel = kernel_for(manifest)?;
    let min_leaf = config.min_leaf_partition_entries() as usize;
    let max_leaf = config.max_leaf_partition_entries() as usize;

    let mut tree_ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0;
    while start < shard.leaves.len() {
        let tk = shard.leaves[start].tree_key.as_bytes();
        let mut end = start + 1;
        while end < shard.leaves.len() && shard.leaves[end].tree_key.as_bytes() == tk {
            end += 1;
        }
        tree_ranges.push(start..end);
        start = end;
    }

    for range in tree_ranges {
        let leaves = &mut shard.leaves[range];
        let count = leaves.len();
        let needed = count
            .checked_mul(per_leaf)
            .and_then(|b| b.checked_add(candidate_scratch_bytes(count, rounds as usize).ok()?))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if needed > memory_budget_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        if count < 2 {
            continue;
        }
        refine_leaves(
            &check,
            &kernel,
            leaves,
            min_leaf,
            max_leaf,
            rounds as usize,
            |row_idx| shard.rows.vector(shard.rows.rows[row_idx].vec_slot),
            |&a, &b| shard.rows.rows[a].id.cmp(&shard.rows.rows[b].id),
            |_, _, _, _| {},
        )?;
    }
    Ok(())
}

/// Bounded-halo neighborhood admission, canonical shard ordering, and move-proposal scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "halo scorer binds kernel, plan, source shard state, leaf/memory bounds, cancellation, and neighbor loader"
)]
pub(crate) fn score_halo_shard(
    kernel: &VectorKernel,
    plan: &ShardPlan,
    src_shard: u32,
    src_state: &ShardState,
    max_halo_leaves: usize,
    per_leaf: usize,
    per_worker_budget: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
    mut load_nbr_centers: impl FnMut(u32) -> Result<Vec<PartitionCentroid>>,
) -> Result<Vec<MoveProposal>> {
    check()?;
    if src_state.leaves.is_empty() {
        return Ok(Vec::new());
    }
    let src_leaves = src_state.leaves.len();
    let src_needed = halo_needed_bytes(src_leaves, per_leaf)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    if src_needed > per_worker_budget {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }

    // Neighbor admission is governed solely by `plan.max_halo_leaves` so peers with
    // different local `memory_bytes` build identical halo neighborhoods; workers whose
    // local budget cannot hold the admitted halo fail closed with `LimitExceeded`.
    let ranked_nbrs = plan.halo_shards(kernel, src_shard);
    let src_centers: Vec<PartitionCentroid> = src_state
        .leaves
        .iter()
        .map(|l| l.centroid.clone())
        .collect();
    let mut chosen_leaves = src_leaves;
    let mut chosen_shards = vec![(src_shard, src_centers)];

    for &nbr_shard in ranked_nbrs.iter().skip(1) {
        if chosen_leaves >= max_halo_leaves {
            break;
        }
        check()?;
        let nbr_centers = load_nbr_centers(nbr_shard)?;
        if nbr_centers.is_empty() {
            continue;
        }
        let next_leaves = chosen_leaves + nbr_centers.len();
        if next_leaves > max_halo_leaves {
            break;
        }
        chosen_shards.push((nbr_shard, nbr_centers));
        chosen_leaves = next_leaves;
    }

    if halo_needed_bytes(chosen_leaves, per_leaf).is_none_or(|b| b > per_worker_budget) {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }

    chosen_shards.sort_unstable_by_key(|(s, _)| *s);

    let mut halo_centers = Vec::with_capacity(chosen_leaves);
    let mut halo_map = Vec::with_capacity(chosen_leaves);
    let mut src_leaf_base = 0_usize;
    for (s_id, centers) in chosen_shards {
        if s_id == src_shard {
            src_leaf_base = halo_centers.len();
        }
        for (ll, centroid) in centers.into_iter().enumerate() {
            halo_centers.push(CentroidRef { centroid });
            halo_map.push((s_id, ll as u32));
        }
    }
    if halo_centers.len() < 2 {
        return Ok(Vec::new());
    }

    let neighbors = leaf_neighbors(&check, kernel, &halo_centers)?;
    let mut out = Vec::new();
    for (local_l, leaf) in src_state.leaves.iter().enumerate() {
        check()?;
        let g_src = src_leaf_base + local_l;
        for &row_idx in &leaf.members {
            let vec = src_state.rows.vector(src_state.rows.rows[row_idx].vec_slot);
            if let Some((gain, g_dst)) =
                best_move(kernel, &halo_centers, g_src, vec, &neighbors[g_src])
            {
                let (dst_shard, dst_local_leaf) = halo_map[g_dst];
                out.push(MoveProposal {
                    gain,
                    id: src_state.rows.rows[row_idx].id.clone(),
                    src_shard,
                    src_local_leaf: local_l as u32,
                    src_row_idx: row_idx as u32,
                    dst_shard,
                    dst_local_leaf,
                });
            }
        }
    }
    Ok(out)
}

/// Compact accepted relocation produced by [`arbitrate_tree_proposals`].
#[derive(Clone, Copy)]
pub(crate) struct AcceptedMove {
    pub src_shard: u32,
    pub src_row_idx: u32,
    pub dst_shard: u32,
    pub dst_local_leaf: u32,
}

/// Arbitrates all `MoveProposal`s for one heavy tree (`[shard_start, shard_start + shard_count)`),
/// accepting capacity-safe moves in deterministic `(gain DESC, id ASC)` order via [`accept_moves`].
pub(crate) fn arbitrate_tree_proposals(
    shard_start: u32,
    shard_leaf_member_counts: &[Vec<usize>],
    proposals: Vec<MoveProposal>,
    min_leaf: usize,
    max_leaf: usize,
) -> Result<Vec<AcceptedMove>> {
    let shard_count = shard_leaf_member_counts.len() as u32;
    let end_shard = shard_start.checked_add(shard_count).ok_or_else(corrupt)?;
    let mut leaf_offsets = Vec::with_capacity(shard_leaf_member_counts.len() + 1);
    let mut counts = Vec::new();
    leaf_offsets.push(0_usize);
    for shard_counts in shard_leaf_member_counts {
        counts.extend_from_slice(shard_counts);
        leaf_offsets.push(counts.len());
    }
    if proposals.is_empty() || counts.len() < 2 {
        return Ok(Vec::new());
    }

    let mut seen_src_rows = HashSet::with_capacity(proposals.len());
    let mut candidates = Vec::with_capacity(proposals.len());
    for p in proposals {
        if p.src_shard < shard_start
            || p.src_shard >= end_shard
            || p.dst_shard < shard_start
            || p.dst_shard >= end_shard
            || !seen_src_rows.insert((p.src_shard, p.src_row_idx))
        {
            return Err(corrupt());
        }
        let local_src = (p.src_shard - shard_start) as usize;
        let local_dst = (p.dst_shard - shard_start) as usize;
        if (p.src_local_leaf as usize) >= shard_leaf_member_counts[local_src].len()
            || (p.dst_local_leaf as usize) >= shard_leaf_member_counts[local_dst].len()
        {
            return Err(corrupt());
        }
        let g_src = leaf_offsets[local_src] + p.src_local_leaf as usize;
        let g_dst = leaf_offsets[local_dst] + p.dst_local_leaf as usize;
        candidates.push((p.gain, p, g_src, g_dst));
    }

    let mut accepted = Vec::new();
    accept_moves(
        candidates,
        &mut counts,
        min_leaf,
        max_leaf,
        |left, right| left.id.cmp(&right.id),
        |p, _, _| {
            accepted.push(AcceptedMove {
                src_shard: p.src_shard,
                src_row_idx: p.src_row_idx,
                dst_shard: p.dst_shard,
                dst_local_leaf: p.dst_local_leaf,
            });
        },
    );
    Ok(accepted)
}

/// Applies accepted intra-shard and inbound cross-shard moves to `shard`, moving surviving
/// rows into compacted storage without deep-cloning metadata and recomputing dirty leaf centroids.
pub(crate) fn apply_moves_to_shard(
    kernel: &VectorKernel,
    shard_id: u32,
    shard: &mut ShardState,
    moved_out: &BTreeMap<usize, (u32, u32)>,
    moved_in: Vec<(u32, CompactMeta, Vec<f32>)>,
) -> Result<()> {
    if moved_out.is_empty() && moved_in.is_empty() {
        return Ok(());
    }
    let mut next_members = vec![Vec::new(); shard.leaves.len()];
    let mut dirty = vec![false; shard.leaves.len()];
    for (local_l, leaf) in shard.leaves.iter().enumerate() {
        for &row_idx in &leaf.members {
            if let Some(&(dst_s, dst_l)) = moved_out.get(&row_idx) {
                dirty[local_l] = true;
                if dst_s == shard_id {
                    next_members
                        .get_mut(dst_l as usize)
                        .ok_or_else(corrupt)?
                        .push(row_idx);
                    *dirty.get_mut(dst_l as usize).ok_or_else(corrupt)? = true;
                }
            } else {
                next_members[local_l].push(row_idx);
            }
        }
    }

    let old_base = shard.rows.rows.len();
    for (in_idx, (dst_l, _, _)) in moved_in.iter().enumerate() {
        next_members
            .get_mut(*dst_l as usize)
            .ok_or_else(corrupt)?
            .push(old_base + in_idx);
        *dirty.get_mut(*dst_l as usize).ok_or_else(corrupt)? = true;
    }

    let active_total = next_members.iter().map(Vec::len).sum::<usize>();
    let dim = shard.rows.dim;
    let mut compacted = ShardRows {
        dim,
        rows: Vec::with_capacity(active_total),
        vectors: Vec::with_capacity(active_total * dim),
    };
    let mut old_rows: Vec<Option<CompactMeta>> = std::mem::take(&mut shard.rows.rows)
        .into_iter()
        .map(Some)
        .collect();
    let old_vectors = std::mem::take(&mut shard.rows.vectors);
    let mut moved_in_slots: Vec<Option<(CompactMeta, Vec<f32>)>> =
        moved_in.into_iter().map(|(_, r, v)| Some((r, v))).collect();

    for ((leaf, mut mem), changed) in shard.leaves.iter_mut().zip(next_members).zip(dirty) {
        if changed {
            let row_id = |idx: usize| -> &Bytes {
                if idx < old_base {
                    &old_rows[idx].as_ref().expect("active row").id
                } else {
                    &moved_in_slots[idx - old_base]
                        .as_ref()
                        .expect("inbound row")
                        .0
                        .id
                }
            };
            mem.sort_unstable_by(|&a, &b| row_id(a).cmp(row_id(b)));
        }
        let mut remapped = Vec::with_capacity(mem.len());
        for old_idx in mem {
            let new_idx = compacted.rows.len();
            if old_idx < old_base {
                let r = old_rows
                    .get_mut(old_idx)
                    .and_then(Option::take)
                    .ok_or_else(corrupt)?;
                let start = r.vec_slot * dim;
                let v = &old_vectors[start..start + dim];
                compacted.push_packed(r.tree_key, r.id, r.fields, v);
            } else {
                let (r, v) = moved_in_slots[old_idx - old_base]
                    .take()
                    .ok_or_else(corrupt)?;
                compacted.push_packed(r.tree_key, r.id, r.fields, &v);
            }
            remapped.push(new_idx);
        }
        if changed {
            leaf.centroid = compute_leaf_centroid(kernel, &compacted, &remapped)?;
        }
        leaf.members = remapped;
    }
    shard.rows = compacted;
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
    pub final_round: u8,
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

        let mut synopsis = PartitionSynopsis::empty(manifest);
        let mut leaf_entry_kvs = Vec::with_capacity(leaf.members.len());
        for &row_idx in &leaf.members {
            let row = &shard.rows.rows[row_idx];
            let fields = if has_fields {
                if row.fields.is_empty() {
                    return Err(corrupt());
                }
                let (decoded_id, decoded_fields) =
                    source::decode_row_meta(config, row.fields.clone())?;
                if decoded_id != row.id {
                    return Err(corrupt());
                }
                decoded_fields
            } else if row.fields.is_empty() {
                Box::<[Value]>::default()
            } else {
                return Err(corrupt());
            };
            synopsis.expand(manifest, &fields)?;
            let rabitq = RaBitQ7::quantize(shard.rows.vector(row.vec_slot))?;
            let rabitq_len = rabitq.len();
            let kv = encode_kv(
                codec,
                hard_limits,
                LogicalKey::LeafEntry {
                    index: index_id,
                    tree_key: tk.clone(),
                    partition: pk,
                    id: row.id.clone(),
                },
                PersistentValue::LeafEntry(LeafEntry::new(row.id.clone(), fields, rabitq)),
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
            PersistentValue::TreeManifest(TreeManifest::new(
                PartitionKey::new(1)?,
                PartitionKey::new(1)?,
            )?),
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
            let centroid = mean(&kernel, children.iter().map(|(_, c)| c.components()), 2)?;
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
                let centroid = mean(&kernel, owned.iter().map(|(_, c)| c.components()), 2)?;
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
        PersistentValue::TreeManifest(TreeManifest::new(
            PartitionKey::new(1)?,
            PartitionKey::new(high_water)?,
        )?),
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

pub(crate) type DonorRow = (u32, CompactMeta, Vec<f32>);

pub(crate) fn encode_outbound_slices(
    manifest: &IndexManifest,
    slices: &[Vec<DonorRow>],
) -> Result<(Vec<Vec<u8>>, Vec<u64>)> {
    let has_fields = !manifest.config().fields().is_empty();
    encode_counted_slices(slices, Vec::len, |rows, w| {
        for (dst_local_leaf, meta, vec) in rows {
            w.u32(*dst_local_leaf);
            w.compact_row(has_fields, meta, vec)?;
        }
        Ok(())
    })
}

pub(crate) fn decode_outbound_slice(
    raw: &[u8],
    manifest: &IndexManifest,
    out: &mut Vec<DonorRow>,
) -> Result<()> {
    let mut r = ScratchCursor::new(raw);
    let count = r.u32()? as usize;
    let (has_fields, dim, min_item_bytes) = row_codec_params(manifest, 16)?;
    if count == 0 {
        return Err(corrupt());
    }
    r.check_min_items(count, min_item_bytes)?;
    let (types, type_count) = manifest.tree_key_types();
    out.reserve(count.min(65_536));
    let mut vec_f32 = vec![0.0_f32; dim];
    for _ in 0..count {
        let dst_local_leaf = r.u32()?;
        let (tree_key, id, fields) =
            r.compact_row(has_fields, &types[..type_count], &mut vec_f32)?;
        out.push((
            dst_local_leaf,
            CompactMeta {
                tree_key,
                id,
                fields,
                vec_slot: 0,
            },
            vec_f32.clone(),
        ));
    }
    r.finish()
}

pub(crate) fn encode_proposals(proposals: &[MoveProposal]) -> Result<Vec<u8>> {
    let mut w = ScratchWriter::with_capacity(4 + proposals.len() * 40);
    w.len_u32(proposals.len())?;
    for p in proposals {
        w.canonical_f64(p.gain)?;
        w.sized(&p.id)?;
        w.u32(p.src_shard);
        w.u32(p.src_local_leaf);
        w.u32(p.src_row_idx);
        w.u32(p.dst_shard);
        w.u32(p.dst_local_leaf);
    }
    Ok(w.into_bytes())
}

pub(crate) fn decode_proposals(raw: &[u8]) -> Result<Vec<MoveProposal>> {
    let mut r = ScratchCursor::new(raw);
    let count = r.u32()? as usize;
    r.check_min_items(count, 33)?;
    let mut out = Vec::with_capacity(count.min(65_536));
    for _ in 0..count {
        let gain = r.canonical_f64()?;
        if gain <= 0.0 {
            return Err(corrupt());
        }
        let id = r.bytes(1, MAX_RECORD_ID_BYTES)?;
        out.push(MoveProposal {
            gain,
            id,
            src_shard: r.u32()?,
            src_local_leaf: r.u32()?,
            src_row_idx: r.u32()?,
            dst_shard: r.u32()?,
            dst_local_leaf: r.u32()?,
        });
    }
    r.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{FieldSchema, IndexConfig, Metric};

    fn test_manifest(config: IndexConfig, seed: u8, blooms: usize) -> IndexManifest {
        IndexManifest::new(
            crate::storage::values::IndexLifecycle::Building,
            crate::api::LogicalIndexId::new(1).unwrap(),
            config,
            [seed; 32],
            vec![None; blooms],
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
        let centers = vec![Box::from([0.0_f32, 0.0]), Box::from([10.0_f32, 0.0])];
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
            rebalance_by_margin(&kernel, &centers, &mut items, &mut counts, 2);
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
            let kc: Vec<Box<[f32]>> = (0..k).map(|c| Box::from([(c * 10) as f32, 0.0])).collect();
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
            rebalance_by_margin(&kernel, &kc, &mut items, &mut counts, min);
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
        let seq = build_shard_leaves_with_parallelism(&manifest, 256, rows.clone(), 1, &|| Ok(()))
            .unwrap();
        for p in [2, 4] {
            let par =
                build_shard_leaves_with_parallelism(&manifest, 256, rows.clone(), p, &|| Ok(()))
                    .unwrap();
            assert_eq!(seq.leaves.len(), par.leaves.len());
            assert!(
                seq.leaves
                    .iter()
                    .zip(&par.leaves)
                    .all(|(a, b)| a.members == b.members && a.centroid == b.centroid)
            );
        }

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
            max_halo_leaves: 64,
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
