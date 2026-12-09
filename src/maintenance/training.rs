//! Deterministic binary K-means split training (ADR 0015).
//!
//! Split training turns one consistent snapshot of a split source into the two
//! target centroids the split state machine persists on the exposed
//! targets. Training output is a routing model, not persistent authority
//! (ADR 0014): concurrent source writes need not restart training, and every
//! committed split phase stays searchable regardless of centroid freshness.
//!
//! # Contract
//!
//! - **One consistent snapshot.** The loader reads every source entry — Leaf
//!   Entries with their Vector Records for a level-1 source, Child Entry
//!   centroids above level 1 — from one read transaction, then closes it.
//!   Training itself is a pure in-memory function of the loaded entries.
//! - **Deterministic protocol.** The seeding source centroid is the
//!   arithmetic mean of the loaded snapshot — never a persisted centroid,
//!   which the initial leaf root does not have and which concurrent writes
//!   may have moved past — so training stays a function of the snapshot
//!   alone. Farthest-pair seeding and every Lloyd round break distance ties
//!   by canonical Child or Record ID order, each round assigns exactly
//!   `floor(n/2)` entries to the left cluster, centroids accumulate in f64
//!   and convert to finite f32, assignment stability stops training early,
//!   and training stops after ten rounds (ADR 0015). The result depends only
//!   on the snapshot, never on scan paging or load batching: entries are
//!   reordered canonically before seeding.
//! - **Deliberately unbounded input.** Training reads the complete source
//!   with no sampling, memory, or CPU bound (ADR 0014); only each scan page
//!   and record-load batch is bounded, so resource use stays proportional to
//!   the source's actual size.
//! - **At least two entries.** Splits train directly from an over-maximum
//!   `Ready` partition (`entry_count > max >= 2`, ADR 0014), so every legal
//!   split source contains at least two entries. Fewer than two loaded entries
//!   fails closed as `Corruption`.
//! - **Fail closed.** A missing source Header, a Leaf Entry whose Vector
//!   Record is absent or no longer preprocesses cleanly, fewer than two loaded
//!   entries, and a malformed training entry are Corruption. Training changes
//!   no persistent state, so the searchable source stays intact for later
//!   diagnosis or retry. State validation — that the source is actually
//!   split-eligible — is the caller's contract, not training's.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::cache::PartitionCache;
use crate::search::numeric::{
    VectorKernel, add_to_centroid_sum, compare_finite, finish_centroid_mean_raw,
};
use crate::storage::backend::{AdmissionBudget, ReadOps, ScanLimits};
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexManifest, PartitionCentroid, PartitionHeader, ValueCodec};
use crate::storage::{LogicalRange, ReadLogicalTxn, topology};

use super::drain;

/// The maximum number of Lloyd rounds; a fixed persistent format protocol choice
/// (ADR 0015).
const MAX_TRAINING_ROUNDS: usize = 10;

/// Float-count threshold (`n * dim`) at or above which Lloyd split training
/// offloads off the Tokio async worker via `tokio::task::spawn_blocking`.
const OFFLOAD_TRAINING_FLOATS: usize = 65_536;

/// The bounds on one source-entry scan page.
///
/// Paging only shapes I/O: training deliberately loads the complete source
/// (ADR 0014), and canonical reordering before seeding makes the result
/// independent of page boundaries.
const ENTRY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 1_024,
    byte_limit: 1_048_576,
};

/// The number of Vector Records loaded by one point-read batch.
///
/// One record is one logical key, so one batch issues at most 128 encoded
/// keys — comfortably below backend batch ceilings, matching the search
/// rerank load shape.
const RECORD_LOAD_BATCH: usize = 128;

/// The two target centroids trained from one consistent source snapshot.
///
/// The left centroid leads the balanced cluster of exactly `floor(n/2)`
/// entries; the right centroid leads the remainder. Cosine centroids are
/// normalized after training because the arithmetic mean of unit vectors is
/// not generally unit-norm. The split state machine persists them on the
/// exposed targets in creation order.
#[derive(Clone, PartialEq)]
pub struct SplitCentroids {
    left: PartitionCentroid,
    right: PartitionCentroid,
}

impl SplitCentroids {
    /// Returns the left target centroid.
    #[must_use]
    pub const fn left(&self) -> &PartitionCentroid {
        &self.left
    }

    /// Returns the right target centroid.
    #[must_use]
    pub const fn right(&self) -> &PartitionCentroid {
        &self.right
    }
}

impl fmt::Debug for SplitCentroids {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SplitCentroids([REDACTED])")
    }
}

/// Trains the two split target centroids for `source` from one consistent
/// snapshot.
///
/// The source Header's level selects the training input: a level-1 (leaf)
/// source trains from its Vector Records, each preprocessed with the metric's
/// routing normalization and the persisted rotation; a higher-level source
/// trains from the full-f32 centroids in its Child Entries and reads no
/// Vector Records. The transaction is only read from; training holds no KV
/// locks and changes nothing, so any failure leaves the searchable source
/// intact. The transaction is consumed and closed after loading, before the
/// in-memory Lloyd rounds begin.
#[cfg(any(test, feature = "test-support"))]
pub async fn train_split_centroids<T: ReadOps>(
    mut txn: ReadLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
) -> Result<SplitCentroids> {
    use crate::storage::keys::LogicalKey;
    use crate::storage::values::PersistentValue;

    let manifest = txn.require_manifest()?;
    let header = match txn
        .get(LogicalKey::Header {
            index: manifest.logical_index_id(),
            tree_key: tree_key.clone(),
            partition: source,
        })
        .await?
    {
        Some(PersistentValue::PartitionHeader(header)) => header,
        // A Header key decodes only as a Partition Header, so a wrong kind is
        // unreachable; a trained partition without a Header is Corruption
        // either way.
        _ => return Err(Error::new(ErrorKind::Corruption)),
    };
    train_split_centroids_observed(txn, tree_key, source, header, None, None).await
}

/// Trains the two split target centroids for `source` reusing the already
/// validated source `header` from the caller's read snapshot, optional
/// epoch-validated [`PartitionCache`], and optional maintenance cancellation.
/// Row-major training vector matrix (`n * dim`), borrowing warm cached
/// internal bodies directly into `spawn_blocking` so large internal splits
/// never copy tens of megabytes on the Tokio async executor thread.
enum TrainingVectors {
    Owned(Vec<f32>),
    Cached(Arc<crate::search::cache::InternalBody>),
}

impl TrainingVectors {
    fn len(&self) -> Result<usize> {
        match self {
            Self::Owned(flat) => Ok(flat.len()),
            Self::Cached(body) => Ok(body.centroids().len()),
        }
    }

    fn as_slice(&self) -> Result<&[f32]> {
        match self {
            Self::Owned(flat) => Ok(flat.as_slice()),
            Self::Cached(body) => Ok(body.centroids()),
        }
    }

    fn into_owned_vec(self) -> Result<Vec<f32>> {
        match self {
            Self::Owned(flat) => Ok(flat),
            Self::Cached(body) => Ok(body.centroids().to_vec()),
        }
    }
}

/// Owned snapshot entries and exact `SplitBalance` partition assignment ready
/// for a 1-transaction atomic leaf split.
pub(crate) struct PreparedAtomicLeafSplit {
    pub snapshot_epoch: u64,
    pub entries: Vec<(Bytes, Bytes)>,
    pub assign_left: Vec<bool>,
    pub target_counts: [u32; 2],
}

/// Snapshot-planned result of training a level-1 leaf split.
///
/// Always carries bit-identical `(left, right)` centroids; carries `atomic`
/// when the complete leaf snapshot fits the backend's conservative admission
/// budget for a 1-transaction atomic split.
pub(crate) struct TrainedLeafSplit {
    pub centroids: SplitCentroids,
    pub atomic: Option<PreparedAtomicLeafSplit>,
}

/// Loads all `LeafEntry` raw bytes and preprocessed routing vectors for a
/// level-1 `Ready` leaf from one consistent read snapshot, trains bit-identical
/// `(left, right)` centroids, and — when the full atomic split conservatively
/// fits `budget` — precomputes the exact `SplitBalance` entry assignment.
///
/// Always drops the read transaction before running Lloyd rounds and offloads
/// large vector matrices to `tokio::task::spawn_blocking`.
#[expect(
    clippy::too_many_arguments,
    reason = "reuses caller snapshot, budget, reservation mode, removal mode, and cancellation"
)]
pub(crate) async fn train_leaf_split_snapshot<T: ReadOps>(
    mut txn: ReadLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    reserved_from_pool: bool,
    source_removal: topology::SourceRemoval,
    budget: AdmissionBudget,
    cancel: Option<&CancellationToken>,
) -> Result<TrainedLeafSplit> {
    check_cancel(cancel)?;
    let manifest = txn.require_manifest()?;
    let kernel_arc = manifest.vector_kernel_arc()?;
    let dim = manifest.config().dimension();
    let min_leaf = manifest.config().min_leaf_partition_entries();

    let range = LogicalRange::leaf_entries(manifest, tree_key, source)?;
    let prefix = range.prefix();
    let codec = ValueCodec::for_index(manifest);
    let mut entries = Vec::with_capacity(header.entry_count() as usize);
    let mut cursor = None;
    loop {
        check_cancel(cancel)?;
        let (items, next_cursor) = txn
            .scan_raw_validated(&range, cursor.as_ref(), ENTRY_SCAN_LIMITS)
            .await?;
        for (raw_key, raw_value) in items {
            let record_id = drain::parse_raw_leaf_id(prefix, raw_key, &raw_value, codec)?;
            entries.push((record_id, raw_value));
        }
        cursor = next_cursor;
        if cursor.is_none() {
            break;
        }
    }
    if entries.len() as u64 != u64::from(header.entry_count()) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    debug_assert!(
        entries.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "raw leaf scan must yield strictly ascending Record IDs"
    );

    let can_split_atomic = topology::atomic_leaf_split_fits_budget(
        manifest,
        tree_key,
        source,
        &entries,
        reserved_from_pool,
        source_removal,
        budget,
    );

    let entry_count = entries.len();
    let total = entry_count
        .checked_mul(dim)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let mut flat = vec![0.0_f32; total];
    let kept_entries = if can_split_atomic {
        let mut batch_ids = Vec::with_capacity(RECORD_LOAD_BATCH.min(entry_count));
        for (batch_idx, chunk) in entries.chunks(RECORD_LOAD_BATCH).enumerate() {
            check_cancel(cancel)?;
            batch_ids.clear();
            batch_ids.extend(chunk.iter().map(|(id, _)| id.clone()));
            let base = batch_idx * RECORD_LOAD_BATCH;
            drain::for_each_leaf_routing_vector(
                &mut txn,
                manifest,
                &batch_ids,
                |offset, routing| {
                    flat[(base + offset) * dim..(base + offset + 1) * dim].copy_from_slice(routing);
                    Ok(())
                },
            )
            .await?;
        }
        Some(entries)
    } else {
        // Drop raw LeafEntry bytes early when falling back to expose_split.
        let record_ids: Vec<Bytes> = entries.into_iter().map(|(id, _)| id).collect();
        for (batch_idx, batch) in record_ids.chunks(RECORD_LOAD_BATCH).enumerate() {
            check_cancel(cancel)?;
            let base = batch_idx * RECORD_LOAD_BATCH;
            drain::for_each_leaf_routing_vector(&mut txn, manifest, batch, |offset, routing| {
                flat[(base + offset) * dim..(base + offset + 1) * dim].copy_from_slice(routing);
                Ok(())
            })
            .await?;
        }
        None
    };
    drop(txn);

    check_cancel(cancel)?;
    let (trained, partitioned) = if total >= OFFLOAD_TRAINING_FLOATS {
        let cancel_token = cancel.cloned();
        tokio::task::spawn_blocking(move || {
            train_and_partition_leaf(
                &kernel_arc,
                flat,
                can_split_atomic,
                min_leaf,
                cancel_token.as_ref(),
            )
        })
        .await
        .map_err(|source| Error::with_source(ErrorKind::Backend, source))??
    } else {
        train_and_partition_leaf(&kernel_arc, flat, can_split_atomic, min_leaf, cancel)?
    };

    let atomic = match (kept_entries, partitioned) {
        (Some(entries), Some(partition)) => Some(PreparedAtomicLeafSplit {
            snapshot_epoch: header.cache_epoch(),
            entries,
            assign_left: partition.assign_left,
            target_counts: partition.target_counts,
        }),
        _ => None,
    };
    Ok(TrainedLeafSplit {
        centroids: SplitCentroids {
            left: trained.left,
            right: trained.right,
        },
        atomic,
    })
}

/// Exact balanced partition assignment produced by [`partition_leaf_entries_balanced`].
struct BalancedLeafPartition {
    assign_left: Vec<bool>,
    target_counts: [u32; 2],
}

/// Runs bit-identical leaf centroid training and (when `partition` is `true`)
/// exact `SplitBalance` entry assignment against the unmodified preprocessed
/// routing vectors.
fn train_and_partition_leaf(
    kernel: &VectorKernel,
    flat: Vec<f32>,
    partition: bool,
    min_leaf: u32,
    cancel: Option<&CancellationToken>,
) -> Result<(TrainedSplit, Option<BalancedLeafPartition>)> {
    if !partition {
        let trained = train_flat_sorted(kernel, 1, TrainingVectors::Owned(flat), cancel)?;
        return Ok((trained, None));
    }
    let trained = if kernel.is_cosine() {
        let mut normalized = flat.clone();
        normalize_cosine_flat(kernel, &mut normalized, cancel)?;
        train_flat_sorted_prepared(kernel, 1, &normalized, cancel)?
    } else {
        validate_flat_vectors(&flat, kernel.dimension(), cancel)?;
        train_flat_sorted_prepared(kernel, 1, &flat, cancel)?
    };
    check_cancel(cancel)?;
    let partitioned = partition_leaf_entries_balanced(
        kernel,
        &flat,
        trained.left.components(),
        trained.right.components(),
        min_leaf,
    )?;
    Ok((trained, Some(partitioned)))
}

/// Assigns every preprocessed leaf routing vector in `flat` to `left` (`true`)
/// or `right` (`false`) using the exact `SplitBalance` policy and tie-breaking
/// rule (`left < right`) used by [`super::split::drain_batch`].
fn partition_leaf_entries_balanced(
    kernel: &VectorKernel,
    flat: &[f32],
    left_centroid: &[f32],
    right_centroid: &[f32],
    min_leaf: u32,
) -> Result<BalancedLeafPartition> {
    let dim = kernel.dimension();
    let count = flat.len() / dim;
    let total = u32::try_from(count).map_err(|_| Error::new(ErrorKind::Corruption))?;
    // Every reserved split target pair satisfies `left < right`, so ordered
    // slot keys reproduce `nearer_of_two` tie-breaking identically.
    let left_slot = PartitionKey::ROOT;
    let right_slot = PartitionKey::new(2).map_err(|_| Error::new(ErrorKind::Corruption))?;
    let mut balance = super::split::SplitBalance::new(total, 0, 0, min_leaf);
    let mut assign_left = Vec::with_capacity(count);
    let mut left_count = 0_u32;
    let mut right_count = 0_u32;
    for routing in flat.chunks_exact(dim) {
        let left_distance = kernel.placement_distance_validated(left_centroid, routing);
        let right_distance = kernel.placement_distance_validated(right_centroid, routing);
        let target = balance.choose(left_slot, left_distance, right_slot, right_distance)?;
        if target == left_slot {
            assign_left.push(true);
            left_count = left_count
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        } else {
            assign_left.push(false);
            right_count = right_count
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        }
    }
    Ok(BalancedLeafPartition {
        assign_left,
        target_counts: [left_count, right_count],
    })
}

pub(crate) async fn train_split_centroids_observed<T: ReadOps>(
    mut txn: ReadLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    cache: Option<&PartitionCache>,
    cancel: Option<&CancellationToken>,
) -> Result<SplitCentroids> {
    check_cancel(cancel)?;
    let manifest = txn.require_manifest()?;
    let kernel_arc = manifest.vector_kernel_arc()?;
    let vectors = if header.level() == 1 {
        TrainingVectors::Owned(
            load_leaf_source(&mut txn, manifest, tree_key, source, cancel).await?,
        )
    } else {
        load_internal_source(&mut txn, manifest, tree_key, source, header, cache, cancel).await?
    };
    let level = header.level();
    let float_count = vectors.len()?;
    drop(txn);

    check_cancel(cancel)?;
    let trained = if float_count >= OFFLOAD_TRAINING_FLOATS {
        let cancel_token = cancel.cloned();
        tokio::task::spawn_blocking(move || {
            train_flat_sorted(&kernel_arc, level, vectors, cancel_token.as_ref())
        })
        .await
        .map_err(|source| Error::with_source(ErrorKind::Backend, source))??
    } else {
        train_flat_sorted(&kernel_arc, level, vectors, cancel)?
    };
    Ok(SplitCentroids {
        left: trained.left,
        right: trained.right,
    })
}

#[inline]
fn check_cancel(cancel: Option<&CancellationToken>) -> Result<()> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        Err(Error::new(ErrorKind::Cancelled))
    } else {
        Ok(())
    }
}

/// Loads one leaf source's training vectors in canonical ascending Record ID
/// order into one contiguous row-major `Vec<f32>` (`n * dim`).
///
/// Extracts Record IDs directly from raw scanned `LeafEntry` keys while
/// validating each raw `LeafEntry` value zero-alloc against the bound
/// Manifest, then fetches raw `VectorRecord`s via `batch_get_raw_records` and
/// preprocesses each vector through a single reusable `f32` scratch buffer.
/// An absent Vector Record, malformed `LeafEntry`, or record that no longer
/// passes the ingest-time preprocessing contract is Corruption (ADR 0015).
async fn load_leaf_source<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>> {
    let range = LogicalRange::leaf_entries(manifest, tree_key, source)?;
    let prefix = range.prefix();
    let codec = ValueCodec::for_index(manifest);
    let mut record_ids = Vec::new();
    let mut cursor = None;
    loop {
        check_cancel(cancel)?;
        let (items, next_cursor) = txn
            .scan_raw_validated(&range, cursor.as_ref(), ENTRY_SCAN_LIMITS)
            .await?;
        for (raw_key, raw_value) in items {
            record_ids.push(drain::parse_raw_leaf_id(
                prefix, raw_key, &raw_value, codec,
            )?);
        }
        cursor = next_cursor;
        if cursor.is_none() {
            break;
        }
    }
    debug_assert!(
        record_ids.windows(2).all(|pair| pair[0] < pair[1]),
        "raw leaf scan must yield strictly ascending Record IDs"
    );

    let dim = manifest.config().dimension();
    let total = record_ids
        .len()
        .checked_mul(dim)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let mut flat = vec![0.0_f32; total];
    if record_ids.is_empty() {
        return Ok(flat);
    }

    for (batch_idx, batch) in record_ids.chunks(RECORD_LOAD_BATCH).enumerate() {
        check_cancel(cancel)?;
        let base = batch_idx * RECORD_LOAD_BATCH;
        drain::for_each_leaf_routing_vector(txn, manifest, batch, |offset, routing| {
            flat[(base + offset) * dim..(base + offset + 1) * dim].copy_from_slice(routing);
            Ok(())
        })
        .await?;
    }
    Ok(flat)
}

/// Loads one internal source's training centroids in canonical ascending child
/// `PartitionKey` order.
///
/// Reuses an epoch-validated `PartitionCache` [`InternalBody`] (including
/// `InternalGraphBody`) when warm — zero KV scans and zero async-thread copies
/// — and falls back to raw `ChildEntry` scans decoding directly into a flat
/// buffer on cache misses.
async fn load_internal_source<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    cache: Option<&PartitionCache>,
    cancel: Option<&CancellationToken>,
) -> Result<TrainingVectors> {
    let dim = manifest.config().dimension();
    if let Some(cache) = cache.filter(|cache| cache.capacity_bytes() > 0)
        && let Some(cached) = cache.lookup_latest_internal(
            manifest.logical_index_id(),
            tree_key,
            source,
            header.cache_epoch(),
        )
    {
        if cached.matches_internal_header(header) {
            let body = cached.compact_internal_body()?;
            if body.dimension() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            return Ok(TrainingVectors::Cached(body));
        }
        if cached.can_catch_up_internal(header) {
            let body = crate::search::cache::catch_up_internal_body(
                txn,
                manifest,
                tree_key,
                source,
                header,
                &cached,
                Some(cache),
                &|| check_cancel(cancel),
            )
            .await?;
            if body.dimension() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            return Ok(TrainingVectors::Cached(body));
        }
    }

    let range = LogicalRange::child_entries(manifest, tree_key, source)?;
    let prefix = range.prefix();
    let codec = ValueCodec::for_index(manifest);
    let mut flat = Vec::with_capacity(
        (header.entry_count() as usize)
            .checked_mul(dim)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
    );
    let mut prev_child: Option<PartitionKey> = None;
    let mut cursor = None;
    loop {
        check_cancel(cancel)?;
        let (items, next_cursor) = txn
            .scan_raw_validated(&range, cursor.as_ref(), ENTRY_SCAN_LIMITS)
            .await?;
        for (raw_key, raw_value) in items {
            let child =
                drain::parse_raw_child_entry(prefix, &raw_key, &raw_value, codec, &mut flat)?;
            if prev_child.is_some_and(|prev| prev >= child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            prev_child = Some(child);
        }
        cursor = next_cursor;
        if cursor.is_none() {
            break;
        }
    }
    Ok(TrainingVectors::Owned(flat))
}

/// The in-memory outcome of [`train_flat_sorted`]: the two target centroids
/// and the number of Lloyd rounds run.
#[derive(Clone, Debug, PartialEq)]
struct TrainedSplit {
    left: PartitionCentroid,
    right: PartitionCentroid,
    /// The rounds actually run; consumed by the in-module training tests.
    #[cfg(test)]
    rounds: usize,
}

fn normalize_cosine_flat(
    kernel: &VectorKernel,
    flat: &mut [f32],
    cancel: Option<&CancellationToken>,
) -> Result<()> {
    let dim = kernel.dimension();
    if !flat.len().is_multiple_of(dim) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    for (idx, vector) in flat.chunks_exact_mut(dim).enumerate() {
        if idx & 255 == 0 {
            check_cancel(cancel)?;
        }
        if vector.iter().any(|c| !c.is_finite()) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        kernel.normalize_centroid_in_place(vector)?;
    }
    Ok(())
}

fn validate_flat_vectors(
    flat: &[f32],
    dim: usize,
    cancel: Option<&CancellationToken>,
) -> Result<()> {
    if !flat.len().is_multiple_of(dim) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    for (idx, vector) in flat.chunks_exact(dim).enumerate() {
        if idx & 255 == 0 {
            check_cancel(cancel)?;
        }
        if vector.iter().any(|c| !c.is_finite()) {
            return Err(Error::new(ErrorKind::Corruption));
        }
    }
    Ok(())
}

/// Runs the deterministic balanced K-means protocol over a flat row-major
/// vector matrix (`n * dim` floats) already ordered by canonical Record or
/// Child ID.
///
/// Normalizes Cosine vectors in place, fuses left and right `f64` cluster mean
/// sums into a single pass over hoisted scratch buffers (preserving bit-exact
/// reduction order and output against the reference protocol), and checks
/// optional cooperative cancellation between rounds.
fn train_flat_sorted(
    kernel: &VectorKernel,
    level: u32,
    vectors: TrainingVectors,
    cancel: Option<&CancellationToken>,
) -> Result<TrainedSplit> {
    check_cancel(cancel)?;
    let dim = kernel.dimension();
    if kernel.is_cosine() {
        let mut owned = vectors.into_owned_vec()?;
        normalize_cosine_flat(kernel, &mut owned, cancel)?;
        train_flat_sorted_prepared(kernel, level, &owned, cancel)
    } else {
        let borrowed = vectors.as_slice()?;
        validate_flat_vectors(borrowed, dim, cancel)?;
        train_flat_sorted_prepared(kernel, level, borrowed, cancel)
    }
}

fn train_flat_sorted_prepared(
    kernel: &VectorKernel,
    level: u32,
    flat: &[f32],
    cancel: Option<&CancellationToken>,
) -> Result<TrainedSplit> {
    let dim = kernel.dimension();
    let count = flat.len() / dim;
    if count < 2 {
        return Err(Error::new(ErrorKind::Corruption));
    }

    check_cancel(cancel)?;
    let mut left_sum = vec![0.0_f64; dim];
    let mut right_sum = vec![0.0_f64; dim];
    for vector in flat.chunks_exact(dim) {
        add_to_centroid_sum(&mut left_sum, vector);
    }
    let source = finish_centroid_mean_raw(&left_sum, count)?;

    let distance = |vector: &[f32], centroid: &[f32]| -> f64 {
        kernel.placement_distance_validated(vector, centroid)
    };
    let left_seed = farthest_flat(flat, dim, &source, &distance);
    let left_seed_slice = &flat[left_seed * dim..(left_seed + 1) * dim];
    let right_seed = farthest_flat(flat, dim, left_seed_slice, &distance);

    let mut left = PartitionCentroid::new(Box::<[f32]>::from(left_seed_slice));
    let mut right = PartitionCentroid::new(Box::<[f32]>::from(
        &flat[right_seed * dim..(right_seed + 1) * dim],
    ));
    let half = count / 2;
    let mut differences = Vec::with_capacity(count);
    let mut order = Vec::with_capacity(count);
    let mut assignment = vec![false; count];
    let mut previous = vec![false; count];
    let mut has_previous = false;
    let mut rounds = 0_usize;
    loop {
        check_cancel(cancel)?;
        assign_into_flat(
            kernel,
            flat,
            dim,
            left.components(),
            right.components(),
            half,
            &mut differences,
            &mut order,
            &mut assignment,
        );
        let stable = has_previous && previous == assignment;
        // The same canonical membership produces byte-identical means. The
        // confirming round still counts, but has no centroid work to repeat.
        if !stable {
            left_sum.fill(0.0);
            right_sum.fill(0.0);
            let mut left_count = 0_usize;
            let mut right_count = 0_usize;
            for (vector, &is_left) in flat.chunks_exact(dim).zip(&assignment) {
                if is_left {
                    add_to_centroid_sum(&mut left_sum, vector);
                    left_count += 1;
                } else {
                    add_to_centroid_sum(&mut right_sum, vector);
                    right_count += 1;
                }
            }
            left = kernel.finish_centroid_mean(&left_sum, left_count, level)?;
            right = kernel.finish_centroid_mean(&right_sum, right_count, level)?;
        }
        std::mem::swap(&mut previous, &mut assignment);
        has_previous = true;
        rounds += 1;
        if stable || rounds == MAX_TRAINING_ROUNDS {
            return Ok(TrainedSplit {
                left,
                right,
                #[cfg(test)]
                rounds,
            });
        }
    }
}

/// Orders flat canonical-ID-sorted vectors by their distance difference to the
/// two centroids and assigns exactly `half` of them to the left cluster,
/// reusing caller scratch buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "reuses hoisted training scratch buffers across Lloyd rounds"
)]
fn assign_into_flat(
    kernel: &VectorKernel,
    flat: &[f32],
    dim: usize,
    left: &[f32],
    right: &[f32],
    half: usize,
    differences: &mut Vec<f64>,
    order: &mut Vec<usize>,
    assignment: &mut [bool],
) {
    let count = flat.len() / dim;
    differences.clear();
    for vector in flat.chunks_exact(dim) {
        let left_distance = kernel.placement_distance_validated(vector, left);
        let right_distance = kernel.placement_distance_validated(vector, right);
        differences.push(left_distance - right_distance);
    }
    order.clear();
    order.extend(0..count);
    // Only the left membership matters. The canonical position makes this
    // a total order even on ties; mean accumulation still follows ID order.
    order.select_nth_unstable_by(half, |&a, &b| {
        compare_finite(differences[a], differences[b]).then_with(|| a.cmp(&b))
    });
    assignment.fill(false);
    for &member in &order[..half] {
        assignment[member] = true;
    }
}

/// Returns the position of the entry farthest from `from`.
///
/// Vectors are in canonical ID order and a strictly greater distance is
/// required to win, so a distance tie keeps the smaller Child or Record ID.
fn farthest_flat<D: Fn(&[f32], &[f32]) -> f64>(
    flat: &[f32],
    dim: usize,
    from: &[f32],
    distance: &D,
) -> usize {
    let mut chunks = flat.chunks_exact(dim);
    let Some(first) = chunks.next() else {
        return 0;
    };
    let mut farthest = 0_usize;
    let mut best = distance(first, from);
    for (offset, vector) in chunks.enumerate() {
        let candidate = distance(vector, from);
        if candidate > best {
            best = candidate;
            farthest = offset + 1;
        }
    }
    farthest
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
    use crate::api::{IndexConfig, Metric};
    use crate::search::cache::{CacheKey, CachedBody, InternalBody, PartitionKind};
    use crate::storage::keys;
    use crate::storage::test_support::{MockReadTxn, empty_tree_key, id, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, PartitionTransition, PersistentValue,
    };

    const SEED: [u8; 32] = [7; 32];

    fn kernel(dimension: usize, metric: Metric) -> VectorKernel {
        VectorKernel::new(dimension, metric, SEED).expect("valid kernel")
    }

    /// Test adapter: validates dimension, sorts by canonical ID, packs flat,
    /// and invokes the production [`train_flat_sorted`] engine.
    fn train<I: Ord>(
        kernel: &VectorKernel,
        level: u32,
        mut entries: Vec<(I, Box<[f32]>)>,
    ) -> Result<TrainedSplit> {
        let dim = kernel.dimension();
        for (_, vector) in &entries {
            if vector.len() != dim || vector.iter().any(|c| !c.is_finite()) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        let mut flat = Vec::with_capacity(entries.len() * dim);
        for (_, vector) in entries {
            flat.extend_from_slice(&vector);
        }
        train_flat_sorted(kernel, level, TrainingVectors::Owned(flat), None)
    }

    fn cluster_mean<I>(
        kernel: &VectorKernel,
        level: u32,
        entries: &[(I, Box<[f32]>)],
        assignment: &[bool],
        left: bool,
    ) -> Result<PartitionCentroid> {
        kernel.centroid_mean(
            entries
                .iter()
                .zip(assignment)
                .filter(move |(_, member)| **member == left)
                .map(|(entry, _)| &*entry.1),
            level,
        )
    }

    fn farthest<I, D: Fn(&[f32], &[f32]) -> f64>(
        entries: &[(I, Box<[f32]>)],
        from: &[f32],
        distance: &D,
    ) -> usize {
        let mut farthest = 0_usize;
        let mut best = distance(&entries[0].1, from);
        for (index, (_, vector)) in entries.iter().enumerate().skip(1) {
            let candidate = distance(vector, from);
            if candidate > best {
                best = candidate;
                farthest = index;
            }
        }
        farthest
    }

    /// Entries with canonical IDs `a`, `b`, ... in the given vector order.
    fn entries(values: &[&[f32]]) -> Vec<(Bytes, Box<[f32]>)> {
        values
            .iter()
            .enumerate()
            .map(|(index, vector)| {
                (
                    Bytes::copy_from_slice(&[b'a' + index as u8]),
                    vector.to_vec().into_boxed_slice(),
                )
            })
            .collect()
    }

    fn assert_kind<T>(result: Result<T>, expected: ErrorKind) {
        assert_eq!(result.err().map(|error| error.kind()), Some(expected));
    }

    #[test]
    fn seeding_and_early_stop_on_a_one_dimensional_source() {
        // Source mean 3.25 seeds the farthest entry 10.0, whose farthest
        // partner is 0.0. The first balanced assignment {10, 2}|{0, 1} is
        // already stable, so training stops after the confirming round.
        let trained = train(
            &kernel(1, Metric::L2),
            1,
            entries(&[&[0.0], &[1.0], &[2.0], &[10.0]]),
        )
        .expect("trained");
        assert_eq!(trained.left.components(), &[6.0]);
        assert_eq!(trained.right.components(), &[0.5]);
        assert_eq!(trained.rounds, 2);
    }

    #[test]
    fn the_result_is_a_pure_function_of_the_entry_set() {
        let ordered = entries(&[&[0.0], &[1.0], &[2.0], &[10.0], &[4.5]]);
        let mut shuffled = ordered.clone();
        shuffled.reverse();
        let kernel = kernel(1, Metric::L2);
        let first = train(&kernel, 1, ordered).expect("trained");
        let second = train(&kernel, 1, shuffled).expect("trained");
        assert_eq!(first, second);
    }

    #[test]
    fn assignment_ties_break_by_canonical_id_order() {
        // Identical centroids make every distance difference zero, so the
        // balanced left cluster is exactly the first floor(n/2) canonical IDs.
        let flat = vec![0.0_f32, 1.0, 2.0, 10.0, 4.5];
        let mut differences = Vec::new();
        let mut order = Vec::new();
        let mut assignment = vec![false; 5];
        assign_into_flat(
            &kernel(1, Metric::L2),
            &flat,
            1,
            &[0.0],
            &[0.0],
            2,
            &mut differences,
            &mut order,
            &mut assignment,
        );
        assert_eq!(assignment, vec![true, true, false, false, false]);
    }

    #[test]
    fn seed_distance_ties_choose_the_smaller_id() {
        let kernel = kernel(1, Metric::L2);
        let distance = |vector: &[f32], centroid: &[f32]| {
            kernel
                .metric_kernel()
                .routing_distance_validated(vector, centroid)
        };

        // Entries 10.0 ("a") and 0.0 ("b") tie at distance 25 from 5.0; the
        // smaller ID wins even though it holds the larger value.
        let tied = entries(&[&[10.0], &[0.0], &[5.0]]);
        assert_eq!(farthest(&tied, &[5.0], &distance), 0);

        // Swapping the values between the same IDs moves the winner with the
        // ID, proving the tie-break is the ID rather than the value.
        let swapped = entries(&[&[0.0], &[10.0], &[5.0]]);
        assert_eq!(farthest(&swapped, &[5.0], &distance), 0);
    }

    #[test]
    fn identical_entries_still_produce_finite_balanced_centroids() {
        // All distances and differences tie, so both seeds and the left
        // cluster resolve purely by canonical ID order.
        let trained = train(
            &kernel(1, Metric::L2),
            1,
            entries(&[&[5.0], &[5.0], &[5.0]]),
        )
        .expect("trained");
        assert_eq!(trained.left.components(), &[5.0]);
        assert_eq!(trained.right.components(), &[5.0]);
        assert_eq!(trained.rounds, 2);
    }

    #[test]
    fn cosine_training_normalizes_cluster_centroids() {
        // In routing space cosine distance is the negated dot product between
        // unit vectors. The arithmetic mean of the right cluster is
        // `[-0.5, 0.5]`, so spherical training must persist its direction.
        for level in [1, 2] {
            let trained = train(
                &kernel(2, Metric::Cosine),
                level,
                entries(&[&[1.0, 0.0], &[0.0, 1.0], &[-1.0, 0.0]]),
            )
            .expect("trained");
            assert_eq!(trained.left.components(), &[1.0, 0.0]);
            let expected = std::f32::consts::FRAC_1_SQRT_2;
            assert!((trained.right.components()[0] + expected).abs() < 1e-6);
            assert!((trained.right.components()[1] - expected).abs() < 1e-6);
            assert_eq!(trained.rounds, 2);
            assert_eq!(trained.left.dispersion(), 0.0);
            assert_eq!(
                trained.right.dispersion(),
                if level == 1 { 0.5_f64.sqrt() } else { 0.0 }
            );
        }
    }

    #[test]
    fn inner_product_training_separates_norm_shells_with_unnormalized_means() {
        // Two parallel norm shells along +e_0: under Euclidean L2 placement,
        // split training separates r~1 from r~10 while preserving unnormalized
        // arithmetic mean centroids (dispersion = 0) for unbiased MIPS routing.
        let trained = train(
            &kernel(4, Metric::InnerProduct),
            1,
            entries(&[
                &[0.9, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0, 0.0],
                &[1.1, 0.0, 0.0, 0.0],
                &[9.9, 0.0, 0.0, 0.0],
                &[10.0, 0.0, 0.0, 0.0],
                &[10.0, 0.0, 0.0, 0.0],
                &[10.1, 0.0, 0.0, 0.0],
            ]),
        )
        .expect("trained");
        let mut norms = [trained.left.components()[0], trained.right.components()[0]];
        norms.sort_by(f32::total_cmp);
        assert!((norms[0] - 1.0).abs() < 1e-5, "inner shell mean: {norms:?}");
        assert!(
            (norms[1] - 10.0).abs() < 1e-5,
            "outer shell mean: {norms:?}"
        );
        assert_eq!(trained.left.dispersion(), 0.0);
        assert_eq!(trained.right.dispersion(), 0.0);
    }

    #[test]
    fn undersized_source_fails_closed_as_corruption() {
        let kernel = kernel(1, Metric::L2);
        // Atomic Ready -> DrainingSplit exposure only trains partitions with
        // entry_count > max >= 2; fewer than two entries fails closed.
        assert_kind(
            train(&kernel, 1, Vec::<(Bytes, Box<[f32]>)>::new()),
            ErrorKind::Corruption,
        );
        assert_kind(train(&kernel, 1, entries(&[&[3.0]])), ErrorKind::Corruption);
    }

    #[test]
    fn malformed_entry_vectors_are_corruption() {
        let kernel = kernel(2, Metric::L2);
        // Entry validation precedes the degenerate undersized-source handling,
        // so even a one-entry source fails closed on a malformed vector.
        for malformed in [
            entries(&[&[1.0]]),
            entries(&[&[1.0, f32::NAN]]),
            entries(&[&[1.0], &[2.0]]),
            entries(&[&[1.0, f32::NAN], &[2.0, 3.0]]),
        ] {
            assert_kind(train(&kernel, 1, malformed), ErrorKind::Corruption);
        }
    }

    #[test]
    fn extreme_magnitudes_convert_to_finite_f32() {
        let trained = train(
            &kernel(1, Metric::L2),
            1,
            entries(&[&[f32::MAX], &[-f32::MAX], &[0.0]]),
        )
        .expect("trained");
        assert!(
            trained
                .left
                .components()
                .iter()
                .all(|component| component.is_finite())
        );
        assert!(
            trained
                .right
                .components()
                .iter()
                .all(|component| component.is_finite())
        );
        assert_eq!(trained.left.components(), &[f32::MAX]);
        assert_eq!(trained.right.components(), &[-f32::MAX / 2.0]);
    }

    #[test]
    fn training_never_exceeds_the_ten_round_cap() {
        // Balanced binary training stabilizes within a few rounds in practice;
        // the ten-round cap is the deterministic termination backstop. Sweep
        // pseudo-random sources to guard the bound and the stable output.
        let mut rng = crate::storage::test_support::TestRng::new(0x8f3a_2b19);
        let mut rand = move || ((rng.next_u32() >> 8) % 4_001) as f32 / 1_000.0 - 2.0;
        let kernel = kernel(3, Metric::L2);
        for n in 2..64_usize {
            let entries: Vec<(Bytes, Box<[f32]>)> = (0..n)
                .map(|index| {
                    (
                        Bytes::from(index.to_be_bytes().to_vec()),
                        vec![rand(), rand(), rand()].into_boxed_slice(),
                    )
                })
                .collect();
            let trained = train(&kernel, 1, entries.clone()).expect("trained");
            assert!(trained.rounds <= MAX_TRAINING_ROUNDS);
            assert_eq!(train(&kernel, 1, entries).expect("trained"), trained);
        }
    }

    // Independent full-sort/recompute protocol oracle for persisted centroid
    // bytes and round counts. It intentionally retains the specified numeric
    // reduction order while the implementation chooses only a membership set.
    fn reference_train<I: Ord>(
        kernel: &VectorKernel,
        level: u32,
        mut entries: Vec<(I, Box<[f32]>)>,
    ) -> Result<TrainedSplit> {
        for (_, vector) in &entries {
            if vector.len() != kernel.dimension() || vector.iter().any(|c| !c.is_finite()) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        if kernel.is_cosine() {
            for (_, vector) in &mut entries {
                kernel.normalize_centroid_in_place(vector)?;
            }
        }
        if entries.len() < 2 {
            return Err(Error::new(ErrorKind::Corruption));
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));

        // Every input is persistent training data validated above, so the
        // kernel's caller-versus-persistent error distinction collapses to
        // Corruption here.
        let distance = |vector: &[f32], centroid: &[f32]| {
            kernel.placement_distance_validated(vector, centroid)
        };

        let mut source_sum = vec![0.0_f64; kernel.dimension()];
        for (_, vector) in &entries {
            add_to_centroid_sum(&mut source_sum, vector);
        }
        let source = finish_centroid_mean_raw(&source_sum, entries.len())?;
        let left_seed = farthest(&entries, &source, &distance);
        let right_seed = farthest(&entries, &entries[left_seed].1, &distance);

        let mut left = PartitionCentroid::new(entries[left_seed].1.clone());
        let mut right = PartitionCentroid::new(entries[right_seed].1.clone());
        let half = entries.len() / 2;
        let mut previous: Option<Vec<bool>> = None;
        let mut rounds = 0_usize;
        loop {
            let assignment = reference_assign(
                &entries,
                left.components(),
                right.components(),
                half,
                &distance,
            );
            let stable = previous.as_ref() == Some(&assignment);
            left = cluster_mean(kernel, level, &entries, &assignment, true)?;
            right = cluster_mean(kernel, level, &entries, &assignment, false)?;
            previous = Some(assignment);
            rounds += 1;
            if stable || rounds == MAX_TRAINING_ROUNDS {
                return Ok(TrainedSplit {
                    left,
                    right,
                    rounds,
                });
            }
        }
    }

    fn reference_assign<I, D: Fn(&[f32], &[f32]) -> f64>(
        entries: &[(I, Box<[f32]>)],
        left: &[f32],
        right: &[f32],
        half: usize,
        distance: &D,
    ) -> Vec<bool> {
        let mut differences = Vec::with_capacity(entries.len());
        for (_, vector) in entries {
            differences.push(distance(vector, left) - distance(vector, right));
        }
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_by(|&a, &b| {
            compare_finite(differences[a], differences[b]).then_with(|| a.cmp(&b))
        });
        let mut assignment = vec![false; entries.len()];
        for &member in &order[..half] {
            assignment[member] = true;
        }
        assignment
    }

    #[test]
    fn optimized_training_matches_full_sort_protocol_bytes_and_rounds() {
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for dimension in [1, 3, 16, 128] {
                let kernel = kernel(dimension, metric);
                for count in [0, 1, 2, 3, 5, 32, 127, 128, 129] {
                    for pattern in 0..4 {
                        let entries: Vec<(usize, Box<[f32]>)> = (0..count)
                            .rev()
                            .map(|id| {
                                let vector = (0..dimension)
                                    .map(|axis| match pattern {
                                        0 => 0.0,
                                        1 => (id % 3) as f32 - 1.0,
                                        2 => ((id * 17 + axis * 11) % 29) as f32 - 14.0,
                                        _ => {
                                            if (id + axis) % 2 == 0 {
                                                f32::MAX
                                            } else {
                                                -f32::MAX
                                            }
                                        }
                                    })
                                    .collect::<Vec<_>>()
                                    .into_boxed_slice();
                                (id, vector)
                            })
                            .collect();
                        let expected = reference_train(&kernel, 1, entries.clone());
                        let actual = train(&kernel, 1, entries);
                        match (actual, expected) {
                            (Ok(actual), Ok(expected)) => {
                                assert_eq!(actual.rounds, expected.rounds);
                                assert_eq!(
                                    actual.left.dispersion().to_bits(),
                                    expected.left.dispersion().to_bits()
                                );
                                assert_eq!(
                                    actual.right.dispersion().to_bits(),
                                    expected.right.dispersion().to_bits()
                                );
                                assert_eq!(
                                    actual
                                        .left
                                        .components()
                                        .iter()
                                        .map(|x| x.to_bits())
                                        .collect::<Vec<_>>(),
                                    expected
                                        .left
                                        .components()
                                        .iter()
                                        .map(|x| x.to_bits())
                                        .collect::<Vec<_>>()
                                );
                                assert_eq!(
                                    actual
                                        .right
                                        .components()
                                        .iter()
                                        .map(|x| x.to_bits())
                                        .collect::<Vec<_>>(),
                                    expected
                                        .right
                                        .components()
                                        .iter()
                                        .map(|x| x.to_bits())
                                        .collect::<Vec<_>>()
                                );
                            }
                            (Err(actual), Err(expected)) => {
                                assert_eq!(actual.kind(), expected.kind())
                            }
                            outcomes => panic!("protocol mismatch: {outcomes:?}"),
                        }
                    }
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn internal_training_reuses_epoch_validated_partition_cache_with_zero_scans() {
        let index = id(9);
        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, SEED).expect("manifest");
        let tree = empty_tree_key();
        let entries = vec![
            (pk(10), ChildEntry::new(vec![0.0, 0.0])),
            (pk(11), ChildEntry::new(vec![1.0, 0.0])),
            (pk(12), ChildEntry::new(vec![10.0, 0.0])),
            (pk(13), ChildEntry::new(vec![11.0, 0.0])),
        ];
        let body = InternalBody::try_from_child_entries(&entries, 2, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            entries.len() as u32,
            7,
            None,
            PartitionTransition::Ready,
            entries.len() as u64,
            0,
            0,
            body.child_digest(),
        )
        .unwrap();
        let cache = PartitionCache::new(1 << 20);
        cache.install(
            CacheKey::new(index, tree.clone(), pk(1), PartitionKind::Internal),
            std::sync::Arc::new(CachedBody::from_internal_body(7, 2, body)),
        );

        // Warm epoch hit must succeed with zero scans (MockReadTxn::with_failing_scans).
        let read =
            ReadLogicalTxn::for_index(MockReadTxn::new(Vec::new()).with_failing_scans(), &manifest);
        let trained =
            train_split_centroids_observed(read, &tree, pk(1), header, Some(&cache), None)
                .await
                .expect("warm cache hit skips KV scan");
        let mut xs = [
            trained.left().components()[0],
            trained.right().components()[0],
        ];
        xs.sort_by(f32::total_cmp);
        assert_eq!(xs, [0.5, 10.5]);

        // Epoch mismatch falls back to raw KV scan and produces identical centroids.
        let codec = ValueCodec::for_index(&manifest);
        let rows: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|(child, entry)| {
                (
                    keys::child_entry_key(index, &tree, pk(1), *child),
                    codec
                        .encode(&PersistentValue::ChildEntry(entry.clone()))
                        .unwrap(),
                )
            })
            .collect();
        let stale_header = PartitionHeader::new_internal(
            2,
            entries.len() as u32,
            7 + crate::storage::values::CHILD_DELTA_WINDOW + 1,
            None,
            PartitionTransition::Ready,
            entries.len() as u64,
            0,
            0,
            header.child_digest(),
        )
        .unwrap();
        let read = ReadLogicalTxn::for_index(MockReadTxn::new(rows), &manifest);
        let scanned =
            train_split_centroids_observed(read, &tree, pk(1), stale_header, Some(&cache), None)
                .await
                .expect("stale epoch falls back to raw scan");
        assert_eq!(scanned, trained);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn large_training_offloads_with_bit_exact_centroids_and_honors_cancellation() {
        let dim = 128_usize;
        let count = OFFLOAD_TRAINING_FLOATS / dim;
        assert!(count * dim >= OFFLOAD_TRAINING_FLOATS);
        let index = id(11);
        let config = IndexConfig::new(dim, Metric::Cosine).expect("config");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, SEED).expect("manifest");
        let tree = empty_tree_key();
        let mut entries = Vec::with_capacity(count);
        let mut ref_entries = Vec::with_capacity(count);
        for i in 0..count {
            let mut vec = vec![0.0_f32; dim];
            vec[i % dim] = 1.0;
            vec[(i * 7 + 3) % dim] += if i % 2 == 0 { 0.5 } else { -0.5 };
            let child = pk((i + 10) as u64);
            entries.push((child, ChildEntry::new(vec.clone())));
            ref_entries.push((child, vec.into_boxed_slice()));
        }
        let body = InternalBody::try_from_child_entries(&entries, dim, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            count as u32,
            3,
            None,
            PartitionTransition::Ready,
            count as u64,
            0,
            0,
            body.child_digest(),
        )
        .unwrap();
        let cache = PartitionCache::new(4 * 1024 * 1024);
        cache.install(
            CacheKey::new(index, tree.clone(), pk(1), PartitionKind::Internal),
            std::sync::Arc::new(CachedBody::from_internal_body(3, 2, body)),
        );

        let expected = reference_train(manifest.vector_kernel().unwrap(), 2, ref_entries)
            .expect("reference train");
        let read =
            ReadLogicalTxn::for_index(MockReadTxn::new(Vec::new()).with_failing_scans(), &manifest);
        let actual = train_split_centroids_observed(read, &tree, pk(1), header, Some(&cache), None)
            .await
            .expect("offloaded training succeeds");
        assert_eq!(
            actual
                .left()
                .components()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected
                .left
                .components()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual
                .right()
                .components()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected
                .right
                .components()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual.left().dispersion().to_bits(),
            expected.left.dispersion().to_bits()
        );
        assert_eq!(
            actual.right().dispersion().to_bits(),
            expected.right.dispersion().to_bits()
        );

        // Pre-cancelled token exits immediately with Cancelled.
        let cancel = CancellationToken::new();
        cancel.cancel();
        let read =
            ReadLogicalTxn::for_index(MockReadTxn::new(Vec::new()).with_failing_scans(), &manifest);
        let err =
            train_split_centroids_observed(read, &tree, pk(1), header, Some(&cache), Some(&cancel))
                .await
                .expect_err("cancelled");
        assert_eq!(err.kind(), ErrorKind::Cancelled);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn leaf_split_snapshot_matches_train_split_centroids_across_metrics() {
        use crate::search::rabitq::ValidatedRaBitQ;
        use crate::storage::values::{LeafEntry, VectorRecord};

        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            let dim = 4_usize;
            let config = IndexConfig::new(dim, metric)
                .expect("config")
                .with_leaf_partition_entries(2, 4)
                .expect("leaf bounds");
            let manifest =
                IndexManifest::new(IndexLifecycle::Active, id(5), config, SEED).expect("manifest");
            let codec = ValueCodec::for_index(&manifest);
            let tree = empty_tree_key();
            let header =
                PartitionHeader::new(1, 6, 9, None, PartitionTransition::Ready).expect("header");

            let raw_vectors: [[f32; 4]; 6] = [
                [1.0, 0.2, 0.0, 0.1],
                [0.9, 0.3, 0.1, 0.0],
                [1.1, 0.1, 0.0, 0.2],
                [-1.0, 0.1, 0.9, 0.0],
                [-0.8, 0.2, 1.0, 0.1],
                [-1.1, 0.0, 0.8, 0.2],
            ];
            let mut rows = Vec::new();
            rows.push((
                keys::header_key(id(5), &tree, pk(1)),
                codec
                    .encode(&PersistentValue::PartitionHeader(header))
                    .unwrap(),
            ));
            for (idx, vector) in raw_vectors.iter().enumerate() {
                let rec_id = Bytes::from(format!("id-{idx}"));
                let code = ValidatedRaBitQ::quantize(vector).unwrap().into_bytes();
                let leaf_entry = LeafEntry::new(Vec::new(), code);
                rows.push((
                    keys::leaf_entry_key(id(5), &tree, pk(1), &rec_id).unwrap(),
                    codec
                        .encode(&PersistentValue::LeafEntry(leaf_entry))
                        .unwrap(),
                ));
                let record = VectorRecord::new(vector.to_vec(), Vec::new());
                rows.push((
                    keys::record_key(id(5), &rec_id).unwrap(),
                    codec
                        .encode(&PersistentValue::VectorRecord(record))
                        .unwrap(),
                ));
            }
            rows.sort_by(|a, b| a.0.cmp(&b.0));

            let ref_read = ReadLogicalTxn::for_index(MockReadTxn::new(rows.clone()), &manifest);
            let baseline = train_split_centroids(ref_read, &tree, pk(1))
                .await
                .expect("baseline train");

            let generous_budget = AdmissionBudget {
                max_mutations: 1_000,
                max_mutation_bytes: 1 << 20,
                mutation_key_overhead_bytes: 0,
            };
            let atomic_read = ReadLogicalTxn::for_index(MockReadTxn::new(rows.clone()), &manifest);
            let planned = train_leaf_split_snapshot(
                atomic_read,
                &tree,
                pk(1),
                header,
                true,
                topology::SourceRemoval::PointDeletes,
                generous_budget,
                None,
            )
            .await
            .expect("atomic snapshot plan");

            assert_eq!(
                planned.centroids.left().components(),
                baseline.left().components()
            );
            assert_eq!(
                planned.centroids.right().components(),
                baseline.right().components()
            );
            assert_eq!(
                planned.centroids.left().dispersion().to_bits(),
                baseline.left().dispersion().to_bits()
            );
            assert_eq!(
                planned.centroids.right().dispersion().to_bits(),
                baseline.right().dispersion().to_bits()
            );
            let prepared = planned.atomic.expect("fits generous budget");
            assert_eq!(prepared.snapshot_epoch, 9);
            assert_eq!(prepared.entries.len(), 6);
            assert_eq!(prepared.assign_left.len(), 6);
            assert!(prepared.target_counts[0] >= 2 && prepared.target_counts[1] >= 2);
            assert_eq!(prepared.target_counts[0] + prepared.target_counts[1], 6);

            // Tight budget drops atomic payload while keeping bit-identical centroids for expose_split.
            let tight_budget = AdmissionBudget {
                max_mutations: 8,
                max_mutation_bytes: 1_024,
                mutation_key_overhead_bytes: 0,
            };
            let fallback_read = ReadLogicalTxn::for_index(MockReadTxn::new(rows), &manifest);
            let fallback = train_leaf_split_snapshot(
                fallback_read,
                &tree,
                pk(1),
                header,
                true,
                topology::SourceRemoval::PointDeletes,
                tight_budget,
                None,
            )
            .await
            .expect("fallback plan");
            assert!(fallback.atomic.is_none());
            assert_eq!(fallback.centroids, baseline);
        }
    }
}
