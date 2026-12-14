//! Bounded split driver combining 1-transaction atomic leaf splits with the
//! multi-transaction expose-then-drain split protocol (ADR 0014).
//!
//! Cold and warm `Ready` leaves (`level == 1`) attempt a 1-transaction atomic
//! split that commits both `Ready` targets, relocated `LeafEntry`s, repointed
//! `RecordLocation`s, and the single `+2/-1` parent `ChildDelta` (or fresh
//! root installation) in one write transaction whenever
//! `Header(source).cache_epoch()` is unchanged since the planning snapshot and
//! the mutation set fits the transaction budget. Hot leaves mutated
//! concurrently or leaves exceeding the budget instead expose their targets in
//! the same write transaction, entering the durable 2-state machine
//! (`Ready → DrainingSplit →` completed, with `ReceivingSplit` targets promoted
//! to `Ready` at completion), which internal splits (`level > 1`) always use.
//!
//! Two-phase dynamic draining, key warming, and `remaining == 0` finalization
//! chaining are shared with [`super::merge`] via `super::drain`.

use std::sync::Arc;

use bytes::Bytes;

#[cfg(feature = "test-support")]
use crate::api::OperationOptions;
use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::observe::labels::{FixupKind, Operation};
#[cfg(feature = "test-support")]
use crate::runtime::{RetryPolicy, Runtime};
use crate::runtime::{reads, writes};
use crate::search::rabitq::{CentroidQuery, LeafCenter};
use crate::storage::backend::{Backend, ReadOps, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::topology::Fence;
use crate::storage::values::{
    IndexManifest, PartitionHeader, PartitionTransition, expect_leaf_center,
};
use crate::storage::{ReadLogicalTxn, WriteLogicalTxn, maintenance_hints, topology, tree_manifest};

use super::drain::{
    self, DrainBatch, DrainMode, DrainOutcome, FinalizeStep, WarmCandidates, WarmTargets,
};
use super::fixup::{StepContext, StepOutcome, StepResult, StepStatus};
use super::routing;
use super::training;

/// The outcome of [`expose_targets`].
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TargetExposure {
    /// Both targets are published as `ReceivingSplit` (by this or a previous
    /// committed attempt) and the source is `DrainingSplit`.
    Exposed {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
    },
    /// The source is no longer split-eligible (`Ready` at or below maximum,
    /// `ReceivingSplit`, `Merging`, or already retired).
    SourceAdvanced,
}

/// The outcome of one bounded [`drain_batch`].
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DrainStep {
    /// The batch committed; `remaining` is the source's exact entry count
    /// afterwards.
    Drained {
        /// The number of entries this batch moved.
        moved: usize,
        /// The source's exact entry count after the batch.
        remaining: u32,
    },
    /// The source is no longer `DrainingSplit`; a competing worker completed
    /// the split or it never entered `DrainingSplit`.
    SourceAdvanced,
}

/// What one [`advance`] rediscovery pass did.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Advance {
    /// Nothing to do: the partition is `Ready` at or below the split
    /// threshold, a `ReceivingSplit` target waiting for its source, or
    /// `Merging` (advanced by [`super::merge`]).
    Idle,
    /// The partition's targets are exposed and it is now `DrainingSplit`.
    Exposed {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
    },
    /// One drain batch committed.
    Drained {
        /// The number of entries this batch moved.
        moved: usize,
        /// The source's exact entry count after the batch.
        remaining: u32,
    },
    /// The split completed and promoted both targets to `Ready`.
    Completed {
        /// The promoted left target.
        left: PartitionKey,
        /// The promoted right target.
        right: PartitionKey,
        /// The updated parent (or newly installed root on a root split), or
        /// `None` when a competing worker already finalized the split.
        parent: Option<PartitionKey>,
    },
}

/// Trains and atomically exposes both split targets of one over-maximum
/// `Ready` source, advancing it directly to `DrainingSplit` in one write
/// transaction.
#[cfg(feature = "test-support")]
pub async fn expose_targets<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<TargetExposure> {
    expose_targets_ctx(
        backend,
        manifest,
        tree_id,
        source,
        StepContext::standalone(retry),
    )
    .await
}

/// Same as [`expose_targets`], using `runtime`'s pooled `KeyPool` and cache.
#[cfg(feature = "test-support")]
pub async fn expose_targets_in_runtime<B: Backend>(
    runtime: &Runtime<B>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<TargetExposure> {
    let inner = runtime.inner();
    let (_admission, backend) = inner
        .admit(Operation::OpenIndex, &OperationOptions::default())
        .await?;
    expose_targets_ctx(
        backend.as_ref(),
        manifest,
        tree_id,
        source,
        inner.step_context(retry),
    )
    .await
}

#[cfg(feature = "test-support")]
async fn expose_targets_ctx<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<TargetExposure> {
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_id, source).await?
    else {
        return Ok(TargetExposure::SourceAdvanced);
    };
    let header = observed.header;
    match header.transition() {
        PartitionTransition::Ready
            if header.entry_count() > manifest.config().max_partition_entries(header.level()) => {}
        PartitionTransition::DrainingSplit { left, right } => {
            return Ok(TargetExposure::Exposed { left, right });
        }
        _ => return Ok(TargetExposure::SourceAdvanced),
    }
    let centroids = training::train_split_centroids_observed(
        observed.txn,
        tree_id,
        source,
        header,
        ctx.cache,
        ctx.cancel,
    )
    .await?;
    match start_split_txn(
        backend, manifest, tree_id, source, header, ctx, &centroids, None,
    )
    .await?
    {
        topology::SplitStart::Exposure(
            topology::ExposeOutcome::Exposed { left, right, .. }
            | topology::ExposeOutcome::AlreadyExposed { left, right },
        ) => Ok(TargetExposure::Exposed { left, right }),
        _ => Ok(TargetExposure::SourceAdvanced),
    }
}

/// Ephemeral per-worker-turn routing cache carried from a leaf split exposure
/// into subsequent `DrainingSplit` drain batches for the same source leaf.
///
/// Reusing training-time preprocessed routing vectors is sound only once a
/// `DrainingSplit` snapshot proves
/// `drain_epoch - train_epoch == drain_count - train_count`. Because every
/// `LeafCounterDelta` advances `Δcount = added - removed` and
/// `Δepoch = added + removed + touched`, equality implies `removed == 0` and
/// `touched == 0` (zero deletes, zero cross-leaf moves out, and zero in-place
/// upserts since training). Once verified in `DrainingSplit`, foreground writes
/// cannot insert or upsert in place into the draining source, so every ID
/// remaining in the source that is present in `ids` keeps its exact
/// training-time routing vector across all drain batches of the turn.
pub(crate) struct SplitDrainCache {
    train_epoch: u64,
    train_count: u32,
    verified_immutable: bool,
    /// Strictly ascending Record IDs from the training snapshot.
    ids: Vec<Bytes>,
    /// Row-major preprocessed routing vectors (`ids.len() * dim`) aligned with `ids`.
    routings: Vec<f32>,
    dim: usize,
}

impl SplitDrainCache {
    /// Carries the routing vectors of a split trained from every snapshot
    /// entry; a split trained from a sample has none to carry.
    fn from_trained(trained: training::TrainedLeafSplit, dim: usize) -> Option<Self> {
        let complete = trained.complete?;
        let ids: Vec<Bytes> = complete.entries.into_iter().map(|(id, _)| id).collect();
        Some(Self {
            train_epoch: trained.snapshot_epoch,
            train_count: trained.snapshot_count,
            verified_immutable: false,
            ids,
            routings: complete.routings,
            dim,
        })
    }

    /// Validates that no delete or in-place upsert occurred between the
    /// training snapshot and `DrainingSplit` exposure.
    fn verify_for_drain(&mut self, source_header: PartitionHeader) -> bool {
        if self.verified_immutable {
            return true;
        }
        let Some(d_epoch) = source_header.cache_epoch().checked_sub(self.train_epoch) else {
            return false;
        };
        let Some(d_count) =
            u64::from(source_header.entry_count()).checked_sub(u64::from(self.train_count))
        else {
            return false;
        };
        if d_epoch == d_count {
            self.verified_immutable = true;
            true
        } else {
            false
        }
    }

    /// Looks up the preprocessed routing vector for `id` in O(log n).
    fn lookup(&self, id: &[u8]) -> Option<&[f32]> {
        let idx = self
            .ids
            .binary_search_by(|candidate| candidate.as_ref().cmp(id))
            .ok()?;
        let start = idx * self.dim;
        Some(&self.routings[start..start + self.dim])
    }
}

/// Trains a 1-transaction atomic split of one over-maximum `Ready` leaf from
/// the caller's validated snapshot and executes [`start_split_txn`], which
/// exposes instead when the leaf changed since the snapshot or the split
/// exceeds the transaction admission budget.
async fn split_leaf_start<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(topology::SplitStart, Option<SplitDrainCache>)> {
    let source_header = observed.header;
    let trained = training::train_leaf_split_snapshot(
        observed.txn,
        tree_id,
        source,
        observed.header,
        ctx.cancel,
    )
    .await?;
    // A leaf trained from a sample has no complete plan and always exposes.
    let plan = trained
        .complete
        .as_ref()
        .map(|complete| topology::AtomicLeafSplitPlan {
            snapshot_epoch: trained.snapshot_epoch,
            entries: &complete.entries,
            assign_left: &complete.assign_left,
            routings: &complete.routings,
        });
    let outcome = start_split_txn(
        backend,
        manifest,
        tree_id,
        source,
        source_header,
        ctx,
        &trained.centroids,
        plan.as_ref(),
    )
    .await?;
    // Install newly committed immutable target `LeafCenter`s into the cache
    // when this call persisted `trained.centroids`.
    if let Some(cache) = ctx.cache {
        match &outcome {
            topology::SplitStart::CompletedAtomic { left, right, .. }
            | topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                left,
                right,
                ..
            }) => {
                cache.install_leaf_centers(
                    manifest.logical_index_id(),
                    [
                        (
                            tree_id,
                            *left,
                            Arc::new(trained.centroids.left().code().clone()),
                        ),
                        (
                            tree_id,
                            *right,
                            Arc::new(trained.centroids.right().code().clone()),
                        ),
                    ],
                );
            }
            _ => {}
        }
    }
    let drain_cache = match &outcome {
        topology::SplitStart::Exposure(
            topology::ExposeOutcome::Exposed { .. }
            | topology::ExposeOutcome::AlreadyExposed { .. },
        ) => SplitDrainCache::from_trained(trained, manifest.config().dimension()),
        _ => None,
    };
    Ok((outcome, drain_cache))
}

/// Runs one split-start write step with trained `centroids`: a complete atomic
/// leaf split when `atomic_plan` still applies, otherwise target exposure
/// ([`topology::split_or_expose`]). Target keys (and `new_root` for a root
/// split) are reserved beforehand (ADR 0013); a parent that cannot accept the
/// new children retries the step from a fresh snapshot with the same keys.
/// `source_header` is the planning snapshot's view; a leaf whose advisory
/// `parent_hint` turns out stale passes cached-descent parent candidates.
#[expect(
    clippy::too_many_arguments,
    reason = "binds backend, manifest, tree, source identity, snapshot Header, step context, trained centroids, and optional atomic plan"
)]
async fn start_split_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    source_header: PartitionHeader,
    ctx: StepContext<'_, B>,
    centroids: &training::SplitCentroids,
    atomic_plan: Option<&topology::AtomicLeafSplitPlan<'_>>,
) -> Result<topology::SplitStart> {
    let is_root = source_header.is_root();
    let reserved = reserve_split_keys(backend, manifest, is_root, ctx).await?;
    let outcome = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                let target_centroids = [centroids.left(), centroids.right()];
                let source_centroid = is_root.then(|| centroids.source());
                let parent_candidates = routing::stale_leaf_parent_candidates(
                    txn,
                    manifest,
                    tree_id,
                    source,
                    source_header,
                    ctx.cache,
                    ctx.cancel,
                )
                .await?;
                let outcome = topology::split_or_expose(
                    txn,
                    tree_id,
                    source,
                    reserved,
                    target_centroids,
                    source_centroid,
                    atomic_plan,
                    &parent_candidates,
                )
                .await?;
                Ok(match outcome {
                    topology::SplitStart::Exposure(topology::ExposeOutcome::ParentNotAccepting) => {
                        writes::StepControl::Retry
                    }
                    topology::SplitStart::CompletedAtomic { .. }
                    | topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed { .. }) => {
                        writes::StepControl::Commit(outcome)
                    }
                    topology::SplitStart::Exposure(
                        topology::ExposeOutcome::AlreadyExposed { .. }
                        | topology::ExposeOutcome::NotEligible
                        | topology::ExposeOutcome::SourceAdvanced,
                    ) => writes::StepControl::Noop(outcome),
                })
            })
        },
    )
    .await?;
    if let Some(runtime) = ctx.runtime {
        match &outcome {
            topology::SplitStart::CompletedAtomic {
                new_root: Some((new_root, tree_key)),
                ..
            }
            | topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                new_root: Some((new_root, _, tree_key)),
                ..
            }) => {
                runtime.note_tree_root(manifest.logical_index_id(), tree_key, tree_id, *new_root);
            }
            _ => {}
        }
    }
    Ok(outcome)
}

/// Reserves one split's never-reused keys (ADR 0013): 3 keys `(new_root, left,
/// right)` for a root split or 2 keys `(left, right)` for a non-root split,
/// from the Runtime's index-wide pool or for standalone drivers in one short
/// write step of their own. Keys a split never uses are valid gaps.
async fn reserve_split_keys<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    is_root: bool,
    ctx: StepContext<'_, B>,
) -> Result<topology::ReservedSplitKeys> {
    if let Some(runtime) = ctx.runtime {
        return runtime.reserve_split_keys(manifest, is_root).await;
    }
    let needed = if is_root { 3 } else { 2 };
    let reservation = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                tree_manifest::reserve_keys(txn, needed)
                    .await
                    .map(writes::StepControl::Commit)
            })
        },
    )
    .await?;
    topology::ReservedSplitKeys::consecutive(reservation.next_partition(), is_root)
}

/// Moves one bounded batch of source entries to their nearer split target.
#[cfg(feature = "test-support")]
pub async fn drain_batch<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<DrainStep> {
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_id, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    match drain_observed(
        backend,
        manifest,
        tree_id,
        source,
        StepContext::standalone(retry),
        observed,
        &mut None,
    )
    .await?
    {
        DrainOutcome::Drained {
            moved, remaining, ..
        } => Ok(DrainStep::Drained { moved, remaining }),
        DrainOutcome::SourceAdvanced | DrainOutcome::NotDraining | DrainOutcome::NoReadyTarget => {
            Ok(DrainStep::SourceAdvanced)
        }
    }
}

/// Resolves the two immutable target `LeafCenter`s for a `DrainingSplit` leaf,
/// hitting `PartitionCache` first and reading only misses from `read` (and
/// publishing fetched misses back into `PartitionCache`).
async fn load_split_leaf_centers<T: ReadOps>(
    read: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    left: PartitionKey,
    right: PartitionKey,
    cache: Option<&crate::search::cache::PartitionCache>,
) -> Result<(Arc<LeafCenter>, Arc<LeafCenter>)> {
    let index = manifest.logical_index_id();
    let mut left_center = cache.and_then(|c| c.lookup_leaf_center(index, tree_id, left));
    let mut right_center = cache.and_then(|c| c.lookup_leaf_center(index, tree_id, right));

    let mut missing = Vec::new();
    if left_center.is_none() {
        missing.push(left);
    }
    if right_center.is_none() {
        missing.push(right);
    }
    if !missing.is_empty() {
        let keys = missing
            .iter()
            .map(|&partition| LogicalKey::LeafCenter {
                index,
                tree_id,
                partition,
            })
            .collect();
        let values = read.batch_get(keys).await?;
        if values.len() != missing.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut to_install = Vec::with_capacity(missing.len());
        for (partition, raw) in missing.into_iter().zip(values) {
            let center = expect_leaf_center(raw)?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?
                .into_center();
            let center = Arc::new(center);
            to_install.push((tree_id, partition, Arc::clone(&center)));
            if partition == left {
                left_center = Some(center);
            } else {
                right_center = Some(center);
            }
        }
        if let Some(cache) = cache {
            cache.install_leaf_centers(index, to_install);
        }
    }
    match (left_center, right_center) {
        (Some(l), Some(r)) => Ok((l, r)),
        _ => Err(Error::new(ErrorKind::Backend)),
    }
}

/// Fixes the drain candidates in the snapshot that classified the source and
/// executes one bounded split drain write transaction.
async fn drain_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
    split_cache: &mut Option<SplitDrainCache>,
) -> Result<DrainOutcome> {
    let reads::PartitionRead {
        txn: mut read,
        header: source_header,
    } = observed;
    let (left, right) = match source_header.transition() {
        PartitionTransition::DrainingSplit { left, right } => (left, right),
        _ => return Ok(DrainOutcome::SourceAdvanced),
    };
    let Some(scanned) = drain::next_drain_batch(
        &mut read,
        manifest,
        tree_id,
        source,
        source_header,
        DrainMode::Split,
        backend.admission_budget(),
    )
    .await?
    else {
        return Ok(DrainOutcome::Drained {
            moved: 0,
            remaining: 0,
            followups: Vec::new(),
        });
    };
    // Target centroids are immutable once exposed (ADR 0014): leaves read
    // their immutable `LeafCenter`s (hitting `PartitionCache` when warm);
    // internal partitions read `ChildEntry` from their parent via O(1)
    // `parent_hint` (with root-down fallback if the parent concurrently split
    // or merged). Precompute exact left/right routing distances so the write
    // transaction reads zero `VectorRecord`s and runs zero FWHT.
    let kernel = manifest.vector_kernel()?;
    let dim = manifest.config().dimension();

    let scored_batch = match scanned.kind {
        DrainBatch::Leaf(ids) => {
            let (left_center, right_center) =
                load_split_leaf_centers(&mut read, manifest, tree_id, left, right, ctx.cache)
                    .await?;
            if left_center.dimension() != dim || right_center.dimension() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let (left_code, right_code) = (left_center.code_ref(), right_center.code_ref());
            let mut distances = Vec::with_capacity(ids.len());
            let total_floats = ids
                .len()
                .checked_mul(dim)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            if let Some(cache) = split_cache.as_mut()
                && !cache.verify_for_drain(source_header)
            {
                *split_cache = None;
            }
            let routings = if let Some(cache) = split_cache.as_ref() {
                let mut routings = vec![0.0_f32; total_floats];
                let mut missing_slots = Vec::new();
                for (slot, id) in ids.iter().enumerate() {
                    if let Some(cached) = cache.lookup(id.as_ref()) {
                        routings[slot * dim..(slot + 1) * dim].copy_from_slice(cached);
                    } else {
                        missing_slots.push(slot);
                    }
                }
                if !missing_slots.is_empty() {
                    let missing_ids = missing_slots.iter().map(|&slot| &ids[slot]);
                    drain::for_each_leaf_routing_vector(
                        &mut read,
                        manifest,
                        missing_ids,
                        |miss_idx, routing| {
                            let slot = missing_slots[miss_idx];
                            routings[slot * dim..(slot + 1) * dim].copy_from_slice(routing);
                            Ok(())
                        },
                    )
                    .await?;
                }
                routings
            } else {
                let mut routings = Vec::with_capacity(total_floats);
                drain::for_each_leaf_routing_vector(
                    &mut read,
                    manifest,
                    ids.iter(),
                    |_, routing| {
                        routings.extend_from_slice(routing);
                        Ok(())
                    },
                )
                .await?;
                routings
            };
            for routing in routings.chunks_exact(dim) {
                let query = CentroidQuery::new(routing)?;
                let left_distance = kernel.placement_distance_code(&query, left_code);
                let right_distance = kernel.placement_distance_code(&query, right_code);
                distances.push((left_distance, right_distance));
            }
            SplitDrainBatch::Leaf {
                ids,
                distances,
                routings,
            }
        }
        DrainBatch::Child {
            children,
            flat_centroids,
        } => {
            let [left_centroid, right_centroid] = topology::read_split_target_centroids(
                &mut read,
                manifest,
                tree_id,
                source_header,
                left,
                right,
            )
            .await?;
            if left_centroid.dimension() != dim || right_centroid.dimension() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let (left_code, right_code) = (
                left_centroid.code().code_ref(),
                right_centroid.code().code_ref(),
            );
            let mut candidates = Vec::with_capacity(children.len());
            for (child, centroid) in children.into_iter().zip(flat_centroids.chunks_exact(dim)) {
                let query = CentroidQuery::new(centroid)?;
                let left_distance = kernel.placement_distance_code(&query, left_code);
                let right_distance = kernel.placement_distance_code(&query, right_code);
                candidates.push(SplitChildCandidate {
                    child,
                    left_distance,
                    right_distance,
                });
            }
            SplitDrainBatch::Child(candidates)
        }
    };
    drop(read);

    let plan = DrainPlan {
        batch: scored_batch,
        left,
        right,
    };
    let outcome = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            let plan = &plan;
            writes::boxed_step(async move {
                drain_attempt(txn, manifest, tree_id, source, plan)
                    .await
                    .map(writes::StepControl::Commit)
            })
        },
    )
    .await?;
    drain::observe_committed_batch(FixupKind::Split, &outcome);
    Ok(outcome)
}

/// One pre-scored internal child candidate.
struct SplitChildCandidate {
    child: PartitionKey,
    left_distance: f64,
    right_distance: f64,
}

enum SplitDrainBatch {
    Leaf {
        ids: Vec<Bytes>,
        distances: Vec<(f64, f64)>,
        /// Row-major snapshot routing vectors aligned with `ids`, used to
        /// re-encode each moved entry against its target's `LeafCenter`.
        routings: Vec<f32>,
    },
    Child(Vec<SplitChildCandidate>),
}

/// One fixed drain batch with snapshot-computed target distances so write
/// attempts read zero `VectorRecord`s and run zero FWHT.
struct DrainPlan {
    batch: SplitDrainBatch,
    left: PartitionKey,
    right: PartitionKey,
}

/// Runs one drain attempt inside the attempt transaction.
async fn drain_attempt<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    plan: &DrainPlan,
) -> Result<DrainOutcome> {
    let index = manifest.logical_index_id();
    match &plan.batch {
        SplitDrainBatch::Leaf { ids, .. } => {
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_id,
                source,
                WarmTargets(&[plan.left, plan.right]),
                WarmCandidates::Leaf(ids),
            )
            .await?;
        }
        SplitDrainBatch::Child(candidates) => {
            let child_keys: Vec<PartitionKey> = candidates.iter().map(|c| c.child).collect();
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_id,
                source,
                WarmTargets(&[plan.left, plan.right]),
                WarmCandidates::Child(&child_keys),
            )
            .await?;
        }
    }

    // Revalidate the durable state before touching target metadata; served
    // from the warmed transaction-local cache. Only structure is fenced: the
    // batch protects the `RecordLocation` of every entry it moves, and counts
    // move commutatively.
    let Some(source_header) =
        topology::header_for_update(txn, index, tree_id, source, Fence::Structure).await?
    else {
        return Ok(DrainOutcome::SourceAdvanced);
    };
    match source_header.transition() {
        // The DrainingSplit target pair is fixed at exposure, so a different
        // pair contradicts the persisted protocol.
        PartitionTransition::DrainingSplit { left: l, right: r }
            if l == plan.left && r == plan.right => {}
        PartitionTransition::DrainingSplit { .. } => {
            return Err(Error::new(ErrorKind::Corruption));
        }
        _ => return Ok(DrainOutcome::SourceAdvanced),
    }

    // Both targets' structure is fenced; their views carry the counts used as
    // balance hints. A target whose structure contradicts the persisted
    // `DrainingSplit` pair is Corruption.
    let targets = topology::lock_split_targets(txn, tree_id, source, source_header).await?;
    let target_count = |target| {
        targets
            .header(target)
            .map(|header| header.entry_count())
            .ok_or_else(|| Error::new(ErrorKind::Corruption))
    };
    let mut balance = SplitBalance::new(
        source_header.entry_count(),
        target_count(plan.left)?,
        target_count(plan.right)?,
        manifest
            .config()
            .min_partition_entries(source_header.level()),
    );
    let moved = match &plan.batch {
        SplitDrainBatch::Leaf {
            ids,
            distances,
            routings,
        } => {
            let raw_entries =
                topology::read_raw_leaf_drain_candidates(txn, tree_id, source, ids).await?;
            let mut entries = Vec::with_capacity(ids.len());
            let dim = manifest.config().dimension();
            for (((id, &(left_distance, right_distance)), maybe_raw), routing) in ids
                .iter()
                .zip(distances)
                .zip(raw_entries)
                .zip(routings.chunks_exact(dim))
            {
                if let Some(raw_leaf_entry) = maybe_raw {
                    let target =
                        balance.choose(plan.left, left_distance, plan.right, right_distance)?;
                    entries.push(topology::RawLeafDrainEntry {
                        record_id: id.clone(),
                        raw_leaf_entry,
                        target,
                        routing,
                    });
                }
            }
            topology::relocate_raw_leaf_entries(txn, tree_id, &targets, &entries)
                .await?
                .0
        }
        SplitDrainBatch::Child(candidates) => {
            let child_keys: Vec<PartitionKey> = candidates.iter().map(|c| c.child).collect();
            let entries =
                topology::read_child_drain_candidates(txn, tree_id, source, &child_keys).await?;
            let mut moves = Vec::with_capacity(entries.len());
            for (candidate, maybe_entry) in candidates.iter().zip(entries) {
                if let Some(entry) = maybe_entry {
                    let target = balance.choose(
                        plan.left,
                        candidate.left_distance,
                        plan.right,
                        candidate.right_distance,
                    )?;
                    moves.push((candidate.child, entry, target));
                }
            }
            topology::relocate_child_entries(txn, tree_id, &targets, moves)
                .await?
                .0
        }
    };
    let remaining = drain::checked_remaining(source_header.entry_count(), moved)?;
    Ok(DrainOutcome::Drained {
        moved,
        remaining,
        followups: Vec::new(),
    })
}

/// Runs [`topology::finalize_split`] as one bounded whole-retrying step,
/// transactionally range-clearing the retired source prefix.
#[cfg(feature = "test-support")]
pub async fn complete_split<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::FinalizeOutcome> {
    complete_split_txn(
        backend,
        manifest,
        tree_id,
        source,
        StepContext::standalone(retry),
    )
    .await
}

async fn complete_split_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<topology::FinalizeOutcome> {
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                topology::finalize_split(txn, tree_id, source)
                    .await
                    .map(writes::StepControl::Commit)
            })
        },
    )
    .await
}

/// Starts a split of one `Ready` partition from its validated authority
/// snapshot when it is above its level's maximum: a leaf attempts the atomic
/// split (exposing instead when it no longer applies) and an internal
/// partition exposes its trained targets. Returns `None` when the partition is
/// not split-eligible.
async fn start_split<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<Option<(topology::SplitStart, Option<SplitDrainCache>)>> {
    let header = authority.header;
    if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
        return Ok(None);
    }
    let started = if header.level() == 1 {
        split_leaf_start(backend, manifest, tree_id, partition, ctx, authority).await?
    } else {
        let centroids = training::train_split_centroids_observed(
            authority.txn,
            tree_id,
            partition,
            header,
            ctx.cache,
            ctx.cancel,
        )
        .await?;
        let outcome = start_split_txn(
            backend, manifest, tree_id, partition, header, ctx, &centroids, None,
        )
        .await?;
        (outcome, None)
    };
    Ok(Some(started))
}

/// Performs the next bounded split step for one partition, whatever durable
/// state it is rediscovered in (Demand-Driven Maintenance), through the same
/// steps as the Fixup dispatcher.
#[cfg(feature = "test-support")]
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    retry: &RetryPolicy,
) -> Result<Advance> {
    advance_ctx(
        backend,
        manifest,
        tree_id,
        partition,
        StepContext::standalone(retry),
    )
    .await
}

/// Same as [`advance`], using `runtime`'s pooled `KeyPool` and cache.
#[cfg(feature = "test-support")]
pub async fn advance_in_runtime<B: Backend>(
    runtime: &Runtime<B>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    retry: &RetryPolicy,
) -> Result<Advance> {
    let inner = runtime.inner();
    let (_admission, backend) = inner
        .admit(Operation::OpenIndex, &OperationOptions::default())
        .await?;
    advance_ctx(
        backend.as_ref(),
        manifest,
        tree_id,
        partition,
        inner.step_context(retry),
    )
    .await
}

#[cfg(feature = "test-support")]
async fn advance_ctx<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<Advance> {
    let Some(authority) = reads::open_authority_read(backend, manifest, tree_id, partition).await?
    else {
        return Ok(Advance::Idle);
    };
    let header = authority.header;
    match header.transition() {
        PartitionTransition::Ready => Ok(
            match start_split(backend, manifest, tree_id, partition, ctx, authority).await? {
                Some((
                    topology::SplitStart::CompletedAtomic {
                        left,
                        right,
                        new_root,
                        updated_parent,
                        ..
                    },
                    _,
                )) => Advance::Completed {
                    left,
                    right,
                    parent: updated_parent
                        .map(|(p, _, _)| p)
                        .or_else(|| new_root.map(|(p, _)| p)),
                },
                Some((
                    topology::SplitStart::Exposure(
                        topology::ExposeOutcome::Exposed { left, right, .. }
                        | topology::ExposeOutcome::AlreadyExposed { left, right },
                    ),
                    _,
                )) => Advance::Exposed { left, right },
                Some((topology::SplitStart::Exposure(_), _)) | None => Advance::Idle,
            },
        ),
        PartitionTransition::DrainingSplit { left, right } => {
            match drain_observed(
                backend, manifest, tree_id, partition, ctx, authority, &mut None,
            )
            .await?
            {
                DrainOutcome::Drained {
                    moved,
                    remaining: 0,
                    ..
                } => match complete_split_txn(backend, manifest, tree_id, partition, ctx).await {
                    Ok(topology::FinalizeOutcome::Finalized { parent, .. }) => {
                        Ok(Advance::Completed {
                            left,
                            right,
                            parent: Some(parent),
                        })
                    }
                    Ok(
                        topology::FinalizeOutcome::AlreadyCompleted
                        | topology::FinalizeOutcome::NotDraining,
                    ) => Ok(Advance::Completed {
                        left,
                        right,
                        parent: None,
                    }),
                    // As in `drain::finish_drain_step`, a finalize failure after
                    // this batch committed still reports the batch.
                    Ok(topology::FinalizeOutcome::NotDrained) => Ok(Advance::Drained {
                        moved,
                        remaining: 0,
                    }),
                    Err(_) if moved > 0 => Ok(Advance::Drained {
                        moved,
                        remaining: 0,
                    }),
                    Err(error) => Err(error),
                },
                DrainOutcome::Drained {
                    moved, remaining, ..
                } => Ok(Advance::Drained { moved, remaining }),
                DrainOutcome::SourceAdvanced => Ok(Advance::Completed {
                    left,
                    right,
                    parent: None,
                }),
                DrainOutcome::NotDraining | DrainOutcome::NoReadyTarget => Ok(Advance::Idle),
            }
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            Ok(Advance::Idle)
        }
    }
}

/// Runs one split step from a validated authority snapshot.
///
/// The shared Fixup dispatcher uses this entry point after its single
/// preflight read, reusing its snapshot for training and drain discovery.
pub(crate) async fn advance_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
    split_cache: &mut Option<SplitDrainCache>,
) -> StepResult {
    let header = authority.header;
    match header.transition() {
        PartitionTransition::Ready => {
            let started =
                start_split(backend, manifest, tree_id, partition, ctx, authority).await?;
            let (outcome, next_cache) = match started {
                Some((outcome, next_cache)) => (Some(outcome), next_cache),
                None => (None, None),
            };
            *split_cache = next_cache;
            Ok(match outcome {
                Some(topology::SplitStart::CompletedAtomic {
                    left,
                    right,
                    targets,
                    updated_parent,
                    ..
                }) => StepOutcome {
                    status: StepStatus::TopologyCompleted,
                    followups: super::fixup::split_followups(
                        manifest.config(),
                        left,
                        right,
                        Some((targets, updated_parent)),
                    ),
                },
                Some(topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                    new_root,
                    updated_parent,
                    ..
                })) => {
                    let mut followups = Vec::new();
                    if let Some((parent, before, after)) = updated_parent
                        && super::fixup::parent_crossed_actionable(manifest.config(), before, after)
                    {
                        followups.push(parent);
                    }
                    if let Some((root_pk, root_header, _)) = new_root
                        && maintenance_hints::is_actionable(manifest.config(), root_header)
                    {
                        followups.push(root_pk);
                    }
                    StepOutcome {
                        status: StepStatus::Exposed,
                        followups,
                    }
                }
                Some(topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
                    ..
                })) => StepOutcome::status(StepStatus::Exposed),
                Some(topology::SplitStart::Exposure(_)) | None => {
                    StepOutcome::status(StepStatus::Idle)
                }
            })
        }
        PartitionTransition::DrainingSplit { left, right } => {
            let drain = drain_observed(
                backend,
                manifest,
                tree_id,
                partition,
                ctx,
                authority,
                split_cache,
            )
            .await?;
            drain::finish_drain_step(
                drain,
                || super::fixup::split_followups(manifest.config(), left, right, None),
                || async {
                    match complete_split_txn(backend, manifest, tree_id, partition, ctx).await? {
                        topology::FinalizeOutcome::Finalized {
                            targets,
                            updated_parent,
                            ..
                        } => Ok(FinalizeStep::Completed(super::fixup::split_followups(
                            manifest.config(),
                            left,
                            right,
                            Some((targets, Some(updated_parent))),
                        ))),
                        topology::FinalizeOutcome::AlreadyCompleted
                        | topology::FinalizeOutcome::NotDraining => Ok(FinalizeStep::Completed(
                            super::fixup::split_followups(manifest.config(), left, right, None),
                        )),
                        topology::FinalizeOutcome::NotDrained => Ok(FinalizeStep::NotDrained),
                    }
                },
            )
            .await
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            Ok(StepOutcome::status(StepStatus::Idle))
        }
    }
}

/// Exact remaining counts that keep both split targets viable while preserving
/// nearest-centroid routing whenever possible.
#[derive(Clone, Copy)]
pub(crate) struct SplitBalance {
    source_remaining: u64,
    left_needed: u64,
    right_needed: u64,
}

impl SplitBalance {
    pub(crate) fn new(source: u32, left: u32, right: u32, minimum: u32) -> Self {
        Self {
            source_remaining: u64::from(source),
            left_needed: u64::from(minimum.saturating_sub(left)),
            right_needed: u64::from(minimum.saturating_sub(right)),
        }
    }

    /// Places one source entry between persisted targets `left` and `right`.
    fn choose(
        &mut self,
        left: PartitionKey,
        left_distance: f64,
        right: PartitionKey,
        right_distance: f64,
    ) -> Result<PartitionKey> {
        let nearer_left =
            routing::nearer_of_two(left, left_distance, right, right_distance) == left;
        Ok(if self.place(nearer_left)? {
            left
        } else {
            right
        })
    }

    /// Places one source entry before target keys exist, returning `true` for
    /// the left target; distance ties go left, matching [`Self::choose`]
    /// because split targets are reserved in ascending key order.
    pub(crate) fn choose_left(&mut self, left_distance: f64, right_distance: f64) -> Result<bool> {
        self.place(left_distance <= right_distance)
    }

    /// Returns whether the next entry goes left: forced to a target that still
    /// needs every remaining entry to reach the minimum, otherwise the nearer.
    fn place(&mut self, nearer_left: bool) -> Result<bool> {
        self.source_remaining = self
            .source_remaining
            .checked_sub(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let attainable = self
            .left_needed
            .checked_add(self.right_needed)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?
            <= self.source_remaining.saturating_add(1);
        let go_left = if attainable && self.left_needed > self.source_remaining {
            true
        } else if attainable && self.right_needed > self.source_remaining {
            false
        } else {
            nearer_left
        };
        if go_left {
            self.left_needed = self.left_needed.saturating_sub(1);
        } else {
            self.right_needed = self.right_needed.saturating_sub(1);
        }
        Ok(go_left)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn partition(value: u64) -> PartitionKey {
        PartitionKey::new(value).expect("nonzero Partition Key")
    }

    #[test]
    fn split_balance_reserves_the_minimum_after_nearest_routing_fills_one_side() {
        let left = partition(2);
        let right = partition(3);
        let mut balance = SplitBalance::new(9, 0, 0, 3);
        let mut counts = (0_u32, 0_u32);

        for _ in 0..9 {
            match balance
                .choose(left, 0.0, right, 1.0)
                .expect("one source entry remains")
            {
                target if target == left => counts.0 += 1,
                target if target == right => counts.1 += 1,
                _ => unreachable!("the policy returns one of its two targets"),
            }
        }

        assert_eq!(counts, (6, 3));
    }

    #[test]
    fn split_drain_cache_guard_allows_pure_inserts_and_rejects_deletes_or_upserts() {
        use crate::storage::values::{LeafCounter, LeafHeader};

        let header = |count: u64, epoch: u64| {
            LeafHeader::new(
                None,
                PartitionTransition::DrainingSplit {
                    left: partition(2),
                    right: partition(3),
                },
            )
            .expect("leaf header")
            .with_counter(LeafCounter::new(count, epoch))
            .expect("view")
        };
        let make_cache = || SplitDrainCache {
            train_epoch: 100,
            train_count: 10,
            verified_immutable: false,
            ids: vec![Bytes::from_static(b"a"), Bytes::from_static(b"c")],
            routings: vec![1.0, 2.0, 3.0, 4.0],
            dim: 2,
        };

        // Zero concurrent mutations (e.g., tight-budget expose): accepted.
        let mut c0 = make_cache();
        assert!(c0.verify_for_drain(header(10, 100)));
        assert_eq!(c0.lookup(b"a"), Some([1.0, 2.0].as_slice()));
        assert_eq!(c0.lookup(b"b"), None);
        assert_eq!(c0.lookup(b"c"), Some([3.0, 4.0].as_slice()));

        // Pure concurrent inserts (added = 5, removed = 0, touched = 0):
        // Δepoch == Δcount == 5 -> accepted, and subsequent drain batches with
        // lower counts stay valid because `DrainingSplit` rejects writes.
        let mut c1 = make_cache();
        assert!(c1.verify_for_drain(header(15, 105)));
        assert!(c1.verify_for_drain(header(7, 113)));

        // Concurrent in-place upsert (added = 0, removed = 0, touched = 1):
        // Δepoch = 1 != Δcount = 0 -> rejected.
        let mut c2 = make_cache();
        assert!(!c2.verify_for_drain(header(10, 101)));

        // Concurrent delete (added = 0, removed = 1, touched = 0):
        // count dropped -> rejected.
        let mut c3 = make_cache();
        assert!(!c3.verify_for_drain(header(9, 101)));

        // Mixed concurrent insert + delete (added = 2, removed = 1):
        // Δepoch = 3 != Δcount = 1 -> rejected.
        let mut c4 = make_cache();
        assert!(!c4.verify_for_drain(header(11, 103)));

        // Mixed concurrent insert + in-place upsert (added = 2, touched = 1):
        // Δepoch = 3 != Δcount = 2 -> rejected.
        let mut c5 = make_cache();
        assert!(!c5.verify_for_drain(header(12, 103)));
    }
}
