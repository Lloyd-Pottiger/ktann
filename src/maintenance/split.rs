//! Bounded split driver combining 1-transaction atomic leaf splits with the
//! multi-transaction expose-then-drain split protocol (ADR 0014).
//!
//! Cold and warm `Ready` leaves (`level == 1`) attempt a 1-transaction atomic
//! split that commits both `Ready` targets, relocated `LeafEntry`s, repointed
//! `RecordLocation`s, exact `PartitionSynopsis`es, and the single `+2/-1` parent
//! `ChildDelta` (or in-place root promotion) in one write transaction whenever
//! `Header(source).cache_epoch()` is unchanged since the planning snapshot and
//! the mutation set fits the transaction budget. Hot leaves mutated
//! concurrently or leaves exceeding the budget instead expose their targets in
//! the same write transaction, entering the durable 2-state machine
//! (`Ready → DrainingSplit →` completed, with `ReceivingSplit` targets promoted
//! to `Ready` at completion), which internal splits (`level > 1`) always use.
//!
//! Two-phase dynamic draining, key warming, and `remaining == 0` finalization
//! chaining are shared with [`super::merge`] via `super::drain`.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::{FixupKind, Operation};
#[cfg(feature = "test-support")]
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionSynopsis, PartitionTransition, PersistentValue, ValueCodec,
    expect_centroid, expect_drain_header, expect_header,
};
use crate::storage::{WriteLogicalTxn, topology};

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
    /// Both targets are published as `ReceivingSplit` with their transient
    /// centroids (by this or a previous committed attempt) and the source is
    /// `DrainingSplit`.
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
        /// The updated parent, or `None` when the root split in place.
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
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<TargetExposure> {
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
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
    let ctx = StepContext::standalone(retry);
    let centroids = training::train_split_centroids_observed(
        observed.txn,
        tree_key,
        source,
        header,
        ctx.cache,
        ctx.cancel,
    )
    .await?;
    match start_split_txn(backend, manifest, tree_key, source, ctx, &centroids, None).await? {
        topology::SplitStart::Exposure(
            topology::ExposeOutcome::Exposed { left, right, .. }
            | topology::ExposeOutcome::AlreadyExposed { left, right },
        ) => Ok(TargetExposure::Exposed { left, right }),
        _ => Ok(TargetExposure::SourceAdvanced),
    }
}

/// Trains a 1-transaction atomic split of one over-maximum `Ready` leaf from
/// the caller's validated snapshot and executes [`start_split_txn`], which
/// exposes instead when the leaf changed since the snapshot or the split
/// exceeds the transaction admission budget.
async fn split_leaf_start<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<topology::SplitStart> {
    let trained = training::train_leaf_split_snapshot(
        observed.txn,
        tree_key,
        source,
        observed.header,
        ctx.cancel,
    )
    .await?;
    let target_synopses = if manifest.has_synopsis() {
        let codec = ValueCodec::for_index(manifest);
        let mut synopses = [
            PartitionSynopsis::empty(manifest),
            PartitionSynopsis::empty(manifest),
        ];
        let mut fields_buf = Vec::new();
        for ((_, raw_leaf_entry), &go_left) in trained.entries.iter().zip(&trained.assign_left) {
            codec.decode_leaf_fields_into(raw_leaf_entry, &mut fields_buf)?;
            synopses[usize::from(!go_left)].expand_validated(manifest, &fields_buf);
        }
        Some(synopses)
    } else {
        None
    };
    let plan = topology::AtomicLeafSplitPlan {
        snapshot_epoch: trained.snapshot_epoch,
        entries: &trained.entries,
        assign_left: &trained.assign_left,
        target_synopses: target_synopses.as_ref(),
        source_removal: topology::SourceRemoval::for_capabilities(backend.capabilities()),
    };
    start_split_txn(
        backend,
        manifest,
        tree_key,
        source,
        ctx,
        &trained.centroids,
        Some(&plan),
    )
    .await
}

/// Runs one split-start write step with trained `centroids`: a complete atomic
/// leaf split when `atomic_plan` still applies, otherwise target exposure
/// ([`topology::split_or_expose`]). Target keys are reserved from the Runtime
/// pool beforehand when available (ADR 0013); a parent that cannot accept the
/// new children retries the step from a fresh snapshot.
async fn start_split_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    centroids: &training::SplitCentroids,
    atomic_plan: Option<&topology::AtomicLeafSplitPlan<'_>>,
) -> Result<topology::SplitStart> {
    let reserved = match ctx.runtime {
        Some(runtime) => Some(runtime.reserve_split_keys(manifest, tree_key).await?),
        None => None,
    };
    struct StartSplitStep<'a> {
        tree_key: &'a TreeKey,
        source: PartitionKey,
        reserved: Option<(PartitionKey, PartitionKey)>,
        centroids: &'a training::SplitCentroids,
        atomic_plan: Option<&'a topology::AtomicLeafSplitPlan<'a>>,
    }

    impl<'m, T: WriteTxn> writes::WriteStep<'m, T, topology::SplitStart> for StartSplitStep<'_> {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (
            Self,
            WriteLogicalTxn<'m, T>,
            Result<writes::StepControl<topology::SplitStart>>,
        ) {
            let target_centroids = [self.centroids.left(), self.centroids.right()];
            let outcome = topology::split_or_expose(
                &mut txn,
                self.tree_key,
                self.source,
                self.reserved,
                target_centroids,
                self.atomic_plan,
            )
            .await
            .map(|outcome| match outcome {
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
            });
            (self, txn, outcome)
        }
    }

    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        StartSplitStep {
            tree_key,
            source,
            reserved,
            centroids,
            atomic_plan,
        },
    )
    .await
}

/// Moves one bounded batch of source entries to their nearer split target.
#[cfg(feature = "test-support")]
pub async fn drain_batch<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<DrainStep> {
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    match drain_observed(
        backend,
        manifest,
        tree_key,
        source,
        StepContext::standalone(retry),
        observed,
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

/// Fixes the drain candidates in the snapshot that classified the source and
/// executes one bounded split drain write transaction.
async fn drain_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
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
        tree_key,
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
            committed_txn: false,
            followups: Vec::new(),
        });
    };
    // Target centroids are immutable once exposed (ADR 0014): read them once
    // from this snapshot (plus target foreground Headers for leaf balance
    // hints, saving a write-txn RTT) and precompute exact left/right routing
    // distances so the write transaction reads zero `VectorRecord`s and runs
    // zero FWHT.
    let index = manifest.logical_index_id();
    let is_leaf = matches!(scanned.kind, DrainBatch::Leaf(_));
    let mut meta_keys = Vec::with_capacity(if is_leaf { 4 } else { 2 });
    for partition in [left, right] {
        meta_keys.push(LogicalKey::Centroid {
            index,
            tree_key: tree_key.clone(),
            partition,
        });
    }
    if is_leaf {
        for partition in [left, right] {
            meta_keys.push(LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            });
        }
    }
    let mut meta_values = read.batch_get(meta_keys).await?.into_iter();
    let (left_centroid, right_centroid) = take_required_pair(&mut meta_values, expect_centroid)?;
    let kernel = manifest.vector_kernel()?;
    let dim = manifest.config().dimension();
    if left_centroid.components().len() != dim || right_centroid.components().len() != dim {
        return Err(Error::new(ErrorKind::Corruption));
    }

    let scored_batch = match scanned.kind {
        DrainBatch::Leaf(ids) => {
            let (left_header, right_header) = take_required_pair(&mut meta_values, expect_header)?;
            let mut distances = Vec::with_capacity(ids.len());
            drain::for_each_leaf_routing_vector(&mut read, manifest, ids.iter(), |_, routing| {
                let left_distance =
                    kernel.placement_distance_validated(left_centroid.components(), routing);
                let right_distance =
                    kernel.placement_distance_validated(right_centroid.components(), routing);
                distances.push((left_distance, right_distance));
                Ok(())
            })
            .await?;
            SplitDrainBatch::Leaf {
                ids,
                distances,
                fg_counts: [left_header.entry_count(), right_header.entry_count()],
            }
        }
        DrainBatch::Child {
            children,
            flat_centroids,
        } => {
            let mut candidates = Vec::with_capacity(children.len());
            for (child, centroid) in children.into_iter().zip(flat_centroids.chunks_exact(dim)) {
                let left_distance =
                    kernel.placement_distance_validated(left_centroid.components(), centroid);
                let right_distance =
                    kernel.placement_distance_validated(right_centroid.components(), centroid);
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
    struct DrainSplitStep<'a> {
        manifest: &'a IndexManifest,
        tree_key: &'a TreeKey,
        source: PartitionKey,
        plan: &'a DrainPlan,
    }

    impl<'m, T: WriteTxn> writes::WriteStep<'m, T, DrainOutcome> for DrainSplitStep<'_> {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (
            Self,
            WriteLogicalTxn<'m, T>,
            Result<writes::StepControl<DrainOutcome>>,
        ) {
            let outcome = drain_attempt(
                &mut txn,
                self.manifest,
                self.tree_key,
                self.source,
                self.plan,
            )
            .await
            .map(writes::StepControl::Commit);
            (self, txn, outcome)
        }
    }

    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        DrainSplitStep {
            manifest,
            tree_key,
            source,
            plan: &plan,
        },
    )
    .await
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
        /// Snapshot foreground `Header` counts for `SplitBalance` hints
        /// (avoiding an extra plain `Header` RTT inside the write txn).
        fg_counts: [u32; 2],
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
    tree_key: &TreeKey,
    source: PartitionKey,
    plan: &DrainPlan,
) -> Result<DrainOutcome> {
    let index = manifest.logical_index_id();
    match &plan.batch {
        SplitDrainBatch::Leaf { ids, .. } => {
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_key,
                source,
                WarmTargets::SplitLeaf([plan.left, plan.right]),
                WarmCandidates::Leaf(ids),
            )
            .await?;
        }
        SplitDrainBatch::Child(candidates) => {
            let child_keys: Vec<PartitionKey> = candidates.iter().map(|c| c.child).collect();
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_key,
                source,
                WarmTargets::Primary(&[plan.left, plan.right]),
                WarmCandidates::Child(&child_keys),
            )
            .await?;
        }
    }

    // Revalidate the durable state before touching target metadata; served
    // from the warmed transaction-local cache.
    let Some(source_header) = topology::header_for_update(txn, index, tree_key, source).await?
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

    let minimum = manifest
        .config()
        .min_partition_entries(source_header.level());
    let moved = match &plan.batch {
        SplitDrainBatch::Leaf {
            ids,
            distances,
            fg_counts,
        } => {
            let mut drain_values = txn
                .batch_get_for_update(
                    [plan.left, plan.right]
                        .map(|partition| LogicalKey::DrainHeader {
                            index,
                            tree_key: tree_key.clone(),
                            partition,
                        })
                        .into(),
                )
                .await?
                .into_iter();
            let (left_drain, right_drain) =
                take_required_pair(&mut drain_values, expect_drain_header)?;
            if left_drain.source() != source || right_drain.source() != source {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let mut balance = SplitBalance::new(
                source_header.entry_count(),
                fg_counts[0].saturating_add(left_drain.entry_count()),
                fg_counts[1].saturating_add(right_drain.entry_count()),
                minimum,
            );
            let raw_entries =
                topology::read_raw_leaf_drain_candidates(txn, tree_key, source, ids).await?;
            let mut entries = Vec::with_capacity(ids.len());
            for ((id, &(left_distance, right_distance)), maybe_raw) in
                ids.iter().zip(distances).zip(raw_entries)
            {
                if let Some(raw_leaf_entry) = maybe_raw {
                    let target =
                        balance.choose(plan.left, left_distance, plan.right, right_distance)?;
                    entries.push(topology::RawLeafDrainEntry {
                        record_id: id.clone(),
                        raw_leaf_entry,
                        target,
                    });
                }
            }
            topology::relocate_raw_leaf_entries(
                txn,
                tree_key,
                source,
                source_header,
                topology::LockedLeafTargets::Split([
                    (plan.left, left_drain),
                    (plan.right, right_drain),
                ]),
                entries,
            )
            .await?
            .0
        }
        SplitDrainBatch::Child(candidates) => {
            let mut header_values = txn
                .batch_get_for_update(
                    [plan.left, plan.right]
                        .map(|partition| LogicalKey::Header {
                            index,
                            tree_key: tree_key.clone(),
                            partition,
                        })
                        .into(),
                )
                .await?
                .into_iter();
            let (left_header, right_header) =
                take_required_pair(&mut header_values, expect_header)?;
            let mut balance = SplitBalance::new(
                source_header.entry_count(),
                left_header.entry_count(),
                right_header.entry_count(),
                minimum,
            );
            let child_keys: Vec<PartitionKey> = candidates.iter().map(|c| c.child).collect();
            let entries =
                topology::read_child_drain_candidates(txn, tree_key, source, &child_keys).await?;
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
            topology::relocate_child_entries(
                txn,
                tree_key,
                source,
                source_header,
                topology::LockedChildTargets::Split([
                    (plan.left, left_header),
                    (plan.right, right_header),
                ]),
                moves,
            )
            .await?
            .0
        }
    };
    let remaining = drain::checked_remaining(source_header.entry_count(), moved)?;
    Ok(DrainOutcome::Drained {
        moved,
        remaining,
        committed_txn: true,
        followups: Vec::new(),
    })
}

/// Extracts a required `(left, right)` pair from the head of a batch-read iterator.
fn take_required_pair<T>(
    values: &mut impl Iterator<Item = Option<PersistentValue>>,
    expect: fn(Option<PersistentValue>) -> Result<Option<T>>,
) -> Result<(T, T)> {
    let (Some(left), Some(right)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    match (expect(left)?, expect(right)?) {
        (Some(left), Some(right)) => Ok((left, right)),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Runs [`topology::finalize_split`] as one bounded whole-retrying step,
/// clearing the source prefix transactionally when the backend supports it
/// and with bounded point deletes otherwise.
#[cfg(feature = "test-support")]
pub async fn complete_split<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::FinalizeOutcome> {
    complete_split_txn(
        backend,
        manifest,
        tree_key,
        source,
        StepContext::standalone(retry),
    )
    .await
}

async fn complete_split_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<topology::FinalizeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    struct CompleteSplitStep<'a> {
        tree_key: &'a TreeKey,
        source: PartitionKey,
        removal: topology::SourceRemoval,
    }

    impl<'m, T: WriteTxn> writes::WriteStep<'m, T, topology::FinalizeOutcome>
        for CompleteSplitStep<'_>
    {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (
            Self,
            WriteLogicalTxn<'m, T>,
            Result<writes::StepControl<topology::FinalizeOutcome>>,
        ) {
            let outcome =
                topology::finalize_split(&mut txn, self.tree_key, self.source, self.removal)
                    .await
                    .map(writes::StepControl::Commit);
            (self, txn, outcome)
        }
    }

    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        CompleteSplitStep {
            tree_key,
            source,
            removal,
        },
    )
    .await
}

/// Builds eligible `ReceivingSplit` internal target graphs before finalizing
/// a drained internal split on Local Graph Indexes.
async fn prepare_internal_target_graphs<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    level: u32,
    targets: [PartitionKey; 2],
    ctx: StepContext<'_, B>,
) -> Result<()> {
    if level > 1 && manifest.config().local_graph().is_some() {
        for target in targets {
            super::graph::build_target_before_finalize(backend, manifest, tree_key, target, ctx)
                .await?;
        }
    }
    Ok(())
}

/// Performs the next bounded split step for one partition, whatever durable
/// state it is rediscovered in (Demand-Driven Maintenance).
#[cfg(feature = "test-support")]
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    retry: &RetryPolicy,
) -> Result<Advance> {
    let Some(authority) =
        reads::open_authority_read(backend, manifest, tree_key, partition).await?
    else {
        return Ok(Advance::Idle);
    };
    let ctx = StepContext::standalone(retry);
    let header = authority.header;
    match header.transition() {
        PartitionTransition::Ready => {
            if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
                return Ok(Advance::Idle);
            }
            let started = if header.level() == 1 {
                split_leaf_start(backend, manifest, tree_key, partition, ctx, authority).await?
            } else {
                let centroids = training::train_split_centroids_observed(
                    authority.txn,
                    tree_key,
                    partition,
                    header,
                    ctx.cache,
                    ctx.cancel,
                )
                .await?;
                start_split_txn(
                    backend, manifest, tree_key, partition, ctx, &centroids, None,
                )
                .await?
            };
            Ok(match started {
                topology::SplitStart::CompletedAtomic {
                    left,
                    right,
                    parent,
                    ..
                } => Advance::Completed {
                    left,
                    right,
                    parent,
                },
                topology::SplitStart::Exposure(
                    topology::ExposeOutcome::Exposed { left, right, .. }
                    | topology::ExposeOutcome::AlreadyExposed { left, right },
                ) => Advance::Exposed { left, right },
                topology::SplitStart::Exposure(_) => Advance::Idle,
            })
        }
        PartitionTransition::DrainingSplit { left, right } => {
            match drain_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                DrainOutcome::Drained {
                    moved,
                    remaining: 0,
                    ..
                } => {
                    prepare_internal_target_graphs(
                        backend,
                        manifest,
                        tree_key,
                        header.level(),
                        [left, right],
                        ctx,
                    )
                    .await?;
                    match complete_split_txn(backend, manifest, tree_key, partition, ctx).await? {
                        topology::FinalizeOutcome::Finalized { parent, .. } => {
                            Ok(Advance::Completed {
                                left,
                                right,
                                parent,
                            })
                        }
                        topology::FinalizeOutcome::AlreadyCompleted
                        | topology::FinalizeOutcome::NotDraining => Ok(Advance::Completed {
                            left,
                            right,
                            parent: None,
                        }),
                        topology::FinalizeOutcome::NotDrained => Ok(Advance::Drained {
                            moved,
                            remaining: 0,
                        }),
                    }
                }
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
    tree_key: &TreeKey,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> StepResult {
    let header = authority.header;
    match header.transition() {
        PartitionTransition::Ready => {
            if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
                return Ok(StepOutcome {
                    kind: FixupKind::Split,
                    status: StepStatus::Idle {
                        wait_for_completion: false,
                    },
                    followups: Vec::new(),
                });
            }
            let started = if header.level() == 1 {
                split_leaf_start(backend, manifest, tree_key, partition, ctx, authority).await?
            } else {
                let centroids = training::train_split_centroids_observed(
                    authority.txn,
                    tree_key,
                    partition,
                    header,
                    ctx.cache,
                    ctx.cancel,
                )
                .await?;
                start_split_txn(
                    backend, manifest, tree_key, partition, ctx, &centroids, None,
                )
                .await?
            };
            Ok(match started {
                topology::SplitStart::CompletedAtomic {
                    left,
                    right,
                    targets,
                    updated_parent,
                    ..
                } => StepOutcome {
                    kind: FixupKind::Split,
                    status: StepStatus::TopologyCompleted {
                        drained_entries: None,
                    },
                    followups: super::fixup::split_followups(
                        manifest.config(),
                        left,
                        right,
                        Some((targets, updated_parent)),
                    ),
                },
                topology::SplitStart::Exposure(topology::ExposeOutcome::Exposed {
                    updated_parent,
                    ..
                }) => {
                    let followups = updated_parent
                        .into_iter()
                        .filter_map(|(parent, before, after)| {
                            super::fixup::parent_crossed_actionable(
                                manifest.config(),
                                parent,
                                before,
                                after,
                            )
                            .then_some(parent)
                        })
                        .collect();
                    StepOutcome {
                        kind: FixupKind::Split,
                        status: StepStatus::Exposed,
                        followups,
                    }
                }
                topology::SplitStart::Exposure(topology::ExposeOutcome::AlreadyExposed {
                    ..
                }) => StepOutcome {
                    kind: FixupKind::Split,
                    status: StepStatus::Exposed,
                    followups: Vec::new(),
                },
                topology::SplitStart::Exposure(_) => StepOutcome {
                    kind: FixupKind::Split,
                    status: StepStatus::Idle {
                        wait_for_completion: false,
                    },
                    followups: Vec::new(),
                },
            })
        }
        PartitionTransition::DrainingSplit { left, right } => {
            let drain =
                drain_observed(backend, manifest, tree_key, partition, ctx, authority).await?;
            drain::finish_drain_step(
                FixupKind::Split,
                drain,
                || super::fixup::split_followups(manifest.config(), left, right, None),
                || async {
                    prepare_internal_target_graphs(
                        backend,
                        manifest,
                        tree_key,
                        header.level(),
                        [left, right],
                        ctx,
                    )
                    .await?;
                    match complete_split_txn(backend, manifest, tree_key, partition, ctx).await? {
                        topology::FinalizeOutcome::Finalized {
                            targets,
                            updated_parent,
                            ..
                        } => Ok(FinalizeStep::Completed(super::fixup::split_followups(
                            manifest.config(),
                            left,
                            right,
                            Some((targets, updated_parent)),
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
            Ok(StepOutcome {
                kind: FixupKind::Split,
                status: StepStatus::Idle {
                    wait_for_completion: false,
                },
                followups: Vec::new(),
            })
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
    pub(super) fn choose(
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
}
