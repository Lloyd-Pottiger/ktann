//! Bounded split driver combining 1-transaction atomic leaf splits with the
//! multi-transaction expose-then-drain split protocol (ADR 0014).
//!
//! Cold and warm `Ready` leaves (`level == 1`) attempt a 1-transaction atomic
//! split (`split_leaf_atomic`) that commits both `Ready` targets, relocated
//! `LeafEntry`s, repointed `RecordLocation`s, exact `PartitionSynopsis`es, and
//! the single `+2/-1` parent `ChildDelta` (or in-place root promotion) in one
//! write transaction whenever `Header(source).cache_epoch()` is unchanged since
//! the planning snapshot and the mutation set fits the transaction budget. Hot
//! leaves mutated concurrently or leaves exceeding the budget fall back
//! seamlessly in the exact same write transaction to the durable 2-state
//! machine (`Ready → DrainingSplit →` completed, with `ReceivingSplit` targets
//! promoted to `Ready` at completion), which internal splits (`level > 1`)
//! always use. Every committed intermediate state stays searchable, so a crash
//! between steps loses nothing that a later access cannot rediscover
//! (Demand-Driven Maintenance, ADR 0006).
//!
//! # Contract
//!
//! - **Whole-step retry.** Every step runs as a sequence of whole attempts
//!   from fresh snapshots under the caller's bounded [`RetryPolicy`];
//!   exhaustion returns `ContentionExhausted`. A commit of unknown outcome is
//!   never retried (ADR 0012): the caller recovers by re-driving the same
//!   step, which observes the persisted state and proceeds idempotently.
//! - **Bounded work.** Each step commits at most one atomic target exposure
//!   (reserving target keys beforehand from the Runtime key pool when
//!   available), one schema- and Backend-budget-bounded drain batch, or one
//!   completion — small enough to stay within the adapter's conservative
//!   admission budget. Draining stores no durable cursor: every batch starts
//!   at the source's current smallest entry because successful moves delete
//!   that prefix.
//! - **Training without locks.** Target centroids are trained directly from
//!   one consistent `Ready` read snapshot outside any write transaction, via
//!   [`training`]. Published centroids are routing models; concurrent source
//!   writes never restart training, and an already-exposed target always keeps
//!   its persisted centroid.
//! - **Viable target counts.** Draining normally routes by the persisted
//!   target centroids, but exact remaining and target counts reserve enough
//!   entries for each target to reach the configured minimum when possible.
//! - **Rediscovery.** [`advance`] inspects one partition's durable Header and
//!   performs the next bounded step: training and atomically exposing an
//!   over-maximum `Ready` partition, draining one batch of a `DrainingSplit`
//!   one, and completing at exact count zero. Repeating `advance` converges a
//!   split; abandoning it at any point leaves a searchable state.
//! - **Pre-`Ready` target graphs.** On Local Graph Indexes, when an internal
//!   `DrainingSplit` source reaches exact count zero, [`advance`] builds and
//!   commits each eligible `ReceivingSplit` target's local HNSW graph in its
//!   own independent single-partition transaction before finalizing the split.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::{FixupKind, Operation};
use crate::observe::metrics;
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionSynopsis, PartitionTransition, PersistentValue, ValueCodec,
    expect_centroid, expect_drain_header, expect_header,
};
use crate::storage::{WriteLogicalTxn, topology};

pub use super::drain::DRAIN_BATCH_INTERNAL;
use super::drain::{self, DrainBatch};
use super::routing;
use super::training;

/// The outcome of [`expose_targets`].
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
///
/// Training reads the complete `Ready` source through one consistent snapshot,
/// outside any write transaction, via [`training`]. One bounded transaction
/// then unique-creates both targets with their transient centroids, installs
/// their incoming Child Entries, and flips the source to `DrainingSplit`
/// (ADR 0014). The first committed exposure fixes both centroids for the
/// duration of the split: a competing attempt conflicts on the update-protected
/// source Header and retries onto the persisted `DrainingSplit` state, so no
/// worker ever overwrites a published centroid.
///
/// An exposure whose discovered parent cannot accept new children is abandoned
/// and retried from a fresh snapshot under the caller's single bounded
/// [`RetryPolicy`] (exhaustion returns `ContentionExhausted`).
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
    expose_observed(
        backend,
        manifest,
        tree_key,
        source,
        super::fixup::StepContext::standalone(retry),
        observed,
    )
    .await
    .map(|(exposure, _)| exposure)
}

/// Attempts a 1-transaction atomic leaf split (`level == 1`) from the caller's
/// validated `Ready` snapshot and seamlessly falls back in the exact same write
/// transaction to `expose_split` when the leaf mutated concurrently or exceeds
/// the transaction admission budget.
async fn split_leaf_atomic_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(Advance, [Option<PartitionKey>; 3])> {
    let reserved_from_pool = ctx.runtime.is_some();
    let source_removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    let budget = backend.admission_budget();

    let trained = training::train_leaf_split_snapshot(
        observed.txn,
        tree_key,
        source,
        observed.header,
        reserved_from_pool,
        source_removal,
        budget,
        ctx.cancel,
    )
    .await?;

    let target_synopses = if manifest.has_synopsis() {
        if let Some(prepared) = &trained.atomic {
            let codec = ValueCodec::for_index(manifest);
            let mut synopses = [
                PartitionSynopsis::empty(manifest),
                PartitionSynopsis::empty(manifest),
            ];
            let mut fields_buf = Vec::new();
            for ((_, raw_leaf_entry), &go_left) in
                prepared.entries.iter().zip(prepared.assign_left.iter())
            {
                codec.decode_leaf_fields_into(raw_leaf_entry, &mut fields_buf)?;
                let slot = usize::from(!go_left);
                synopses[slot].expand_validated(manifest, &fields_buf);
            }
            Some(synopses)
        } else {
            None
        }
    } else {
        None
    };

    let reserved = match ctx.runtime {
        Some(runtime) => Some(runtime.reserve_split_keys(manifest, tree_key).await?),
        None => None,
    };

    let atomic_plan = trained
        .atomic
        .as_ref()
        .map(|prepared| topology::AtomicLeafSplitPlan {
            snapshot_epoch: prepared.snapshot_epoch,
            entries: &prepared.entries,
            assign_left: &prepared.assign_left,
            target_counts: prepared.target_counts,
            target_synopses: target_synopses.as_ref(),
        });

    let atomic_plan_ref = atomic_plan.as_ref();
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            let target_centroids = [trained.centroids.left(), trained.centroids.right()];
            writes::boxed_step(async move {
                match topology::split_leaf_atomic_or_expose_outcome(
                    txn,
                    tree_key,
                    source,
                    reserved,
                    target_centroids,
                    atomic_plan_ref,
                    source_removal,
                )
                .await?
                {
                    topology::LeafSplitOutcome::ParentNotAccepting => {
                        Ok(writes::StepControl::Retry)
                    }
                    topology::LeafSplitOutcome::CompletedAtomic {
                        left,
                        right,
                        parent,
                        targets,
                        updated_parent,
                    } => Ok(writes::StepControl::Commit((
                        Advance::Completed {
                            left,
                            right,
                            parent,
                        },
                        super::fixup::split_followups(
                            manifest.config(),
                            left,
                            right,
                            Some((targets, updated_parent)),
                        ),
                    ))),
                    topology::LeafSplitOutcome::ExposedFallback {
                        left,
                        right,
                        updated_parent,
                    } => {
                        let parent_followup = updated_parent.and_then(|(parent, before, after)| {
                            super::fixup::parent_crossed_actionable(
                                manifest.config(),
                                parent,
                                before,
                                after,
                            )
                            .then_some(parent)
                        });
                        Ok(writes::StepControl::Commit((
                            Advance::Exposed { left, right },
                            [None, None, parent_followup],
                        )))
                    }
                    topology::LeafSplitOutcome::AlreadyExposed { left, right } => Ok(
                        writes::StepControl::Noop((Advance::Exposed { left, right }, [None; 3])),
                    ),
                    topology::LeafSplitOutcome::NotEligible
                    | topology::LeafSplitOutcome::SourceAdvanced => {
                        Ok(writes::StepControl::Noop((Advance::Idle, [None; 3])))
                    }
                }
            })
        },
    )
    .await
}

/// Trains and atomically exposes split targets reusing the caller's
/// already-validated `Ready` authority snapshot (`txn` + `header`), reserving
/// target keys from the Runtime pool beforehand when available (ADR 0013) and
/// returning an optional boundary-crossing parent follow-up.
async fn expose_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(TargetExposure, Option<PartitionKey>)> {
    match observed.header.transition() {
        PartitionTransition::Ready => {
            if observed.header.entry_count()
                <= manifest
                    .config()
                    .max_partition_entries(observed.header.level())
            {
                return Ok((TargetExposure::SourceAdvanced, None));
            }
        }
        // Exposure and the DrainingSplit transition commit atomically, so a
        // DrainingSplit source is already fully exposed.
        PartitionTransition::DrainingSplit { left, right } => {
            return Ok((TargetExposure::Exposed { left, right }, None));
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            return Ok((TargetExposure::SourceAdvanced, None));
        }
    }
    let centroids = training::train_split_centroids_observed(
        observed.txn,
        tree_key,
        source,
        observed.header,
        ctx.cache,
        ctx.cancel,
    )
    .await?;

    let reserved = match ctx.runtime {
        Some(runtime) => Some(runtime.reserve_split_keys(manifest, tree_key).await?),
        None => None,
    };

    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            let target_centroids = [centroids.left(), centroids.right()];
            writes::boxed_step(async move {
                match topology::expose_split_outcome(
                    txn,
                    tree_key,
                    source,
                    reserved,
                    target_centroids,
                )
                .await?
                {
                    // The parent rejected the new children: roll back and
                    // rediscover from a fresh snapshot under the shared policy.
                    topology::ExposeOutcome::ParentNotAccepting => Ok(writes::StepControl::Retry),
                    topology::ExposeOutcome::Exposed {
                        left,
                        right,
                        updated_parent,
                    } => {
                        let parent_followup = updated_parent.and_then(|(parent, before, after)| {
                            super::fixup::parent_crossed_actionable(
                                manifest.config(),
                                parent,
                                before,
                                after,
                            )
                            .then_some(parent)
                        });
                        Ok(writes::StepControl::Commit((
                            TargetExposure::Exposed { left, right },
                            parent_followup,
                        )))
                    }
                    topology::ExposeOutcome::AlreadyExposed { left, right } => Ok(
                        writes::StepControl::Noop((TargetExposure::Exposed { left, right }, None)),
                    ),
                    topology::ExposeOutcome::NotEligible
                    | topology::ExposeOutcome::SourceAdvanced => Ok(writes::StepControl::Noop((
                        TargetExposure::SourceAdvanced,
                        None,
                    ))),
                }
            })
        },
    )
    .await
}

/// Moves one bounded batch of source entries to their nearer split target.
///
/// A short read snapshot first fixes the batch: the source's current smallest
/// entries, using the largest safe Leaf Entry batch for the current schema,
/// Backend budget, and configured split threshold, or at most
/// [`DRAIN_BATCH_INTERNAL`] Child Entries. The write
/// transaction revalidates the `DrainingSplit` state, then re-reads each
/// candidate with update protection: an entry removed by a concurrent
/// completed mutation is skipped and a remaining membership mismatch is
/// Corruption. Every remaining entry routes against the two persisted target
/// centroids and moves atomically — Leaf Entries with their Record Location and
/// target Synopsis, Child Entries with exact counts alone (ADR 0014). Exact
/// remaining and target counts reserve the last necessary entries for each
/// target to reach the configured minimum before nearest routing could make
/// that impossible.
pub async fn drain_batch<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<DrainStep> {
    // The read phase fixes the batch from one consistent snapshot via the
    // single-key source Header read.
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    drain_observed(
        backend,
        manifest,
        tree_key,
        source,
        super::fixup::StepContext::standalone(retry),
        observed,
    )
    .await
}

/// Fixes the drain candidates in the snapshot that classified the source.
pub(super) async fn drain_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<DrainStep> {
    let reads::PartitionRead {
        txn: mut read,
        header: source_header,
    } = observed;
    let (left, right) = match source_header.transition() {
        PartitionTransition::DrainingSplit { left, right } => (left, right),
        _ => return Ok(DrainStep::SourceAdvanced),
    };
    let Some(batch) = drain::next_drain_batch(
        &mut read,
        manifest,
        tree_key,
        source,
        source_header,
        topology::Movement::Split,
        backend.admission_budget(),
    )
    .await?
    else {
        return Ok(DrainStep::Drained {
            moved: 0,
            remaining: 0,
        });
    };
    // Target centroids are immutable once exposed (ADR 0014): read them once
    // from this snapshot (plus target foreground Headers for leaf balance
    // hints, saving a write-txn RTT) and precompute exact left/right routing
    // distances so the write transaction reads zero `VectorRecord`s and runs
    // zero FWHT.
    let index = manifest.logical_index_id();
    let is_leaf = matches!(batch, DrainBatch::Leaf(_));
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

    let scored_batch = match batch {
        DrainBatch::Leaf(ids) => {
            let (left_header, right_header) = take_required_pair(&mut meta_values, expect_header)?;
            let mut distances = Vec::with_capacity(ids.len());
            drain::for_each_leaf_routing_vector(&mut read, manifest, &ids, |_, routing| {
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
    let step = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async {
                drain_attempt(txn, manifest, tree_key, source, &plan)
                    .await
                    .map(writes::StepControl::Commit)
            })
        },
    )
    .await?;
    if let DrainStep::Drained { moved, .. } = step {
        metrics::fixup_drain_step(FixupKind::Split, moved);
    }
    Ok(step)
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
) -> Result<DrainStep> {
    let index = manifest.logical_index_id();
    // Warm every update-protected key this attempt reads in one backend call,
    // avoiding sequential round trips across validation, candidate reads, and
    // relocation. For leaves, target authority warms ONLY `DrainHeader` +
    // optional `DrainSynopsis` without touching target `Header` or `Synopsis`,
    // eliminating conflicts with concurrent foreground writes.
    let mut warm_keys = Vec::with_capacity(match &plan.batch {
        SplitDrainBatch::Leaf { ids, .. } => 5 + ids.len() * 2,
        SplitDrainBatch::Child(children) => 3 + children.len(),
    });
    warm_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    let has_synopsis = manifest.has_synopsis();
    match &plan.batch {
        SplitDrainBatch::Leaf { ids, .. } => {
            for target in [plan.left, plan.right] {
                warm_keys.push(LogicalKey::DrainHeader {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                if has_synopsis {
                    warm_keys.push(LogicalKey::DrainSynopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    });
                }
            }
            for id in ids {
                warm_keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                    id: id.clone(),
                });
                warm_keys.push(LogicalKey::Location {
                    index,
                    id: id.clone(),
                });
            }
        }
        SplitDrainBatch::Child(children) => {
            for target in [plan.left, plan.right] {
                warm_keys.push(LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
            for candidate in children {
                warm_keys.push(LogicalKey::ChildEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                    child: candidate.child,
                });
            }
        }
    }
    txn.warm_for_update(warm_keys).await?;

    // Revalidate the durable state before touching target metadata; served
    // from the warmed transaction-local cache.
    let Some(source_header) = topology::header_for_update(txn, index, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    match source_header.transition() {
        // The DrainingSplit target pair is fixed at exposure, so a different
        // pair contradicts the persisted protocol.
        PartitionTransition::DrainingSplit { left: l, right: r }
            if l == plan.left && r == plan.right => {}
        PartitionTransition::DrainingSplit { .. } => {
            return Err(Error::new(ErrorKind::Corruption));
        }
        _ => return Ok(DrainStep::SourceAdvanced),
    }

    let (left_count, right_count) = match &plan.batch {
        SplitDrainBatch::Leaf { fg_counts, .. } => {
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
            (
                fg_counts[0].saturating_add(left_drain.entry_count()),
                fg_counts[1].saturating_add(right_drain.entry_count()),
            )
        }
        SplitDrainBatch::Child(_) => {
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
            (left_header.entry_count(), right_header.entry_count())
        }
    };

    let mut balance = SplitBalance::new(
        source_header.entry_count(),
        left_count,
        right_count,
        manifest
            .config()
            .min_partition_entries(source_header.level()),
    );
    let moved = match &plan.batch {
        SplitDrainBatch::Leaf { ids, distances, .. } => {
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
            topology::relocate_split_raw_leaf_entries(txn, tree_key, source, entries).await?
        }
        SplitDrainBatch::Child(candidates) => {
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
                moves,
                topology::Movement::Split,
            )
            .await?
        }
    };
    let remaining = source_header
        .entry_count()
        .checked_sub(u32::try_from(moved).map_err(|_| Error::new(ErrorKind::Corruption))?)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    Ok(DrainStep::Drained { moved, remaining })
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
pub async fn complete_split<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::SplitCompletion> {
    complete_split_outcome(
        backend,
        manifest,
        tree_key,
        source,
        super::fixup::StepContext::standalone(retry),
    )
    .await
    .map(topology::FinalizeOutcome::into_public)
}

async fn complete_split_outcome<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
) -> Result<topology::FinalizeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome =
                    topology::finalize_split_outcome(txn, tree_key, source, removal).await?;
                Ok(writes::StepControl::Commit(outcome))
            })
        },
    )
    .await
}

/// Performs the next bounded split step for one partition, whatever durable
/// state it is rediscovered in (Demand-Driven Maintenance).
///
/// Any process may call this for any index it has open; the steps are
/// idempotent and every committed intermediate state is searchable, so a cold
/// intermediate state resumes exactly where it stopped. One call performs at
/// most one atomic train-and-expose, one drain batch, or one completion. A
/// partition with no durable Header has nothing to maintain: it either never
/// existed or its maintenance already completed, so the call is an idle no-op.
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    retry: &RetryPolicy,
) -> Result<Advance> {
    let observed = reads::open_authority_read(backend, manifest, tree_key, partition).await?;
    // Nothing was ever persisted here, or a completed split already removed
    // every value: nothing to advance.
    let Some(authority) = observed else {
        return Ok(Advance::Idle);
    };
    advance_observed(
        backend,
        manifest,
        tree_key,
        partition,
        super::fixup::StepContext::standalone(retry),
        authority,
    )
    .await
    .map(|(step, _)| step)
}

/// Runs one split step from a validated authority snapshot.
///
/// The shared Fixup dispatcher uses this entry point after its single
/// preflight read, reusing its snapshot for training and drain discovery.
/// Direct drivers retain [`advance`] as the complete read-and-dispatch
/// operation.
pub(crate) async fn advance_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(Advance, [Option<PartitionKey>; 3])> {
    let header = authority.header;

    match header.transition() {
        PartitionTransition::Ready => {
            if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
                return Ok((Advance::Idle, [None; 3]));
            }
            if header.level() == 1 {
                return split_leaf_atomic_observed(
                    backend, manifest, tree_key, partition, ctx, authority,
                )
                .await;
            }
            match expose_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                (TargetExposure::Exposed { left, right }, parent_followup) => Ok((
                    Advance::Exposed { left, right },
                    [None, None, parent_followup],
                )),
                (TargetExposure::SourceAdvanced, _) => Ok((Advance::Idle, [None; 3])),
            }
        }
        PartitionTransition::DrainingSplit { left, right } => {
            match drain_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                DrainStep::Drained { moved, remaining } => {
                    if remaining == 0 {
                        // On Local Graph Indexes, build and commit each eligible
                        // `ReceivingSplit` internal target's graph in its own
                        // independent single-partition write transaction before
                        // promoting them to `Ready` (zero parent contention,
                        // zero post-promotion P99 spike, crash-safe via source
                        // `MaintenanceHint`).
                        if header.level() > 1 && manifest.config().local_graph().is_some() {
                            for target in [left, right] {
                                super::graph::build_target_before_finalize(
                                    backend, manifest, tree_key, target, ctx,
                                )
                                .await?;
                            }
                        }
                        match complete_split_outcome(backend, manifest, tree_key, partition, ctx)
                            .await?
                        {
                            topology::FinalizeOutcome::Finalized {
                                parent,
                                targets,
                                updated_parent,
                            } => Ok((
                                Advance::Completed {
                                    left,
                                    right,
                                    parent,
                                },
                                super::fixup::split_followups(
                                    manifest.config(),
                                    left,
                                    right,
                                    Some((targets, updated_parent)),
                                ),
                            )),
                            topology::FinalizeOutcome::AlreadyCompleted
                            | topology::FinalizeOutcome::NotDraining => Ok((
                                Advance::Completed {
                                    left,
                                    right,
                                    parent: None,
                                },
                                super::fixup::split_followups(manifest.config(), left, right, None),
                            )),
                            topology::FinalizeOutcome::NotDrained => {
                                Ok((Advance::Drained { moved, remaining }, [None; 3]))
                            }
                        }
                    } else {
                        Ok((Advance::Drained { moved, remaining }, [None; 3]))
                    }
                }
                DrainStep::SourceAdvanced => Ok((
                    Advance::Completed {
                        left,
                        right,
                        parent: None,
                    },
                    super::fixup::split_followups(manifest.config(), left, right, None),
                )),
            }
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            Ok((Advance::Idle, [None; 3]))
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

    pub(super) fn choose(
        &mut self,
        left: PartitionKey,
        left_distance: f64,
        right: PartitionKey,
        right_distance: f64,
    ) -> Result<PartitionKey> {
        self.source_remaining = self
            .source_remaining
            .checked_sub(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let attainable = self
            .left_needed
            .checked_add(self.right_needed)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?
            <= self.source_remaining.saturating_add(1);
        let target = if attainable && self.left_needed > self.source_remaining {
            left
        } else if attainable && self.right_needed > self.source_remaining {
            right
        } else {
            routing::nearer_of_two(left, left_distance, right, right_distance)
        };
        if target == left {
            self.left_needed = self.left_needed.saturating_sub(1);
        } else {
            self.right_needed = self.right_needed.saturating_sub(1);
        }
        Ok(target)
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
