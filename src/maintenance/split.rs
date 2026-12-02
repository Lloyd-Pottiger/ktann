//! The bounded multi-transaction expose-then-drain split driver (ADR 0014).
//!
//! This module drives one split through its durable state machine —
//! `Ready → Splitting → DrainingSplit →` completed, with both targets exposed
//! as `ReceivingSplit` and promoted to `Ready` at completion — composing the
//! typed topology operations of [`crate::storage::topology`] into
//! independently retryable short transactions. It owns no queue, worker, or
//! lease: every step is one bounded transaction that any process may drive,
//! and every committed intermediate state stays searchable, so a crash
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
//! - **Bounded work.** Each step commits at most one transition, one atomic
//!   target exposure, or one schema- and Backend-budget-bounded drain batch —
//!   small enough to stay within the adapter's conservative admission budget.
//!   Draining stores no durable cursor: every batch starts at the source's current smallest
//!   entry because successful moves delete that prefix.
//! - **Training without locks.** Target centroids are trained from one
//!   consistent read snapshot while the source is `Splitting`, outside any
//!   write transaction, via [`training::train_split_centroids`]. Published
//!   centroids are routing models; concurrent source writes never restart
//!   training, and an already-exposed target always keeps its persisted
//!   centroid.
//! - **Viable target counts.** Draining normally routes by the persisted
//!   target centroids, but exact remaining and target counts reserve enough
//!   entries for each target to reach the configured minimum when possible.
//! - **Rediscovery.** [`advance`] inspects one partition's durable state and
//!   performs the next bounded step: beginning an over-maximum `Ready`
//!   partition, exposing a `Splitting` one, draining one batch
//!   of a `DrainingSplit` one, and completing at exact count zero. Repeating
//!   `advance` converges a split; abandoning it at any point leaves a
//!   searchable state.
//!
//! Graph indexes use [`super::graph_topology::advance`] for body-changing
//! steps. These direct drivers reject such operations because graph preparation
//! requires the caller's bounded native executor.

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::{FixupKind, Operation};
use crate::observe::metrics;
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionCentroid, PartitionTransition, PersistentValue, expect_centroid,
    expect_drain_header, expect_header,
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
    /// Both targets are published as `ReceivingSplit` with their persisted
    /// centroids (by this or a previous committed attempt) and the source is
    /// `DrainingSplit`.
    Exposed {
        /// The left target.
        left: PartitionKey,
        /// The right target.
        right: PartitionKey,
    },
    /// The source is no longer `Splitting` or `DrainingSplit`; a competing
    /// worker's progress made this step obsolete.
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
    /// the split.
    SourceAdvanced,
    /// The source is not `DrainingSplit` yet (still `Splitting`).
    NotDraining,
}

/// What one [`advance`] rediscovery pass did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Advance {
    /// Nothing to do: the partition is `Ready` at or below the split
    /// threshold, a `ReceivingSplit` target waiting for its source, or
    /// `Merging` (advanced by [`super::merge`]).
    Idle,
    /// The partition began a split.
    Began {
        /// The reserved left target.
        left: PartitionKey,
        /// The reserved right target.
        right: PartitionKey,
    },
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

/// Runs [`topology::begin_split`] as one bounded whole-retrying step.
pub async fn begin_split<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<topology::SplitStart> {
    writes::run_write_attempts(
        backend,
        None,
        manifest,
        retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(topology::begin_split(
                txn,
                tree_key,
                source,
                started_at_unix_millis,
            ))
        },
    )
    .await
}

/// Trains and exposes both split targets of one `Splitting` source, advancing
/// it to `DrainingSplit` in the same transaction.
///
/// Training reads the complete source through one consistent snapshot while
/// the source is `Splitting`, outside any write transaction, via
/// [`training::train_split_centroids`]. One bounded transaction then
/// unique-creates both targets with the trained centroids, installs their
/// incoming Child Entries, and advances the source (ADR 0014). The first
/// committed exposure fixes both centroids forever: a competing attempt
/// conflicts on the update-protected source authority pair and retries onto
/// the persisted `DrainingSplit` state, so no worker ever overwrites a
/// published centroid. Centroids are routing models, not authority (exact
/// movement preserves membership regardless of their freshness), so a pair
/// trained from one snapshot is never revalidated against later source
/// writes.
///
/// An exposure whose discovered parent cannot accept new children is abandoned
/// and retried from a fresh snapshot under the retry policy, so a later
/// attempt rediscovers the source's current parent. That outer retry
/// deliberately shares the same bounded policy as the whole-step runner's
/// inner one: the total work is bounded by the product of the two (still a
/// small constant), and exhaustion retires the worker for a later access to
/// rediscover.
pub async fn expose_targets<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<TargetExposure> {
    if manifest.config().local_graph().is_some() {
        return Err(Error::invalid_argument());
    }
    // One consistent snapshot classifies the source and trains both target
    // centroids without holding KV locks.
    let mut read = reads::open_validated_read(backend, manifest).await?;
    let Some((_, state)) =
        topology::read_authority_pair(&mut read, manifest.logical_index_id(), tree_key, source)
            .await?
    else {
        return Ok(TargetExposure::SourceAdvanced);
    };
    let (left, right) = match state {
        PartitionTransition::Splitting { left, right, .. } => (left, right),
        // Exposure and the DrainingSplit transition commit atomically, so a
        // DrainingSplit source is already fully exposed.
        PartitionTransition::DrainingSplit { left, right, .. } => {
            return Ok(TargetExposure::Exposed { left, right });
        }
        _ => return Ok(TargetExposure::SourceAdvanced),
    };
    let centroids = training::train_split_centroids(read, tree_key, source).await?;

    let mut failed_attempts = 0_u32;
    loop {
        let outcome = writes::run_write_attempts(
            backend,
            None,
            manifest,
            retry,
            Operation::SplitFixup,
            |txn| {
                writes::boxed_step(topology::expose_split_targets(
                    txn,
                    tree_key,
                    source,
                    [(left, centroids.left()), (right, centroids.right())],
                    started_at_unix_millis,
                ))
            },
        )
        .await?;
        match outcome {
            // The parent rejected the new children: abandon and rediscover
            // from a fresh snapshot under the same bounded policy.
            topology::SplitExposure::ParentNotAccepting => {
                retry
                    .wait_or_exhaust(Operation::SplitFixup, &mut failed_attempts)
                    .await?;
            }
            topology::SplitExposure::Exposed | topology::SplitExposure::AlreadyExposed => {
                return Ok(TargetExposure::Exposed { left, right });
            }
            topology::SplitExposure::SourceAdvanced => {
                return Ok(TargetExposure::SourceAdvanced);
            }
        }
    }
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
    // The read phase fixes the batch from one consistent snapshot; one
    // batched read covers both source authority values.
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    if manifest.config().local_graph().is_some() && observed.header.level() > 1 {
        return Err(Error::invalid_argument());
    }
    drain_observed(backend, manifest, tree_key, source, retry, observed).await
}

/// Fixes the drain candidates in the snapshot that classified the source.
pub(super) async fn drain_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<DrainStep> {
    let reads::PartitionRead {
        txn: mut read,
        header: source_header,
        state,
    } = observed;
    let (left, right) = match state {
        PartitionTransition::DrainingSplit { left, right, .. } => (left, right),
        PartitionTransition::Splitting { .. } => return Ok(DrainStep::NotDraining),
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
    // from this snapshot so write attempts and retries skip centroid round trips.
    let index = manifest.logical_index_id();
    let mut centroid_values = read
        .batch_get(
            [left, right]
                .map(|partition| LogicalKey::Centroid {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                })
                .into(),
        )
        .await?
        .into_iter();
    let (left_centroid, right_centroid) =
        take_required_pair(&mut centroid_values, expect_centroid)?;
    drop(read);

    let plan = DrainPlan {
        batch,
        kernel: routing::kernel_for(manifest)?,
        left,
        left_centroid,
        right,
        right_centroid,
    };
    let step = writes::run_write_attempts(
        backend,
        None,
        manifest,
        retry,
        Operation::SplitFixup,
        |txn| writes::boxed_step(drain_attempt(txn, manifest, tree_key, source, &plan)),
    )
    .await?;
    if let DrainStep::Drained { moved, .. } = step {
        metrics::fixup_drain_step(FixupKind::Split, moved);
    }
    Ok(step)
}

/// One fixed drain batch: the candidates fixed by the read snapshot and the
/// routing data the write phase revalidates and moves against.
struct DrainPlan {
    batch: DrainBatch,
    kernel: crate::search::numeric::VectorKernel,
    left: PartitionKey,
    left_centroid: PartitionCentroid,
    right: PartitionKey,
    right_centroid: PartitionCentroid,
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
    // relocation. For leaves, target authority warms `State` + `DrainHeader` +
    // `DrainSynopsis` without locking target `Header` or `Synopsis`, avoiding
    // conflicts with concurrent foreground writes.
    let mut warm_keys = Vec::with_capacity(match &plan.batch {
        DrainBatch::Leaf(candidates) => 8 + candidates.len() * 2,
        DrainBatch::Child(children) => 4 + children.len(),
    });
    warm_keys.push(LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    warm_keys.push(LogicalKey::State {
        index,
        tree_key: tree_key.clone(),
        partition: source,
    });
    let has_synopsis = manifest.has_synopsis();
    match &plan.batch {
        DrainBatch::Leaf(candidates) => {
            for target in [plan.left, plan.right] {
                warm_keys.push(LogicalKey::State {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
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
            for (partition, id) in candidates {
                warm_keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: *partition,
                    id: id.clone(),
                });
                warm_keys.push(LogicalKey::Location {
                    index,
                    id: id.clone(),
                });
            }
        }
        DrainBatch::Child(children) => {
            for target in [plan.left, plan.right] {
                warm_keys.push(LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
            for &child in children {
                warm_keys.push(LogicalKey::ChildEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                    child,
                });
            }
        }
    }
    txn.warm_for_update(warm_keys).await?;

    // Revalidate the durable state before touching target metadata; served
    // from the warmed transaction-local cache.
    let Some((source_header, state)) =
        topology::authority_for_update(txn, index, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    match state {
        // The DrainingSplit target pair is fixed at the transition, so a
        // different pair contradicts the persisted protocol.
        PartitionTransition::DrainingSplit {
            left: l, right: r, ..
        } if l == plan.left && r == plan.right => {}
        PartitionTransition::DrainingSplit { .. } => {
            return Err(Error::new(ErrorKind::Corruption));
        }
        _ => return Ok(DrainStep::SourceAdvanced),
    }

    let (left_count, right_count) = match &plan.batch {
        DrainBatch::Leaf(candidates) => {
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
            // Warm target primary Headers (for SplitBalance hints) together with
            // candidate Vector Records in one plain snapshot batch without
            // adding foreground conflicts or decoding records twice.
            let target_header_keys = [plan.left, plan.right].map(|partition| LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            });
            let mut snapshot_keys = Vec::with_capacity(2 + candidates.len());
            snapshot_keys.extend(target_header_keys.iter().cloned());
            for (_, id) in candidates {
                snapshot_keys.push(LogicalKey::Record {
                    index,
                    id: id.clone(),
                });
            }
            txn.warm(snapshot_keys).await?;
            let mut header_values = txn.batch_get(target_header_keys.into()).await?.into_iter();
            let (left_header, right_header) =
                take_required_pair(&mut header_values, expect_header)?;
            (
                left_header
                    .entry_count()
                    .saturating_add(left_drain.entry_count()),
                right_header
                    .entry_count()
                    .saturating_add(right_drain.entry_count()),
            )
        }
        DrainBatch::Child(_) => {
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
    let target = |vector: &[f32]| {
        nearer_target(
            &plan.kernel,
            vector,
            plan.left,
            &plan.left_centroid,
            plan.right,
            &plan.right_centroid,
            &mut balance,
        )
    };
    let moved = match &plan.batch {
        DrainBatch::Leaf(candidates) => {
            let moves =
                drain::route_leaves(txn, tree_key, candidates, &plan.kernel, target).await?;
            topology::relocate_leaf_entries(txn, tree_key, moves, topology::Movement::Split).await?
        }
        DrainBatch::Child(children) => {
            let moves = drain::route_children(txn, tree_key, source, children, target).await?;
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
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<topology::SplitCompletion> {
    if manifest.config().local_graph().is_some() {
        return Err(Error::invalid_argument());
    }
    complete_split_outcome(
        backend,
        manifest,
        tree_key,
        source,
        started_at_unix_millis,
        retry,
    )
    .await
    .map(topology::FinalizeOutcome::into_public)
}

async fn complete_split_outcome<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<topology::FinalizeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    writes::run_write_attempts(
        backend,
        None,
        manifest,
        retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(topology::finalize_split_with_parent(
                txn,
                tree_key,
                source,
                started_at_unix_millis,
                removal,
                None,
            ))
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
/// most one begin, one atomic expose-and-advance, one drain batch, or one
/// completion. A partition with no durable authority values has nothing to
/// maintain: it either never existed or its maintenance already completed, so
/// the call is an idle no-op.
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<Advance> {
    if manifest.config().local_graph().is_some() {
        return Err(Error::invalid_argument());
    }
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
        started_at_unix_millis,
        retry,
        authority,
    )
    .await
    .map(|(step, _)| step)
}

/// Runs one split step from a validated authority snapshot.
///
/// The shared Fixup dispatcher uses this entry point after its single
/// preflight read, reusing its snapshot for drain discovery. Direct drivers retain [`advance`] as the complete
/// read-and-dispatch operation.
pub(crate) async fn advance_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(Advance, [Option<PartitionKey>; 3])> {
    let header = authority.header;
    let state = authority.state;
    if matches!(
        state,
        PartitionTransition::Splitting { .. } | PartitionTransition::DrainingSplit { .. }
    ) {
        metrics::fixup_state_age(
            FixupKind::Split,
            started_at_unix_millis,
            state.started_at_unix_millis(),
        );
    }

    match state {
        PartitionTransition::Ready { .. } => {
            drop(authority);
            if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
                return Ok((Advance::Idle, [None; 3]));
            }
            match begin_split(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                retry,
            )
            .await?
            {
                topology::SplitStart::Started { left, right }
                | topology::SplitStart::AlreadySplitting { left, right } => {
                    Ok((Advance::Began { left, right }, [None; 3]))
                }
                topology::SplitStart::NotEligible => Ok((Advance::Idle, [None; 3])),
            }
        }
        PartitionTransition::Splitting { .. } => {
            drop(authority);
            match expose_targets(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                retry,
            )
            .await?
            {
                TargetExposure::Exposed { left, right } => {
                    Ok((Advance::Exposed { left, right }, [None; 3]))
                }
                TargetExposure::SourceAdvanced => Ok((Advance::Idle, [None; 3])),
            }
        }
        PartitionTransition::DrainingSplit { left, right, .. } => {
            match drain_observed(backend, manifest, tree_key, partition, retry, authority).await? {
                DrainStep::Drained { moved, remaining } => {
                    if remaining == 0 {
                        match complete_split_outcome(
                            backend,
                            manifest,
                            tree_key,
                            partition,
                            started_at_unix_millis,
                            retry,
                        )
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
                DrainStep::NotDraining => Ok((Advance::Idle, [None; 3])),
            }
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging { .. } => {
            Ok((Advance::Idle, [None; 3]))
        }
    }
}

/// Chooses the nearer of two split targets for one routing-space vector.
///
/// Both centroids are persisted routing models, so kernel errors here are
/// fail-closed Corruption rather than caller error. `balance` reserves entries
/// needed to reach the deterministic half-total target quotas.
pub(crate) fn nearer_target(
    kernel: &crate::search::numeric::VectorKernel,
    routing: &[f32],
    left: PartitionKey,
    left_centroid: &PartitionCentroid,
    right: PartitionKey,
    right_centroid: &PartitionCentroid,
    balance: &mut SplitBalance,
) -> Result<PartitionKey> {
    let left_distance = kernel
        .placement_distance(routing, left_centroid.components())
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    let right_distance = kernel
        .placement_distance(routing, right_centroid.components())
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    balance.choose(left, left_distance, right, right_distance)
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

    fn choose(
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
