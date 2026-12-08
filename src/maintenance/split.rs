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
//!   write transaction, via [`training`]. Published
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

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::{FixupKind, Operation};
use crate::observe::metrics;
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::search::numeric::decode_canonical_le_f32s_into;
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionCentroid, PartitionTransition, PersistentValue, ValueCodec,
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
    begin_split_with_context(
        backend,
        manifest,
        tree_key,
        source,
        started_at_unix_millis,
        super::fixup::StepContext::standalone(retry),
    )
    .await
}

/// Starts a split using the Runtime's [`PartitionKeyPool`] when available
/// (ADR 0013), falling back to inline `TreeManifest` allocation for standalone
/// whitebox callers without a Runtime.
async fn begin_split_with_context<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
) -> Result<topology::SplitStart> {
    if let Some(runtime) = ctx.runtime {
        let reserved = runtime.reserve_split_keys(manifest, tree_key).await?;
        return writes::run_write_step(
            backend,
            None,
            ctx.cancel,
            manifest,
            ctx.retry,
            Operation::SplitFixup,
            |txn| {
                writes::boxed_step(async move {
                    let outcome = topology::begin_split_with_reserved_keys(
                        txn,
                        tree_key,
                        source,
                        reserved,
                        started_at_unix_millis,
                    )
                    .await?;
                    Ok(writes::StepControl::Commit(outcome))
                })
            },
        )
        .await;
    }
    writes::run_write_step(
        backend,
        None,
        ctx.cancel,
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome =
                    topology::begin_split(txn, tree_key, source, started_at_unix_millis).await?;
                Ok(writes::StepControl::Commit(outcome))
            })
        },
    )
    .await
}

/// Trains and exposes both split targets of one `Splitting` source, advancing
/// it to `DrainingSplit` in the same transaction.
///
/// Training reads the complete source through one consistent snapshot while
/// the source is `Splitting`, outside any write transaction, via [`training`].
/// One bounded transaction then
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
/// and retried from a fresh snapshot under the caller's single bounded
/// [`RetryPolicy`] (exhaustion returns `ContentionExhausted`).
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
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
    else {
        return Ok(TargetExposure::SourceAdvanced);
    };
    expose_observed(
        backend,
        manifest,
        tree_key,
        source,
        started_at_unix_millis,
        super::fixup::StepContext::standalone(retry),
        observed,
    )
    .await
}

/// Trains and exposes split targets reusing the caller's already-validated
/// authority snapshot (`txn` + `header`), collapsing parent rediscovery and
/// contention retries into one single [`writes::run_write_step`] loop.
async fn expose_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<TargetExposure> {
    let (left, right) = match observed.state {
        PartitionTransition::Splitting { left, right, .. } => (left, right),
        // Exposure and the DrainingSplit transition commit atomically, so a
        // DrainingSplit source is already fully exposed.
        PartitionTransition::DrainingSplit { left, right, .. } => {
            return Ok(TargetExposure::Exposed { left, right });
        }
        _ => return Ok(TargetExposure::SourceAdvanced),
    };
    let centroids = training::train_split_centroids_observed(
        observed.txn,
        tree_key,
        source,
        observed.header,
        ctx.cache,
        ctx.cancel,
    )
    .await?;

    writes::run_write_step(
        backend,
        None,
        ctx.cancel,
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            let targets = [(left, centroids.left()), (right, centroids.right())];
            writes::boxed_step(async move {
                match topology::expose_split_targets(
                    txn,
                    tree_key,
                    source,
                    targets,
                    started_at_unix_millis,
                )
                .await?
                {
                    // The parent rejected the new children: roll back and
                    // rediscover from a fresh snapshot under the shared policy.
                    topology::SplitExposure::ParentNotAccepting => Ok(writes::StepControl::Retry),
                    topology::SplitExposure::Exposed | topology::SplitExposure::AlreadyExposed => {
                        Ok(writes::StepControl::Commit(TargetExposure::Exposed {
                            left,
                            right,
                        }))
                    }
                    topology::SplitExposure::SourceAdvanced => {
                        Ok(writes::StepControl::Noop(TargetExposure::SourceAdvanced))
                    }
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
    // The read phase fixes the batch from one consistent snapshot; one
    // batched read covers both source authority values.
    let Some(observed) = reads::open_authority_read(backend, manifest, tree_key, source).await?
    else {
        return Ok(DrainStep::SourceAdvanced);
    };
    if manifest.config().local_graph().is_some() && observed.header.level() > 1 {
        return Err(Error::invalid_argument());
    }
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
    // from this snapshot and precompute exact left/right routing distances so
    // the write transaction reads zero `VectorRecord`s and runs zero FWHT.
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
    let kernel = manifest.vector_kernel()?;
    let dim = manifest.config().dimension();
    if left_centroid.components().len() != dim || right_centroid.components().len() != dim {
        return Err(Error::new(ErrorKind::Corruption));
    }

    let scored_batch = match batch {
        DrainBatch::Leaf(ids) => {
            let codec = ValueCodec::for_index(manifest);
            let mut raw_scratch = vec![0.0_f32; dim];
            let mut routing_scratch = vec![0.0_f32; dim];
            let raw_records = read.batch_get_raw_records(ids.iter()).await?;
            let mut candidates = Vec::with_capacity(ids.len());
            for (id, maybe_raw) in ids.into_iter().zip(raw_records) {
                let raw = maybe_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                codec.decode_vector_record_with(&id, &raw, |raw_vec| {
                    decode_canonical_le_f32s_into(raw_vec, &mut raw_scratch)?;
                    kernel
                        .preprocess_into(&raw_scratch, &mut routing_scratch)
                        .map_err(|_| Error::new(ErrorKind::Corruption))
                })?;
                let left_distance = kernel
                    .placement_distance_validated(left_centroid.components(), &routing_scratch);
                let right_distance = kernel
                    .placement_distance_validated(right_centroid.components(), &routing_scratch);
                candidates.push(SplitLeafCandidate {
                    id,
                    left_distance,
                    right_distance,
                });
            }
            SplitDrainBatch::Leaf(candidates)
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
        None,
        ctx.cancel,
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

/// One pre-scored leaf candidate ready for zero-record write-txn relocation.
struct SplitLeafCandidate {
    id: Bytes,
    left_distance: f64,
    right_distance: f64,
}

/// One pre-scored internal child candidate.
struct SplitChildCandidate {
    child: PartitionKey,
    left_distance: f64,
    right_distance: f64,
}

enum SplitDrainBatch {
    Leaf(Vec<SplitLeafCandidate>),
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
    // relocation. For leaves, target authority warms `State` + `DrainHeader` +
    // `DrainSynopsis` without locking target `Header` or `Synopsis`, avoiding
    // conflicts with concurrent foreground writes.
    let mut warm_keys = Vec::with_capacity(match &plan.batch {
        SplitDrainBatch::Leaf(candidates) => 8 + candidates.len() * 2,
        SplitDrainBatch::Child(children) => 4 + children.len(),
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
        SplitDrainBatch::Leaf(candidates) => {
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
            for candidate in candidates {
                warm_keys.push(LogicalKey::LeafEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                    id: candidate.id.clone(),
                });
                warm_keys.push(LogicalKey::Location {
                    index,
                    id: candidate.id.clone(),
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
        SplitDrainBatch::Leaf(_) => {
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
            // Read only the two primary target Headers plain (no foreground
            // conflict, zero VectorRecord reads) for SplitBalance hints.
            let target_header_keys = [plan.left, plan.right].map(|partition| LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            });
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
        SplitDrainBatch::Leaf(candidates) => {
            let planned: Vec<(Bytes, PartitionKey)> = candidates
                .iter()
                .map(|c| (c.id.clone(), plan.left))
                .collect();
            let mut entries =
                topology::read_raw_leaf_drain_candidates(txn, tree_key, source, &planned).await?;
            let mut cursor = 0_usize;
            for entry in &mut entries {
                while cursor < candidates.len() && candidates[cursor].id != entry.record_id {
                    cursor += 1;
                }
                let candidate = candidates
                    .get(cursor)
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                entry.target = balance.choose(
                    plan.left,
                    candidate.left_distance,
                    plan.right,
                    candidate.right_distance,
                )?;
                cursor += 1;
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
                    moves.push((entry, target));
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
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
) -> Result<topology::FinalizeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    writes::run_write_step(
        backend,
        None,
        ctx.cancel,
        manifest,
        ctx.retry,
        Operation::SplitFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome = topology::finalize_split_with_parent(
                    txn,
                    tree_key,
                    source,
                    started_at_unix_millis,
                    removal,
                    None,
                )
                .await?;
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
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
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
            match begin_split_with_context(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                ctx,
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
            match expose_observed(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                ctx,
                authority,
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
            match drain_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                DrainStep::Drained { moved, remaining } => {
                    if remaining == 0 {
                        match complete_split_outcome(
                            backend,
                            manifest,
                            tree_key,
                            partition,
                            started_at_unix_millis,
                            ctx,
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
    let left_distance = kernel.placement_distance_validated(left_centroid.components(), routing);
    let right_distance = kernel.placement_distance_validated(right_centroid.components(), routing);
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
