//! The bounded multi-transaction reselect-then-drain merge driver (ADR 0008).
//!
//! This module drives one merge through its durable state machine —
//! `Ready → Merging →` completed, with entries moving to per-batch reselected
//! `Ready` targets and no target state changing at completion — composing the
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
//! - **No persisted target.** Merging stores no fixed target and no drain
//!   cursor. Each bounded batch performs ordinary same-level routing, skips
//!   the source and every non-Ready candidate, and selects the nearest
//!   current `Ready` target by routing distance with the canonical Partition
//!   Key tie-break. A target that leaves `Ready`
//!   between the read snapshot and the write attempt discards the route and
//!   starts target selection again from a fresh snapshot, with no durable or
//!   process-local target affinity. Different entries may move to different
//!   targets, and a target may cross the split threshold.
//! - **Bounded work.** Each step commits at most one transition or one schema-
//!   and Backend-budget-bounded drain batch — small enough to stay within the
//!   adapter's conservative admission budget. Every batch starts at the
//!   source's current smallest entry because successful moves delete that
//!   prefix.
//! - **Zero-count completion.** The exact source Header count is the sole
//!   proof that draining is complete; the final transaction removes the
//!   incoming reference and the source prefix per the backend's capability
//!   branch, changing no target state and leaving no tombstone.
//! - **Rediscovery.** [`advance`] inspects one partition's durable state and
//!   performs the next bounded step: beginning an eligible under-minimum
//!   `Ready` partition, draining one batch of a `Merging` one, and completing
//!   at exact count zero. A merge with no legal target never starts; a
//!   `Merging` partition whose targets disappeared stalls searchable and
//!   never reverts to `Ready`.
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
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{IndexManifest, PartitionState, PartitionTransition, expect_header};
use crate::storage::{WriteLogicalTxn, topology};

use super::drain::{self, DrainBatch};
use super::routing;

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
    /// The source is no longer `Merging`; a competing worker completed the
    /// merge.
    SourceAdvanced,
    /// The source is not `Merging`; no merge has begun.
    NotMerging,
    /// No legal same-level `Ready` target exists under current topology, so
    /// nothing moved: the source stays a searchable `Merging` partition and a
    /// later access may retry (ADR 0008).
    NoReadyTarget,
}

/// What one [`advance`] rediscovery pass did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Advance {
    /// Nothing to do: the partition is not merge-eligible, has no legal
    /// target to begin with, or another state machine owns it.
    Idle,
    /// The partition began a merge.
    Began,
    /// One drain batch committed.
    Drained {
        /// The number of entries this batch moved.
        moved: usize,
        /// The source's exact entry count after the batch.
        remaining: u32,
    },
    /// The partition is `Merging` but no legal `Ready` target exists; the
    /// fixup retires and a later access may rediscover it.
    Stalled,
    /// The merge completed.
    Completed,
}

/// Internal merge advance result retaining newly actionable targets/parent and
/// whether no legal `Ready` merge target was available.
pub(crate) struct MergeObserved {
    pub(crate) step: Advance,
    pub(crate) followups: Vec<PartitionKey>,
    pub(crate) no_ready_target: bool,
}

impl MergeObserved {
    const fn simple(step: Advance) -> Self {
        Self {
            step,
            followups: Vec::new(),
            no_ready_target: false,
        }
    }
}

/// Runs [`topology::begin_merge`] as one bounded whole-retrying step.
pub async fn begin_merge<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    retry: &RetryPolicy,
) -> Result<topology::MergeStart> {
    begin_merge_with_context(
        backend,
        manifest,
        tree_key,
        source,
        started_at_unix_millis,
        super::fixup::StepContext::standalone(retry),
    )
    .await
}

async fn begin_merge_with_context<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
) -> Result<topology::MergeStart> {
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::MergeFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome =
                    topology::begin_merge(txn, tree_key, source, started_at_unix_millis).await?;
                Ok(writes::StepControl::Commit(outcome))
            })
        },
    )
    .await
}

/// Moves one bounded batch of source entries to reselected `Ready` targets.
///
/// A short read snapshot first fixes the batch — the source's current
/// smallest entries, using the largest safe Leaf Entry batch for the current
/// schema, Backend budget, and configured split threshold, or the fixed
/// internal-entry bound — and the same-level candidate set. The write
/// transaction revalidates the `Merging`
/// state, then re-reads each candidate with update protection: an entry
/// removed by a concurrent completed mutation is skipped and a remaining
/// membership mismatch is Corruption. Every remaining entry routes against
/// the current candidate centroids to the nearest `Ready` target with the
/// Partition Key tie-break and moves atomically — Leaf Entries with their
/// Record Location and target Synopsis, Child Entries with exact counts
/// alone. A chosen target that left `Ready` in between discards the route and
/// reselects from a fresh snapshot under the bounded policy (ADR 0008).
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
    .map(|(step, _)| step)
}

/// Fixes the drain batch and initial targets in the dispatch snapshot,
/// reselecting targets from a fresh short read snapshot outside any write
/// transaction (reusing already-preprocessed routing vectors, reading zero
/// `VectorRecord`s inside write transactions) if a chosen target leaves
/// `Ready` or the attempt hits a retryable abort.
pub(super) async fn drain_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> Result<(DrainStep, Vec<PartitionKey>)> {
    let reads::PartitionRead {
        txn: mut read,
        header: source_header,
        state,
    } = observed;
    if !matches!(state, PartitionTransition::Merging { .. }) {
        return Ok((DrainStep::NotMerging, Vec::new()));
    }
    let level = source_header.level();
    let Some(batch) = drain::next_drain_batch(
        &mut read,
        manifest,
        tree_key,
        source,
        source_header,
        topology::Movement::Merge,
        backend.admission_budget(),
    )
    .await?
    else {
        return Ok((
            DrainStep::Drained {
                moved: 0,
                remaining: 0,
            },
            Vec::new(),
        ));
    };

    let dim = manifest.config().dimension();
    let kernel = manifest.vector_kernel()?;
    let routing_control = ctx.routing_execution();
    let (plan_kind, flat_routings) = match batch {
        DrainBatch::Leaf(ids) => {
            let flat = drain::load_leaf_routing_vectors(&mut read, manifest, &ids).await?;
            (MergeBatchKind::Leaf(ids), flat)
        }
        DrainBatch::Child {
            children,
            flat_centroids,
        } => (MergeBatchKind::Child(children), flat_centroids),
    };
    let initial_targets = {
        let slices: Vec<&[f32]> = flat_routings.chunks_exact(dim).collect();
        let Some(selected) = routing::select_merge_targets(
            &mut read,
            manifest,
            kernel,
            tree_key,
            level,
            source,
            &slices,
            None,
            ctx.cache,
            routing_control.as_ref(),
        )
        .await?
        else {
            return Ok((DrainStep::NoReadyTarget, Vec::new()));
        };
        selected
            .into_iter()
            .map(|target| target.partition)
            .collect::<Vec<_>>()
    };
    drop(read);

    let plan = MergeDrainPlan {
        kind: plan_kind,
        level,
        flat_routings,
    };
    let mut targets = initial_targets;
    let mut failures = 0_u32;
    let mut control = writes::WriteControl::Background(ctx.cancel);
    let (step, followups) = loop {
        let attempt = writes::run_write_attempt(
            backend,
            &mut control,
            manifest,
            Operation::MergeFixup,
            |txn| {
                let plan = &plan;
                let targets = &targets;
                writes::boxed_step(async move {
                    match drain_attempt(txn, manifest, tree_key, source, plan, targets).await? {
                        Attempt::Step(step, followups) => {
                            Ok(writes::StepControl::Commit((step, followups)))
                        }
                        Attempt::Reselect => Ok(writes::StepControl::Retry),
                    }
                })
            },
        )
        .await?;
        match attempt {
            writes::AttemptOutcome::Done(result) => break result,
            writes::AttemptOutcome::Retry => {
                // Reselect targets on a short read snapshot outside any write
                // transaction so full-level fallbacks never hold write locks
                // and commit aborts from target transitions reselect promptly.
                targets = loop {
                    ctx.retry
                        .wait_or_exhaust_cancellable(
                            Operation::MergeFixup,
                            &mut failures,
                            ctx.cancel,
                        )
                        .await?;
                    let reselected = async {
                        let Some(mut fresh_read) =
                            reads::open_authority_read(backend, manifest, tree_key, source).await?
                        else {
                            return Ok(ReselectOutcome::SourceAdvanced);
                        };
                        if !matches!(fresh_read.state, PartitionTransition::Merging { .. }) {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        let slices: Vec<&[f32]> = plan.flat_routings.chunks_exact(dim).collect();
                        let Some(selected) = routing::select_merge_targets(
                            &mut fresh_read.txn,
                            manifest,
                            kernel,
                            tree_key,
                            plan.level,
                            source,
                            &slices,
                            None,
                            ctx.cache,
                            routing_control.as_ref(),
                        )
                        .await?
                        else {
                            return Ok(ReselectOutcome::NoReadyTarget);
                        };
                        Ok(ReselectOutcome::Targets(
                            selected.into_iter().map(|t| t.partition).collect(),
                        ))
                    }
                    .await;
                    match reselected {
                        Ok(ReselectOutcome::Targets(next)) => break next,
                        Ok(ReselectOutcome::SourceAdvanced) => {
                            return Ok((DrainStep::SourceAdvanced, Vec::new()));
                        }
                        Ok(ReselectOutcome::NoReadyTarget) => {
                            return Ok((DrainStep::NoReadyTarget, Vec::new()));
                        }
                        Err(error) if error.kind() == ErrorKind::RetryableAbort => continue,
                        Err(error) => return Err(error),
                    }
                };
            }
        }
    };
    if let DrainStep::Drained { moved, .. } = step {
        metrics::fixup_drain_step(FixupKind::Merge, moved);
    }
    Ok((step, followups))
}

/// Runs [`topology::finalize_merge`] as one bounded whole-retrying step,
/// clearing the source prefix transactionally when the backend supports it
/// and with bounded point deletes otherwise.
pub async fn complete_merge<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::MergeCompletion> {
    if manifest.config().local_graph().is_some() {
        return Err(Error::invalid_argument());
    }
    complete_merge_outcome(
        backend,
        manifest,
        tree_key,
        source,
        super::fixup::StepContext::standalone(retry),
    )
    .await
    .map(topology::FinalizeMergeOutcome::into_public)
}

async fn complete_merge_outcome<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: super::fixup::StepContext<'_, B>,
) -> Result<topology::FinalizeMergeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::MergeFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome =
                    topology::finalize_merge_with_parent(txn, tree_key, source, removal, None)
                        .await?;
                Ok(writes::StepControl::Commit(outcome))
            })
        },
    )
    .await
}

/// Performs the next bounded merge step for one partition, whatever durable
/// state it is rediscovered in (Demand-Driven Maintenance).
///
/// Any process may call this for any index it has open; the steps are
/// idempotent and every committed intermediate state is searchable, so a cold
/// intermediate state resumes exactly where it stopped. One call performs at
/// most one begin, one drain batch, or one completion. A partition with no
/// durable authority values has nothing to maintain: it either never existed
/// or its merge already completed, so the call is an idle no-op. A
/// `Splitting`, `ReceivingSplit`, or `DrainingSplit` partition belongs to the
/// split state machine ([`crate::maintenance::split::advance`]).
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
    // Nothing was ever persisted here, or a completed merge already removed
    // every value: nothing to advance.
    let Some(authority) = observed else {
        return Ok(Advance::Idle);
    };
    super::fixup::observe_state_age(authority.state, started_at_unix_millis);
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
    .map(|observed| observed.step)
}

/// Runs one merge step from a validated authority snapshot.
///
/// The shared Fixup dispatcher uses this entry point after its single
/// preflight read, reusing its snapshot for drain discovery. Direct drivers
/// retain [`advance`] as the complete read-and-dispatch operation.
pub(crate) async fn advance_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    started_at_unix_millis: u64,
    ctx: super::fixup::StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> Result<MergeObserved> {
    let header = authority.header;
    let state = authority.state;

    match state {
        PartitionTransition::Ready { .. } => {
            drop(authority);
            // Roots never merge; skipping them here keeps rediscovery of a
            // small tree's under-full root from committing an empty write
            // transaction on every pass.
            if partition == topology::root_partition()
                || header.entry_count() >= manifest.config().min_partition_entries(header.level())
            {
                return Ok(MergeObserved::simple(Advance::Idle));
            }
            match begin_merge_with_context(
                backend,
                manifest,
                tree_key,
                partition,
                started_at_unix_millis,
                ctx,
            )
            .await?
            {
                topology::MergeStart::Started | topology::MergeStart::AlreadyMerging => {
                    Ok(MergeObserved::simple(Advance::Began))
                }
                topology::MergeStart::NotEligible => Ok(MergeObserved::simple(Advance::Idle)),
                topology::MergeStart::NoReadyTarget => Ok(MergeObserved {
                    step: Advance::Idle,
                    followups: Vec::new(),
                    no_ready_target: true,
                }),
            }
        }
        PartitionTransition::Merging { .. } => {
            match drain_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                (DrainStep::Drained { moved, remaining }, mut followups) => {
                    if remaining == 0 {
                        match complete_merge_outcome(backend, manifest, tree_key, partition, ctx)
                            .await?
                        {
                            topology::FinalizeMergeOutcome::Finalized {
                                updated_parent: (parent, parent_header),
                            } => {
                                if maintenance_hints::is_actionable(
                                    manifest.config(),
                                    parent,
                                    parent_header,
                                ) {
                                    followups.push(parent);
                                }
                                Ok(MergeObserved {
                                    step: Advance::Completed,
                                    followups,
                                    no_ready_target: false,
                                })
                            }
                            topology::FinalizeMergeOutcome::AlreadyCompleted
                            | topology::FinalizeMergeOutcome::NotMerging => Ok(MergeObserved {
                                step: Advance::Completed,
                                followups,
                                no_ready_target: false,
                            }),
                            topology::FinalizeMergeOutcome::NotDrained => Ok(MergeObserved {
                                step: Advance::Drained { moved, remaining },
                                followups,
                                no_ready_target: false,
                            }),
                        }
                    } else {
                        Ok(MergeObserved {
                            step: Advance::Drained { moved, remaining },
                            followups,
                            no_ready_target: false,
                        })
                    }
                }
                (DrainStep::SourceAdvanced, followups) => Ok(MergeObserved {
                    step: Advance::Completed,
                    followups,
                    no_ready_target: false,
                }),
                (DrainStep::NotMerging, _) => Ok(MergeObserved::simple(Advance::Idle)),
                (DrainStep::NoReadyTarget, _) => Ok(MergeObserved {
                    step: Advance::Stalled,
                    followups: Vec::new(),
                    no_ready_target: true,
                }),
            }
        }
        _ => Ok(MergeObserved::simple(Advance::Idle)),
    }
}

/// Immutable candidate batch fixed by the read snapshot together with
/// preprocessed routing vectors so target reselection on retry never re-reads
/// `VectorRecord`s or re-runs FWHT.
enum MergeBatchKind {
    Leaf(Vec<Bytes>),
    Child(Vec<PartitionKey>),
}

struct MergeDrainPlan {
    kind: MergeBatchKind,
    level: u32,
    flat_routings: Vec<f32>,
}

enum ReselectOutcome {
    Targets(Vec<PartitionKey>),
    SourceAdvanced,
    NoReadyTarget,
}

/// The outcome of one drain attempt inside the attempt transaction.
enum Attempt {
    /// The attempt produced a final step outcome plus any actionable merge targets.
    Step(DrainStep, Vec<PartitionKey>),
    /// A chosen target left `Ready` between the read snapshot and this
    /// attempt; the route is discarded and target selection starts again.
    Reselect,
}

/// Runs one drain attempt inside the attempt transaction.
///
/// Warms source authority, distinct planned target metadata, and all candidate
/// entries/locations in one coalesced `warm_for_update` RTT so revalidation,
/// raw candidate checks, and relocation execute from `txn.read_cache` with
/// zero `VectorRecord` reads and zero FWHT.
async fn drain_attempt<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    plan: &MergeDrainPlan,
    planned_targets: &[PartitionKey],
) -> Result<Attempt> {
    let index = manifest.logical_index_id();
    let has_synopsis = manifest.has_synopsis();

    let mut distinct_targets = planned_targets.to_vec();
    distinct_targets.sort_unstable();
    distinct_targets.dedup();

    let target_keys = match &plan.kind {
        MergeBatchKind::Leaf(_) if has_synopsis => distinct_targets.len() * 2,
        _ => distinct_targets.len(),
    };
    let candidate_keys = match &plan.kind {
        MergeBatchKind::Leaf(ids) => ids.len() * 2,
        MergeBatchKind::Child(children) => children.len(),
    };
    let mut warm_keys = Vec::with_capacity(2 + target_keys + candidate_keys);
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
    for &target in &distinct_targets {
        warm_keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
        if matches!(plan.kind, MergeBatchKind::Leaf(_)) && has_synopsis {
            warm_keys.push(LogicalKey::Synopsis {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
        }
    }
    match &plan.kind {
        MergeBatchKind::Leaf(ids) => {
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
        MergeBatchKind::Child(children) => {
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

    // Revalidate the durable state before moving anything (served from cache).
    let Some((source_header, state)) =
        topology::authority_for_update(txn, index, tree_key, source).await?
    else {
        return Ok(Attempt::Step(DrainStep::SourceAdvanced, Vec::new()));
    };
    if !matches!(state, PartitionTransition::Merging { .. }) {
        // Merging never reverts to another persisted state and completion
        // removes both authority values, so a present non-Merging State
        // contradicts the persisted protocol.
        return Err(Error::new(ErrorKind::Corruption));
    }

    let level = source_header.level();
    let (moved, followups) = match &plan.kind {
        MergeBatchKind::Leaf(ids) => {
            let slots =
                topology::read_raw_leaf_drain_candidates(txn, tree_key, source, ids).await?;
            let mut moves = Vec::with_capacity(slots.len());
            let mut used_targets = Vec::with_capacity(slots.len());
            for ((record_id, &target), maybe_raw) in ids.iter().zip(planned_targets).zip(slots) {
                if let Some(raw_leaf_entry) = maybe_raw {
                    used_targets.push(target);
                    moves.push(topology::RawLeafDrainEntry {
                        record_id: record_id.clone(),
                        raw_leaf_entry,
                        target,
                    });
                }
            }
            if !revalidate_targets(txn, tree_key, level, &used_targets).await? {
                return Ok(Attempt::Reselect);
            }
            topology::relocate_raw_leaf_entries_with_followups(txn, tree_key, source, moves).await?
        }
        MergeBatchKind::Child(children) => {
            let entries =
                topology::read_child_drain_candidates(txn, tree_key, source, children).await?;
            let mut moves = Vec::with_capacity(entries.len());
            let mut used_targets = Vec::with_capacity(entries.len());
            for (maybe_entry, &target) in entries.into_iter().zip(planned_targets) {
                if let Some(entry) = maybe_entry {
                    used_targets.push(target);
                    moves.push((entry, target));
                }
            }
            if !revalidate_targets(txn, tree_key, level, &used_targets).await? {
                return Ok(Attempt::Reselect);
            }
            topology::relocate_child_entries_with_followups(
                txn,
                tree_key,
                source,
                moves,
                topology::Movement::Merge,
            )
            .await?
        }
    };
    let remaining = source_header
        .entry_count()
        .checked_sub(u32::try_from(moved).map_err(|_| Error::new(ErrorKind::Corruption))?)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    Ok(Attempt::Step(
        DrainStep::Drained { moved, remaining },
        followups,
    ))
}

/// Update-protects and revalidates every distinct chosen target inside the
/// attempt transaction (served from the warmed transaction-local cache).
///
/// A target must still be a `Ready` partition at the source's level: a target
/// that left `Ready` — or vanished through its own completed merge — between
/// the read snapshot and this attempt discards the route (`false`), and
/// target selection starts again inside the retry loop (ADR 0008). The
/// update-protected reads establish the commit-time conflict with any
/// concurrent target transition, so a target that changes only afterwards
/// aborts the commit and the whole step retries.
async fn revalidate_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    level: u32,
    used_targets: &[PartitionKey],
) -> Result<bool> {
    if used_targets.is_empty() {
        return Ok(true);
    }
    let index = txn.require_manifest()?.logical_index_id();
    let mut targets = used_targets.to_vec();
    targets.sort_unstable();
    targets.dedup();
    let keys: Vec<LogicalKey> = targets
        .iter()
        .map(|target| LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: *target,
        })
        .collect();
    for value in txn.batch_get_for_update(keys).await? {
        // A target whose own merge completed in between is simply gone.
        let Some(header) = expect_header(value)? else {
            return Ok(false);
        };
        if header.level() != level {
            return Err(Error::new(ErrorKind::Corruption));
        }
        if header.state() != PartitionState::Ready {
            return Ok(false);
        }
    }
    Ok(true)
}
