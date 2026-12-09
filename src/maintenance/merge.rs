//! Bounded merge driver combining 1-transaction atomic leaf merges with the
//! multi-transaction reselect-then-drain protocol (ADR 0008).
//!
//! Quiet undersized non-root `Ready` leaves (`level == 1`) attempt a
//! 1-transaction atomic merge — retiring empty leaves or relocating all entries
//! verbatim to snapshot-selected `Ready` targets, updating target Headers and
//! Synopses, removing the incoming `ChildEntry` with one parent `ChildDelta`,
//! and retiring the source in one write transaction whenever
//! `Header(source).cache_epoch()` is unchanged, all targets remain `Ready`, and
//! the mutation set fits the transaction admission budget. Concurrently mutated
//! leaves, leaves whose targets transition concurrently, over-budget leaves,
//! and all internal partitions (`level > 1`) fall back to the durable state
//! machine (`Ready → Merging →` completed, with entries moving to per-batch
//! reselected `Ready` targets and no target state changing at completion).
//!
//! Two-phase dynamic actual-byte batching, key warming, and `remaining == 0`
//! finalization chaining are shared with [`super::split`] via `super::drain`.

use std::collections::BTreeMap;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::{FixupKind, Operation};
#[cfg(feature = "test-support")]
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    IndexManifest, PartitionHeader, PartitionState, PartitionTransition, expect_header,
};
use crate::storage::{WriteLogicalTxn, topology};

use super::drain::{
    self, DrainBatch, DrainCostModel, DrainMode, DrainOutcome, FinalizeStep, TxnCharge,
    WarmCandidates, WarmTargets,
};
use super::fixup::{StepContext, StepOutcome, StepResult, StepStatus, parent_crossed_actionable};
use super::routing;
use super::training;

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
#[cfg(feature = "test-support")]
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

/// Runs [`topology::begin_merge`] as one bounded whole-retrying step.
#[cfg(feature = "test-support")]
pub async fn begin_merge<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::MergeStart> {
    begin_merge_txn(
        backend,
        manifest,
        tree_key,
        source,
        StepContext::standalone(retry),
    )
    .await
}

async fn start_merge_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    atomic_plan: Option<&topology::AtomicLeafMergePlan<'_>>,
) -> Result<topology::MergeOrBegin> {
    struct StartMergeStep<'a> {
        tree_key: &'a TreeKey,
        source: PartitionKey,
        atomic_plan: Option<&'a topology::AtomicLeafMergePlan<'a>>,
    }

    impl<'m, T: WriteTxn> writes::WriteStep<'m, T, topology::MergeOrBegin> for StartMergeStep<'_> {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (
            Self,
            WriteLogicalTxn<'m, T>,
            Result<writes::StepControl<topology::MergeOrBegin>>,
        ) {
            let outcome =
                topology::merge_or_begin(&mut txn, self.tree_key, self.source, self.atomic_plan)
                    .await
                    .map(|outcome| match outcome {
                        topology::MergeOrBegin::CompletedAtomic { .. }
                        | topology::MergeOrBegin::Begin(topology::MergeStart::Started) => {
                            writes::StepControl::Commit(outcome)
                        }
                        topology::MergeOrBegin::Begin(
                            topology::MergeStart::AlreadyMerging
                            | topology::MergeStart::NotEligible
                            | topology::MergeStart::NoReadyTarget,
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
        Operation::MergeFixup,
        StartMergeStep {
            tree_key,
            source,
            atomic_plan,
        },
    )
    .await
}

async fn begin_merge_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<topology::MergeStart> {
    match start_merge_txn(backend, manifest, tree_key, source, ctx, None).await? {
        topology::MergeOrBegin::Begin(start) => Ok(start),
        topology::MergeOrBegin::CompletedAtomic { .. } => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Plans a 1-transaction atomic merge of one undersized non-root `Ready` leaf
/// from the caller's validated read snapshot and executes [`start_merge_txn`],
/// falling back to `begin_merge` in the same transaction when the leaf changed
/// concurrently, a chosen target/witness left `Ready`, or the mutation set
/// exceeds the transaction admission budget.
async fn merge_leaf_start<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<topology::MergeOrBegin> {
    let reads::PartitionRead {
        mut txn,
        header: source_header,
    } = observed;
    let source_removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    let entry_count = source_header.entry_count();
    let snapshot_epoch = source_header.cache_epoch();

    if entry_count == 0 {
        let Some(witness) = topology::find_first_ready_peer_with_hint(
            &mut txn,
            manifest,
            tree_key,
            source,
            source_header,
        )
        .await?
        else {
            return Ok(topology::MergeOrBegin::Begin(
                topology::MergeStart::NoReadyTarget,
            ));
        };
        drop(txn);
        let plan = topology::AtomicLeafMergePlan {
            snapshot_epoch,
            kind: topology::AtomicLeafMergeKind::Empty { witness },
            source_removal,
        };
        return start_merge_txn(backend, manifest, tree_key, source, ctx, Some(&plan)).await;
    }

    // Skip scanning and routing a large undersized leaf when the mutation
    // count alone cannot fit this backend's admission budget.
    let min_mutations_per_entry = match source_removal {
        topology::SourceRemoval::TransactionalClear => 2_usize,
        topology::SourceRemoval::PointDeletes => 3_usize,
    };
    let min_mutations = (entry_count as usize)
        .saturating_mul(min_mutations_per_entry)
        .saturating_add(4);
    if min_mutations > backend.admission_budget().max_mutations {
        drop(txn);
        return start_merge_txn(backend, manifest, tree_key, source, ctx, None).await;
    }

    let (entries, flat_routings) = training::load_leaf_source(
        &mut txn,
        manifest,
        tree_key,
        source,
        source_header,
        ctx.cancel,
    )
    .await?;
    if entries.len() as u64 != u64::from(entry_count) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let dim = manifest.config().dimension();
    let kernel = manifest.vector_kernel()?;
    let routing_control = ctx.routing_execution();
    let slices: Vec<&[f32]> = flat_routings.chunks_exact(dim).collect();
    let Some(selected) = routing::select_merge_targets(
        &mut txn,
        manifest,
        kernel,
        tree_key,
        1,
        source,
        &slices,
        None,
        ctx.cache,
        routing_control.as_ref(),
    )
    .await?
    else {
        return Ok(topology::MergeOrBegin::Begin(
            topology::MergeStart::NoReadyTarget,
        ));
    };
    drop(txn);

    let targets: Vec<PartitionKey> = selected.into_iter().map(|t| t.partition).collect();
    let plan = topology::AtomicLeafMergePlan {
        snapshot_epoch,
        kind: topology::AtomicLeafMergeKind::NonEmpty {
            entries: &entries,
            targets: &targets,
        },
        source_removal,
    };
    start_merge_txn(backend, manifest, tree_key, source, ctx, Some(&plan)).await
}

/// Moves one bounded batch of source entries to reselected `Ready` targets.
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
        DrainOutcome::SourceAdvanced => Ok(DrainStep::SourceAdvanced),
        DrainOutcome::NotDraining => Ok(DrainStep::NotMerging),
        DrainOutcome::NoReadyTarget => Ok(DrainStep::NoReadyTarget),
    }
}

/// Fixes the drain batch and initial targets in the dispatch snapshot, cutting
/// the batch dynamically against actual scanned entry bytes and actual distinct
/// selected targets, and reselecting from a fresh short read snapshot outside
/// any write transaction if a chosen target leaves `Ready` or the attempt hits
/// a retryable abort.
async fn drain_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> Result<DrainOutcome> {
    let reads::PartitionRead {
        txn: mut read,
        header: source_header,
    } = observed;
    if !matches!(source_header.transition(), PartitionTransition::Merging) {
        return Ok(DrainOutcome::NotDraining);
    }
    let level = source_header.level();
    let Some(scanned) = drain::next_drain_batch(
        &mut read,
        manifest,
        tree_key,
        source,
        source_header,
        DrainMode::Merge,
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

    let dim = manifest.config().dimension();
    let kernel = manifest.vector_kernel()?;
    let routing_control = ctx.routing_execution();
    let (mut plan_kind, mut flat_routings) = match scanned.kind {
        DrainBatch::Leaf(ids) => {
            let flat = drain::load_leaf_routing_vectors(&mut read, manifest, &ids).await?;
            (MergeBatchKind::Leaf(ids), flat)
        }
        DrainBatch::Child {
            children,
            flat_centroids,
        } => (MergeBatchKind::Child(children), flat_centroids),
    };
    let mut entry_charges = scanned.entry_charges;
    let cost = scanned.cost;

    let mut targets = {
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
            return Ok(DrainOutcome::NoReadyTarget);
        };
        selected
            .into_iter()
            .map(|target| target.partition)
            .collect::<Vec<_>>()
    };
    drop(read);

    // Cut the batch dynamically against actual distinct selected targets so
    // Bloom/String merges with few targets keep large batches while dispersed
    // targets stay strictly within AdmissionBudget and MAX_TXN_AFFECTED_BYTES.
    let initial_cut = cost.cut_merge_prefix(&entry_charges, &targets)?;
    if initial_cut < targets.len() {
        targets.truncate(initial_cut);
        entry_charges.truncate(initial_cut);
        flat_routings.truncate(initial_cut * dim);
        match &mut plan_kind {
            MergeBatchKind::Leaf(ids) => ids.truncate(initial_cut),
            MergeBatchKind::Child(children) => children.truncate(initial_cut),
        }
    }

    let plan = MergeDrainPlan {
        kind: plan_kind,
        level,
        flat_routings,
        cost,
        entry_charges,
    };
    let mut failures = 0_u32;
    let mut control = writes::WriteControl::Background(ctx.cancel);
    loop {
        struct DrainMergeStep<'a> {
            manifest: &'a IndexManifest,
            tree_key: &'a TreeKey,
            source: PartitionKey,
            plan: &'a MergeDrainPlan,
            targets: &'a [PartitionKey],
        }

        impl<'m, T: WriteTxn> writes::WriteStep<'m, T, DrainOutcome> for DrainMergeStep<'_> {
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
                    self.targets,
                )
                .await
                .map(|attempt| match attempt {
                    Attempt::Done(outcome) => writes::StepControl::Commit(outcome),
                    Attempt::Reselect => writes::StepControl::Retry,
                });
                (self, txn, outcome)
            }
        }

        let attempt = writes::run_write_attempt(
            backend,
            &mut control,
            manifest,
            Operation::MergeFixup,
            DrainMergeStep {
                manifest,
                tree_key,
                source,
                plan: &plan,
                targets: &targets,
            },
        )
        .await?;
        match attempt {
            writes::AttemptOutcome::Done(outcome) => return Ok(outcome),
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
                        if !matches!(fresh_read.header.transition(), PartitionTransition::Merging) {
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
                        let mut next: Vec<PartitionKey> =
                            selected.into_iter().map(|t| t.partition).collect();
                        let cut = plan.cost.cut_merge_prefix(&plan.entry_charges, &next)?;
                        next.truncate(cut);
                        Ok(ReselectOutcome::Targets(next))
                    }
                    .await;
                    match reselected {
                        Ok(ReselectOutcome::Targets(next)) => break next,
                        Ok(ReselectOutcome::SourceAdvanced) => {
                            return Ok(DrainOutcome::SourceAdvanced);
                        }
                        Ok(ReselectOutcome::NoReadyTarget) => {
                            return Ok(DrainOutcome::NoReadyTarget);
                        }
                        Err(error) if error.kind() == ErrorKind::RetryableAbort => continue,
                        Err(error) => return Err(error),
                    }
                };
            }
        }
    }
}

/// Runs [`topology::finalize_merge`] as one bounded whole-retrying step,
/// clearing the source prefix transactionally when the backend supports it
/// and with bounded point deletes otherwise.
#[cfg(feature = "test-support")]
pub async fn complete_merge<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    retry: &RetryPolicy,
) -> Result<topology::FinalizeMergeOutcome> {
    complete_merge_txn(
        backend,
        manifest,
        tree_key,
        source,
        StepContext::standalone(retry),
    )
    .await
}

async fn complete_merge_txn<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<topology::FinalizeMergeOutcome> {
    let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
    struct CompleteMergeStep<'a> {
        tree_key: &'a TreeKey,
        source: PartitionKey,
        removal: topology::SourceRemoval,
    }

    impl<'m, T: WriteTxn> writes::WriteStep<'m, T, topology::FinalizeMergeOutcome>
        for CompleteMergeStep<'_>
    {
        async fn execute(
            self,
            mut txn: WriteLogicalTxn<'m, T>,
        ) -> (
            Self,
            WriteLogicalTxn<'m, T>,
            Result<writes::StepControl<topology::FinalizeMergeOutcome>>,
        ) {
            let outcome =
                topology::finalize_merge(&mut txn, self.tree_key, self.source, self.removal)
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
        Operation::MergeFixup,
        CompleteMergeStep {
            tree_key,
            source,
            removal,
        },
    )
    .await
}

/// Performs the next bounded merge step for one partition, whatever durable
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
            if partition == PartitionKey::ROOT
                || header.entry_count() >= manifest.config().min_partition_entries(header.level())
            {
                return Ok(Advance::Idle);
            }
            let started = if header.level() == 1 {
                merge_leaf_start(backend, manifest, tree_key, partition, ctx, authority).await?
            } else {
                drop(authority);
                topology::MergeOrBegin::Begin(
                    begin_merge_txn(backend, manifest, tree_key, partition, ctx).await?,
                )
            };
            Ok(match started {
                topology::MergeOrBegin::CompletedAtomic { .. } => Advance::Completed,
                topology::MergeOrBegin::Begin(
                    topology::MergeStart::Started | topology::MergeStart::AlreadyMerging,
                ) => Advance::Began,
                topology::MergeOrBegin::Begin(
                    topology::MergeStart::NotEligible | topology::MergeStart::NoReadyTarget,
                ) => Advance::Idle,
            })
        }
        PartitionTransition::Merging => {
            match drain_observed(backend, manifest, tree_key, partition, ctx, authority).await? {
                DrainOutcome::Drained {
                    moved,
                    remaining: 0,
                    ..
                } => match complete_merge_txn(backend, manifest, tree_key, partition, ctx).await? {
                    topology::FinalizeMergeOutcome::Finalized { .. }
                    | topology::FinalizeMergeOutcome::AlreadyCompleted
                    | topology::FinalizeMergeOutcome::NotMerging => Ok(Advance::Completed),
                    topology::FinalizeMergeOutcome::NotDrained => Ok(Advance::Drained {
                        moved,
                        remaining: 0,
                    }),
                },
                DrainOutcome::Drained {
                    moved, remaining, ..
                } => Ok(Advance::Drained { moved, remaining }),
                DrainOutcome::SourceAdvanced => Ok(Advance::Completed),
                DrainOutcome::NotDraining => Ok(Advance::Idle),
                DrainOutcome::NoReadyTarget => Ok(Advance::Stalled),
            }
        }
        _ => Ok(Advance::Idle),
    }
}

/// Runs one merge step from a validated authority snapshot.
///
/// The shared Fixup dispatcher uses this entry point after its single
/// preflight read, reusing its snapshot for drain discovery.
pub(crate) async fn advance_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> StepResult {
    let header = authority.header;
    match header.transition() {
        PartitionTransition::Ready => {
            // Roots never merge; skipping them here keeps rediscovery of a
            // small tree's under-full root from committing an empty write
            // transaction on every pass.
            if partition == PartitionKey::ROOT
                || header.entry_count() >= manifest.config().min_partition_entries(header.level())
            {
                return Ok(StepOutcome {
                    kind: FixupKind::Merge,
                    status: StepStatus::Idle {
                        wait_for_completion: false,
                    },
                    followups: Vec::new(),
                });
            }
            let started = if header.level() == 1 {
                merge_leaf_start(backend, manifest, tree_key, partition, ctx, authority).await?
            } else {
                drop(authority);
                topology::MergeOrBegin::Begin(
                    begin_merge_txn(backend, manifest, tree_key, partition, ctx).await?,
                )
            };
            Ok(match started {
                topology::MergeOrBegin::CompletedAtomic {
                    updated_parent: (parent, parent_before, parent_after),
                    mut target_followups,
                } => {
                    let config = manifest.config();
                    if parent_crossed_actionable(config, parent, parent_before, parent_after)
                        || (parent_after.entry_count()
                            < config.min_partition_entries(parent_after.level())
                            && maintenance_hints::is_actionable(config, parent, parent_after))
                    {
                        target_followups.push(parent);
                    }
                    StepOutcome {
                        kind: FixupKind::Merge,
                        status: StepStatus::TopologyCompleted {
                            drained_entries: None,
                        },
                        followups: target_followups,
                    }
                }
                topology::MergeOrBegin::Begin(start) => {
                    let status = match start {
                        topology::MergeStart::Started | topology::MergeStart::AlreadyMerging => {
                            StepStatus::Began
                        }
                        topology::MergeStart::NotEligible => StepStatus::Idle {
                            wait_for_completion: false,
                        },
                        topology::MergeStart::NoReadyTarget => StepStatus::Idle {
                            wait_for_completion: true,
                        },
                    };
                    StepOutcome {
                        kind: FixupKind::Merge,
                        status,
                        followups: Vec::new(),
                    }
                }
            })
        }
        PartitionTransition::Merging => {
            let drain =
                drain_observed(backend, manifest, tree_key, partition, ctx, authority).await?;
            drain::finish_drain_step(FixupKind::Merge, drain, Vec::new, || async {
                match complete_merge_txn(backend, manifest, tree_key, partition, ctx).await? {
                    topology::FinalizeMergeOutcome::Finalized {
                        updated_parent: (parent, parent_header),
                    } => {
                        let followups = if maintenance_hints::is_actionable(
                            manifest.config(),
                            parent,
                            parent_header,
                        ) {
                            vec![parent]
                        } else {
                            Vec::new()
                        };
                        Ok(FinalizeStep::Completed(followups))
                    }
                    topology::FinalizeMergeOutcome::AlreadyCompleted
                    | topology::FinalizeMergeOutcome::NotMerging => {
                        Ok(FinalizeStep::Completed(Vec::new()))
                    }
                    topology::FinalizeMergeOutcome::NotDrained => Ok(FinalizeStep::NotDrained),
                }
            })
            .await
        }
        _ => Ok(StepOutcome {
            kind: FixupKind::Merge,
            status: StepStatus::Idle {
                wait_for_completion: false,
            },
            followups: Vec::new(),
        }),
    }
}

/// Immutable candidate batch fixed by the read snapshot together with
/// preprocessed routing vectors and per-entry charges so target reselection on
/// retry never re-reads `VectorRecord`s or re-runs FWHT.
enum MergeBatchKind {
    Leaf(Vec<Bytes>),
    Child(Vec<PartitionKey>),
}

struct MergeDrainPlan {
    kind: MergeBatchKind,
    level: u32,
    flat_routings: Vec<f32>,
    cost: DrainCostModel,
    entry_charges: Vec<TxnCharge>,
}

enum ReselectOutcome {
    Targets(Vec<PartitionKey>),
    SourceAdvanced,
    NoReadyTarget,
}

/// The outcome of one drain attempt inside the attempt transaction.
enum Attempt {
    /// The attempt produced a final drain outcome.
    Done(DrainOutcome),
    /// A chosen target left `Ready` between the read snapshot and this
    /// attempt; the route is discarded and target selection starts again.
    Reselect,
}

/// Runs one drain attempt inside the attempt transaction.
///
/// Warms source authority, distinct planned target metadata, and the active
/// candidate prefix (`planned_targets.len()`) in one coalesced
/// `warm_for_update` RTT so revalidation, candidate checks, and relocation
/// execute from `txn.read_cache` with zero `VectorRecord` reads, zero FWHT,
/// and zero redundant header re-decoding.
async fn drain_attempt<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    plan: &MergeDrainPlan,
    planned_targets: &[PartitionKey],
) -> Result<Attempt> {
    let index = manifest.logical_index_id();
    let active_len = planned_targets.len();

    let mut distinct_targets = planned_targets.to_vec();
    distinct_targets.sort_unstable();
    distinct_targets.dedup();

    match &plan.kind {
        MergeBatchKind::Leaf(ids) => {
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_key,
                source,
                WarmTargets::Primary(&distinct_targets),
                WarmCandidates::Leaf(&ids[..active_len]),
            )
            .await?;
        }
        MergeBatchKind::Child(children) => {
            drain::warm_drain_keys(
                txn,
                manifest,
                tree_key,
                source,
                WarmTargets::Primary(&distinct_targets),
                WarmCandidates::Child(&children[..active_len]),
            )
            .await?;
        }
    }

    // Revalidate the durable state before moving anything (served from cache).
    let Some(source_header) = topology::header_for_update(txn, index, tree_key, source).await?
    else {
        return Ok(Attempt::Done(DrainOutcome::SourceAdvanced));
    };
    if !matches!(source_header.transition(), PartitionTransition::Merging) {
        // Merging never reverts to another persisted state and completion
        // removes the Header, so a present non-Merging Header contradicts the
        // persisted protocol.
        return Err(Error::new(ErrorKind::Corruption));
    }

    let level = source_header.level();
    let (moved, followups) = match &plan.kind {
        MergeBatchKind::Leaf(ids) => {
            let ids = &ids[..active_len];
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
            let Some(locked_targets) =
                revalidate_targets(txn, tree_key, level, &used_targets).await?
            else {
                return Ok(Attempt::Reselect);
            };
            topology::relocate_raw_leaf_entries(
                txn,
                tree_key,
                source,
                source_header,
                topology::LockedLeafTargets::Merge(locked_targets),
                moves,
            )
            .await?
        }
        MergeBatchKind::Child(children) => {
            let children = &children[..active_len];
            let entries =
                topology::read_child_drain_candidates(txn, tree_key, source, children).await?;
            let mut moves = Vec::with_capacity(entries.len());
            let mut used_targets = Vec::with_capacity(entries.len());
            for ((&child, maybe_entry), &target) in
                children.iter().zip(entries).zip(planned_targets)
            {
                if let Some(entry) = maybe_entry {
                    used_targets.push(target);
                    moves.push((child, entry, target));
                }
            }
            let Some(locked_targets) =
                revalidate_targets(txn, tree_key, level, &used_targets).await?
            else {
                return Ok(Attempt::Reselect);
            };
            topology::relocate_child_entries(
                txn,
                tree_key,
                source,
                source_header,
                topology::LockedChildTargets::Merge(locked_targets),
                moves,
            )
            .await?
        }
    };
    let remaining = drain::checked_remaining(source_header.entry_count(), moved)?;
    Ok(Attempt::Done(DrainOutcome::Drained {
        moved,
        remaining,
        committed_txn: true,
        followups,
    }))
}

/// Update-protects and revalidates every distinct chosen target inside the
/// attempt transaction (served from the warmed transaction-local cache),
/// returning their locked Headers directly for relocation.
///
/// A target must still be a `Ready` partition at the source's level: a target
/// that left `Ready` — or vanished through its own completed merge — between
/// the read snapshot and this attempt discards the route (`Ok(None)`), and
/// target selection starts again inside the retry loop (ADR 0008).
async fn revalidate_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    level: u32,
    used_targets: &[PartitionKey],
) -> Result<Option<BTreeMap<PartitionKey, PartitionHeader>>> {
    if used_targets.is_empty() {
        return Ok(Some(BTreeMap::new()));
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
    let mut locked = BTreeMap::new();
    for (target, value) in targets
        .into_iter()
        .zip(txn.batch_get_for_update(keys).await?)
    {
        // A target whose own merge completed in between is simply gone.
        let Some(header) = expect_header(value)? else {
            return Ok(None);
        };
        if header.level() != level {
            return Err(Error::new(ErrorKind::Corruption));
        }
        if header.state() != PartitionState::Ready {
            return Ok(None);
        }
        locked.insert(target, header);
    }
    Ok(Some(locked))
}
