//! Single-transaction atomic merge and single-child root collapse driver (ADR 0008).
//!
//! Every merge executes in one atomic write transaction (`Ready -> retired`):
//! - Undersized non-root `Ready` leaves (`level == 1`) and internal partitions
//!   (`level > 1`) read their snapshot entries, select current `Ready` same-level
//!   peers via bounded O(log N) cached descent, move every entry, remove the
//!   incoming `ChildEntry` with one parent `ChildDelta`, and range-clear the
//!   retired source prefix in one transaction.
//! - Internal (`level > 1`) roots reduced to a single child collapse atomically
//!   onto that child (`TreeManifest.root = child`, retiring the old root),
//!   preventing permanent single-child stalls on shrinking trees.
//! - Under concurrent churn (`EpochChanged` on hot underfull leaves or exhausted
//!   target/parent retries), the driver returns [`StepStatus::Contended`] so the
//!   Runtime applies a per-partition exponential cooldown instead of spinning
//!   workers or triggering index-wide error backoff. On retry of a contended
//!   internal merge, child routing collapses onto a single nearest `Ready` peer
//!   to narrow target `Header` locks to one partition.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::observe::labels::Operation;
#[cfg(feature = "test-support")]
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::search::numeric::{add_to_centroid_sum, finish_centroid_mean_raw};
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::maintenance_hints;
use crate::storage::topology::TargetUse;
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionHeader, PartitionTransition, ValueCodec, expect_child_entry,
};
use crate::storage::{LogicalRange, ReadLogicalTxn, topology};

use super::fixup::{StepContext, StepOutcome, StepResult, StepStatus};
use super::routing;
use super::training;

/// Maximum fresh snapshot re-plans a leaf merge performs on `EpochChanged`
/// before returning `StepStatus::Contended` for per-partition cooldown.
const MAX_LEAF_EPOCH_RETRIES: u32 = 1;

/// Scan page bounds for loading an undersized internal merge source (`< min_internal`).
const INTERNAL_MERGE_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 1_024,
    byte_limit: 1_048_576,
};

/// What one [`advance`] pass did.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Advance {
    /// Nothing to do: the partition is not merge- or collapse-eligible.
    Idle,
    /// No legal same-level `Ready` target exists; nothing was committed.
    Stalled,
    /// Concurrent epoch or target contention deferred the atomic merge.
    Contended,
    /// The atomic merge or single-child root collapse committed.
    Completed,
}

/// The status of a step that completed an atomic merge or root collapse.
const MERGED: StepStatus = StepStatus::TopologyCompleted { split: None };

/// Performs one bounded merge or single-child root collapse step for
/// `partition` through the same driver as the Fixup dispatcher.
#[cfg(feature = "test-support")]
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    retry: &RetryPolicy,
) -> Result<Advance> {
    let Some(authority) = reads::open_authority_read(backend, manifest, tree_id, partition).await?
    else {
        return Ok(Advance::Idle);
    };
    let step = advance_observed(
        backend,
        manifest,
        tree_id,
        partition,
        StepContext::standalone(retry),
        authority,
    )
    .await?;
    Ok(match step.status {
        StepStatus::Idle | StepStatus::Exposed { .. } | StepStatus::Drained { .. } => Advance::Idle,
        StepStatus::Stalled => Advance::Stalled,
        StepStatus::Contended => Advance::Contended,
        StepStatus::TopologyCompleted { .. } => Advance::Completed,
    })
}

/// Runs one atomic merge or single-child root collapse step from a validated
/// authority snapshot.
pub(crate) async fn advance_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> StepResult {
    let header = authority.header;
    if header.transition() != PartitionTransition::Ready {
        return Ok(StepOutcome::status(StepStatus::Idle));
    }
    if header.is_root() {
        if header.level() > 1 && header.entry_count() == 1 {
            drop(authority);
            return collapse_root_step(backend, manifest, tree_id, partition, ctx).await;
        }
        return Ok(StepOutcome::status(StepStatus::Idle));
    }
    if header.entry_count() >= manifest.config().min_partition_entries(header.level()) {
        return Ok(StepOutcome::status(StepStatus::Idle));
    }
    if header.level() == 1 {
        merge_leaf_step(backend, manifest, tree_id, partition, ctx, authority).await
    } else {
        merge_internal_step(backend, manifest, tree_id, partition, ctx, authority).await
    }
}

/// Collapses a single-child internal (`level > 1`) root onto its sole `Ready`
/// child in one atomic write transaction, updating `RootHintCache` post-commit.
async fn collapse_root_step<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    root: PartitionKey,
    ctx: StepContext<'_, B>,
) -> StepResult {
    let outcome = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel()),
        manifest,
        ctx.retry,
        Operation::MergeFixup,
        |txn| {
            writes::boxed_step(async move {
                let outcome = topology::collapse_root(txn, tree_id, root).await?;
                Ok(match outcome {
                    topology::CollapseRootOutcome::Collapsed { .. } => {
                        writes::StepControl::Commit(outcome)
                    }
                    topology::CollapseRootOutcome::NotEligible => {
                        writes::StepControl::Noop(outcome)
                    }
                })
            })
        },
    )
    .await;
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) if error.kind() == ErrorKind::ContentionExhausted => {
            return Ok(StepOutcome::status(StepStatus::Contended));
        }
        Err(error) => return Err(error),
    };
    match outcome {
        topology::CollapseRootOutcome::Collapsed {
            new_root,
            new_root_header,
            tree_key,
        } => {
            if let Some(runtime) = ctx.runtime {
                runtime.note_tree_root(manifest.logical_index_id(), &tree_key, tree_id, new_root);
            }
            let followups = if maintenance_hints::is_actionable(manifest.config(), new_root_header)
            {
                vec![new_root]
            } else {
                Vec::new()
            };
            Ok(StepOutcome {
                status: MERGED,
                followups,
            })
        }
        topology::CollapseRootOutcome::NotEligible => Ok(StepOutcome::status(StepStatus::Idle)),
    }
}

/// Plans and executes a 1-transaction atomic merge for an undersized non-root
/// `Ready` leaf (`level == 1`).
async fn merge_leaf_step<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> StepResult {
    let mut plan = match plan_leaf_merge(manifest, tree_id, source, ctx, observed).await? {
        PlanOutcome::Ready(plan) => plan,
        PlanOutcome::Idle => return Ok(StepOutcome::status(StepStatus::Idle)),
        PlanOutcome::Stalled => return Ok(StepOutcome::status(StepStatus::Stalled)),
    };

    let mut failures = 0_u32;
    let mut epoch_retries = 0_u32;
    let mut control = writes::WriteControl::Background(ctx.cancel());
    let dim = manifest.config().dimension();

    loop {
        let moves: Vec<topology::RawLeafDrainEntry<'_>> = plan
            .entries
            .iter()
            .zip(&plan.targets)
            .zip(plan.flat_routings.chunks_exact(dim))
            .map(
                |(((record_id, raw_leaf_entry), &target), routing)| topology::RawLeafDrainEntry {
                    record_id: record_id.clone(),
                    raw_leaf_entry: raw_leaf_entry.clone(),
                    target,
                    routing,
                },
            )
            .collect();
        let atomic_plan = topology::AtomicMergePlan::Leaf {
            snapshot_epoch: plan.header.cache_epoch(),
            moves: &moves,
        };
        let source_header = plan.header;
        let attempt = writes::run_write_attempt(
            backend,
            &mut control,
            manifest,
            Operation::MergeFixup,
            |txn| {
                writes::boxed_step(async move {
                    let parent_candidates = routing::stale_leaf_parent_candidates(
                        txn,
                        manifest,
                        tree_id,
                        source,
                        source_header,
                        ctx.cache(),
                        ctx.cancel(),
                    )
                    .await?;
                    let outcome = topology::atomic_merge(
                        txn,
                        tree_id,
                        source,
                        atomic_plan,
                        &parent_candidates,
                    )
                    .await?;
                    Ok(match outcome {
                        topology::AtomicMergeOutcome::Completed { .. } => {
                            writes::StepControl::Commit(outcome)
                        }
                        topology::AtomicMergeOutcome::NotEligible
                        | topology::AtomicMergeOutcome::EpochChanged
                        | topology::AtomicMergeOutcome::TargetChanged
                        | topology::AtomicMergeOutcome::NoReadyTarget => {
                            writes::StepControl::Noop(outcome)
                        }
                    })
                })
            },
        )
        .await?;

        match attempt {
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::Completed {
                updated_parent,
                target_followups,
            }) => {
                return Ok(StepOutcome {
                    status: MERGED,
                    followups: merge_followups(manifest, updated_parent, target_followups),
                });
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NotEligible) => {
                return Ok(StepOutcome::status(StepStatus::Idle));
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NoReadyTarget) => {
                return Ok(StepOutcome::status(StepStatus::Stalled));
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::EpochChanged) => {
                if epoch_retries >= MAX_LEAF_EPOCH_RETRIES {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                epoch_retries += 1;
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                let Some(fresh) =
                    reads::open_authority_read(backend, manifest, tree_id, source).await?
                else {
                    return Ok(StepOutcome::status(StepStatus::Idle));
                };
                match plan_leaf_merge(manifest, tree_id, source, ctx, fresh).await? {
                    PlanOutcome::Ready(next) => plan = next,
                    PlanOutcome::Idle => return Ok(StepOutcome::status(StepStatus::Idle)),
                    PlanOutcome::Stalled => return Ok(StepOutcome::status(StepStatus::Stalled)),
                }
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::TargetChanged) => {
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                let Some(mut fresh) =
                    reads::open_authority_read(backend, manifest, tree_id, source).await?
                else {
                    return Ok(StepOutcome::status(StepStatus::Idle));
                };
                if !is_merge_eligible(manifest, fresh.header) {
                    return Ok(StepOutcome::status(StepStatus::Idle));
                }
                if fresh.header.cache_epoch() == plan.header.cache_epoch() {
                    if plan.entries.is_empty() {
                        continue;
                    }
                    let slices: Vec<&[f32]> = plan.flat_routings.chunks_exact(dim).collect();
                    let Some(selected) = routing::select_merge_targets(
                        &mut fresh.txn,
                        manifest,
                        manifest.vector_kernel()?,
                        tree_id,
                        None,
                        1,
                        source,
                        &slices,
                        TargetUse::Merge,
                        ctx.cache(),
                        ctx.cancel(),
                    )
                    .await?
                    else {
                        return Ok(StepOutcome::status(StepStatus::Stalled));
                    };
                    plan.targets = selected.into_iter().map(|t| t.partition).collect();
                } else {
                    if epoch_retries >= MAX_LEAF_EPOCH_RETRIES {
                        return Ok(StepOutcome::status(StepStatus::Contended));
                    }
                    epoch_retries += 1;
                    match plan_leaf_merge(manifest, tree_id, source, ctx, fresh).await? {
                        PlanOutcome::Ready(next) => plan = next,
                        PlanOutcome::Idle => return Ok(StepOutcome::status(StepStatus::Idle)),
                        PlanOutcome::Stalled => {
                            return Ok(StepOutcome::status(StepStatus::Stalled));
                        }
                    }
                }
            }
            writes::AttemptOutcome::Retry => {
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
            }
        }
    }
}

/// Plans and executes a 1-transaction atomic merge for an undersized non-root
/// `Ready` internal partition (`level > 1`).
///
/// Attempt 0 routes each child independently to its nearest `Ready` peer. On
/// any conflict or target change, subsequent attempts collapse routing onto the
/// single nearest `Ready` peer of the source's mean centroid to narrow target
/// `Header` locks to one partition.
async fn merge_internal_step<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> StepResult {
    let mut plan =
        match plan_internal_merge(manifest, tree_id, source, ctx, observed, false).await? {
            PlanOutcome::Ready(plan) => plan,
            PlanOutcome::Idle => return Ok(StepOutcome::status(StepStatus::Idle)),
            PlanOutcome::Stalled => return Ok(StepOutcome::status(StepStatus::Stalled)),
        };

    let mut failures = 0_u32;
    let mut control = writes::WriteControl::Background(ctx.cancel());
    loop {
        let atomic_plan = topology::AtomicMergePlan::Internal {
            snapshot_epoch: plan.header.cache_epoch(),
            moves: &plan.moves,
        };
        let attempt = writes::run_write_attempt(
            backend,
            &mut control,
            manifest,
            Operation::MergeFixup,
            |txn| {
                writes::boxed_step(async move {
                    let outcome =
                        topology::atomic_merge(txn, tree_id, source, atomic_plan, &[]).await?;
                    Ok(match outcome {
                        topology::AtomicMergeOutcome::Completed { .. } => {
                            writes::StepControl::Commit(outcome)
                        }
                        topology::AtomicMergeOutcome::NotEligible
                        | topology::AtomicMergeOutcome::EpochChanged
                        | topology::AtomicMergeOutcome::TargetChanged
                        | topology::AtomicMergeOutcome::NoReadyTarget => {
                            writes::StepControl::Noop(outcome)
                        }
                    })
                })
            },
        )
        .await?;

        match attempt {
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::Completed {
                updated_parent,
                target_followups,
            }) => {
                return Ok(StepOutcome {
                    status: MERGED,
                    followups: merge_followups(manifest, updated_parent, target_followups),
                });
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NotEligible) => {
                return Ok(StepOutcome::status(StepStatus::Idle));
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NoReadyTarget) => {
                return Ok(StepOutcome::status(StepStatus::Stalled));
            }
            writes::AttemptOutcome::Done(
                topology::AtomicMergeOutcome::EpochChanged
                | topology::AtomicMergeOutcome::TargetChanged,
            )
            | writes::AttemptOutcome::Retry => {
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                let Some(fresh) =
                    reads::open_authority_read(backend, manifest, tree_id, source).await?
                else {
                    return Ok(StepOutcome::status(StepStatus::Idle));
                };
                // Collapse to one nearest Ready peer on retry so concurrent
                // leaf splits under multiple targets cannot starve the merge.
                match plan_internal_merge(manifest, tree_id, source, ctx, fresh, true).await? {
                    PlanOutcome::Ready(next) => plan = next,
                    PlanOutcome::Idle => return Ok(StepOutcome::status(StepStatus::Idle)),
                    PlanOutcome::Stalled => return Ok(StepOutcome::status(StepStatus::Stalled)),
                }
            }
        }
    }
}

enum PlanOutcome<T> {
    Ready(T),
    Idle,
    Stalled,
}

struct LeafMergePlan {
    header: PartitionHeader,
    entries: Vec<(Bytes, Bytes)>,
    flat_routings: Vec<f32>,
    targets: Vec<PartitionKey>,
}

struct InternalMergePlan {
    header: PartitionHeader,
    moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
}

fn is_merge_eligible(manifest: &IndexManifest, header: PartitionHeader) -> bool {
    header.transition() == PartitionTransition::Ready
        && !header.is_root()
        && header.entry_count() < manifest.config().min_partition_entries(header.level())
}

async fn plan_leaf_merge<B: Backend>(
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<PlanOutcome<LeafMergePlan>> {
    let reads::PartitionRead {
        mut txn,
        header: source_header,
    } = observed;
    if !is_merge_eligible(manifest, source_header) || source_header.level() != 1 {
        return Ok(PlanOutcome::Idle);
    }
    let dim = manifest.config().dimension();
    let (mut entries, mut flat_routings, mut targets) = (Vec::new(), Vec::new(), Vec::new());
    if source_header.entry_count() > 0 {
        (entries, flat_routings) = training::load_leaf_source(
            &mut txn,
            manifest,
            tree_id,
            source,
            source_header,
            ctx.cancel(),
        )
        .await?;
        let slices: Vec<&[f32]> = flat_routings.chunks_exact(dim).collect();
        let Some(selected) = routing::select_merge_targets(
            &mut txn,
            manifest,
            manifest.vector_kernel()?,
            tree_id,
            None,
            1,
            source,
            &slices,
            TargetUse::Merge,
            ctx.cache(),
            ctx.cancel(),
        )
        .await?
        else {
            return Ok(PlanOutcome::Stalled);
        };
        targets = selected.into_iter().map(|t| t.partition).collect();
    }
    drop(txn);
    Ok(PlanOutcome::Ready(LeafMergePlan {
        header: source_header,
        entries,
        flat_routings,
        targets,
    }))
}

async fn plan_internal_merge<B: Backend>(
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
    single_target: bool,
) -> Result<PlanOutcome<InternalMergePlan>> {
    let reads::PartitionRead {
        mut txn,
        header: source_header,
    } = observed;
    if !is_merge_eligible(manifest, source_header) || source_header.level() <= 1 {
        return Ok(PlanOutcome::Idle);
    }
    let mut moves = Vec::new();
    if source_header.entry_count() > 0 {
        let (children, flat_centroids) =
            load_internal_source(&mut txn, manifest, tree_id, source, source_header).await?;
        let dim = manifest.config().dimension();
        let kernel = manifest.vector_kernel()?;
        let targets: Vec<PartitionKey> = if single_target && children.len() > 1 {
            let mut sums = vec![0.0_f64; dim];
            for centroid in flat_centroids.chunks_exact(dim) {
                add_to_centroid_sum(&mut sums, centroid);
            }
            let mean = finish_centroid_mean_raw(&sums, children.len())?;
            let Some(selected) = routing::select_merge_targets(
                &mut txn,
                manifest,
                kernel,
                tree_id,
                None,
                source_header.level(),
                source,
                &[mean.as_ref()],
                TargetUse::Merge,
                ctx.cache(),
                ctx.cancel(),
            )
            .await?
            else {
                return Ok(PlanOutcome::Stalled);
            };
            vec![selected[0].partition; children.len()]
        } else {
            let slices: Vec<&[f32]> = flat_centroids.chunks_exact(dim).collect();
            let Some(selected) = routing::select_merge_targets(
                &mut txn,
                manifest,
                kernel,
                tree_id,
                None,
                source_header.level(),
                source,
                &slices,
                TargetUse::Merge,
                ctx.cache(),
                ctx.cancel(),
            )
            .await?
            else {
                return Ok(PlanOutcome::Stalled);
            };
            selected.into_iter().map(|t| t.partition).collect()
        };
        moves = children
            .into_iter()
            .zip(targets)
            .map(|((child, entry), target)| (child, entry, target))
            .collect();
    }
    drop(txn);
    Ok(PlanOutcome::Ready(InternalMergePlan {
        header: source_header,
        moves,
    }))
}

/// Loads all validated `(child, ChildEntry)` pairs and row-major dequantized
/// centroids of an undersized internal merge source (`< min_internal`).
async fn load_internal_source<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
) -> Result<(Vec<(PartitionKey, ChildEntry)>, Vec<f32>)> {
    let index = manifest.logical_index_id();
    let expected = header.entry_count() as usize;
    let dim = manifest.config().dimension();
    let range = LogicalRange::child_entries(manifest, tree_id, source)?;
    let prefix = range.prefix();
    let codec = ValueCodec::for_index(manifest);
    let mut children = Vec::with_capacity(expected);
    let mut flat_centroids = Vec::with_capacity(expected.saturating_mul(dim));
    let mut cursor = None;
    loop {
        let (items, next_cursor) = txn
            .scan_raw_validated(&range, cursor.as_ref(), INTERNAL_MERGE_SCAN_LIMITS)
            .await?;
        for (raw_key, raw_value) in items {
            let suffix = raw_key
                .strip_prefix(prefix)
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let bytes: [u8; 8] = suffix
                .try_into()
                .map_err(|_| Error::new(ErrorKind::Corruption))?;
            let child = PartitionKey::new(u64::from_be_bytes(bytes))
                .map_err(|_| Error::new(ErrorKind::Corruption))?;
            let key = crate::storage::keys::LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: source,
                child,
            };
            let entry = expect_child_entry(Some(codec.decode(&key, raw_value)?))?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            entry
                .model()
                .code()
                .code_ref()
                .dequantize_into(&mut flat_centroids);
            children.push((child, entry));
        }
        if next_cursor.is_none() {
            break;
        }
        cursor = next_cursor;
    }
    if children.len() != expected {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok((children, flat_centroids))
}

/// Waits one conflict-retry backoff interval, converting retry exhaustion into
/// `Ok(false)` (contended) while propagating cancellation or deadline errors.
async fn wait_or_contended<B: Backend>(
    ctx: StepContext<'_, B>,
    failures: &mut u32,
) -> Result<bool> {
    match ctx
        .retry
        .wait_or_exhaust_cancellable(Operation::MergeFixup, failures, ctx.cancel())
        .await
    {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::ContentionExhausted => Ok(false),
        Err(error) => Err(error),
    }
}

/// Orders post-merge follow-up partitions, prioritizing a parent that became a
/// single-child root (or crossed actionable) ahead of target follow-ups so a
/// collapsing root retires before its sole remaining child is re-examined.
fn merge_followups(
    manifest: &IndexManifest,
    (parent, parent_before, parent_after): (PartitionKey, PartitionHeader, PartitionHeader),
    target_followups: Vec<PartitionKey>,
) -> Vec<PartitionKey> {
    let config = manifest.config();
    let mut followups = Vec::with_capacity(1 + target_followups.len());
    let parent_needs_collapse =
        parent_after.is_root() && parent_after.level() > 1 && parent_after.entry_count() == 1;
    let parent_actionable = parent_needs_collapse
        || maintenance_hints::crossed_actionable(config, parent_before, parent_after)
        || (!parent_after.is_root()
            && parent_after.entry_count() < config.min_partition_entries(parent_after.level())
            && maintenance_hints::is_actionable(config, parent_after));
    if parent_actionable {
        followups.push(parent);
    }
    followups.extend(target_followups);
    followups
}
