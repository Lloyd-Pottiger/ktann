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
//!   target/parent retries), the driver returns `StepStatus::Contended` so the
//!   Runtime applies a per-partition exponential cooldown instead of spinning
//!   workers or triggering index-wide error backoff. On retry of a contended
//!   internal merge, child routing collapses onto a single nearest `Ready` peer
//!   to narrow target `Header` locks to one partition.

use std::ops::ControlFlow;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::observe::labels::Operation;
#[cfg(feature = "test-support")]
use crate::runtime::RetryPolicy;
use crate::runtime::{reads, writes};
use crate::search::numeric::{add_to_centroid_sum, finish_centroid_mean_raw};
use crate::search::rabitq::CentroidFormat;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys;
use crate::storage::maintenance_hints;
use crate::storage::topology::TargetUse;
use crate::storage::values::{ChildEntry, IndexManifest, PartitionHeader, PartitionTransition};
use crate::storage::{ReadLogicalTxn, topology};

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

/// The status of a step that completed an atomic merge or root collapse.
const MERGED: StepStatus = StepStatus::TopologyCompleted { split: None };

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
    merge_partition_step(backend, manifest, tree_id, partition, ctx, authority).await
}

/// Collapses a single-child internal (`level > 1`) root onto its sole `Ready`
/// child in one atomic write transaction, updating `PartitionCache`'s root
/// hints post-commit.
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
                confirm_hints: Vec::new(),
            })
        }
        topology::CollapseRootOutcome::NotEligible => Ok(StepOutcome::status(StepStatus::Idle)),
    }
}

/// Unified 1-transaction atomic merge driver for both leaves (`level == 1`)
/// and internal partitions (`level > 1`).
///
/// Leaves re-plan at most [`MAX_LEAF_EPOCH_RETRIES`] times on `EpochChanged`
/// before returning `StepStatus::Contended` for per-partition cooldown.
/// Contended internal retries collapse child routing onto the single nearest
/// `Ready` peer of the source's mean centroid to narrow target `Header` locks.
async fn merge_partition_step<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> StepResult {
    let mut plan = match plan_merge(manifest, tree_id, source, ctx, observed, false).await? {
        ControlFlow::Continue(plan) => plan,
        ControlFlow::Break(status) => return Ok(StepOutcome::status(status)),
    };

    let mut failures = 0_u32;
    let mut epoch_retries = 0_u32;
    let mut control = writes::WriteControl::Background(ctx.cancel());
    let dim = manifest.config().dimension();

    loop {
        let leaf_moves: Vec<topology::RawLeafDrainEntry<'_>> = match &plan {
            MergePlan::Leaf {
                entries,
                flat_routings,
                targets,
                ..
            } => entries
                .iter()
                .zip(targets)
                .zip(flat_routings.chunks_exact(dim))
                .map(|(((record_id, raw_leaf_entry), &target), routing)| {
                    topology::RawLeafDrainEntry {
                        record_id: record_id.clone(),
                        raw_leaf_entry: raw_leaf_entry.clone(),
                        target,
                        routing,
                    }
                })
                .collect(),
            MergePlan::Internal { .. } => Vec::new(),
        };
        let (atomic_plan, source_header) = match &plan {
            MergePlan::Leaf { header, .. } => (
                topology::AtomicMergePlan::Leaf {
                    snapshot_epoch: header.cache_epoch(),
                    moves: &leaf_moves,
                },
                *header,
            ),
            MergePlan::Internal { header, moves } => (
                topology::AtomicMergePlan::Internal {
                    snapshot_epoch: header.cache_epoch(),
                    moves,
                },
                *header,
            ),
        };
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

        let is_leaf = matches!(plan, MergePlan::Leaf { .. });
        match attempt {
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::Completed {
                updated_parent,
                target_followups,
                target_confirm_hints,
            }) => {
                return Ok(StepOutcome {
                    status: MERGED,
                    followups: merge_followups(manifest, updated_parent, target_followups),
                    confirm_hints: target_confirm_hints,
                });
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NotEligible) => {
                return Ok(StepOutcome::status(StepStatus::Idle));
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::NoReadyTarget) => {
                return Ok(StepOutcome::status(StepStatus::Stalled));
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::EpochChanged) if is_leaf => {
                if epoch_retries >= MAX_LEAF_EPOCH_RETRIES
                    || !wait_or_contended(ctx, &mut failures).await?
                {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                epoch_retries += 1;
                match replan_merge(backend, manifest, tree_id, source, ctx, false).await? {
                    ControlFlow::Continue(next) => plan = next,
                    ControlFlow::Break(status) => return Ok(StepOutcome::status(status)),
                }
            }
            writes::AttemptOutcome::Retry if is_leaf => {
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
            }
            writes::AttemptOutcome::Done(topology::AtomicMergeOutcome::TargetChanged)
                if is_leaf =>
            {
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
                if let MergePlan::Leaf {
                    header,
                    entries,
                    flat_routings,
                    targets,
                } = &mut plan
                    && fresh.header.cache_epoch() == header.cache_epoch()
                {
                    if entries.is_empty() {
                        continue;
                    }
                    let slices: Vec<&[f32]> = flat_routings.chunks_exact(dim).collect();
                    let Some(next) =
                        select_targets(&mut fresh.txn, manifest, tree_id, 1, source, &slices, ctx)
                            .await?
                    else {
                        return Ok(StepOutcome::status(StepStatus::Stalled));
                    };
                    *targets = next;
                    continue;
                }
                if epoch_retries >= MAX_LEAF_EPOCH_RETRIES {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                epoch_retries += 1;
                match plan_merge(manifest, tree_id, source, ctx, fresh, false).await? {
                    ControlFlow::Continue(next) => plan = next,
                    ControlFlow::Break(status) => return Ok(StepOutcome::status(status)),
                }
            }
            writes::AttemptOutcome::Done(
                topology::AtomicMergeOutcome::EpochChanged
                | topology::AtomicMergeOutcome::TargetChanged,
            )
            | writes::AttemptOutcome::Retry => {
                if !wait_or_contended(ctx, &mut failures).await? {
                    return Ok(StepOutcome::status(StepStatus::Contended));
                }
                // Collapse to one nearest Ready peer on retry so concurrent
                // leaf splits under multiple targets cannot starve the merge.
                match replan_merge(backend, manifest, tree_id, source, ctx, true).await? {
                    ControlFlow::Continue(next) => plan = next,
                    ControlFlow::Break(status) => return Ok(StepOutcome::status(status)),
                }
            }
        }
    }
}

enum MergePlan {
    Leaf {
        header: PartitionHeader,
        entries: Vec<(Bytes, Bytes)>,
        flat_routings: Vec<f32>,
        targets: Vec<PartitionKey>,
    },
    Internal {
        header: PartitionHeader,
        moves: Vec<(PartitionKey, ChildEntry, PartitionKey)>,
    },
}

fn is_merge_eligible(manifest: &IndexManifest, header: PartitionHeader) -> bool {
    header.transition() == PartitionTransition::Ready
        && !header.is_root()
        && header.entry_count() < manifest.config().min_partition_entries(header.level())
}

async fn select_targets<B: Backend>(
    txn: &mut ReadLogicalTxn<'_, B::ReadTxn<'_>>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    level: u32,
    source: PartitionKey,
    vectors: &[&[f32]],
    ctx: StepContext<'_, B>,
) -> Result<Option<Vec<PartitionKey>>> {
    let selected = routing::select_merge_targets(
        txn,
        manifest,
        manifest.vector_kernel()?,
        tree_id,
        None,
        level,
        source,
        vectors,
        TargetUse::Merge,
        ctx.cache(),
        ctx.cancel(),
    )
    .await?;
    Ok(selected.map(|targets| targets.into_iter().map(|t| t.partition).collect()))
}

/// Opens a fresh authority snapshot and plans a merge, returning
/// `ControlFlow::Break` when the partition is no longer eligible or stalled.
async fn replan_merge<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    single_target: bool,
) -> Result<ControlFlow<StepStatus, MergePlan>> {
    let Some(fresh) = reads::open_authority_read(backend, manifest, tree_id, source).await? else {
        return Ok(ControlFlow::Break(StepStatus::Idle));
    };
    plan_merge(manifest, tree_id, source, ctx, fresh, single_target).await
}

async fn plan_merge<B: Backend>(
    manifest: &IndexManifest,
    tree_id: TreeId,
    source: PartitionKey,
    ctx: StepContext<'_, B>,
    observed: reads::PartitionRead<'_, B::ReadTxn<'_>>,
    single_target: bool,
) -> Result<ControlFlow<StepStatus, MergePlan>> {
    let reads::PartitionRead {
        mut txn,
        header: source_header,
    } = observed;
    if !is_merge_eligible(manifest, source_header) {
        return Ok(ControlFlow::Break(StepStatus::Idle));
    }
    let dim = manifest.config().dimension();
    if source_header.level() == 1 {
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
            let Some(selected) =
                select_targets(&mut txn, manifest, tree_id, 1, source, &slices, ctx).await?
            else {
                return Ok(ControlFlow::Break(StepStatus::Stalled));
            };
            targets = selected;
        }
        return Ok(ControlFlow::Continue(MergePlan::Leaf {
            header: source_header,
            entries,
            flat_routings,
            targets,
        }));
    }

    let mut moves = Vec::new();
    if source_header.entry_count() > 0 {
        let (children, flat_centroids) =
            load_internal_source(&mut txn, manifest, tree_id, source, source_header).await?;
        let targets = if single_target && children.len() > 1 {
            let mut sums = vec![0.0_f64; dim];
            for centroid in flat_centroids.chunks_exact(dim) {
                add_to_centroid_sum(&mut sums, centroid);
            }
            let mean = finish_centroid_mean_raw(&sums, children.len())?;
            let Some(selected) = select_targets(
                &mut txn,
                manifest,
                tree_id,
                source_header.level(),
                source,
                &[mean.as_ref()],
                ctx,
            )
            .await?
            else {
                return Ok(ControlFlow::Break(StepStatus::Stalled));
            };
            vec![selected[0]; children.len()]
        } else {
            let slices: Vec<&[f32]> = flat_centroids.chunks_exact(dim).collect();
            let Some(selected) = select_targets(
                &mut txn,
                manifest,
                tree_id,
                source_header.level(),
                source,
                &slices,
                ctx,
            )
            .await?
            else {
                return Ok(ControlFlow::Break(StepStatus::Stalled));
            };
            selected
        };
        moves = children
            .into_iter()
            .zip(targets)
            .map(|((child, entry), target)| (child, entry, target))
            .collect();
    }
    Ok(ControlFlow::Continue(MergePlan::Internal {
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
    let range = keys::child_entry_range(index, tree_id, source);
    let prefix = range.start();
    let expected_format = CentroidFormat::for_child_level(dim, header.level());
    let mut children = Vec::with_capacity(expected);
    let mut flat_centroids = Vec::with_capacity(expected.saturating_mul(dim));
    let mut cursor: Option<Bytes> = None;
    loop {
        let (items, next_cursor) = txn
            .scan_raw(&range, cursor.as_ref(), INTERNAL_MERGE_SCAN_LIMITS)
            .await?;
        for (raw_key, raw_value) in items {
            if children.len() >= expected {
                return Err(Error::new(ErrorKind::Corruption));
            }
            let child = keys::parse_raw_child_key(prefix, &raw_key)?;
            let entry = ChildEntry::decode(manifest, &raw_value)?;
            if entry.model().format() != expected_format {
                return Err(Error::new(ErrorKind::Corruption));
            }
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
/// single-child root or undersized internal ahead of target follow-ups.
fn merge_followups(
    manifest: &IndexManifest,
    (parent, parent_after): (PartitionKey, PartitionHeader),
    target_followups: Vec<PartitionKey>,
) -> Vec<PartitionKey> {
    let config = manifest.config();
    let mut followups = Vec::with_capacity(1 + target_followups.len());
    if maintenance_hints::is_actionable(config, parent_after)
        && parent_after.entry_count() <= config.max_partition_entries(parent_after.level())
    {
        followups.push(parent);
    }
    followups.extend(target_followups);
    followups
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::api::{ErrorKind, IndexConfig, LogicalIndexId, Metric, PartitionKey, TreeId};
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys;
    use crate::storage::test_support::MockReadTxn;
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, PartitionHeader, PartitionTransition,
    };

    use super::load_internal_source;

    fn pk(raw: u64) -> PartitionKey {
        PartitionKey::new(raw).expect("nonzero partition key")
    }

    #[tokio::test]
    async fn load_internal_source_fails_closed_early_on_excess_child_entries() {
        let index = LogicalIndexId::new(1).expect("nonzero index");
        let config = IndexConfig::new(2, Metric::L2).expect("valid config");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, [7; 32]).expect("manifest");
        let tree_id = TreeId::INITIAL;
        let source = pk(2);
        let child_val = ChildEntry::new(vec![1.0, 0.0]).encode(&manifest).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            1,
            1,
            Some(pk(1)),
            PartitionTransition::Ready,
            [1; 16],
        )
        .unwrap();

        let mut data = BTreeMap::new();
        data.insert(
            keys::child_entry_key(index, tree_id, source, pk(10)),
            child_val,
        );
        // Second entry exceeds `header.entry_count() == 1`; even with an
        // invalid payload, `load_internal_source` must reject immediately.
        data.insert(
            keys::child_entry_key(index, tree_id, source, pk(11)),
            vec![0xff; 3],
        );
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        assert_eq!(
            load_internal_source(&mut txn, &manifest, tree_id, source, header)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
