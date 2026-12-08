//! Atomic graph publication around the existing topology state machines.
//!
//! A snapshot fixes each changed internal body. Native graph work finishes
//! before opening a write transaction; exact source fences then protect both
//! topology and graph publication. A stale plan is discarded and rediscovered.

use std::collections::{BTreeMap, BTreeSet};

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::Operation;
use crate::runtime::{GraphMaintenance, reads, writes};
use crate::search::cache::InternalBody;
use crate::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use crate::storage::graph_transitions::{
    GraphTransitionSource, PreparedGraphTransition, protect_sources, publish_batch,
};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::membership::{added_entry, removed_entry};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionCentroid, PartitionHeader, PartitionState,
    PartitionTransition, PersistentValue, expect_centroid,
};
use crate::storage::{LogicalRange, ReadLogicalTxn, WriteLogicalTxn, topology};

use super::{fixup, merge, routing, split, training};

/// One changed body together with its exact final authority header and sparse
/// topology edits applied directly over the shared `Arc<InternalBody>`.
struct BodyPlan {
    source: GraphTransitionSource,
    header: Option<PartitionHeader>,
    added: BTreeMap<PartitionKey, PartitionCentroid>,
    removed: BTreeSet<PartitionKey>,
}

impl BodyPlan {
    async fn read<T: ReadOps>(
        read: &mut ReadLogicalTxn<'_, T>,
        cache: &crate::search::cache::PartitionCache,
        tree: &TreeKey,
        partition: PartitionKey,
        working_bytes: &mut usize,
    ) -> Result<Self> {
        let source = GraphTransitionSource::read_cached(
            read,
            Some(cache),
            tree,
            partition,
            *working_bytes,
            &|| Ok(()),
        )
        .await?;
        let next_bytes = source.projection_bytes(source.internal_body().len())?;
        *working_bytes = working_bytes
            .checked_sub(
                source
                    .retained_bytes()?
                    .checked_add(next_bytes)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
            )
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        Ok(Self {
            header: source.header(),
            added: BTreeMap::new(),
            removed: BTreeSet::new(),
            source,
        })
    }

    fn add(
        &mut self,
        child: PartitionKey,
        centroid: &PartitionCentroid,
        working_bytes: &mut usize,
    ) -> Result<()> {
        let in_base = self
            .source
            .internal_body()
            .keys()
            .binary_search(&child)
            .is_ok()
            && !self.removed.contains(&child);
        if in_base || self.added.contains_key(&child) {
            return Err(corrupt());
        }
        let header = added_entry(self.header.ok_or_else(corrupt)?)?;
        let entry_bytes = centroid
            .components()
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<PartitionCentroid>() + 64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        *working_bytes = working_bytes
            .checked_sub(entry_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.added.insert(child, centroid.clone());
        self.header = Some(header);
        Ok(())
    }

    fn remove(&mut self, partition: PartitionKey) -> Result<()> {
        if self.added.remove(&partition).is_none()
            && (self
                .source
                .internal_body()
                .keys()
                .binary_search(&partition)
                .is_err()
                || !self.removed.insert(partition))
        {
            return Err(corrupt());
        }
        self.header = Some(removed_entry(self.header.ok_or_else(corrupt)?)?);
        Ok(())
    }

    /// Applies sparse additions and removals to produce the next shared
    /// `Arc<InternalBody>` without materializing `Vec<ChildEntry>`.
    fn into_target(
        self,
    ) -> Result<(
        GraphTransitionSource,
        Option<PartitionHeader>,
        std::sync::Arc<InternalBody>,
    )> {
        let next = self
            .source
            .internal_body()
            .with_edits(&self.removed, &self.added)?;
        Ok((self.source, self.header, next))
    }
}

/// Admits a centroid copy and any replacement backing buffer before allocating.
/// The old buffer remains charged, covering transient overlap during growth.
fn admit_plan_entry<T>(
    entries: &mut Vec<T>,
    dimensions: usize,
    working_bytes: &mut usize,
) -> Result<()> {
    let limit = || Error::new(ErrorKind::LimitExceeded);
    let capacity = if entries.len() == entries.capacity() {
        entries.capacity().checked_mul(2).ok_or_else(limit)?.max(4)
    } else {
        0
    };
    let bytes = dimensions
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(64))
        .and_then(|bytes| bytes.checked_add(capacity.checked_mul(std::mem::size_of::<T>())?))
        .ok_or_else(limit)?;
    let remaining = working_bytes.checked_sub(bytes).ok_or_else(limit)?;
    if capacity != 0 {
        entries
            .try_reserve_exact(capacity - entries.len())
            .map_err(|_| limit())?;
    }
    *working_bytes = remaining;
    Ok(())
}

/// Existing topology operation whose changed bodies are prepared together.
enum Edit<'a> {
    Expose {
        left: PartitionKey,
        right: PartitionKey,
        centroids: &'a training::SplitCentroids,
    },
    Drain {
        moves: Vec<(ChildEntry, PartitionKey)>,
        movement: topology::Movement,
        remaining: u32,
        other_target: Option<(PartitionKey, PartitionHeader)>,
    },
    SplitComplete {
        left: PartitionKey,
        right: PartitionKey,
    },
    MergeComplete,
}

/// Topology discovery retained for planning against the same snapshot.
struct BodyParticipants {
    keys: Vec<PartitionKey>,
    proof: Option<topology::IncomingEdgeProof>,
}

/// Discovers ownership from topology metadata before loading graph payloads.
/// Split drains also own the other sibling, whose header guides balancing.
#[expect(
    clippy::too_many_arguments,
    reason = "participant discovery binds snapshot reader, manifest, tree, partition authority, cache, and routing control"
)]
async fn body_participants<T: ReadOps>(
    read: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    state: &PartitionTransition,
    cache: &crate::search::cache::PartitionCache,
    control: &crate::runtime::routing_graph::RoutingExecution<'_>,
) -> Result<BodyParticipants> {
    let mut participants = vec![partition];
    let mut proof = None;
    match state {
        PartitionTransition::Splitting { .. }
        | PartitionTransition::DrainingSplit { .. }
        | PartitionTransition::Merging { .. }
            if matches!(state, PartitionTransition::Splitting { .. })
                || header.entry_count() == 0 =>
        {
            if partition != topology::root_partition() {
                let resolved = topology::IncomingEdgeProof::read(
                    read,
                    manifest,
                    tree,
                    partition,
                    header.level(),
                )
                .await?;
                participants.push(resolved.parent());
                proof = Some(resolved);
            }
        }
        PartitionTransition::DrainingSplit { left, right, .. } => {
            participants.extend([*left, *right]);
        }
        PartitionTransition::Merging { .. } => {
            // The first child fixes the receiver for this bounded merge batch.
            // Discovery needs one centroid, not the source or receiver graph.
            let range = LogicalRange::child_entries(manifest, tree, partition)?;
            let page = read
                .scan(
                    &range,
                    None,
                    ScanLimits {
                        item_limit: 1,
                        byte_limit: manifest.config().dimension() * 4
                            + tree.as_bytes().len()
                            + 1024,
                    },
                )
                .await?;
            let (items, _) = page.into_parts();
            let entry = match items.into_iter().next().map(|item| item.into_value()) {
                Some(PersistentValue::ChildEntry(entry)) => entry,
                _ => return Err(corrupt()),
            };
            let ceiling = manifest.config().max_internal_partition_entries() + 2;
            let kernel = manifest.vector_kernel()?;
            if let Some(targets) = routing::select_merge_targets(
                read,
                manifest,
                kernel,
                tree,
                header.level(),
                partition,
                &[entry.centroid()],
                Some(ceiling),
                Some(cache),
                Some(control),
            )
            .await?
                && let Some(target) = targets.first()
            {
                participants.push(target.partition);
            }
        }
        _ => {}
    }
    participants.sort_unstable();
    participants.dedup();
    Ok(BodyParticipants {
        keys: participants,
        proof,
    })
}

/// Advances one graph partition by one committed topology step.
///
/// Reuse the same executor across concurrent drivers to retain native CPU
/// admission. Bound simultaneous drivers as each owns a snapshot plan before
/// native admission. Unknown commit outcomes are
/// returned without replay; the next call rediscovers the persisted state.
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    now_unix_millis: u64,
    retry: &crate::runtime::RetryPolicy,
    executor: &GraphMaintenance,
) -> Result<()> {
    if manifest.config().local_graph().is_none() {
        return Err(Error::invalid_argument());
    }
    let Some(authority) = reads::open_authority_read(backend, manifest, tree, partition).await?
    else {
        return Ok(());
    };
    let outcome = advance_observed(
        backend,
        manifest,
        tree,
        partition,
        fixup::StepPolicy {
            now_unix_millis,
            recovery: None,
            runtime: None,
            retry,
            graph: Some(executor),
        },
        authority,
    )
    .await?;
    match outcome {
        fixup::Advance::Stale { .. }
        | fixup::Advance::Deferred { .. }
        | fixup::Advance::WaitingOnTopology { .. } => Ok(()),
        fixup::Advance::Split { step, .. } => step.map(|_| ()),
        fixup::Advance::Merge { step, .. } => step.map(|_| ()),
    }
}

/// Executes a graph-aware maintenance step using the worker's bounded executor.
pub(crate) async fn advance_observed<'b, B: Backend>(
    backend: &'b B,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    policy: fixup::StepPolicy<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'b>>,
) -> Result<fixup::Advance> {
    let executor = policy.graph.ok_or_else(Error::invalid_argument)?;
    let now = policy.now_unix_millis;
    let retry = policy.retry;
    let ctx = policy.context();
    let header = authority.header;
    let initial_state = authority.state;
    // Beginning maintenance changes State alone and retains the same body epoch.
    if matches!(initial_state, PartitionTransition::Ready { .. }) {
        return match fixup::action(manifest.config(), partition, header) {
            Some(fixup::Action::Split) => Ok(fixup::Advance::from_split(
                split::advance_observed(backend, manifest, tree, partition, now, ctx, authority)
                    .await,
            )),
            Some(fixup::Action::Merge) => Ok(fixup::Advance::from_merge(
                merge::advance_observed(backend, manifest, tree, partition, now, ctx, authority)
                    .await,
            )),
            None => Ok(fixup::Advance::Stale {
                hint_present: false,
            }),
        };
    }
    // Graph publication owns in-flight steps that bypass the ordinary drivers.
    // Preserve their state-age observation before graph planning or leaf drains.
    let kind = match initial_state {
        PartitionTransition::Splitting { .. } | PartitionTransition::DrainingSplit { .. } => {
            Some(crate::observe::labels::FixupKind::Split)
        }
        PartitionTransition::Merging { .. } => Some(crate::observe::labels::FixupKind::Merge),
        _ => None,
    };
    if let Some(kind) = kind {
        crate::observe::metrics::fixup_state_age(kind, now, initial_state.started_at_unix_millis());
    }
    // Leaf movement changes exact membership, not an internal routing graph.
    if header.level() == 1 && header.entry_count() > 0 {
        match initial_state {
            PartitionTransition::DrainingSplit { .. } => {
                return Ok(fixup::Advance::split(
                    split::drain_observed(backend, manifest, tree, partition, ctx, authority)
                        .await
                        .map(|step| match step {
                            split::DrainStep::Drained { moved, remaining } => {
                                split::Advance::Drained { moved, remaining }
                            }
                            _ => split::Advance::Idle,
                        }),
                ));
            }
            PartitionTransition::Merging { .. } => {
                return Ok(
                    match merge::drain_observed(backend, manifest, tree, partition, ctx, authority)
                        .await
                    {
                        Ok((merge::DrainStep::Drained { moved, remaining }, followups)) => {
                            fixup::Advance::Merge {
                                step: Ok(merge::Advance::Drained { moved, remaining }),
                                followups,
                                no_ready_target: false,
                            }
                        }
                        Ok((merge::DrainStep::NoReadyTarget, _)) => fixup::Advance::Merge {
                            step: Ok(merge::Advance::Stalled),
                            followups: Vec::new(),
                            no_ready_target: true,
                        },
                        Ok((_, followups)) => fixup::Advance::Merge {
                            step: Ok(merge::Advance::Idle),
                            followups,
                            no_ready_target: false,
                        },
                        Err(err) => fixup::Advance::Merge {
                            step: Err(err),
                            followups: Vec::new(),
                            no_ready_target: false,
                        },
                    },
                );
            }
            _ => {}
        }
    }
    // Split training needs only the source snapshot. Bind its routing model to
    // the allocated targets before taking guards; non-Splitting steps reuse
    // `authority` for their initial participant discovery pass.
    let (trained_split, mut pending_read) =
        if matches!(initial_state, PartitionTransition::Splitting { .. }) {
            executor.check_cancelled()?;
            (
                Some(
                    training::train_split_centroids_observed(
                        authority.txn,
                        tree,
                        partition,
                        authority.header,
                        Some(executor.cache()),
                        ctx.cancel,
                    )
                    .await?,
                ),
                None,
            )
        } else {
            (None, Some(authority))
        };
    let cache = executor.cache();
    let routing_control = crate::runtime::routing_graph::RoutingExecution::for_maintenance(
        executor.working_bytes(),
        ctx.cancel,
    );
    let mut failures = 0;
    // Keep body ownership while refreshing a stale plan, so another local
    // publisher cannot invalidate the replacement snapshot during that read.
    let mut locked_bodies = None;
    loop {
        let observed = match pending_read.take() {
            Some(observed) => observed,
            None => {
                let Some(observed) =
                    reads::open_authority_read(backend, manifest, tree, partition).await?
                else {
                    return Ok(fixup::Advance::Stale {
                        hint_present: false,
                    });
                };
                observed
            }
        };
        let reads::PartitionRead {
            txn: mut read,
            header,
            state,
        } = observed;
        if trained_split.is_some() && state != initial_state {
            // Another worker advanced the split. Its new phase owns the next step.
            return Ok(fixup::Advance::Stale {
                hint_present: false,
            });
        }
        let participants = body_participants(
            &mut read,
            manifest,
            tree,
            partition,
            header,
            &state,
            cache,
            &routing_control,
        )
        .await?;
        if locked_bodies
            .as_ref()
            .is_none_or(|(held, _)| *held != participants.keys)
        {
            drop(locked_bodies.take());
            // A body owner may need the backend's only transaction slot to
            // publish. Release discovery's slot before waiting for its locks,
            // then refresh the snapshot while holding the acquired bodies.
            drop(read);
            let guards = executor
                .lock_bodies(manifest.logical_index_id(), tree, participants.keys.clone())
                .await?;
            locked_bodies = Some((participants.keys.clone(), guards));
            continue;
        }
        let parent = participants.proof.map(topology::IncomingEdgeProof::parent);
        let mut bodies = Vec::new();
        let mut read_bytes = executor.working_bytes();
        let edit = match state {
            PartitionTransition::Splitting { left, right, .. } => {
                let centroids = trained_split.as_ref().ok_or_else(corrupt)?;
                if partition != topology::root_partition() {
                    let parent = parent.ok_or_else(corrupt)?;
                    let mut body =
                        BodyPlan::read(&mut read, cache, tree, parent, &mut read_bytes).await?;
                    let parent_header = body.header.ok_or_else(corrupt)?;
                    if !matches!(
                        parent_header.state(),
                        PartitionState::Ready | PartitionState::Splitting
                    ) || parent_header.entry_count()
                        > manifest.config().max_internal_partition_entries()
                    {
                        let followup =
                            fixup::is_actionable(manifest.config(), parent, parent_header)
                                .then_some(parent);
                        return Ok(fixup::Advance::WaitingOnTopology { followup });
                    }
                    body.add(left, centroids.left(), &mut read_bytes)?;
                    body.add(right, centroids.right(), &mut read_bytes)?;
                    bodies.push(body);
                }
                Edit::Expose {
                    left,
                    right,
                    centroids,
                }
            }
            PartitionTransition::DrainingSplit { left, right, .. } if header.entry_count() == 0 => {
                let mut source_body =
                    BodyPlan::read(&mut read, cache, tree, partition, &mut read_bytes).await?;
                if partition == topology::root_partition() {
                    for target in [left, right] {
                        let centroid = centroid(&mut read, manifest, tree, target).await?;
                        source_body.add(target, &centroid, &mut read_bytes)?;
                    }
                    let promoted = source_body.header.ok_or_else(corrupt)?;
                    source_body.header = Some(
                        PartitionHeader::new(
                            promoted.level().checked_add(1).ok_or_else(corrupt)?,
                            promoted.entry_count(),
                            promoted.cache_epoch(),
                            PartitionState::Ready,
                        )
                        .map_err(|_| corrupt())?,
                    );
                } else {
                    let parent = parent.ok_or_else(corrupt)?;
                    let mut body =
                        BodyPlan::read(&mut read, cache, tree, parent, &mut read_bytes).await?;
                    body.remove(partition)?;
                    bodies.push(body);
                    source_body.header = None;
                }
                bodies.push(source_body);
                Edit::SplitComplete { left, right }
            }
            PartitionTransition::Merging { .. } if header.entry_count() == 0 => {
                let parent = parent.ok_or_else(corrupt)?;
                let mut body =
                    BodyPlan::read(&mut read, cache, tree, parent, &mut read_bytes).await?;
                body.remove(partition)?;
                bodies.push(body);
                let mut source_body =
                    BodyPlan::read(&mut read, cache, tree, partition, &mut read_bytes).await?;
                source_body.header = None;
                bodies.push(source_body);
                Edit::MergeComplete
            }
            PartitionTransition::DrainingSplit { left, right, .. } => {
                let mut source_body =
                    BodyPlan::read(&mut read, cache, tree, partition, &mut read_bytes).await?;
                let mut headers = read
                    .batch_get(
                        [left, right]
                            .map(|partition| LogicalKey::Header {
                                index: manifest.logical_index_id(),
                                tree_key: tree.clone(),
                                partition,
                            })
                            .into(),
                    )
                    .await?
                    .into_iter();
                let left_header =
                    crate::storage::values::expect_header(headers.next().ok_or_else(corrupt)?)?
                        .ok_or_else(corrupt)?;
                let right_header =
                    crate::storage::values::expect_header(headers.next().ok_or_else(corrupt)?)?
                        .ok_or_else(corrupt)?;
                let left_centroid = centroid(&mut read, manifest, tree, left).await?;
                let right_centroid = centroid(&mut read, manifest, tree, right).await?;
                let kernel = manifest.vector_kernel()?;
                let balance = split::SplitBalance::new(
                    header.entry_count(),
                    left_header.entry_count(),
                    right_header.entry_count(),
                    manifest.config().min_partition_entries(header.level()),
                );
                let moves = split_drain_moves(
                    source_body.source.internal_body(),
                    kernel,
                    [(left, &left_centroid), (right, &right_centroid)],
                    balance,
                    &mut read_bytes,
                )?;
                let target = moves.first().ok_or_else(corrupt)?.1;
                let mut receiver =
                    BodyPlan::read(&mut read, cache, tree, target, &mut read_bytes).await?;
                for (entry, _) in &moves {
                    receiver.add(entry.child(), entry.model(), &mut read_bytes)?;
                }
                for (entry, _) in &moves {
                    source_body.remove(entry.child())?;
                }
                let remaining = source_body.header.ok_or_else(corrupt)?.entry_count();
                let other_target = Some(if target == left {
                    (right, right_header)
                } else {
                    (left, left_header)
                });
                bodies.push(source_body);
                bodies.push(receiver);
                Edit::Drain {
                    moves,
                    movement: topology::Movement::Split,
                    remaining,
                    other_target,
                }
            }
            PartitionTransition::Merging { .. } => {
                let mut source_body =
                    BodyPlan::read(&mut read, cache, tree, partition, &mut read_bytes).await?;
                let ceiling = manifest.config().max_internal_partition_entries() + 2;
                let kernel = manifest.vector_kernel()?;
                let source_internal = source_body.source.internal_body();
                let limit = source_internal
                    .len()
                    .min(super::drain::DRAIN_BATCH_INTERNAL);
                let centroids: Vec<&[f32]> = (0..limit)
                    .map(|ordinal| source_internal.centroid(ordinal))
                    .collect();
                let Some(targets) = routing::select_merge_targets(
                    &mut read,
                    manifest,
                    kernel,
                    tree,
                    header.level(),
                    partition,
                    &centroids,
                    Some(ceiling),
                    Some(cache),
                    Some(&routing_control),
                )
                .await?
                else {
                    return Ok(fixup::Advance::Merge {
                        step: Ok(merge::Advance::Stalled),
                        followups: Vec::new(),
                        no_ready_target: true,
                    });
                };
                let mut moves = Vec::new();
                let mut receiver = None;
                for (ordinal, selected) in (0..limit).zip(targets) {
                    let target = selected.partition;
                    if moves.first().is_some_and(|(_, first)| *first != target) {
                        continue;
                    }
                    if receiver.is_none() {
                        receiver = Some(
                            BodyPlan::read(&mut read, cache, tree, target, &mut read_bytes).await?,
                        );
                    }
                    let body = receiver.as_mut().ok_or_else(corrupt)?;
                    if body.header.ok_or_else(corrupt)?.entry_count() >= ceiling {
                        break;
                    }
                    let entry = source_internal.child_entry(ordinal);
                    body.add(entry.child(), entry.model(), &mut read_bytes)?;
                    admit_plan_entry(&mut moves, entry.centroid().len(), &mut read_bytes)?;
                    moves.push((entry, target));
                }
                if moves.is_empty() {
                    return Ok(fixup::Advance::Merge {
                        step: Ok(merge::Advance::Stalled),
                        followups: Vec::new(),
                        no_ready_target: true,
                    });
                }
                for (entry, _) in &moves {
                    source_body.remove(entry.child())?;
                }
                let remaining = source_body.header.ok_or_else(corrupt)?.entry_count();
                bodies.push(source_body);
                bodies.push(receiver.ok_or_else(corrupt)?);
                Edit::Drain {
                    moves,
                    movement: topology::Movement::Merge,
                    remaining,
                    other_target: None,
                }
            }
            _ => {
                return Ok(fixup::Advance::Stale {
                    hint_present: false,
                });
            }
        };
        drop(read);
        let (partitions, body_guards) = locked_bodies.take().ok_or_else(corrupt)?;
        if bodies
            .iter()
            .any(|body| !partitions.contains(&body.source.partition()))
        {
            // An independent owner can relocate an incoming edge. Rediscover
            // its new participants before preparing any native graph.
            drop(body_guards);
            continue;
        }
        let edit_bytes = match &edit {
            Edit::Expose { centroids, .. } => {
                (centroids.left().components().len() + centroids.right().components().len()) * 4
            }
            Edit::Drain { moves, .. } => moves
                .iter()
                .try_fold(
                    moves.capacity() * std::mem::size_of::<(ChildEntry, PartitionKey)>(),
                    |bytes, (entry, _)| bytes.checked_add(entry.centroid().len() * 4),
                )
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
            Edit::SplitComplete { .. } | Edit::MergeComplete => 0,
        };
        let (prepared, body_guards) = executor
            .prepare(move |bytes, check| {
                let bytes = bytes
                    .checked_sub(edit_bytes)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                let targets = bodies
                    .into_iter()
                    .map(BodyPlan::into_target)
                    .collect::<Result<Vec<_>>>()?;
                let prepared = GraphTransitionSource::prepare_batch_bodies(targets, bytes, check)?;
                Ok((prepared, body_guards))
            })
            .await?;
        let operation = if matches!(
            edit,
            Edit::MergeComplete
                | Edit::Drain {
                    movement: topology::Movement::Merge,
                    ..
                }
        ) {
            Operation::MergeFixup
        } else {
            Operation::SplitFixup
        };
        let removal = topology::SourceRemoval::for_capabilities(backend.capabilities());
        let outcome = writes::run_write_step(
            backend,
            None,
            ctx.cancel,
            manifest,
            retry,
            operation,
            |txn| {
                writes::boxed_step(async {
                    apply(
                        txn,
                        tree,
                        partition,
                        now,
                        removal,
                        &edit,
                        &prepared,
                        participants.proof,
                    )
                    .await
                    .map(writes::StepControl::Commit)
                })
            },
        )
        .await?;
        if let Some(outcome) = outcome {
            for transition in prepared {
                transition.cache_committed(cache);
            }
            match &outcome {
                fixup::Advance::Split {
                    step: Ok(split::Advance::Drained { moved, .. }),
                    ..
                } => crate::observe::metrics::fixup_drain_step(
                    crate::observe::labels::FixupKind::Split,
                    *moved,
                ),
                fixup::Advance::Merge {
                    step: Ok(merge::Advance::Drained { moved, .. }),
                    ..
                } => crate::observe::metrics::fixup_drain_step(
                    crate::observe::labels::FixupKind::Merge,
                    *moved,
                ),
                _ => {}
            }
            return Ok(outcome);
        }
        locked_bodies = Some((partitions, body_guards));
        retry
            .wait_or_exhaust_cancellable(operation, &mut failures, ctx.cancel)
            .await?;
    }
}

/// Selects one receiver from a bounded candidate page. Skipped candidates stay
/// in the source and do not consume the split's minimum-occupancy reservation.
fn split_drain_moves(
    children: &InternalBody,
    kernel: &crate::search::numeric::VectorKernel,
    targets: [(PartitionKey, &crate::storage::values::PartitionCentroid); 2],
    mut balance: split::SplitBalance,
    working_bytes: &mut usize,
) -> Result<Vec<(ChildEntry, PartitionKey)>> {
    let [(left, left_centroid), (right, right_centroid)] = targets;
    let mut moves = Vec::new();
    let limit = children.len().min(super::drain::DRAIN_BATCH_INTERNAL);
    for ordinal in 0..limit {
        let centroid_slice = children.centroid(ordinal);
        let mut trial = balance;
        let target = split::nearer_target(
            kernel,
            centroid_slice,
            left,
            left_centroid,
            right,
            right_centroid,
            &mut trial,
        )?;
        if moves
            .first()
            .is_some_and(|(_, receiver)| *receiver != target)
        {
            continue;
        }
        balance = trial;
        admit_plan_entry(&mut moves, centroid_slice.len(), working_bytes)?;
        moves.push((children.child_entry(ordinal), target));
    }
    Ok(moves)
}

async fn centroid<T: ReadOps>(
    read: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
) -> Result<crate::storage::values::PartitionCentroid> {
    expect_centroid(
        read.get(LogicalKey::Centroid {
            index: manifest.logical_index_id(),
            tree_key: tree.clone(),
            partition,
        })
        .await?,
    )?
    .ok_or_else(corrupt)
}

/// Protects all sources before the first topology edit and publishes in the same commit.
#[expect(
    clippy::too_many_arguments,
    reason = "prepared topology and optional snapshot discovery proof"
)]
async fn apply<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree: &TreeKey,
    source: PartitionKey,
    now: u64,
    removal: topology::SourceRemoval,
    edit: &Edit<'_>,
    graphs: &[PreparedGraphTransition],
    parent_proof: Option<topology::IncomingEdgeProof>,
) -> Result<Option<fixup::Advance>> {
    let parent = if let Some(proof) = parent_proof {
        if !proof.validate(txn, tree).await? {
            return Ok(None);
        }
        Some(proof.parent())
    } else {
        None
    };
    if !protect_sources(txn, graphs).await? {
        return Ok(None);
    }
    if let Edit::Drain {
        other_target: Some((partition, expected)),
        ..
    } = edit
    {
        let index = txn.require_manifest()?.logical_index_id();
        let actual = crate::storage::values::expect_header(
            txn.get_for_update(LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: *partition,
            })
            .await?,
        )?;
        if actual != Some(*expected) {
            return Ok(None);
        }
    }
    let outcome = match edit {
        Edit::Expose {
            left,
            right,
            centroids,
        } => match topology::expose_split_targets_with_parent(
            txn,
            tree,
            source,
            [(*left, centroids.left()), (*right, centroids.right())],
            now,
            parent,
        )
        .await?
        {
            topology::SplitExposure::Exposed => {
                fixup::Advance::split(Ok(split::Advance::Exposed {
                    left: *left,
                    right: *right,
                }))
            }
            _ => return Ok(None),
        },
        Edit::Drain {
            moves,
            movement,
            remaining,
            ..
        } => {
            let (moved, followups) = topology::relocate_child_entries_with_followups(
                txn,
                tree,
                source,
                moves.clone(),
                *movement,
            )
            .await?;
            if matches!(movement, topology::Movement::Split) {
                fixup::Advance::split(Ok(split::Advance::Drained {
                    moved,
                    remaining: *remaining,
                }))
            } else {
                fixup::Advance::Merge {
                    step: Ok(merge::Advance::Drained {
                        moved,
                        remaining: *remaining,
                    }),
                    followups,
                    no_ready_target: false,
                }
            }
        }
        Edit::SplitComplete { left, right } => {
            match topology::finalize_split_with_parent(txn, tree, source, now, removal, parent)
                .await?
            {
                topology::FinalizeOutcome::Finalized {
                    parent,
                    targets,
                    updated_parent,
                } => fixup::Advance::Split {
                    step: Ok(split::Advance::Completed {
                        left: *left,
                        right: *right,
                        parent,
                    }),
                    followups: fixup::split_followups(
                        txn.require_manifest()?.config(),
                        *left,
                        *right,
                        Some((targets, updated_parent)),
                    ),
                },
                _ => return Ok(None),
            }
        }
        Edit::MergeComplete => {
            match topology::finalize_merge_with_parent(txn, tree, source, removal, parent).await? {
                topology::FinalizeMergeOutcome::Finalized {
                    updated_parent: (parent, parent_header),
                } => {
                    let followups = if fixup::is_actionable(
                        txn.require_manifest()?.config(),
                        parent,
                        parent_header,
                    ) {
                        vec![parent]
                    } else {
                        Vec::new()
                    };
                    fixup::Advance::Merge {
                        step: Ok(merge::Advance::Completed),
                        followups,
                        no_ready_target: false,
                    }
                }
                topology::FinalizeMergeOutcome::AlreadyCompleted => fixup::Advance::Merge {
                    step: Ok(merge::Advance::Completed),
                    followups: Vec::new(),
                    no_ready_target: false,
                },
                _ => return Ok(None),
            }
        }
    };
    publish_batch(txn, graphs).await?;
    Ok(Some(outcome))
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Metric;
    use crate::storage::values::PartitionCentroid;

    #[test]
    fn plan_admission_rejects_before_growing_high_dimension_payload_buffers() {
        let dimensions = 16_384;
        let mut entries: Vec<ChildEntry> = Vec::new();
        let first_bytes = dimensions * 4 + 64 + 4 * std::mem::size_of::<ChildEntry>();
        let mut remaining = first_bytes - 1;
        assert_eq!(
            admit_plan_entry(&mut entries, dimensions, &mut remaining)
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded,
        );
        assert_eq!(remaining, first_bytes - 1);
        assert_eq!(entries.capacity(), 0);

        remaining = first_bytes;
        admit_plan_entry(&mut entries, dimensions, &mut remaining).unwrap();
        assert_eq!(remaining, 0);
        let capacity = entries.capacity();
        entries.resize_with(capacity, || {
            ChildEntry::new(PartitionKey::new(10).unwrap(), vec![0.0; dimensions])
        });
        let growth_bytes = dimensions * 4 + 64 + capacity * 2 * std::mem::size_of::<ChildEntry>();
        remaining = growth_bytes - 1;
        assert_eq!(
            admit_plan_entry(&mut entries, dimensions, &mut remaining)
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded,
        );
        assert_eq!(entries.capacity(), capacity);
        assert_eq!(entries.len(), capacity);
    }

    #[test]
    fn split_drain_rejects_high_dimension_copies_without_budget() {
        let dimensions = 16_384;
        let left = PartitionKey::new(2).unwrap();
        let right = PartitionKey::new(3).unwrap();
        let centers = [
            PartitionCentroid::new(vec![0.0; dimensions]),
            PartitionCentroid::new(vec![1.0; dimensions]),
        ];
        let children = InternalBody::try_from_child_entries(
            &[ChildEntry::new(
                PartitionKey::new(10).unwrap(),
                vec![0.0; dimensions],
            )],
            dimensions,
            &|| Ok(()),
        )
        .unwrap();
        let kernel =
            crate::search::numeric::VectorKernel::new(dimensions, Metric::L2, [7; 32]).unwrap();
        let mut remaining = dimensions * 4 - 1;
        assert_eq!(
            split_drain_moves(
                &children,
                &kernel,
                [(left, &centers[0]), (right, &centers[1])],
                split::SplitBalance::new(1, 0, 0, 0),
                &mut remaining,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::LimitExceeded,
        );
        assert_eq!(remaining, dimensions * 4 - 1);
    }

    #[test]
    fn split_batch_keeps_noncontiguous_children_for_one_receiver() {
        let left = PartitionKey::new(2).unwrap();
        let right = PartitionKey::new(3).unwrap();
        let centers = [
            PartitionCentroid::new(vec![0.0]),
            PartitionCentroid::new(vec![10.0]),
        ];
        let kernel = crate::search::numeric::VectorKernel::new(1, Metric::L2, [7; 32]).unwrap();
        for count in [8, super::super::drain::DRAIN_BATCH_INTERNAL + 4] {
            let children = InternalBody::try_from_child_entries(
                &(0..count)
                    .map(|i| {
                        ChildEntry::new(
                            PartitionKey::new(i as u64 + 10).unwrap(),
                            vec![if i % 2 == 0 { 0.0 } else { 10.0 }],
                        )
                    })
                    .collect::<Vec<_>>(),
                1,
                &|| Ok(()),
            )
            .unwrap();
            let mut working_bytes = usize::MAX;
            let moves = split_drain_moves(
                &children,
                &kernel,
                [(left, &centers[0]), (right, &centers[1])],
                split::SplitBalance::new(count as u32, 0, 0, 3),
                &mut working_bytes,
            )
            .unwrap();
            let expected = count.min(super::super::drain::DRAIN_BATCH_INTERNAL) / 2;
            assert_eq!(moves.len(), expected);
            for (ordinal, (entry, target)) in moves.into_iter().enumerate() {
                assert_eq!(entry.child().get(), ordinal as u64 * 2 + 10);
                assert_eq!(target, left);
            }
        }
    }
}
