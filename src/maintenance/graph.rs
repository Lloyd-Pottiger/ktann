//! Decoupled asynchronous partition-local HNSW graph maintenance.
//!
//! Internal partition topology transitions (`split` and `merge`) never
//! synchronously mutate persisted HNSW graphs. Instead:
//!
//! - When an internal `DrainingSplit` source reaches `entry_count == 0` on a
//!   Local Graph Index, `build_target_before_finalize` builds and commits
//!   each eligible `ReceivingSplit` target's graph in its own independent
//!   single-partition transaction before `finalize_split` promotes them to
//!   `Ready`.
//! - When a `Ready` internal partition lacks a graph (`graph_epoch == 0`),
//!   accumulates soft edit drift (`child_edits - graph_edits >= graph_drift_soft`),
//!   or shrinks below `GRAPH_MIN_NODES` with a stale graph (`graph_epoch > 0`),
//!   [`advance`] builds, rebuilds, or drops the persisted graph in a
//!   single-partition transaction.
//!
//! Commits require only monotonic `header.graph_epoch < build_epoch` (not
//! `cache_epoch == build_epoch`), never bump `header.cache_epoch`, never write
//! a `ChildDelta`, and reuse already-built `GraphRecords` in RAM across
//! `RetryableAbort` retries with zero CPU redo.

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::observe::labels::Operation;
use crate::runtime::graph_maintenance::GraphMaintenance;
use crate::runtime::{RetryPolicy, reads, writes};
use crate::search::cache;
use crate::search::local_hnsw::{
    body::InternalGraphBody,
    persistence::{self, GraphSource},
};
use crate::search::numeric::MetricKernel;
use crate::storage::backend::{Backend, ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::values::{
    GRAPH_MIN_NODES, IndexManifest, MAX_GRAPH_NODES, PartitionHeader, PartitionState,
    PartitionTransition, PersistentValue, expect_graph_descriptor, expect_header, expect_state,
};

use super::fixup::StepContext;

/// Bounded scan page limits used when loading a cold internal body for graph build.
const GRAPH_BODY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 4_096,
    byte_limit: 1_048_576,
};

/// What one decoupled asynchronous graph maintenance step did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Advance {
    /// No graph work was needed, the partition transitioned concurrently, or
    /// another local worker is already building this partition's graph.
    Idle,
    /// Built and published a complete partition-local HNSW graph at `graph_epoch`.
    Built {
        /// Snapshot `cache_epoch` published as `header.graph_epoch()`.
        graph_epoch: u64,
    },
    /// Dropped a stale persisted graph after the partition fell below
    /// `GRAPH_MIN_NODES`.
    Dropped,
}

/// Performs one decoupled graph build, drift rebuild, or stale-graph drop for
/// one partition.
pub async fn advance<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    retry: &RetryPolicy,
    graph: &GraphMaintenance,
) -> Result<Advance> {
    let Some(authority) =
        reads::open_authority_read(backend, manifest, tree_key, partition).await?
    else {
        return Ok(Advance::Idle);
    };
    let ctx = StepContext {
        retry,
        runtime: None,
        graph: Some(graph),
        cache: Some(graph.cache()),
        cancel: Some(graph.cancellation()),
        working_bytes: graph.working_bytes(),
    };
    advance_observed(backend, manifest, tree_key, partition, ctx, authority)
        .await
        .map(|(step, _)| step)
}

/// Runs one asynchronous graph step from an already-validated authority snapshot.
///
/// Returns `(step, still_actionable)` so the Runtime Fixup worker can settle
/// immediately with zero extra read RTT when the committed Header is healthy.
pub(crate) async fn advance_observed<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(Advance, bool)> {
    let header = authority.header;
    if manifest.config().local_graph().is_none()
        || header.level() <= 1
        || !matches!(authority.state, PartitionTransition::Ready { .. })
    {
        return Ok((Advance::Idle, false));
    }
    if header.entry_count() < GRAPH_MIN_NODES {
        drop(authority);
        if header.graph_epoch() == 0 {
            return Ok((Advance::Idle, false));
        }
        return drop_stale_graph(backend, manifest, tree_key, partition, ctx).await;
    }
    build_and_publish(
        backend, manifest, tree_key, partition, false, ctx, authority,
    )
    .await
}

/// Builds and commits an independent single-partition graph for one
/// `ReceivingSplit` internal target before `finalize_split` promotes it to
/// `Ready`.
///
/// A crash between target graph commits and `finalize_split` leaves the
/// persistent `MaintenanceHint` on the `DrainingSplit` source; recovery
/// observes already-built targets (`graph_epoch > 0`) as `Idle` and finishes
/// the remaining target and finalization cleanly.
pub(crate) async fn build_target_before_finalize<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    target: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<Advance> {
    if manifest.config().local_graph().is_none() {
        return Ok(Advance::Idle);
    }
    let Some(authority) = reads::open_authority_read(backend, manifest, tree_key, target).await?
    else {
        return Ok(Advance::Idle);
    };
    if authority.header.level() <= 1
        || !matches!(authority.state, PartitionTransition::ReceivingSplit { .. })
        || authority.header.graph_epoch() > 0
        || authority.header.entry_count() < GRAPH_MIN_NODES
    {
        return Ok(Advance::Idle);
    }
    build_and_publish(backend, manifest, tree_key, target, true, ctx, authority)
        .await
        .map(|(step, _)| step)
}

/// Reads the snapshot internal body (reusing warm cache or `ChildDelta`
/// catch-up), builds the HNSW graph off-transaction, and commits it under
/// livelock-free monotonic `graph_epoch < build_epoch` fencing.
async fn build_and_publish<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    allow_receiving_split: bool,
    ctx: StepContext<'_, B>,
    authority: reads::PartitionRead<'_, B::ReadTxn<'_>>,
) -> Result<(Advance, bool)> {
    let Some(graph_config) = manifest.config().local_graph() else {
        return Ok((Advance::Idle, false));
    };
    let build_header = authority.header;
    let state = authority.state;
    if build_header.level() <= 1 {
        return Ok((Advance::Idle, false));
    }
    let state_eligible = match state {
        PartitionTransition::Ready { .. } => true,
        PartitionTransition::ReceivingSplit { .. } => allow_receiving_split,
        _ => false,
    };
    if !state_eligible {
        return Ok((Advance::Idle, false));
    }
    let count = build_header.entry_count();
    let max_build_nodes = manifest
        .config()
        .max_internal_partition_entries()
        .min(MAX_GRAPH_NODES);
    if count < GRAPH_MIN_NODES || count > max_build_nodes {
        return Ok((Advance::Idle, false));
    }
    let needs_build = match state {
        PartitionTransition::ReceivingSplit { .. } => build_header.graph_epoch() == 0,
        PartitionTransition::Ready { .. } => {
            maintenance_hints::needs_graph_maintenance(manifest.config(), build_header)
        }
        _ => false,
    };
    if !needs_build {
        return Ok((Advance::Idle, false));
    }
    let build_epoch = build_header.cache_epoch();
    let build_edits = build_header.child_edits();
    if build_epoch == 0 || build_epoch <= build_header.graph_epoch() {
        return Err(Error::new(ErrorKind::Corruption));
    }

    let index = manifest.logical_index_id();
    let dedup_guard = match ctx.graph {
        Some(graph_maint) => match graph_maint.try_begin_rebuild(index, tree_key, partition)? {
            Some(guard) => Some(guard),
            None => return Ok((Advance::Idle, false)),
        },
        None => {
            check_cancel(ctx.cancel)?;
            None
        }
    };

    let mut read_txn = authority.txn;
    let body = cache::load_internal_body(
        &mut read_txn,
        manifest,
        tree_key,
        partition,
        build_header,
        ctx.cache,
        GRAPH_BODY_SCAN_LIMITS,
        &|| check_cancel(ctx.cancel),
    )
    .await?;
    drop(read_txn);

    let kernel = MetricKernel::new(manifest.config().dimension(), manifest.config().metric())?;
    let parameters = graph_config.parameters();
    let (prepared, _dedup_guard) = match ctx.graph {
        Some(graph_maint) => {
            let body_for_build = Arc::clone(&body);
            let tree_for_build = tree_key.clone();
            graph_maint
                .prepare(move |working_bytes, check| {
                    let source = GraphSource {
                        index,
                        tree: &tree_for_build,
                        parent: partition,
                        header: build_header,
                        parameters,
                    };
                    let built = persistence::build_records(
                        &body_for_build,
                        kernel,
                        source,
                        working_bytes,
                        check,
                    )?;
                    Ok((built, dedup_guard))
                })
                .await?
        }
        None => {
            let source = GraphSource {
                index,
                tree: tree_key,
                parent: partition,
                header: build_header,
                parameters,
            };
            let built =
                persistence::build_records(&body, kernel, source, ctx.working_bytes, &|| {
                    check_cancel(ctx.cancel)
                })?;
            (built, dedup_guard)
        }
    };

    // Commit reuses `prepared.records` in RAM across `RetryableAbort` retries
    // with zero CPU redo and requires only monotonic `graph_epoch < build_epoch`.
    let records = &prepared.records;
    let outcome = writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::GraphFixup,
        |txn| {
            writes::boxed_step(async move {
                commit_built_graph(
                    txn,
                    manifest,
                    tree_key,
                    partition,
                    build_header,
                    build_epoch,
                    build_edits,
                    allow_receiving_split,
                    records,
                )
                .await
            })
        },
    )
    .await?;

    if matches!(outcome.0, Advance::Built { .. })
        && let Some(partition_cache) = ctx.cache
        && partition_cache.capacity_bytes() > 0
    {
        let installed_header = build_header.with_graph_published(build_epoch, build_edits)?;
        let prepared_body = InternalGraphBody::prepared_from_body(
            body,
            kernel,
            prepared.graph,
            prepared.records.descriptor,
            installed_header,
        )?;
        cache::graph::install_prepared(
            partition_cache,
            manifest,
            tree_key.clone(),
            partition,
            prepared_body,
        );
    }

    Ok(outcome)
}

/// Stages one prebuilt graph under monotonic `header.graph_epoch < build_epoch`
/// fencing without bumping `header.cache_epoch` or writing a `ChildDelta`.
#[expect(
    clippy::too_many_arguments,
    reason = "single-attempt commit helper threading validated snapshot bounds and prebuilt records"
)]
async fn commit_built_graph<T: WriteTxn>(
    txn: &mut crate::storage::WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    build_header: PartitionHeader,
    build_epoch: u64,
    build_edits: u64,
    allow_receiving_split: bool,
    records: &persistence::GraphRecords,
) -> Result<writes::StepControl<(Advance, bool)>> {
    let index = manifest.logical_index_id();
    let keys = vec![
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        LogicalKey::State {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        LogicalKey::GraphDescriptor {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
    ];
    let mut values = txn.batch_get_for_update(keys).await?.into_iter();
    let (Some(header_val), Some(state_val), Some(desc_val)) =
        (values.next(), values.next(), values.next())
    else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let (header, state) = match (expect_header(header_val)?, expect_state(state_val)?) {
        (Some(header), Some(state)) => (header, state),
        (None, None) => return Ok(writes::StepControl::Noop((Advance::Idle, false))),
        _ => return Err(Error::new(ErrorKind::Corruption)),
    };
    if header.state() != state.state() {
        return Err(Error::new(ErrorKind::Corruption));
    }
    if header.level() != build_header.level() {
        if partition == PartitionKey::ROOT && header.level() > build_header.level() {
            return Ok(writes::StepControl::Noop((Advance::Idle, false)));
        }
        return Err(Error::new(ErrorKind::Corruption));
    }
    let state_ok = match state {
        PartitionTransition::Ready { .. } => true,
        PartitionTransition::ReceivingSplit { .. } => allow_receiving_split,
        _ => false,
    };
    if !state_ok || header.entry_count() < GRAPH_MIN_NODES {
        return Ok(writes::StepControl::Noop((Advance::Idle, false)));
    }
    if header.graph_epoch() >= build_epoch {
        return Ok(writes::StepControl::Noop((Advance::Idle, false)));
    }
    if header.cache_epoch() < build_epoch || header.child_edits() < build_edits {
        return Err(Error::new(ErrorKind::Corruption));
    }

    let old_chunks = match (header.graph_epoch(), expect_graph_descriptor(desc_val)?) {
        (0, None) => 0_u32,
        (epoch, Some(desc)) if epoch > 0 && desc.epoch == epoch => desc.chunks(),
        _ => return Err(Error::new(ErrorKind::Corruption)),
    };

    let updated_header = header.with_graph_published(build_epoch, build_edits)?;
    let new_chunks = records.descriptor.chunks();

    let mut mutations = txn.mutations();
    mutations.put(
        LogicalKey::GraphDescriptor {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::GraphDescriptor(records.descriptor.clone()),
    )?;
    for (ordinal, chunk) in records.chunks() {
        mutations.put(
            LogicalKey::GraphChunk {
                index,
                tree_key: tree_key.clone(),
                partition,
                chunk: ordinal,
            },
            PersistentValue::GraphChunk(chunk),
        )?;
    }
    for stale_chunk in new_chunks..old_chunks {
        mutations.delete(LogicalKey::GraphChunk {
            index,
            tree_key: tree_key.clone(),
            partition,
            chunk: stale_chunk,
        })?;
    }
    mutations.put(
        LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::PartitionHeader(updated_header),
    )?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        partition,
        header,
        updated_header,
    )?;
    txn.apply_final(mutations).await?;

    let recheck = maintenance_hints::is_actionable(manifest.config(), partition, updated_header);
    Ok(writes::StepControl::Commit((
        Advance::Built {
            graph_epoch: build_epoch,
        },
        recheck,
    )))
}

/// Drops persisted graph keys from a `Ready` internal partition whose exact
/// `entry_count` fell below `GRAPH_MIN_NODES`, without bumping `cache_epoch`.
async fn drop_stale_graph<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    ctx: StepContext<'_, B>,
) -> Result<(Advance, bool)> {
    let index = manifest.logical_index_id();
    writes::run_write_step(
        backend,
        writes::WriteControl::Background(ctx.cancel),
        manifest,
        ctx.retry,
        Operation::GraphFixup,
        |txn| {
            writes::boxed_step(async move {
                let keys = vec![
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    },
                    LogicalKey::State {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    },
                    LogicalKey::GraphDescriptor {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    },
                ];
                let mut values = txn.batch_get_for_update(keys).await?.into_iter();
                let (Some(header_val), Some(state_val), Some(desc_val)) =
                    (values.next(), values.next(), values.next())
                else {
                    return Err(Error::new(ErrorKind::Backend));
                };
                let (header, state) = match (expect_header(header_val)?, expect_state(state_val)?) {
                    (Some(header), Some(state)) => (header, state),
                    (None, None) => return Ok(writes::StepControl::Noop((Advance::Idle, false))),
                    _ => return Err(Error::new(ErrorKind::Corruption)),
                };
                if header.state() != state.state() {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                if header.level() <= 1
                    || header.state() != PartitionState::Ready
                    || header.entry_count() >= GRAPH_MIN_NODES
                    || header.graph_epoch() == 0
                {
                    return Ok(writes::StepControl::Noop((Advance::Idle, false)));
                }
                let Some(desc) = expect_graph_descriptor(desc_val)? else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                if desc.epoch != header.graph_epoch() {
                    return Err(Error::new(ErrorKind::Corruption));
                }

                let updated_header = header.with_graph_dropped()?;
                let mut mutations = txn.mutations();
                mutations.delete(LogicalKey::GraphDescriptor {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                })?;
                for chunk in 0..desc.chunks() {
                    mutations.delete(LogicalKey::GraphChunk {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                        chunk,
                    })?;
                }
                mutations.put(
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    },
                    PersistentValue::PartitionHeader(updated_header),
                )?;
                maintenance_hints::stage_transition(
                    &mut mutations,
                    manifest.config(),
                    index,
                    tree_key,
                    partition,
                    header,
                    updated_header,
                )?;
                txn.apply_final(mutations).await?;

                let recheck =
                    maintenance_hints::is_actionable(manifest.config(), partition, updated_header);
                Ok(writes::StepControl::Commit((Advance::Dropped, recheck)))
            })
        },
    )
    .await
}

fn check_cancel(cancel: Option<&CancellationToken>) -> Result<()> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::new(ErrorKind::Cancelled));
    }
    Ok(())
}
