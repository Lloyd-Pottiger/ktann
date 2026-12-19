//! Foreground mutation routing and whole-operation retry orchestration.
//!
//! One mutation operation — a single insert, upsert, or delete, or one atomic
//! batch — is validated in the API layer, pre-encoded once into immutable
//! canonical wire bytes, then runs here as a single-loop sequence of whole
//! attempts (ADR 0012). Each attempt opens a fresh write transaction,
//! update-protects and validates the Active Index Manifest, prefetches every
//! item's Record Location (its only per-record read) in the same round trip,
//! routes every insert/upsert through the current searchable topology, merges
//! the target leaves' Header prefetch with the remaining membership reads into
//! one combined snapshot read, and applies the typed atomic membership
//! operations in input order. One commit either installs every mutation or
//! none; there is no record revision, no partial outcome, and no repair
//! branch.
//!
//! - **Routing.** Insert and upsert targets come from one grouped descent per
//!   distinct Tree Key
//!   ([`routing::descend_leaves_for_write_preprocessed`]): a single-tree
//!   write with a warm root hint (or the zero-Tree-Key default) reads only the
//!   hinted root's `Header`, while cold or stale hints and multi-tree batches
//!   read `TreeManifest` for the authoritative root; every visited internal
//!   partition is read once per attempt, and all descent authority reads stay
//!   plain (`Snapshot`) regardless of `write_beam_size` so unchosen siblings
//!   and `DrainingSplit` sources are never protected; only the
//!   final chosen target leaves' structural `Header`s are protected after the
//!   combined prefetch. A descent that meets an empty non-root internal
//!   partition reselects a populated same-level `Ready` peer via bounded
//!   O(log N) descent; when none exists the attempt rolls back and retries
//!   under the shared [`RetryPolicy`], surfacing `ContentionExhausted` on
//!   exhaustion.
//! - **Writes.** Immutable `VectorRecord` and `OpaquePayload` bytes are
//!   pre-encoded once per operation in `PreparedRecord` (each `LeafEntry` is
//!   encoded per attempt against its routed target's `LeafCenter`) and queued
//!   via `put_raw_validated` without cloning or re-encoding vectors or payloads
//!   across retries.
//!   Commutative `LeafCounter` adds and `MaintenanceHint` puts accumulate per
//!   leaf in `LeafAccumulator::flush_actionable` and commit via `apply_final`
//!   in canonical key order, so concurrent batches writing the same leaf do
//!   not conflict on its count.
//! - **Retry.** A definite backend abort or `NoPopulatedPeer` discards every
//!   route and replays the complete operation from a fresh snapshot under one
//!   bounded contention policy (`writes::run_write_step`). A commit of unknown
//!   outcome is never retried and returns `CommitOutcomeUnknown`.
//! - **Errors.** Any item failure fails the whole operation with the input
//!   position attached and no partial outcomes. Cancellation and deadline are
//!   checked before every attempt and before commit; once commit starts, the
//!   real result wins.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{
    Error, ErrorKind, Mutation, MutationOutcome, PartitionKey, Record, Result, TreeId,
    VectorPrecision,
};
use crate::observe::labels::{MutationStage, Operation};
use crate::observe::metrics;
use crate::runtime::key_pool::KeyPool;
use crate::runtime::lifecycle::RetryPolicy;
use crate::runtime::{OperationContext, writes};
use crate::search::numeric::VectorKernel;
use crate::search::rabitq::{LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{self, TreeKey};
use crate::storage::values::wire::f16_bits_to_f32_finite;
use crate::storage::values::{
    IndexManifest, LeafCenterValue, LeafEntry, OpaquePayload, RecordLocation, TreeManifest,
    VectorRecord, source,
};
use crate::storage::{WriteLogicalTxn, membership, topology};

use super::routing;

/// The result of one committed mutation batch: per-item outcomes, newly
/// actionable partitions for immediate Fixup admission, and marked leaves
/// awaiting delayed local hint confirmation.
pub(crate) struct MutationReport {
    /// Per-item outcomes aligned to the validated input batch.
    pub(crate) outcomes: Vec<MutationOutcome>,
    /// Actionable `(TreeId, PartitionKey)` maintenance candidates emitted by
    /// `LeafAccumulator::flush_actionable`.
    pub(crate) maintenance: Vec<(TreeId, PartitionKey)>,
    /// Marked `(TreeId, PartitionKey)` leaves whose `MaintenanceHint` was
    /// staged without an immediate Fixup offer.
    pub(crate) confirm_hints: Vec<(TreeId, PartitionKey)>,
}

/// Process-local cache updates gathered during one write attempt and published
/// strictly after the transaction commits.
struct PostCommitUpdates {
    loaded_centers: LoadedLeafCenters,
    created_trees: Vec<(TreeKey, TreeId, PartitionKey)>,
}

/// Outcome of one [`apply_all`] attempt inside [`mutate`].
enum ApplyOutcome {
    /// Batch applied and committed cleanly.
    Done(MutationReport, PostCommitUpdates),
    /// Cold or exhausted [`KeyPool`] needs `needed` pre-reserved `TreeId`s
    /// outside the foreground transaction so concurrent writers share one
    /// serialized `KeyAllocator` advance.
    NeedsTreeIds(usize),
}

/// Runs one validated, non-empty mutation batch as a single-loop bounded
/// sequence of whole attempts.
///
/// `mutations` must already be validated against the handle's immutable
/// configuration; the public operations reject or short-circuit empty batches
/// before admission. The returned outcomes correspond to the inputs in order
/// and are produced only after the single atomic commit succeeds; any failure
/// returns one error for the entire operation.
pub(crate) async fn mutate<B: Backend>(
    context: &mut OperationContext<B>,
    handle_manifest: &IndexManifest,
    mutations: &[Mutation],
    retry: RetryPolicy,
    operation: Operation,
) -> Result<MutationReport> {
    let kernel = handle_manifest.vector_kernel()?;
    let prepared = prepare_all(handle_manifest, kernel, mutations)?;
    let prepared_ref = &prepared;
    let write_beam_size = context.write_beam_size();
    let cache = context.partition_cache();
    let cache_ref = &cache;
    let key_pool = context.key_pool_arc();
    let key_pool_ref = &key_pool;
    let backend = context.backend();
    let mut preallocated: Vec<TreeId> = Vec::new();
    let (report, post_commit) = loop {
        context.checkpoint()?;
        let outcome = writes::run_write_step_with_prefetch(
            backend.as_ref(),
            writes::WriteControl::Foreground(&mut *context),
            handle_manifest,
            &retry,
            operation,
            || initial_prefetch_keys(handle_manifest, mutations, prepared_ref, cache_ref),
            |txn| {
                // Take any preallocated IDs for this attempt; if the attempt
                // hits a retryable conflict, unused IDs stay valid gaps and
                // later attempts pop from the warm `KeyPool`.
                let attempt_ids = std::mem::take(&mut preallocated);
                writes::boxed_step(apply_all(
                    txn,
                    kernel,
                    mutations,
                    prepared_ref,
                    write_beam_size,
                    cache_ref,
                    key_pool_ref,
                    attempt_ids,
                ))
            },
        )
        .await?;
        match outcome {
            ApplyOutcome::Done(report, post_commit) => break (report, post_commit),
            ApplyOutcome::NeedsTreeIds(needed) => {
                context.checkpoint()?;
                preallocated = key_pool
                    .reserve_tree_ids(
                        backend.as_ref(),
                        handle_manifest,
                        needed,
                        &retry,
                        operation,
                        context.options.cancellation(),
                    )
                    .await?;
            }
        }
    };
    let index = handle_manifest.logical_index_id();
    for (tree_key, tree_id, root) in post_commit.created_trees {
        // Publish newly created `(tree_key -> (tree_id, root))` mappings only
        // post-commit so aborted tree creations never poison the root hints.
        cache.note_root(index, &tree_key, tree_id, root);
    }
    if !post_commit.loaded_centers.is_empty() {
        // Install immutable `LeafCenter`s only after the transaction definitely
        // committed, so uncommitted lazy tree creations never enter the cache.
        cache.install_leaf_centers(index, post_commit.loaded_centers);
    }
    Ok(report)
}

/// Builds the RTT-1 snapshot keys coalesced with Active Manifest validation for
/// one foreground mutation attempt:
/// - For every distinct `TreeKey` routed by `Insert`/`Upsert`: when warm in
///   `PartitionCache` root hints (or zero-Tree-Key default), its hinted root `Header` and
///   `LeafCounter` view keys; on a cache miss or in a multi-tree batch, its
///   `TreeManifest` key.
/// - Every item's `Location` key up to one read chunk.
///
/// The combined count stays bounded by [`membership::MEMBERSHIP_READ_CHUNK`]
/// (leaving room for the prepended `Manifest` key); overflow keys still resolve
/// cleanly through the normal chunked paths.
fn initial_prefetch_keys(
    manifest: &IndexManifest,
    mutations: &[Mutation],
    prepared: &[Option<PreparedRecord>],
    cache: &crate::search::cache::PartitionCache,
) -> Result<Vec<Bytes>> {
    let index = manifest.logical_index_id();
    // Reserve 1 slot for Manifest so the coalesced batch stays within one chunk.
    let cap = membership::MEMBERSHIP_READ_CHUNK.saturating_sub(1);
    let mut keys = Vec::new();
    let mut seen_trees: BTreeSet<&[u8]> = BTreeSet::new();
    let trees: Vec<&TreeKey> = prepared
        .iter()
        .flatten()
        .map(|item| &item.tree_key)
        .filter(|tree_key| seen_trees.insert(tree_key.as_bytes()))
        .collect();
    // Multi-tree batches also read every hinted tree's `TreeManifest` here so
    // the `route_all` warm-up finds stale hints without another round trip.
    let multi_tree = trees.len() > 1;
    for tree_key in trees {
        let hint = cache.root_hint(index, tree_key);
        let needed = match hint {
            Some(_) => 2 + usize::from(multi_tree),
            None => 1,
        };
        if keys.len() + needed > cap {
            break;
        }
        if let Some((tree_id, root)) = hint {
            keys.push(keys::header_key(index, tree_id, root).into());
            keys.push(keys::leaf_counter_key(index, tree_id, root).into());
        }
        if hint.is_none() || multi_tree {
            keys.push(keys::tree_manifest_key(index, tree_key).into());
        }
    }
    for mutation in mutations {
        if keys.len() >= cap {
            break;
        }
        keys.push(keys::location_key(index, mutation_id(mutation))?.into());
    }
    Ok(keys)
}

/// Newly decoded `LeafCenter`s collected during one write attempt for
/// post-commit publication into [`crate::search::cache::PartitionCache`].
type LoadedLeafCenters = Vec<(TreeId, PartitionKey, Arc<LeafCenter>)>;

/// Applies every mutation in input order inside the attempt transaction.
#[expect(
    clippy::too_many_arguments,
    reason = "attempt execution binds transaction, kernel, validated inputs, beam, caches, and key pool"
)]
async fn apply_all<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    kernel: &VectorKernel,
    mutations: &[Mutation],
    prepared: &[Option<PreparedRecord>],
    write_beam_size: u32,
    cache: &crate::search::cache::PartitionCache,
    key_pool: &KeyPool,
    mut preallocated: Vec<TreeId>,
) -> Result<writes::StepControl<ApplyOutcome>> {
    debug_assert_eq!(mutations.len(), prepared.len());
    let manifest = txn.require_manifest()?;

    let mut prefetch_timer = metrics::MutationStageAccumulator::new(MutationStage::Prefetch);
    let mut deferred = txn.mutations();

    // Grouped tree descent per distinct Tree Key; every authority read stays
    // plain until the membership write protects each target leaf's Header.
    // Newly created trees are staged into `deferred` without flushing
    // `txn.read_cache`, so multi-tree creation shares one combined mutation
    // batch and zero extra read round trips.
    let routing_timer = metrics::MutationStageAccumulator::started(MutationStage::Routing);
    let (targets, created_trees) = match route_all(
        txn,
        &mut deferred,
        kernel,
        prepared,
        write_beam_size,
        cache,
        key_pool,
        &mut preallocated,
    )
    .await?
    {
        RouteAll::Routed {
            targets,
            created_trees,
        } => (targets, created_trees),
        RouteAll::NeedsTreeIds(needed) => {
            return Ok(writes::StepControl::Noop(ApplyOutcome::NeedsTreeIds(
                needed,
            )));
        }
        // Routing staged only into `deferred` (dropped on retry); retry under
        // the shared bounded policy.
        RouteAll::NoPopulatedPeer => return Ok(writes::StepControl::Retry),
    };
    drop(routing_timer);

    let mut centers = LeafCenters::new();
    let mut leaves = membership::LeafAccumulator::new();
    let mut loaded_centers = LoadedLeafCenters::new();
    let mut post_commit_trees = Vec::with_capacity(created_trees.len());
    for created in created_trees {
        let center = Arc::new(created.center);
        leaves.note_created_leaf(created.tree_id, created.root, created.header);
        centers.insert((created.tree_id, created.root), Arc::clone(&center));
        loaded_centers.push((created.tree_id, created.root, center));
        post_commit_trees.push((created.tree_key, created.tree_id, created.root));
    }

    // One combined snapshot read of ALL remaining uncached membership keys
    // (target `Header` and `LeafCounter`, uncached target `LeafCenter`, and
    // any overflow `Location(id)` beyond RTT 1). Warm writes with cached
    // `LeafCenter`s satisfy every key from `read_cache` and issue zero backend
    // reads here; the membership write then checks and protects each target
    // `Header` from the cache.
    warm_combined(
        txn,
        manifest,
        cache,
        mutations,
        &targets,
        &leaves,
        &mut centers,
        &mut prefetch_timer,
    )
    .await;
    drop(prefetch_timer);

    let _apply_timer = metrics::MutationStageAccumulator::started(MutationStage::Apply);
    let mut writes = membership::WriteSinks {
        deferred: &mut deferred,
        leaves: &mut leaves,
    };
    let mut outcomes = Vec::with_capacity(mutations.len());
    for (position, mutation) in mutations.iter().enumerate() {
        let routed = prepared[position].as_ref().zip(targets[position]);
        let outcome = apply_one(
            txn,
            mutation,
            routed,
            &mut writes,
            &mut centers,
            &mut loaded_centers,
        )
        .await
        .map_err(|error| error.at_position(position))?;
        outcomes.push(outcome);
    }
    let flushed = leaves.flush_actionable(txn, &mut deferred)?;
    txn.apply_final(deferred).await?;
    Ok(writes::StepControl::Commit(ApplyOutcome::Done(
        MutationReport {
            outcomes,
            maintenance: flushed.actionable,
            confirm_hints: flushed.marked,
        },
        PostCommitUpdates {
            loaded_centers,
            created_trees: post_commit_trees,
        },
    )))
}

/// One Tree Key's routing group: the items routed together in one descent.
struct RouteGroup<'a> {
    tree_key: &'a TreeKey,
    /// The group's first input position, used for error attribution.
    first_position: usize,
    members: Vec<(usize, &'a PreparedRecord)>,
}

/// One lazily created tree staged into the attempt's `MutationBuilder`.
struct CreatedTree {
    tree_key: TreeKey,
    tree_id: TreeId,
    root: PartitionKey,
    header: crate::storage::values::PartitionHeader,
    center: LeafCenter,
}

/// The outcome of descending every Insert/Upsert item to its target leaf.
enum RouteAll {
    /// Every item descended to the target locations aligned to the input
    /// positions.
    Routed {
        targets: Vec<Option<RecordLocation>>,
        created_trees: Vec<CreatedTree>,
    },
    /// Lazy multi-tree creation needs `usize` pre-reserved `TreeId`s from
    /// [`KeyPool`] outside this foreground attempt.
    NeedsTreeIds(usize),
    /// An empty non-root internal partition blocked routing and no populated
    /// `Ready` same-level peer exists.
    NoPopulatedPeer,
}

/// Reads plain raw keys in bounded [`membership::MEMBERSHIP_READ_CHUNK`] batches,
/// warming `txn.read_cache` in input order.
async fn batch_get_raw_plain_chunked<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    keys: Vec<Bytes>,
) -> Result<Vec<Option<Bytes>>> {
    let mut values = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(membership::MEMBERSHIP_READ_CHUNK) {
        values.extend(txn.batch_get_raw(chunk.to_vec()).await?);
    }
    Ok(values)
}

/// Descends every Insert/Upsert item to its target leaf with one grouped
/// descent per distinct Tree Key, aligned to the input positions.
#[expect(
    clippy::too_many_arguments,
    reason = "grouped write routing binds txn, deferred builder, kernel, prepared records, beam, cache, and key pool"
)]
async fn route_all<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    deferred: &mut crate::storage::MutationBuilder<'_>,
    kernel: &VectorKernel,
    prepared: &[Option<PreparedRecord>],
    write_beam_size: u32,
    cache: &crate::search::cache::PartitionCache,
    key_pool: &KeyPool,
    preallocated: &mut Vec<TreeId>,
) -> Result<RouteAll> {
    let mut targets: Vec<Option<RecordLocation>> = vec![None; prepared.len()];
    let mut group_index: BTreeMap<&[u8], usize> = BTreeMap::new();
    let mut groups: Vec<RouteGroup<'_>> = Vec::new();
    for (position, prepared) in prepared.iter().enumerate() {
        let Some(prepared) = prepared else { continue };
        match group_index.get(prepared.tree_key.as_bytes()) {
            Some(&group) => groups[group].members.push((position, prepared)),
            None => {
                group_index.insert(prepared.tree_key.as_bytes(), groups.len());
                groups.push(RouteGroup {
                    tree_key: &prepared.tree_key,
                    first_position: position,
                    members: vec![(position, prepared)],
                });
            }
        }
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let hints: Vec<Option<(TreeId, PartitionKey)>> = groups
        .iter()
        .map(|group| cache.root_hint(index, group.tree_key))
        .collect();
    let mut absent_trees = vec![false; groups.len()];
    if groups.len() > 1 {
        // Warm every group in at most two chunked plain snapshot reads so each
        // descent below is served from the transaction-local cache: first each
        // `TreeManifest` plus the hinted root's view, then the actual root's
        // view wherever the manifest disagrees with the hint (cold or stale).
        // Groups whose `TreeManifest` key exceeds the backend limit are left
        // to their own descent, which reports `LimitExceeded` at their position.
        let max_key_bytes = txn.hard_limits().max_key_bytes;
        let mut warm_keys = Vec::with_capacity(groups.len() * 3);
        let mut manifest_slots = Vec::with_capacity(groups.len());
        for (group_idx, (group, hint)) in groups.iter().zip(&hints).enumerate() {
            if keys::tree_manifest_key_len(group.tree_key) > max_key_bytes {
                continue;
            }
            manifest_slots.push((group_idx, warm_keys.len()));
            warm_keys.push(Bytes::from(keys::tree_manifest_key(index, group.tree_key)));
            if let Some((tree_id, root)) = *hint {
                warm_keys.extend(topology::header_keys(index, tree_id, root));
            }
        }
        let values = batch_get_raw_plain_chunked(txn, warm_keys).await?;
        let mut root_keys = Vec::new();
        for (group_idx, pos) in manifest_slots {
            let Some(raw) = &values[pos] else {
                absent_trees[group_idx] = true;
                continue;
            };
            // Decode failures are left to the descent, which fails closed.
            if let Ok(tree) = TreeManifest::decode(manifest, raw)
                && hints[group_idx] != Some((tree.tree_id(), tree.root()))
            {
                root_keys.extend(topology::header_keys(index, tree.tree_id(), tree.root()));
            }
        }
        batch_get_raw_plain_chunked(txn, root_keys).await?;
    }
    let mut next_tree_id = || {
        preallocated
            .pop()
            .or_else(|| key_pool.try_pop_tree_id(index))
    };
    let mut created_trees = Vec::new();
    for (group_idx, (group, hint)) in groups.into_iter().zip(hints).enumerate() {
        let routings: Vec<&[f32]> = group
            .members
            .iter()
            .map(|(_, prepared)| &*prepared.routing)
            .collect();
        let (tree_id, actual_root, created, routes) =
            match routing::descend_leaves_for_write_preprocessed(
                txn,
                deferred,
                group.tree_key,
                kernel,
                &routings,
                write_beam_size,
                hint,
                cache,
                &mut next_tree_id,
            )
            .await
            .map_err(|error| error.at_position(group.first_position))?
            {
                routing::GroupedDescent::Routed {
                    tree_id,
                    root,
                    created,
                    routes,
                } => (tree_id, root, created, routes),
                routing::GroupedDescent::NeedsTreeId => {
                    let needed = absent_trees[group_idx..]
                        .iter()
                        .filter(|&&absent| absent)
                        .count()
                        .max(1);
                    return Ok(RouteAll::NeedsTreeIds(needed));
                }
                routing::GroupedDescent::NoPopulatedPeer => {
                    return Ok(RouteAll::NoPopulatedPeer);
                }
            };
        if let Some((header, center)) = created {
            created_trees.push(CreatedTree {
                tree_key: group.tree_key.clone(),
                tree_id,
                root: actual_root,
                header,
                center,
            });
        } else if hint != Some((tree_id, actual_root)) {
            cache.note_root(index, group.tree_key, tree_id, actual_root);
        }
        for ((position, _), route) in group.members.into_iter().zip(&routes) {
            targets[position] = Some(RecordLocation::new(tree_id, route.leaf()));
        }
    }
    Ok(RouteAll::Routed {
        targets,
        created_trees,
    })
}

/// Merges all remaining membership read keys across every tree and mutation
/// item into one combined snapshot read, warming `read_cache` without
/// protecting any key. Source leaves of upserts and deletes contribute no key:
/// membership follows the protected Record Location without reading them.
#[expect(
    clippy::too_many_arguments,
    reason = "combined membership warm-up binds txn, manifest, cache, mutations, targets, accumulator, centers, and stage timer"
)]
async fn warm_combined<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    cache: &crate::search::cache::PartitionCache,
    mutations: &[Mutation],
    targets: &[Option<RecordLocation>],
    leaves: &membership::LeafAccumulator,
    centers: &mut LeafCenters,
    prefetch_timer: &mut metrics::MutationStageAccumulator,
) {
    let index = manifest.logical_index_id();
    let mut keys = Vec::with_capacity(mutations.len().saturating_mul(2));

    // Every item's `Location`; those prefetched in RTT 1 are cache hits.
    for mutation in mutations {
        if let Ok(key) = keys::location_key(index, mutation_id(mutation)) {
            keys.push(Bytes::from(key));
        }
    }
    let target_leaves: BTreeSet<(TreeId, PartitionKey)> = targets
        .iter()
        .flatten()
        .map(|target| (target.tree_id(), target.leaf()))
        .collect();
    for &(tree_id, partition) in &target_leaves {
        // Newly created leaves are already staged in `deferred` and recorded
        // in `leaves` and `centers`.
        if !leaves.has_snapshot(tree_id, partition) {
            // The membership write checks and protects the target `Header`.
            keys.extend(topology::header_keys(index, tree_id, partition));
        }
        // Written entries are encoded against the target's immutable center;
        // serve from `PartitionCache` when resident to avoid a KV read.
        if centers.contains_key(&(tree_id, partition)) {
            continue;
        }
        if let Some(center) = cache.lookup_leaf_center(index, tree_id, partition) {
            centers.insert((tree_id, partition), center);
        } else {
            keys.push(Bytes::from(keys::leaf_center_key(
                index, tree_id, partition,
            )));
        }
    }

    if !keys.is_empty() {
        prefetch_timer.start();
        membership::warm_keys(txn, &keys).await;
        prefetch_timer.pause();
    }
}

/// The Record ID one mutation item writes or deletes.
fn mutation_id(mutation: &Mutation) -> &Bytes {
    match mutation {
        Mutation::Insert(record) | Mutation::Upsert(record) => record.id(),
        Mutation::Delete(id) => id,
    }
}

/// Decoded `LeafCenter`s of the attempt's target leaves, populated from
/// `PartitionCache` hits or read once per leaf from KV.
type LeafCenters = HashMap<(TreeId, PartitionKey), Arc<LeafCenter>>;

/// Encodes a routed record's Leaf Entry against its target leaf's
/// `LeafCenter`, served from `PartitionCache` or read through the attempt's
/// warmed cache.
///
/// The center is not protected: it is immutable until the leaf retires, and
/// retirement clears the leaf `Header` that the membership write protects.
async fn encode_routed_entry<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    centers: &mut LeafCenters,
    loaded_centers: &mut LoadedLeafCenters,
    prepared: &PreparedRecord,
    target: RecordLocation,
) -> Result<Bytes> {
    let manifest = txn.require_manifest()?;
    let slot = (target.tree_id(), target.leaf());
    let center = match centers.entry(slot) {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let raw = txn
                .get_raw(Bytes::from(keys::leaf_center_key(
                    manifest.logical_index_id(),
                    slot.0,
                    slot.1,
                )))
                .await?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let center = LeafCenterValue::decode(manifest, &raw)?;
            let center = Arc::new(center.into_center());
            loaded_centers.push((slot.0, slot.1, Arc::clone(&center)));
            entry.insert(center)
        }
    };
    prepared.encode_entry(manifest, center)
}

/// Applies one mutation item inside the attempt transaction, queueing every
/// write into the shared `writes` sinks.
async fn apply_one<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutation: &Mutation,
    routed: Option<(&PreparedRecord, RecordLocation)>,
    writes: &mut membership::WriteSinks<'_, '_>,
    centers: &mut LeafCenters,
    loaded_centers: &mut LoadedLeafCenters,
) -> Result<MutationOutcome> {
    match mutation {
        Mutation::Insert(_) => {
            let (prepared, target) = routed.ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let entry = encode_routed_entry(txn, centers, loaded_centers, prepared, target).await?;
            membership::insert_prepared_record(txn, writes, prepared.as_write(&entry), target)
                .await?;
            Ok(MutationOutcome::Inserted)
        }
        Mutation::Upsert(_) => {
            let (prepared, target) = routed.ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let entry = encode_routed_entry(txn, centers, loaded_centers, prepared, target).await?;
            let replaced =
                membership::upsert_prepared_record(txn, writes, prepared.as_write(&entry), target)
                    .await?;
            Ok(MutationOutcome::Upserted { replaced })
        }
        Mutation::Delete(id) => {
            let existed = membership::delete_record(txn, writes, id).await?.is_some();
            Ok(MutationOutcome::Deleted { existed })
        }
    }
}

/// Derives and pre-encodes every routed item's persistent projection once per
/// operation so retries perform zero cloning or re-encoding of vectors or
/// payloads.
fn prepare_all(
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    mutations: &[Mutation],
) -> Result<Vec<Option<PreparedRecord>>> {
    mutations
        .iter()
        .enumerate()
        .map(|(position, mutation)| match mutation {
            Mutation::Insert(record) | Mutation::Upsert(record) => {
                PreparedRecord::new(manifest, kernel, record)
                    .map(Some)
                    .map_err(|error| error.at_position(position))
            }
            Mutation::Delete(_) => Ok(None),
        })
        .collect()
}

/// The snapshot-independent pre-encoded projection of one caller Record: its
/// Tree Key, preprocessed routing vector, canonical wire bytes for immutable
/// persistent values, and pre-encoded non-Tree-Key leaf fields. The Leaf Entry
/// itself is encoded per attempt once routing fixes the target leaf, because
/// its RaBitQ code is relative to that leaf's `LeafCenter`.
struct PreparedRecord {
    id: Bytes,
    tree_key: TreeKey,
    routing: Box<[f32]>,
    encoded_record: Bytes,
    encoded_payload: Option<Bytes>,
    encoded_leaf_fields: Box<[u8]>,
}

impl PreparedRecord {
    /// Derives and pre-encodes one validated caller Record's persistent bytes.
    fn new(manifest: &IndexManifest, kernel: &VectorKernel, record: &Record) -> Result<Self> {
        let tree_key = source::project_tree_key(manifest, record.fields())?;
        let leaf_fields = manifest.project_leaf_fields(record.fields())?;
        let encoded_record =
            VectorRecord::encode_parts(manifest, record.vector(), record.fields())?;
        // Quantize-then-widen before preprocessing so routing, RaBitQ coding,
        // Cosine zero-norm checks, and `verify_partition` all observe the exact
        // persisted vector value.
        let routing = match manifest.config().vector_precision() {
            VectorPrecision::F32 => kernel.preprocess(record.vector())?,
            VectorPrecision::F16 => {
                let dim = manifest.config().dimension();
                let mut widened = Vec::with_capacity(dim);
                for &bytes in encoded_record[1..1 + dim * 2].as_chunks::<2>().0 {
                    widened.push(f16_bits_to_f32_finite(u16::from_le_bytes(bytes)));
                }
                kernel.preprocess_in_place(&mut widened)?;
                widened.into_boxed_slice()
            }
        };
        let encoded_payload = record
            .payload()
            .map(|p| OpaquePayload::encode_bytes(p))
            .transpose()?;
        let encoded_leaf_fields =
            LeafEntry::encode_fields(manifest, &leaf_fields)?.into_boxed_slice();
        Ok(Self {
            id: record.id().clone(),
            tree_key,
            routing,
            encoded_record,
            encoded_payload,
            encoded_leaf_fields,
        })
    }

    /// Encodes this record's Leaf Entry against the target leaf's center.
    fn encode_entry(&self, manifest: &IndexManifest, center: &LeafCenter) -> Result<Bytes> {
        let code = ValidatedRaBitQ::encode(&self.routing, center)?;
        LeafEntry::encode_from_fields(manifest, &self.encoded_leaf_fields, &code)
    }

    fn as_write<'a>(&'a self, encoded_entry: &'a Bytes) -> membership::PreparedWrite<'a> {
        membership::PreparedWrite {
            id: &self.id,
            encoded_record: &self.encoded_record,
            encoded_payload: self.encoded_payload.as_ref(),
            encoded_entry,
        }
    }
}
