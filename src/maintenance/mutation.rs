//! Foreground mutation routing and whole-operation retry orchestration.
//!
//! One mutation operation — a single insert, upsert, or delete, or one atomic
//! batch — is validated in the API layer, pre-encoded once into immutable
//! canonical wire bytes, then runs here as a single-loop sequence of whole
//! attempts (ADR 0012). Each attempt opens a fresh write transaction,
//! update-protects and validates the Active Index Manifest, hoists any
//! upsert/delete Record/Location reads into the earliest round trip, routes
//! every insert/upsert through the current searchable topology, merges route
//! validation and membership prefetch into one combined snapshot read, and
//! applies the typed atomic membership operations in input order. One
//! commit either installs every mutation or none; there is no record revision,
//! no partial outcome, and no repair branch.
//!
//! - **Routing.** Insert and upsert targets come from one grouped descent per
//!   distinct Tree Key
//!   ([`routing::descend_leaves_for_write_preprocessed`]): steady-state trees
//!   read only `Header(ROOT)` (never `TreeManifest`), every visited internal
//!   partition is read once per attempt, and all descent authority reads stay
//!   plain (`Snapshot`) regardless of `write_beam_size` so unchosen siblings
//!   and `DrainingSplit` / `Merging` sources are never protected; only the
//!   final chosen target leaves' structural `Header`s are protected after the
//!   combined prefetch. A descent that meets a `Merging` partition reselects a current
//!   same-level `Ready` target via bounded O(log N) descent (ADR 0008); when
//!   no `Ready` target exists the attempt rolls back and retries under the
//!   shared [`RetryPolicy`], surfacing `ContentionExhausted` on exhaustion.
//! - **Writes.** Immutable `VectorRecord` and `OpaquePayload` bytes are
//!   pre-encoded once per operation in `PreparedRecord` (each `LeafEntry` is
//!   encoded per attempt against its routed target's `LeafCenter`) and queued
//!   via `put_raw_validated` without cloning or re-encoding vectors or payloads
//!   across retries.
//!   Commutative `LeafCounter` adds and `MaintenanceHint` puts accumulate per
//!   leaf in `LeafAccumulator::flush_actionable` and commit via `apply_final`
//!   in canonical key order, so concurrent batches writing the same leaf do
//!   not conflict on its count.
//! - **Retry.** A definite backend abort or `NoReadyMergeTarget` discards every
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
    Error, ErrorKind, Mutation, MutationOutcome, PartitionKey, Record, Result, TreeId, Value,
};
use crate::observe::labels::{MutationStage, Operation};
use crate::observe::metrics;
use crate::runtime::key_pool::KeyPool;
use crate::runtime::lifecycle::RetryPolicy;
use crate::runtime::{OperationContext, writes};
use crate::search::numeric::VectorKernel;
use crate::search::rabitq::{LeafCenter, ValidatedRaBitQ};
use crate::storage::backend::{Backend, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    IndexManifest, RecordLocation, StoredHeader, TreeManifest, ValueCodec, expect_leaf_center,
    source,
};
use crate::storage::{WriteLogicalTxn, membership, topology};

use super::routing;

/// The result of one committed mutation batch: per-item outcomes and the
/// newly actionable partitions to offer to demand-driven maintenance.
pub(crate) struct MutationReport {
    /// Per-item outcomes aligned to the validated input batch.
    pub(crate) outcomes: Vec<MutationOutcome>,
    /// Actionable `(TreeId, PartitionKey)` maintenance candidates emitted by
    /// `LeafAccumulator::flush_actionable`.
    pub(crate) maintenance: Vec<(TreeId, PartitionKey)>,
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
    let root_hints = context.root_hints_arc();
    let root_hints_ref = &root_hints;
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
            || initial_prefetch_keys(handle_manifest, mutations, prepared_ref, root_hints_ref),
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
                    root_hints_ref,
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
        // post-commit so aborted tree creations never poison `RootHintCache`.
        root_hints.note(index, &tree_key, tree_id, root);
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
///   `RootHintCache` (or zero-Tree-Key default), its hinted root `Header` and
///   `LeafCounter` view keys; on a multi-tree cache miss, its `TreeManifest` key.
/// - `Insert` `Record` keys and `Upsert`/`Delete` `[Record, Location]` keys up
///   to one read chunk.
///
/// The combined count stays bounded by [`membership::MEMBERSHIP_READ_CHUNK`]
/// (leaving room for the prepended `Manifest` key); overflow keys still resolve
/// cleanly through the normal chunked paths.
fn initial_prefetch_keys(
    manifest: &IndexManifest,
    mutations: &[Mutation],
    prepared: &[Option<PreparedRecord>],
    root_hints: &crate::runtime::root_hints::RootHintCache,
) -> Result<Vec<Bytes>> {
    let index = manifest.logical_index_id();
    // Reserve 1 slot for Manifest so the coalesced batch stays within one chunk.
    let cap = membership::MEMBERSHIP_READ_CHUNK.saturating_sub(1);
    let mut keys = Vec::new();
    let mut seen_trees: BTreeSet<&[u8]> = BTreeSet::new();
    for item in prepared.iter().flatten() {
        if !seen_trees.insert(item.tree_key.as_bytes()) {
            continue;
        }
        match root_hints.get(index, &item.tree_key) {
            Some((tree_id, hint)) => {
                if keys.len() + 2 > cap {
                    break;
                }
                keys.push(keys::header_key(index, tree_id, hint).into());
                keys.push(keys::leaf_counter_key(index, tree_id, hint).into());
            }
            None => {
                if keys.len() + 1 > cap {
                    break;
                }
                keys.push(keys::tree_manifest_key(index, &item.tree_key).into());
            }
        }
    }
    for mutation in mutations {
        match mutation {
            Mutation::Insert(record) => {
                if keys.len() + 1 > cap {
                    break;
                }
                keys.push(keys::record_key(index, record.id())?.into());
            }
            Mutation::Upsert(record) => {
                if keys.len() + 2 > cap {
                    break;
                }
                keys.push(keys::record_key(index, record.id())?.into());
                keys.push(keys::location_key(index, record.id())?.into());
            }
            Mutation::Delete(id) => {
                if keys.len() + 2 > cap {
                    break;
                }
                keys.push(keys::record_key(index, id)?.into());
                keys.push(keys::location_key(index, id)?.into());
            }
        }
    }
    Ok(keys)
}

/// Pre-routed Record/Location lookup state hoisted into the earliest RTT for
/// batches containing `Upsert` or `Delete` items.
struct HoistedLocations {
    /// Per-position hoisted location result:
    /// - `Insert`: `Ok(None)`
    /// - `Upsert`: `Ok(None | Some(loc))`, or `Err(Corruption)` deferred to
    ///   exact input position in `apply_one` so earlier errors take precedence
    /// - `Delete`: `Ok(Some(loc))` when both `Record(id)` and `Location(id)`
    ///   validated cleanly; otherwise `Ok(None)` so `delete_record_in_batch`
    ///   enforces `NotFound` vs `Corruption` semantics at exact position.
    expected: Vec<Result<Option<RecordLocation>>>,
    /// Whether `Insert` items had their `Record(id)` lock piggybacked into the
    /// hoisted RTT.
    piggybacked_inserts: bool,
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
    root_hints: &crate::runtime::root_hints::RootHintCache,
    key_pool: &KeyPool,
    mut preallocated: Vec<TreeId>,
) -> Result<writes::StepControl<ApplyOutcome>> {
    debug_assert_eq!(mutations.len(), prepared.len());
    let manifest = txn.require_manifest()?;

    // RTT 1 (Upsert/Delete/mixed batches): hoist `[Record(id), Location(id)]`
    // `for_update` into the earliest round trip (and piggyback Insert
    // `Record(id)` for free). Insert-only batches skip this RTT and fold
    // `Record(id)` into the combined validation + prefetch RTT after descent.
    let mut prefetch_timer = metrics::MutationStageAccumulator::new(MutationStage::Prefetch);
    let hoisted = hoist_record_locations(txn, manifest, mutations, &mut prefetch_timer).await?;

    // Grouped tree descent per distinct Tree Key (without issuing a separate
    // per-tree validation RTT yet).
    let routing_timer = metrics::mutation_stage_started(MutationStage::Routing);
    let (routed_groups, targets, created_trees) = match route_all(
        txn,
        kernel,
        prepared,
        write_beam_size,
        cache,
        root_hints,
        key_pool,
        &mut preallocated,
    )
    .await?
    {
        RouteAll::Routed {
            groups,
            targets,
            created_trees,
        } => (groups, targets, created_trees),
        RouteAll::NeedsTreeIds(needed) => {
            return Ok(writes::StepControl::Noop(ApplyOutcome::NeedsTreeIds(
                needed,
            )));
        }
        // Routing queued no writes (except possibly lazy tree creation which
        // rolls back with the attempt); retry under the shared bounded policy.
        RouteAll::NoReadyMergeTarget => return Ok(writes::StepControl::Retry),
    };
    drop(routing_timer);

    // One combined snapshot read of ALL remaining uncached route validation and
    // membership keys (`Header(target)`, uncached target `LeafCenter`, target
    // and source `LeafCounter`, source `LeafEntry`, cross-leaf / delete source
    // `Header`, and any overflow `Record(id)` beyond RTT 1). Warm inserts and
    // new-ID upserts with cached `LeafCenter`s satisfy every key from
    // `read_cache` and issue zero backend reads here.
    let mut centers = LeafCenters::new();
    warm_combined(
        txn,
        manifest,
        cache,
        mutations,
        &routed_groups,
        &targets,
        &hoisted.expected,
        hoisted.piggybacked_inserts,
        &mut centers,
        &mut prefetch_timer,
    )
    .await;
    drop(prefetch_timer);

    // Validate all routed leaves from `txn.read_cache` (0 backend RTTs).
    for &(tree_id, first_position, ref routes) in &routed_groups {
        routing::validate_routes_for_write(txn, manifest, tree_id, routes)
            .await
            .map_err(|error| error.at_position(first_position))?;
    }

    let _apply_timer = metrics::mutation_stage_started(MutationStage::Apply);
    let mut deferred = txn.mutations();
    let mut leaves = membership::LeafAccumulator::new();
    let mut writes = membership::WriteSinks {
        deferred: &mut deferred,
        leaves: &mut leaves,
    };
    let mut outcomes = Vec::with_capacity(mutations.len());
    let mut loaded_centers = LoadedLeafCenters::new();
    for (position, (mutation, expected)) in mutations.iter().zip(hoisted.expected).enumerate() {
        let expected = expected.map_err(|error| error.at_position(position))?;
        let routed = prepared[position].as_ref().zip(targets[position]);
        let outcome = apply_one(
            txn,
            mutation,
            routed,
            expected,
            &mut writes,
            &mut centers,
            &mut loaded_centers,
        )
        .await
        .map_err(|error| error.at_position(position))?;
        outcomes.push(outcome);
    }
    let maintenance = leaves.flush_actionable(txn, &mut deferred)?;
    txn.apply_final(deferred).await?;
    Ok(writes::StepControl::Commit(ApplyOutcome::Done(
        MutationReport {
            outcomes,
            maintenance,
        },
        PostCommitUpdates {
            loaded_centers,
            created_trees,
        },
    )))
}

/// Hoists `[Record(id), Location(id)]` `for_update` into the earliest RTT for
/// any batch containing `Upsert` or `Delete` mutations (piggybacking `Insert`
/// `Record(id)` locks into the same batch). Pure `Insert` batches perform zero
/// reads here and fold `Record(id)` into the combined post-descent RTT.
async fn hoist_record_locations<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    mutations: &[Mutation],
    prefetch_timer: &mut metrics::MutationStageAccumulator,
) -> Result<HoistedLocations> {
    let mut expected: Vec<Result<Option<RecordLocation>>> =
        (0..mutations.len()).map(|_| Ok(None)).collect();
    let has_lookup = mutations
        .iter()
        .any(|mutation| matches!(mutation, Mutation::Upsert(_) | Mutation::Delete(_)));
    if !has_lookup {
        return Ok(HoistedLocations {
            expected,
            piggybacked_inserts: false,
        });
    }

    prefetch_timer.start();
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(manifest);
    let mut keys = Vec::with_capacity(mutations.len().saturating_mul(2));
    for mutation in mutations {
        match mutation {
            Mutation::Insert(record) => keys.push(LogicalKey::Record {
                index,
                id: record.id().clone(),
            }),
            Mutation::Upsert(record) => {
                keys.push(LogicalKey::Record {
                    index,
                    id: record.id().clone(),
                });
                keys.push(LogicalKey::Location {
                    index,
                    id: record.id().clone(),
                });
            }
            Mutation::Delete(id) => {
                keys.push(LogicalKey::Record {
                    index,
                    id: id.clone(),
                });
                keys.push(LogicalKey::Location {
                    index,
                    id: id.clone(),
                });
            }
        }
    }

    let mut raw_values = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(membership::MEMBERSHIP_READ_CHUNK) {
        raw_values.extend(txn.batch_get_raw_for_update(chunk.to_vec()).await?);
    }
    prefetch_timer.pause();
    let mut raw_iter = raw_values.into_iter();
    for (position, mutation) in mutations.iter().enumerate() {
        match mutation {
            Mutation::Insert(_) => {
                let _ = raw_iter
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
            }
            Mutation::Upsert(_) => {
                let raw_record = raw_iter
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                let raw_location = raw_iter
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                expected[position] =
                    membership::classify_raw_location_pair(codec, raw_record, raw_location);
            }
            Mutation::Delete(_) => {
                let raw_record = raw_iter
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                let raw_location = raw_iter
                    .next()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                // Only cache cleanly decoded delete locations; half-present or
                // corrupt pairs defer to `delete_record_in_batch` so the
                // checked delete path preserves `NotFound` vs `Corruption`.
                if let Ok(Some(location)) =
                    membership::classify_raw_location_pair(codec, raw_record, raw_location)
                {
                    expected[position] = Ok(Some(location));
                }
            }
        }
    }

    Ok(HoistedLocations {
        expected,
        piggybacked_inserts: true,
    })
}

/// One Tree Key's routing group: the items routed together in one descent.
struct RouteGroup<'a> {
    tree_key: &'a TreeKey,
    /// The group's first input position, used for error attribution.
    first_position: usize,
    members: Vec<(usize, &'a PreparedRecord)>,
}

/// The outcome of descending every Insert/Upsert item to its target leaf.
enum RouteAll {
    /// Every item descended, retaining per-tree routes for combined
    /// validation and target locations aligned to the input positions.
    Routed {
        groups: Vec<(TreeId, usize, Vec<routing::Route>)>,
        targets: Vec<Option<RecordLocation>>,
        created_trees: Vec<(TreeKey, TreeId, PartitionKey)>,
    },
    /// Lazy multi-tree creation needs `usize` pre-reserved `TreeId`s from
    /// [`KeyPool`] outside this foreground attempt.
    NeedsTreeIds(usize),
    /// A `Merging` leaf blocked routing and no `Ready` same-level target
    /// exists.
    NoReadyMergeTarget,
}

/// Reads plain raw keys in bounded [`membership::MEMBERSHIP_READ_CHUNK`] batches,
/// warming `txn.read_cache` in input order.
async fn batch_get_raw_plain_chunked<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    keys: Vec<LogicalKey>,
) -> Result<Vec<Option<Bytes>>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    if keys.len() <= membership::MEMBERSHIP_READ_CHUNK {
        return txn.batch_get_raw_plain(keys).await;
    }
    let mut values = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(membership::MEMBERSHIP_READ_CHUNK) {
        values.extend(txn.batch_get_raw_plain(chunk.to_vec()).await?);
    }
    Ok(values)
}

/// Descends every Insert/Upsert item to its target leaf with one grouped
/// descent per distinct Tree Key, aligned to the input positions.
#[expect(
    clippy::too_many_arguments,
    reason = "grouped multi-tree routing binds txn, kernel, prepared records, beam, caches, key pool, and preallocated TreeIds"
)]
async fn route_all<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    kernel: &VectorKernel,
    prepared: &[Option<PreparedRecord>],
    write_beam_size: u32,
    cache: &crate::search::cache::PartitionCache,
    root_hints: &crate::runtime::root_hints::RootHintCache,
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
        .map(|group| root_hints.get(index, group.tree_key))
        .collect();
    let mut absent_trees = vec![false; groups.len()];
    if groups.len() > 1 {
        // Warm every hinted root's complete view (Header + LeafCounter) and
        // every unhinted tree's TreeManifest in chunked plain snapshot batches,
        // skipping any oversized key so per-group descent attributes
        // LimitExceeded to its exact input position.
        enum WarmSlot {
            Hinted { group_idx: usize, header_pos: usize },
            Manifest { group_idx: usize, pos: usize },
        }
        let max_key_bytes = txn.hard_limits().max_key_bytes;
        let header_fits = keys::PARTITION_METADATA_KEY_LEN <= max_key_bytes;
        let mut warm_keys = Vec::with_capacity(groups.len() * 2);
        let mut slots = Vec::with_capacity(groups.len());
        for (idx, (group, hint)) in groups.iter().zip(&hints).enumerate() {
            match *hint {
                Some((tree_id, root)) if header_fits => {
                    slots.push(WarmSlot::Hinted {
                        group_idx: idx,
                        header_pos: warm_keys.len(),
                    });
                    warm_keys.extend(topology::header_keys(index, tree_id, root));
                }
                None if keys::tree_manifest_key_len(group.tree_key) <= max_key_bytes => {
                    slots.push(WarmSlot::Manifest {
                        group_idx: idx,
                        pos: warm_keys.len(),
                    });
                    warm_keys.push(LogicalKey::TreeManifest {
                        index,
                        tree_key: group.tree_key.clone(),
                    });
                }
                _ => {}
            }
        }
        let values = batch_get_raw_plain_chunked(txn, warm_keys).await?;
        let mut stale_manifests = Vec::new();
        let mut stale_group_indices = Vec::new();
        let mut discovered_roots = Vec::new();
        for slot in slots {
            match slot {
                WarmSlot::Hinted {
                    group_idx,
                    header_pos,
                } => {
                    let is_valid_root = values[header_pos].as_ref().is_some_and(|raw| {
                        hints[group_idx].is_some_and(|(_, root)| {
                            StoredHeader::decode_raw_for_partition(root, raw.clone())
                                .is_ok_and(StoredHeader::is_root)
                        })
                    });
                    if !is_valid_root
                        && keys::tree_manifest_key_len(groups[group_idx].tree_key) <= max_key_bytes
                    {
                        stale_group_indices.push(group_idx);
                        stale_manifests.push(LogicalKey::TreeManifest {
                            index,
                            tree_key: groups[group_idx].tree_key.clone(),
                        });
                    }
                }
                WarmSlot::Manifest { group_idx, pos } => match &values[pos] {
                    Some(raw) => {
                        if let Ok(tm) = TreeManifest::decode_raw_for_index(manifest, raw.clone()) {
                            discovered_roots.push((tm.tree_id(), tm.root()));
                        }
                    }
                    None => absent_trees[group_idx] = true,
                },
            }
        }
        if !stale_manifests.is_empty() {
            let stale_values = batch_get_raw_plain_chunked(txn, stale_manifests).await?;
            for (group_idx, raw_opt) in stale_group_indices.into_iter().zip(stale_values) {
                match raw_opt {
                    Some(raw) => {
                        if let Ok(tm) = TreeManifest::decode_raw_for_index(manifest, raw) {
                            discovered_roots.push((tm.tree_id(), tm.root()));
                        }
                    }
                    None => absent_trees[group_idx] = true,
                }
            }
        }
        // Batch-warm every newly discovered root's `[Header, LeafCounter]` so
        // cold or stale-hint multi-tree batches pay O(1) root RTTs instead of O(G).
        if !discovered_roots.is_empty() && header_fits {
            let mut root_keys = Vec::with_capacity(discovered_roots.len() * 2);
            for (tree_id, root) in discovered_roots {
                root_keys.extend(topology::header_keys(index, tree_id, root));
            }
            let _ = batch_get_raw_plain_chunked(txn, root_keys).await?;
        }
    }
    let mut id_provider = routing::TreeIdProvider::Pooled {
        pool: key_pool,
        index,
        preallocated,
    };
    let mut routed_groups = Vec::with_capacity(groups.len());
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
                group.tree_key,
                kernel,
                &routings,
                write_beam_size,
                hint,
                cache,
                &mut id_provider,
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
                routing::GroupedDescent::NoReadyMergeTarget => {
                    return Ok(RouteAll::NoReadyMergeTarget);
                }
            };
        if created {
            created_trees.push((group.tree_key.clone(), tree_id, actual_root));
        } else if hint != Some((tree_id, actual_root)) {
            root_hints.note(index, group.tree_key, tree_id, actual_root);
        }
        for ((position, _), route) in group.members.into_iter().zip(&routes) {
            targets[position] = Some(RecordLocation::new(tree_id, route.leaf()));
        }
        routed_groups.push((tree_id, group.first_position, routes));
    }
    Ok(RouteAll::Routed {
        groups: routed_groups,
        targets,
        created_trees,
    })
}

/// Merges all route validation keys and all remaining membership read keys
/// across every tree and mutation item into one combined snapshot read,
/// warming `read_cache` without protecting any key.
#[expect(
    clippy::too_many_arguments,
    reason = "coalesces route validation and remaining membership keys into one batch while skipping cached LeafCenters"
)]
async fn warm_combined<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    cache: &crate::search::cache::PartitionCache,
    mutations: &[Mutation],
    routed_groups: &[(TreeId, usize, Vec<routing::Route>)],
    targets: &[Option<RecordLocation>],
    expected: &[Result<Option<RecordLocation>>],
    piggybacked_inserts: bool,
    centers: &mut LeafCenters,
    prefetch_timer: &mut metrics::MutationStageAccumulator,
) {
    let index = manifest.logical_index_id();
    let mut keys = Vec::with_capacity(mutations.len().saturating_mul(3));

    for &(tree_id, _, ref routes) in routed_groups {
        routing::collect_write_validation_keys(manifest, tree_id, routes, &mut keys);
    }

    // Leaves whose `LeafCounter` the batch reads; sources also need their
    // structural `Header` for the view.
    let mut target_leaves: BTreeSet<(TreeId, PartitionKey)> = BTreeSet::new();
    let mut source_leaves: BTreeSet<(TreeId, PartitionKey)> = BTreeSet::new();
    for (position, mutation) in mutations.iter().enumerate() {
        match mutation {
            Mutation::Insert(record) => {
                let Some(target) = targets[position] else {
                    continue;
                };
                if !piggybacked_inserts {
                    keys.push(LogicalKey::Record {
                        index,
                        id: record.id().clone(),
                    });
                }
                target_leaves.insert((target.tree_id(), target.leaf()));
            }
            Mutation::Upsert(record) => {
                let Some(target) = targets[position] else {
                    continue;
                };
                target_leaves.insert((target.tree_id(), target.leaf()));
                if let Ok(Some(exp)) = expected[position].as_ref().copied() {
                    keys.push(LogicalKey::LeafEntry {
                        index,
                        tree_id: exp.tree_id(),
                        partition: exp.leaf(),
                        id: record.id().clone(),
                    });
                    if exp != target {
                        source_leaves.insert((exp.tree_id(), exp.leaf()));
                    }
                }
            }
            Mutation::Delete(id) => {
                if let Ok(Some(loc)) = expected[position].as_ref().copied() {
                    keys.push(LogicalKey::LeafEntry {
                        index,
                        tree_id: loc.tree_id(),
                        partition: loc.leaf(),
                        id: id.clone(),
                    });
                    source_leaves.insert((loc.tree_id(), loc.leaf()));
                }
            }
        }
    }
    for &(tree_id, partition) in &target_leaves {
        keys.push(topology::leaf_counter_key(index, tree_id, partition));
        // Written entries are encoded against the target's immutable center;
        // serve from `PartitionCache` when resident to avoid a KV read.
        if let Some(center) = cache.lookup_leaf_center(index, tree_id, partition) {
            centers.insert((tree_id, partition), center);
        } else {
            keys.push(LogicalKey::LeafCenter {
                index,
                tree_id,
                partition,
            });
        }
    }
    for &(tree_id, partition) in source_leaves.difference(&target_leaves) {
        keys.extend(topology::header_keys(index, tree_id, partition));
    }

    if !keys.is_empty() {
        prefetch_timer.start();
        membership::warm_keys(txn, &keys).await;
        prefetch_timer.pause();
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
/// retirement clears the leaf `Header` that route validation protects.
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
            let center = expect_leaf_center(
                txn.get(LogicalKey::LeafCenter {
                    index: manifest.logical_index_id(),
                    tree_id: slot.0,
                    partition: slot.1,
                })
                .await?,
            )?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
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
    expected: Option<RecordLocation>,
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
            match expected {
                None => {
                    membership::insert_prepared_record(
                        txn,
                        writes,
                        prepared.as_write(&entry),
                        target,
                    )
                    .await?;
                    Ok(MutationOutcome::Upserted { replaced: false })
                }
                Some(expected) => {
                    membership::replace_prepared_record(
                        txn,
                        writes,
                        prepared.as_write(&entry),
                        expected,
                        target,
                    )
                    .await?;
                    Ok(MutationOutcome::Upserted { replaced: true })
                }
            }
        }
        Mutation::Delete(id) => {
            let existed = membership::delete_record_in_batch(txn, writes, id, expected)
                .await?
                .is_some();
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
/// persistent values, and leaf fields. The Leaf Entry itself is encoded per
/// attempt once routing fixes the target leaf, because its code is relative
/// to that leaf's `LeafCenter`.
struct PreparedRecord {
    id: Bytes,
    tree_key: TreeKey,
    routing: Box<[f32]>,
    encoded_record: Bytes,
    encoded_payload: Option<Bytes>,
    leaf_fields: Box<[Value]>,
}

impl PreparedRecord {
    /// Derives and pre-encodes one validated caller Record's persistent bytes.
    fn new(manifest: &IndexManifest, kernel: &VectorKernel, record: &Record) -> Result<Self> {
        let tree_key = source::project_tree_key(manifest, record.fields())?;
        let leaf_fields = manifest.project_leaf_fields(record.fields())?;
        let routing = kernel.preprocess(record.vector())?;
        let codec = ValueCodec::for_index(manifest);
        let encoded_record = codec.encode_vector_record_parts(record.vector(), record.fields())?;
        let encoded_payload = record
            .payload()
            .map(|payload| codec.encode_opaque_payload_bytes(payload))
            .transpose()?;
        Ok(Self {
            id: record.id().clone(),
            tree_key,
            routing,
            encoded_record,
            encoded_payload,
            leaf_fields,
        })
    }

    /// Encodes this record's Leaf Entry against the target leaf's center.
    fn encode_entry(&self, manifest: &IndexManifest, center: &LeafCenter) -> Result<Bytes> {
        let code = ValidatedRaBitQ::encode(&self.routing, center)?;
        ValueCodec::for_index(manifest).encode_leaf_entry_parts(&self.leaf_fields, &code)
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
