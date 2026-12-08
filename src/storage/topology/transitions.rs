//! Atomic split and merge state transitions.
//! Each operation leaves committed topology searchable and rolls back on error.

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::storage::backend::{Capabilities, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::maintenance_hints;
use crate::storage::tree_manifest::reserve_partition_keys;
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildEntry, DrainHeader, IndexManifest, PartitionCentroid, PartitionHeader,
    PartitionState, PartitionSynopsis, PartitionTransition, PersistentValue,
    child_entry_digest_u128, expect_centroid, expect_drain_header, expect_graph_descriptor,
    expect_header, expect_state, expect_synopsis,
};
use crate::storage::{LogicalRange, MutationBuilder, WriteLogicalTxn};

use super::authority::{authority_keys, authority_pair, expect_agreement};
use super::discovery::{
    lock_incoming_edge_and_has_ready_peer, lock_incoming_edge_and_parent_header,
};
use super::{corrupt, expect_all_absent, root_partition, stage_child_delta};

/// The number of split targets one split reserves and exposes; binary fanout
/// is a fixed persistent format protocol choice.
const SPLIT_TARGETS: u32 = 2;

/// The outcome of [`begin_split`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SplitStart {
    /// This transaction transitioned the source to `Splitting`.
    Started {
        /// The reserved left target.
        left: PartitionKey,
        /// The reserved right target.
        right: PartitionKey,
    },
    /// The source was already `Splitting`; the persisted targets are
    /// returned. This is the recovery path after an unknown commit outcome.
    AlreadySplitting {
        /// The persisted left target.
        left: PartitionKey,
        /// The persisted right target.
        right: PartitionKey,
    },
    /// The source is not a `Ready` partition above the split threshold.
    NotEligible,
}

/// The outcome of [`expose_split_targets`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SplitExposure {
    /// This transaction unique-created both targets and advanced the source
    /// to `DrainingSplit`.
    Exposed,
    /// The source was already `DrainingSplit` naming these targets; nothing
    /// was written. This is the recovery path after an unknown commit
    /// outcome.
    AlreadyExposed,
    /// The source no longer `Splitting`-names the targets (the split
    /// completed); the step wrote nothing and must be abandoned.
    SourceAdvanced,
    /// The source's current parent cannot accept the new Child Entries (it is
    /// draining or merging); the step wrote nothing and must be abandoned so a
    /// later attempt can rediscover the source's parent.
    ParentNotAccepting,
}

/// The outcome of [`finalize_split`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SplitCompletion {
    /// The split completed: both targets are `Ready` and the source topology
    /// is switched.
    Completed {
        /// The updated parent when this call completed a non-root split.
        /// `None` denotes a root split or an idempotent re-drive.
        parent: Option<PartitionKey>,
    },
    /// The source is `DrainingSplit` but its exact entry count is not zero.
    NotDrained,
    /// The source is not `DrainingSplit` (anymore). A split that was draining
    /// reached this state only through a completed finalize, so re-driving a
    /// finalize after an unknown commit outcome observes this outcome.
    NotDraining,
}

/// Internal [`finalize_split_outcome`] result retaining the committed Headers
/// of the promoted targets and updated parent for follow-up admission.
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per split completion off hot paths; keeping Copy avoids heap allocation"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FinalizeOutcome {
    /// This transaction promoted `[left, right]` and updated `updated_parent`
    /// (`parent` for a non-root split or `root_partition()` for a root split).
    Finalized {
        parent: Option<PartitionKey>,
        targets: [PartitionHeader; 2],
        updated_parent: (PartitionKey, PartitionHeader),
    },
    /// A prior committed finalize already removed the source's authority keys.
    AlreadyCompleted,
    /// The source is `DrainingSplit` but its exact entry count is not zero.
    NotDrained,
    /// The source is no longer `DrainingSplit`.
    NotDraining,
}

impl FinalizeOutcome {
    /// Projects into the public [`SplitCompletion`] contract.
    pub(crate) const fn into_public(self) -> SplitCompletion {
        match self {
            Self::Finalized { parent, .. } => SplitCompletion::Completed { parent },
            Self::AlreadyCompleted => SplitCompletion::Completed { parent: None },
            Self::NotDrained => SplitCompletion::NotDrained,
            Self::NotDraining => SplitCompletion::NotDraining,
        }
    }
}

/// Starts the split of one `Ready` partition above the split threshold.
///
/// The update-protected source Header and State reads revalidate eligibility:
/// the source must be `Ready` with an exact entry count above the configured
/// maximum. One transaction reserves the two never-reused target Partition
/// Keys and writes `Splitting { left, right }` on the source State and Header
/// discriminator. A near-exhaustion reservation shorter than two keys fails
/// with [`ErrorKind::IdExhausted`] and must not be committed.
///
/// Observing `Splitting { left, right }` returns the persisted targets, so
/// re-driving after an unknown commit outcome never reserves a second pair.
/// A source with no authority values — a completed split removed them, or it
/// never existed — reports [`SplitStart::NotEligible`]; a half-present pair
/// is Corruption.
pub async fn begin_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
) -> Result<SplitStart> {
    begin_split_inner(txn, tree_key, source, None, started_at_unix_millis).await
}

/// Starts the split of one `Ready` partition above the split threshold using
/// two caller-reserved never-reused target Partition Keys (ADR 0013).
///
/// Unlike [`begin_split`], this skips locking and updating the tree's
/// `TreeManifest` high-water mark inside the split-start transaction so
/// concurrent splits in the same tree do not serialize on `TreeManifest`.
/// Callers must draw `(left, right)` from a monotonically reserved pool and
/// never reuse rejected or abandoned keys.
pub async fn begin_split_with_reserved_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    targets: (PartitionKey, PartitionKey),
    started_at_unix_millis: u64,
) -> Result<SplitStart> {
    begin_split_inner(txn, tree_key, source, Some(targets), started_at_unix_millis).await
}

async fn begin_split_inner<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    reserved: Option<(PartitionKey, PartitionKey)>,
    started_at_unix_millis: u64,
) -> Result<SplitStart> {
    if let Some((left, right)) = reserved
        && (left == right
            || left == root_partition()
            || right == root_partition()
            || left == source
            || right == source)
    {
        return Err(Error::invalid_argument());
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let (header_key, state_key) = authority_keys(index, tree_key, source);
    let Some((header, state)) = authority_pair(txn, header_key.clone(), state_key.clone()).await?
    else {
        // Both authority values are gone: a completed split already removed
        // the source (or it never existed), so there is nothing to start.
        return Ok(SplitStart::NotEligible);
    };

    match state {
        PartitionTransition::Splitting { left, right, .. } => {
            return Ok(SplitStart::AlreadySplitting { left, right });
        }
        PartitionTransition::Ready { .. } => {}
        // ReceivingSplit cannot split until its own source drains; a source in
        // any other state has nothing to (re)start.
        _ => return Ok(SplitStart::NotEligible),
    }
    if header.entry_count() <= manifest.config().max_partition_entries(header.level()) {
        return Ok(SplitStart::NotEligible);
    }

    let targets = match reserved {
        Some(targets) => targets,
        None => {
            let reservation = reserve_partition_keys(txn, tree_key, SPLIT_TARGETS).await?;
            if reservation.count() != u64::from(SPLIT_TARGETS) {
                // A short final suffix cannot host both targets; the rolled-back
                // reservation leaves the high-water mark untouched.
                return Err(Error::new(ErrorKind::IdExhausted));
            }
            (reservation.next(), reservation.last())
        }
    };
    stage_begin_split(
        txn,
        manifest,
        tree_key,
        source,
        header_key,
        state_key,
        header,
        targets,
        started_at_unix_millis,
    )
    .await
}

/// Returns whether a non-root parent partition's committed Header permits
/// installing two new child split targets.
const fn parent_accepts_split_exposure(parent_header: PartitionHeader) -> bool {
    matches!(
        parent_header.state(),
        PartitionState::Ready | PartitionState::Splitting | PartitionState::ReceivingSplit
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared split-start write helper for reserved and inline key allocation"
)]
async fn stage_begin_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header_key: LogicalKey,
    state_key: LogicalKey,
    header: PartitionHeader,
    targets: (PartitionKey, PartitionKey),
    started_at_unix_millis: u64,
) -> Result<SplitStart> {
    let (left, right) = targets;
    let index = manifest.logical_index_id();
    let updated_header = header.with_state(PartitionState::Splitting);
    let mut mutations = txn.mutations();
    mutations.put(
        state_key,
        PersistentValue::PartitionState(PartitionTransition::Splitting {
            left,
            right,
            started_at_unix_millis,
        }),
    )?;
    mutations.put(header_key, PersistentValue::PartitionHeader(updated_header))?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        source,
        header,
        updated_header,
    )?;
    txn.apply_final(mutations).await?;
    Ok(SplitStart::Started { left, right })
}

/// Unique-creates both split targets, installs their incoming Child Entries,
/// and advances the source from `Splitting` to `DrainingSplit`, atomically.
///
/// Exposure is one transaction (ADR 0014): both targets are created as
/// `ReceivingSplit { source }` with their persisted centroids, a non-root
/// source's current parent gains both Child Entries, and the source flips to
/// `DrainingSplit`, so no committed state holds a partially exposed split. The
/// update-protected source authority pair aborts the commit against a
/// concurrent transition or foreground write to the source; the caller's
/// whole-step retry absorbs that, and exhaustion leaves the searchable
/// `Splitting` state for a later access to rediscover. The first successful
/// exposure fixes both target centroids forever: a competing attempt conflicts
/// on the source State before commit and retries onto the persisted
/// `DrainingSplit` state, so no worker ever overwrites a published centroid.
///
/// For a non-root source the same transaction rediscovers the source's unique
/// incoming Child Entry by an exact bounded root-down scan (ADR 0007),
/// update-protects the traversed parent Header and the source edge, verifies
/// that the parent still contains the source and accepts new children, and
/// inserts both target edges. Root targets have no parent: they occupy the
/// exclusive target slots named by Partition Key 1's persisted state until
/// root completion exposes them.
///
/// The transition deliberately ignores the source's entries, count, and cache
/// epoch: training and publication never restart or revalidate because of
/// concurrent foreground writes (ADR 0014). Under the atomic protocol a
/// `DrainingSplit` source always has both targets complete, so the
/// [`SplitExposure::AlreadyExposed`] re-drive only checks that the persisted
/// state names the caller's targets and writes nothing; a `Splitting` source
/// whose targets already exist is a torn committed state the unique inserts
/// below fail closed on.
///
/// Only [`SplitExposure::Exposed`] carries writes; every other outcome leaves
/// the transaction without mutations.
pub async fn expose_split_targets<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    targets: [(PartitionKey, &PartitionCentroid); 2],
    started_at_unix_millis: u64,
) -> Result<SplitExposure> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let (source_header_key, source_state_key) = authority_keys(index, tree_key, source);
    // The two targets in the order the persisted `Splitting` state names them.
    let [(left, left_centroid), (right, right_centroid)] = targets;

    // The source authority pair is update-protected so a concurrent
    // transition or foreground write to the source aborts the commit; its
    // absence means a completed split already removed it.
    let Some((source_header, state)) =
        authority_pair(txn, source_header_key.clone(), source_state_key.clone()).await?
    else {
        return Ok(SplitExposure::SourceAdvanced);
    };
    let level = source_header.level();
    let draining = matches!(state, PartitionTransition::DrainingSplit { .. });
    match state {
        PartitionTransition::Splitting {
            left: persisted_left,
            right: persisted_right,
            ..
        }
        | PartitionTransition::DrainingSplit {
            left: persisted_left,
            right: persisted_right,
            ..
        } => {
            if left != persisted_left || right != persisted_right {
                return Err(Error::invalid_argument());
            }
        }
        // Ready, ReceivingSplit, or Merging: the split completed or never
        // began; a stale worker must abandon, not recreate.
        _ => return Ok(SplitExposure::SourceAdvanced),
    }
    if draining {
        return Ok(SplitExposure::AlreadyExposed);
    }

    // For a non-root source, discover and validate the incoming topology
    // before writing anything. The parent Header's update-protected read both
    // validates the acceptance rules and feeds the exact-count update below.
    let parent = if source == root_partition() {
        None
    } else {
        let (parent, parent_header, _) =
            lock_incoming_edge_and_parent_header(txn, tree_key, source, level).await?;
        if !parent_accepts_split_exposure(parent_header) {
            // A draining or merging parent is completing its own maintenance;
            // abandoning lets a later attempt rediscover the moved edge.
            return Ok(SplitExposure::ParentNotAccepting);
        }
        Some((parent, parent_header))
    };

    let has_synopsis = manifest.has_synopsis();
    // Every key of each target partition must be absent: under atomic exposure
    // the partition cannot exist yet and Partition Keys are never reused, so
    // an existing key is a torn committed state. Verify all unique keys in one
    // batched update-protected read, then stage every mutation in one batch.
    let mut unique_keys = Vec::with_capacity(if level == 1 { 14 } else { 8 });
    for target in [left, right] {
        let (target_header_key, target_state_key) = authority_keys(index, tree_key, target);
        unique_keys.push(target_header_key);
        unique_keys.push(target_state_key);
        unique_keys.push(LogicalKey::Centroid {
            index,
            tree_key: tree_key.clone(),
            partition: target,
        });
        if level == 1 {
            unique_keys.push(LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
            if has_synopsis {
                unique_keys.push(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                unique_keys.push(LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
        }
        if let Some((parent, _)) = &parent {
            unique_keys.push(LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: *parent,
                child: target,
            });
        }
    }
    expect_all_absent(txn, unique_keys).await?;

    let mut mutations = txn.mutations();
    for (target, centroid) in [(left, left_centroid), (right, right_centroid)] {
        let (target_header_key, target_state_key) = authority_keys(index, tree_key, target);
        mutations.put(
            target_header_key,
            PersistentValue::PartitionHeader(
                PartitionHeader::new(level, 0, 0, PartitionState::ReceivingSplit)
                    .map_err(|_| corrupt())?,
            ),
        )?;
        mutations.put(
            target_state_key,
            PersistentValue::PartitionState(PartitionTransition::ReceivingSplit {
                source,
                started_at_unix_millis,
            }),
        )?;
        mutations.put(
            LogicalKey::Centroid {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            },
            PersistentValue::PartitionCentroid(centroid.clone()),
        )?;
        if level == 1 {
            mutations.put(
                LogicalKey::DrainHeader {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                },
                PersistentValue::DrainHeader(DrainHeader::empty()),
            )?;
            if has_synopsis {
                mutations.put(
                    LogicalKey::Synopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                )?;
                mutations.put(
                    LogicalKey::DrainSynopsis {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    },
                    PersistentValue::PartitionSynopsis(PartitionSynopsis::empty(manifest)),
                )?;
            }
        }
        if let Some((parent, _)) = &parent {
            mutations.put(
                LogicalKey::ChildEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: *parent,
                    child: target,
                },
                PersistentValue::ChildEntry(ChildEntry::from_centroid(target, centroid.clone())),
            )?;
        }
    }
    if let Some((parent, parent_header)) = parent {
        let digest_added =
            child_entry_digest_u128(left, left_centroid.components(), left_centroid.dispersion())
                .wrapping_add(child_entry_digest_u128(
                    right,
                    right_centroid.components(),
                    right_centroid.dispersion(),
                ));
        let updated_parent_header =
            parent_header.apply_internal_membership_commit(2, 0, digest_added, 0)?;
        let mut added = vec![left, right];
        added.sort_unstable();
        stage_child_delta(
            &mut mutations,
            index,
            tree_key,
            parent,
            updated_parent_header.cache_epoch(),
            added,
            Vec::new(),
        )?;
        mutations.put(
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
            },
            PersistentValue::PartitionHeader(updated_parent_header),
        )?;
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            parent,
            parent_header,
            updated_parent_header,
        )?;
    }

    let updated_source_header = source_header.with_state(PartitionState::DrainingSplit);
    mutations.put(
        source_state_key,
        PersistentValue::PartitionState(PartitionTransition::DrainingSplit {
            left,
            right,
            started_at_unix_millis,
        }),
    )?;
    mutations.put(
        source_header_key,
        PersistentValue::PartitionHeader(updated_source_header),
    )?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        source,
        source_header,
        updated_source_header,
    )?;
    txn.apply(mutations).await?;
    Ok(SplitExposure::Exposed)
}

/// How [`finalize_split`] removes a drained non-root source's prefix.
///
/// After exact count zero the prefix holds only the four fixed metadata keys,
/// so both forms are bounded; only the exact-count-zero invariant makes the
/// point form complete.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceRemoval {
    /// One transactional range clear of the whole partition prefix, on
    /// backends advertising `transactional_clear_range`.
    TransactionalClear,
    /// Bounded point deletes of the four fixed metadata keys.
    PointDeletes,
}

impl SourceRemoval {
    /// Selects the removal form one backend's declared capabilities support.
    pub fn for_capabilities(capabilities: Capabilities) -> Self {
        if capabilities.transactional_clear_range {
            Self::TransactionalClear
        } else {
            Self::PointDeletes
        }
    }
}

/// Completes one fully drained split in a single final transaction.
///
/// The exact update-protected source Header count is the sole proof of
/// emptiness; no entry scan is repeated (ADR 0014). The transaction
/// revalidates the `DrainingSplit { left, right }` state, promotes both
/// targets from `ReceivingSplit` to `Ready` (folding level-1 target
/// `DrainHeader` and `DrainSynopsis` sidecars into their primary keys and
/// deleting both sidecars), and switches the topology:
///
/// - **Non-root**: the source's unique incoming Child Entry — rediscovered by
///   an exact bounded root-down scan and update-protected — is removed with
///   the parent's exact count, and the source prefix is removed per
///   `source_removal`.
/// - **Root**: Partition Key 1 is converted in place to a `Ready` internal
///   root one level above the drained source containing the two target Child
///   Entries with their persisted centroids; the obsolete leaf Synopsis is
///   deleted and no range is cleared because the root survives.
pub async fn finalize_split<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    source_removal: SourceRemoval,
) -> Result<SplitCompletion> {
    finalize_split_outcome(
        txn,
        tree_key,
        source,
        started_at_unix_millis,
        source_removal,
    )
    .await
    .map(FinalizeOutcome::into_public)
}

/// Internal finalize split returning promoted target Headers and the updated
/// parent Header for follow-up maintenance admission.
pub(crate) async fn finalize_split_outcome<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
    source_removal: SourceRemoval,
) -> Result<FinalizeOutcome> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let (header_key, state_key) = authority_keys(index, tree_key, source);
    let Some((header, state)) = authority_pair(txn, header_key.clone(), state_key.clone()).await?
    else {
        // Both authority values are gone: a previous committed finalize
        // completed this split.
        return Ok(FinalizeOutcome::AlreadyCompleted);
    };
    let PartitionTransition::DrainingSplit { left, right, .. } = state else {
        return Ok(FinalizeOutcome::NotDraining);
    };
    if header.entry_count() != 0 {
        return Ok(FinalizeOutcome::NotDrained);
    }
    let level = header.level();
    let has_synopsis = manifest.has_synopsis();

    // Promote both targets; a target in any other state contradicts the
    // committed DrainingSplit source and is Corruption. One update-protected
    // batch reads both targets' authority values and, for level-1 leaves,
    // their Drain Header (plus Synopsis and Drain Synopsis when the schema has
    // non-Tree-Key fields) to fold back into the primary keys.
    let mut target_read_keys = Vec::with_capacity(if level == 1 { 10 } else { 4 });
    for target in [left, right] {
        let (target_header_key, target_state_key) = authority_keys(index, tree_key, target);
        target_read_keys.push(target_state_key);
        target_read_keys.push(target_header_key);
        if level == 1 {
            target_read_keys.push(LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            });
            if has_synopsis {
                target_read_keys.push(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
                target_read_keys.push(LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                });
            }
        }
    }
    let mut target_values = txn
        .batch_get_for_update(target_read_keys)
        .await?
        .into_iter();
    let mut mutations = txn.mutations();
    let mut promoted_targets = [header; 2];
    for (slot, target) in [left, right].into_iter().enumerate() {
        let (target_header_key, target_state_key) = authority_keys(index, tree_key, target);
        let (Some(state_value), Some(header_value)) = (target_values.next(), target_values.next())
        else {
            // The typed batch read returns exactly one value per input key.
            return Err(Error::new(ErrorKind::Backend));
        };
        let target_state = expect_state(state_value)?.ok_or_else(corrupt)?;
        match target_state {
            PartitionTransition::ReceivingSplit { source: s, .. } if s == source => {}
            _ => return Err(corrupt()),
        }
        let target_header = expect_header(header_value)?.ok_or_else(corrupt)?;
        expect_agreement(target_header, target_state)?;
        if target_header.level() != level {
            return Err(corrupt());
        }
        let promoted_target_header = if level == 1 {
            let Some(drain_header_value) = target_values.next() else {
                return Err(Error::new(ErrorKind::Backend));
            };
            let drain_header = expect_drain_header(drain_header_value)?.ok_or_else(corrupt)?;
            if has_synopsis {
                let (Some(synopsis_value), Some(drain_synopsis_value)) =
                    (target_values.next(), target_values.next())
                else {
                    return Err(Error::new(ErrorKind::Backend));
                };
                let mut synopsis = expect_synopsis(synopsis_value)?.ok_or_else(corrupt)?;
                let drain_synopsis = expect_synopsis(drain_synopsis_value)?.ok_or_else(corrupt)?;
                if synopsis
                    .merge(manifest, &drain_synopsis)
                    .map_err(|_| corrupt())?
                {
                    mutations.put(
                        LogicalKey::Synopsis {
                            index,
                            tree_key: tree_key.clone(),
                            partition: target,
                        },
                        PersistentValue::PartitionSynopsis(synopsis),
                    )?;
                }
                mutations.delete(LogicalKey::DrainSynopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                })?;
            }
            mutations.delete(LogicalKey::DrainHeader {
                index,
                tree_key: tree_key.clone(),
                partition: target,
            })?;
            target_header.fold_drain_to_ready(drain_header)?
        } else {
            target_header.with_state(PartitionState::Ready)
        };
        mutations.put(
            target_state_key,
            PersistentValue::PartitionState(PartitionTransition::Ready {
                started_at_unix_millis,
            }),
        )?;
        mutations.put(
            target_header_key,
            PersistentValue::PartitionHeader(promoted_target_header),
        )?;
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            target,
            target_header,
            promoted_target_header,
        )?;
        promoted_targets[slot] = promoted_target_header;
    }

    if source == root_partition() {
        // The root converts in place: it gains one level and the two target
        // Child Entries carrying the persisted target centroids, read in one
        // batch.
        let mut centroids = txn
            .batch_get(
                [left, right]
                    .map(|target| LogicalKey::Centroid {
                        index,
                        tree_key: tree_key.clone(),
                        partition: target,
                    })
                    .into(),
            )
            .await?
            .into_iter();
        let child_keys = [left, right].map(|target| LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: root_partition(),
            child: target,
        });
        // The drained root holds no entries, so both Child Entries must be
        // absent.
        expect_all_absent(txn, child_keys.to_vec()).await?;
        if level > 1 {
            stage_delete_internal_aux_keys(
                txn,
                &mut mutations,
                manifest,
                tree_key,
                root_partition(),
                header,
            )
            .await?;
        }
        let mut digest_added = 0_u128;
        for (target, child_key) in [left, right].into_iter().zip(child_keys) {
            let Some(centroid_value) = centroids.next() else {
                // The typed batch read returns exactly one value per input key.
                return Err(Error::new(ErrorKind::Backend));
            };
            let centroid = expect_centroid(centroid_value)?.ok_or_else(corrupt)?;
            digest_added = digest_added.wrapping_add(child_entry_digest_u128(
                target,
                centroid.components(),
                centroid.dispersion(),
            ));
            mutations.put(
                child_key,
                PersistentValue::ChildEntry(ChildEntry::from_centroid(target, centroid)),
            )?;
        }
        // The leaf root's Synopsis is obsolete one level up.
        if level == 1 && has_synopsis {
            mutations.delete(LogicalKey::Synopsis {
                index,
                tree_key: tree_key.clone(),
                partition: root_partition(),
            })?;
        }
        let promoted = header.promote_root_to_internal(digest_added.to_be_bytes())?;
        let mut added = vec![left, right];
        added.sort_unstable();
        stage_child_delta(
            &mut mutations,
            index,
            tree_key,
            root_partition(),
            promoted.cache_epoch(),
            added,
            Vec::new(),
        )?;
        mutations.put(header_key, PersistentValue::PartitionHeader(promoted))?;
        mutations.put(
            state_key,
            PersistentValue::PartitionState(PartitionTransition::Ready {
                started_at_unix_millis,
            }),
        )?;
        maintenance_hints::stage_transition(
            &mut mutations,
            manifest.config(),
            index,
            tree_key,
            root_partition(),
            header,
            promoted,
        )?;
        txn.apply(mutations).await?;
        return Ok(FinalizeOutcome::Finalized {
            parent: None,
            targets: promoted_targets,
            updated_parent: (root_partition(), promoted),
        });
    }

    // Remove the source's unique incoming reference, rediscovered on this
    // transaction's snapshot and update-protected (ADR 0007).
    let (parent, parent_header) =
        stage_remove_incoming_edge(txn, &mut mutations, tree_key, source, level).await?;
    apply_remove_source_prefix(
        txn,
        mutations,
        manifest,
        tree_key,
        source,
        header,
        header_key,
        state_key,
        source_removal,
    )
    .await?;
    Ok(FinalizeOutcome::Finalized {
        parent: Some(parent),
        targets: promoted_targets,
        updated_parent: (parent, parent_header),
    })
}

/// The outcome of [`begin_merge`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MergeStart {
    /// This transaction transitioned the source to `Merging`.
    Started,
    /// The source was already `Merging`; nothing was written. This is the
    /// recovery path after an unknown commit outcome.
    AlreadyMerging,
    /// The source is not an eligible non-root `Ready` partition below the
    /// merge threshold, or its authority values are already gone.
    NotEligible,
    /// The source is eligible but no legal same-level `Ready` target exists,
    /// so no state starts (ADR 0008).
    NoReadyTarget,
}

/// Starts the merge of one eligible `Ready` partition by marking it
/// `Merging`.
///
/// The update-protected source Header and State reads revalidate eligibility:
/// the source must be `Ready`, non-root, and below the configured minimum
/// entry count; an intermediate-state partition cannot start another
/// structural change, and roots never merge or collapse. The same transaction
/// locks the source's unique incoming Child Entry — rediscovered by the exact
/// bounded root-down scan and update-protected (ADR 0007) — so a concurrent
/// edge move aborts the commit instead of starting a merge against a stale
/// parent observation. Before the transition it validates that at least one
/// legal same-level `Ready` target exists; when none exists no state starts.
/// The target validation reads the current snapshot without update protection
/// on purpose: merging persists no target, and a target that disappears later
/// stalls the drain, never corrupts it.
///
/// Observing `Merging` reports [`MergeStart::AlreadyMerging`], so re-driving
/// after an unknown commit outcome never restarts anything. A source with no
/// authority values — a completed merge removed them, or it never existed —
/// reports [`MergeStart::NotEligible`]; a half-present pair is Corruption.
pub async fn begin_merge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    started_at_unix_millis: u64,
) -> Result<MergeStart> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let (header_key, state_key) = authority_keys(index, tree_key, source);
    let Some((header, state)) = authority_pair(txn, header_key.clone(), state_key.clone()).await?
    else {
        // Both authority values are gone: a completed merge already removed
        // the source (or it never existed), so there is nothing to start.
        return Ok(MergeStart::NotEligible);
    };

    match state {
        PartitionTransition::Merging { .. } => return Ok(MergeStart::AlreadyMerging),
        PartitionTransition::Ready { .. } => {}
        // An intermediate-state partition cannot start a merge.
        _ => return Ok(MergeStart::NotEligible),
    }
    if source == root_partition() {
        return Ok(MergeStart::NotEligible);
    }
    if header.entry_count() >= manifest.config().min_partition_entries(header.level()) {
        return Ok(MergeStart::NotEligible);
    }

    // Lock the source's unique incoming reference and verify at least one
    // legal same-level `Ready` target exists (ADR 0007, ADR 0008), scanning
    // only the owning parent's raw Child Entry keys first and short-circuiting
    // on the first `Ready` sibling.
    if !lock_incoming_edge_and_has_ready_peer(txn, tree_key, source, header.level()).await? {
        return Ok(MergeStart::NoReadyTarget);
    }

    let updated_header = header.with_state(PartitionState::Merging);
    let mut mutations = txn.mutations();
    mutations.put(
        state_key,
        PersistentValue::PartitionState(PartitionTransition::Merging {
            started_at_unix_millis,
        }),
    )?;
    mutations.put(header_key, PersistentValue::PartitionHeader(updated_header))?;
    maintenance_hints::stage_transition(
        &mut mutations,
        manifest.config(),
        index,
        tree_key,
        source,
        header,
        updated_header,
    )?;
    txn.apply_final(mutations).await?;
    Ok(MergeStart::Started)
}

/// The outcome of [`finalize_merge`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MergeCompletion {
    /// The merge completed: the source's incoming reference is removed and
    /// its prefix is gone.
    Completed,
    /// The source is `Merging` but its exact entry count is not zero.
    NotDrained,
    /// The source is not `Merging` (anymore). A merging source left the state
    /// only through a completed finalize, so re-driving a finalize after an
    /// unknown commit outcome observes this outcome.
    NotMerging,
}

/// Internal [`finalize_merge_outcome`] result retaining the updated parent
/// Header for follow-up admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FinalizeMergeOutcome {
    /// This transaction removed the source and updated `updated_parent`.
    Finalized {
        updated_parent: (PartitionKey, PartitionHeader),
    },
    /// A prior committed finalize already removed the source's authority keys.
    AlreadyCompleted,
    /// The source is `Merging` but its exact entry count is not zero.
    NotDrained,
    /// The source is no longer `Merging`.
    NotMerging,
}

impl FinalizeMergeOutcome {
    /// Projects into the public [`MergeCompletion`] contract.
    pub(crate) const fn into_public(self) -> MergeCompletion {
        match self {
            Self::Finalized { .. } | Self::AlreadyCompleted => MergeCompletion::Completed,
            Self::NotDrained => MergeCompletion::NotDrained,
            Self::NotMerging => MergeCompletion::NotMerging,
        }
    }
}

/// Completes one fully drained merge in a single final transaction.
///
/// The exact update-protected source Header count is the sole proof of
/// emptiness; no entry rescan is performed. The transaction revalidates the
/// `Merging` state, removes the source's unique incoming Child Entry with the
/// parent's exact count, and removes the source prefix per `source_removal` —
/// one transactional range clear, or bounded point deletes of the four fixed
/// metadata keys. Merging persists no targets, so no target state changes and
/// no tombstone remains (ADR 0008). Roots never merge, so a `Merging` root is
/// Corruption.
pub async fn finalize_merge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<MergeCompletion> {
    finalize_merge_outcome(txn, tree_key, source, source_removal)
        .await
        .map(FinalizeMergeOutcome::into_public)
}

/// Internal finalize merge returning the updated parent Header for follow-up
/// maintenance admission.
pub(crate) async fn finalize_merge_outcome<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_removal: SourceRemoval,
) -> Result<FinalizeMergeOutcome> {
    let manifest = txn.require_manifest()?;
    let (header_key, state_key) = authority_keys(manifest.logical_index_id(), tree_key, source);
    let Some((header, state)) = authority_pair(txn, header_key.clone(), state_key.clone()).await?
    else {
        // Both authority values are gone: a previous committed finalize
        // completed this merge.
        return Ok(FinalizeMergeOutcome::AlreadyCompleted);
    };
    if !matches!(state, PartitionTransition::Merging { .. }) {
        return Ok(FinalizeMergeOutcome::NotMerging);
    }
    if source == root_partition() {
        // Roots never merge, so a Merging root contradicts the protocol
        // regardless of its count.
        return Err(corrupt());
    }
    if header.entry_count() != 0 {
        return Ok(FinalizeMergeOutcome::NotDrained);
    }
    let level = header.level();
    let mut mutations = txn.mutations();
    let updated_parent =
        stage_remove_incoming_edge(txn, &mut mutations, tree_key, source, level).await?;
    apply_remove_source_prefix(
        txn,
        mutations,
        manifest,
        tree_key,
        source,
        header,
        header_key,
        state_key,
        source_removal,
    )
    .await?;
    Ok(FinalizeMergeOutcome::Finalized { updated_parent })
}

/// Stages removal of one drained non-root source's unique incoming Child Entry
/// and decrements the parent's exact count into `mutations`.
///
/// The edge is rediscovered on this transaction's snapshot by the exact
/// bounded root-down scan and update-protected together with the parent Header
/// in one batched read (ADR 0007): a concurrent edge move aborts the commit
/// with a retryable conflict, and a missing or duplicated edge fails closed. A
/// parent whose own maintenance moved the edge is rediscovered afresh on the
/// next attempt.
async fn stage_remove_incoming_edge<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    tree_key: &TreeKey,
    source: PartitionKey,
    level: u32,
) -> Result<(PartitionKey, PartitionHeader)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let (parent, parent_header, edge) =
        lock_incoming_edge_and_parent_header(txn, tree_key, source, level).await?;
    let parent_header_key = LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition: parent,
    };
    let digest_removed =
        child_entry_digest_u128(edge.child(), edge.centroid(), edge.model().dispersion());
    let updated_parent_header =
        parent_header.apply_internal_membership_commit(0, 1, 0, digest_removed)?;
    stage_child_delta(
        mutations,
        index,
        tree_key,
        parent,
        updated_parent_header.cache_epoch(),
        Vec::new(),
        vec![source],
    )?;
    mutations.delete(LogicalKey::ChildEntry {
        index,
        tree_key: tree_key.clone(),
        partition: parent,
        child: source,
    })?;
    mutations.put(
        parent_header_key,
        PersistentValue::PartitionHeader(updated_parent_header),
    )?;
    maintenance_hints::stage_transition(
        mutations,
        manifest.config(),
        index,
        tree_key,
        parent,
        parent_header,
        updated_parent_header,
    )?;
    Ok((parent, updated_parent_header))
}

/// Stages point deletes for any persisted `GraphDescriptor`, `GraphChunk`s,
/// and `ChildDelta` keys owned by an internal partition (`level > 1`).
async fn stage_delete_internal_aux_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mutations: &mut MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    let index = manifest.logical_index_id();
    if header.graph_epoch() > 0 {
        let desc_key = LogicalKey::GraphDescriptor {
            index,
            tree_key: tree_key.clone(),
            partition,
        };
        let descriptor = expect_graph_descriptor(txn.get_for_update(desc_key.clone()).await?)?
            .ok_or_else(corrupt)?;
        if descriptor.epoch != header.graph_epoch() {
            return Err(corrupt());
        }
        mutations.delete(desc_key)?;
        for chunk in 0..descriptor.chunks() {
            mutations.delete(LogicalKey::GraphChunk {
                index,
                tree_key: tree_key.clone(),
                partition,
                chunk,
            })?;
        }
    }
    let range = LogicalRange::child_deltas(manifest, tree_key, partition)?;
    let prefix = keys::child_delta_prefix(index, tree_key, partition);
    let mut cursor = None;
    let limits = ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: 1_048_576,
    };
    loop {
        let mut pages = txn
            .batch_scan_raw_validated(&[(&range, cursor.as_ref())], limits)
            .await?;
        let Some((items, next_cursor)) = pages.pop() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        for (raw_key, _) in items {
            let epoch = keys::parse_raw_child_delta_key(&prefix, &raw_key)?;
            mutations.delete(LogicalKey::ChildDelta {
                index,
                tree_key: tree_key.clone(),
                partition,
                epoch,
            })?;
        }
        if next_cursor.is_none() {
            break;
        }
        cursor = next_cursor;
    }
    Ok(())
}

/// Applies `mutations` together with removal of one fully drained source's
/// partition prefix per the backend's capability branch.
///
/// After exact count zero the prefix holds only fixed metadata keys (plus any
/// internal `ChildDelta` window and persisted graph keys on `level > 1`), so
/// both forms are bounded; only the exact-count-zero invariant makes the point
/// form complete without a rescan. Internal partitions (`level > 1`) carry no
/// `Synopsis` key, so `PointDeletes` emits its delete only for `level == 1`
/// leaves when the index tracks synopses.
#[expect(
    clippy::too_many_arguments,
    reason = "shared prefix-cleanup arguments plus the batched transition mutations"
)]
async fn apply_remove_source_prefix<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    mut mutations: MutationBuilder<'_>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    header: PartitionHeader,
    header_key: LogicalKey,
    state_key: LogicalKey,
    source_removal: SourceRemoval,
) -> Result<()> {
    let index = manifest.logical_index_id();
    // The retired source's persistent hint lives under KIND_MAINTENANCE_HINT
    // (outside LogicalRange::partition), so delete it explicitly on both
    // capability branches in the same atomic commit.
    maintenance_hints::stage_delete(&mut mutations, index, tree_key, source)?;
    match source_removal {
        SourceRemoval::TransactionalClear => {
            txn.apply(mutations).await?;
            txn.clear_range(&LogicalRange::partition(manifest, tree_key, source)?)
                .await?;
        }
        SourceRemoval::PointDeletes => {
            if header.level() == 1 && manifest.has_synopsis() {
                mutations.delete(LogicalKey::Synopsis {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                })?;
            } else if header.level() > 1 {
                stage_delete_internal_aux_keys(
                    txn,
                    &mut mutations,
                    manifest,
                    tree_key,
                    source,
                    header,
                )
                .await?;
            }
            for key in [
                LogicalKey::Centroid {
                    index,
                    tree_key: tree_key.clone(),
                    partition: source,
                },
                state_key,
                header_key,
            ] {
                mutations.delete(key)?;
            }
            txn.apply(mutations).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bytes::Bytes;

    use crate::api::{ErrorKind, IndexConfig, Metric};
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::{
        AdmissionBudget, CommitStart, HardLimits, InsertOutcome, Mutation, ReadOps, ScanLimits,
        ScanPage, WriteTxn,
    };
    use crate::storage::keys::{self, KeyRange, LogicalKey};
    use crate::storage::test_support::{empty_tree_key, id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PartitionHeader, PartitionState, PartitionTransition,
        PersistentValue, ValueCodec,
    };

    use super::{SplitStart, begin_split_with_reserved_keys};

    #[derive(Default)]
    struct MapWriteTxn {
        data: BTreeMap<Bytes, Bytes>,
        protected_keys: Vec<Bytes>,
        written_keys: Vec<Bytes>,
    }

    impl ReadOps for MapWriteTxn {
        async fn get(&mut self, key: Bytes) -> crate::api::Result<Option<Bytes>> {
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> crate::api::Result<Vec<Option<Bytes>>> {
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn scan(&mut self, _: &KeyRange, _: ScanLimits) -> crate::api::Result<ScanPage> {
            unreachable!()
        }

        async fn batch_scan(
            &mut self,
            _: &[KeyRange],
            _: ScanLimits,
        ) -> crate::api::Result<Vec<ScanPage>> {
            unreachable!()
        }
    }

    impl WriteTxn for MapWriteTxn {
        async fn get_for_update(&mut self, key: Bytes) -> crate::api::Result<Option<Bytes>> {
            self.protected_keys.push(key.clone());
            Ok(self.data.get(&key).cloned())
        }

        async fn batch_get_for_update(
            &mut self,
            keys: Vec<Bytes>,
        ) -> crate::api::Result<Vec<Option<Bytes>>> {
            self.protected_keys.extend(keys.iter().cloned());
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn put(&mut self, key: Bytes, value: Bytes) -> crate::api::Result<()> {
            self.written_keys.push(key.clone());
            self.data.insert(key, value);
            Ok(())
        }

        async fn insert(&mut self, _: Bytes, _: Bytes) -> crate::api::Result<InsertOutcome> {
            unreachable!()
        }

        async fn delete(&mut self, key: Bytes) -> crate::api::Result<()> {
            self.written_keys.push(key.clone());
            self.data.remove(&key);
            Ok(())
        }

        async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> crate::api::Result<()> {
            for m in mutations {
                match m {
                    Mutation::Put { key, value } => {
                        self.written_keys.push(key.clone());
                        self.data.insert(key, value);
                    }
                    Mutation::Delete { key } => {
                        self.written_keys.push(key.clone());
                        self.data.remove(&key);
                    }
                }
            }
            Ok(())
        }

        async fn clear_range(&mut self, _: &KeyRange) -> crate::api::Result<()> {
            unreachable!()
        }

        async fn commit_with(self, start: CommitStart) -> crate::api::Result<()> {
            start.begin()
        }

        async fn rollback(self) {}
    }

    #[tokio::test]
    async fn begin_split_with_reserved_keys_skips_tree_manifest_and_is_idempotent() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_leaf_partition_entries(1, 4)
            .unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [9; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 32,
            max_mutation_bytes: 16_384,
            mutation_key_overhead_bytes: 0,
        };

        // Seed only root Header (count 5 > max 4) and State — deliberately omit
        // `TreeManifest` to prove `begin_split_with_reserved_keys` never reads
        // or writes it.
        let mut raw = MapWriteTxn::default();
        let header_key = LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
        };
        let state_key = LogicalKey::State {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
        };
        raw.data.insert(
            Bytes::from(keys::encode_key(&header_key).unwrap()),
            Bytes::from(
                codec
                    .encode(&PersistentValue::PartitionHeader(
                        PartitionHeader::new(1, 5, 1, PartitionState::Ready).unwrap(),
                    ))
                    .unwrap(),
            ),
        );
        raw.data.insert(
            Bytes::from(keys::encode_key(&state_key).unwrap()),
            Bytes::from(
                codec
                    .encode(&PersistentValue::PartitionState(
                        PartitionTransition::Ready {
                            started_at_unix_millis: 10,
                        },
                    ))
                    .unwrap(),
            ),
        );

        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);

        // Invalid reserved target pairs fail closed with InvalidArgument.
        for bad_targets in [(pk(2), pk(2)), (pk(1), pk(2)), (pk(2), pk(1))] {
            assert_eq!(
                begin_split_with_reserved_keys(&mut txn, &tree_key, pk(1), bad_targets, 100)
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        }

        // First call transitions Ready -> Splitting without touching TreeManifest
        // and without staging a redundant MaintenanceHint put.
        assert_eq!(
            begin_split_with_reserved_keys(&mut txn, &tree_key, pk(1), (pk(10), pk(11)), 100)
                .await
                .unwrap(),
            SplitStart::Started {
                left: pk(10),
                right: pk(11),
            }
        );
        let tree_manifest_raw = Bytes::from(keys::tree_manifest_key(id(1), &tree_key));
        let hint_raw = Bytes::from(keys::maintenance_hint_key(id(1), &tree_key, pk(1)));
        let raw_after = txn.into_raw();
        assert!(!raw_after.protected_keys.contains(&tree_manifest_raw));
        assert!(!raw_after.written_keys.contains(&tree_manifest_raw));
        assert!(!raw_after.written_keys.contains(&hint_raw));
        assert_eq!(raw_after.written_keys.len(), 2);

        // Re-driving with different reserved keys observes AlreadySplitting
        // with the originally persisted targets.
        let mut redrive = WriteLogicalTxn::for_index(raw_after, &manifest, limits, budget);
        assert_eq!(
            begin_split_with_reserved_keys(&mut redrive, &tree_key, pk(1), (pk(20), pk(21)), 200)
                .await
                .unwrap(),
            SplitStart::AlreadySplitting {
                left: pk(10),
                right: pk(11),
            }
        );
        assert_eq!(redrive.size().mutations(), 0);
        // Absent source reports NotEligible.
        assert_eq!(
            begin_split_with_reserved_keys(&mut redrive, &tree_key, pk(99), (pk(20), pk(21)), 200)
                .await
                .unwrap(),
            SplitStart::NotEligible
        );
    }
}
