//! Persistent lightweight Structure Maintenance hints.
//!
//! An actionable partition — an oversized `Ready` partition, an undersized
//! non-root `Ready` partition, an internal `Ready` partition needing graph
//! maintenance, or a `DrainingSplit` or `Merging` source — carries a
//! zero-value [`LogicalKey::MaintenanceHint`] under the owning Logical Index's
//! hash-sharded hint prefix (`0x07`). Topology transactions update hints
//! atomically with the Header transitions they commit. Writers never see a
//! leaf's exact count, so concurrent writers can jointly push a leaf across a
//! threshold without any of them observing it: every leaf count change and
//! every leaf transition made without the counter protected therefore marks
//! the leaf's hint, and never deletes one, keeping the hint set a superset of
//! the actionable partitions at every commit (ADR 0032). A stale mark costs
//! one batched cleanup. Search never writes hints; process restarts and queue
//! overflows recover pending maintenance via a bounded wraparound scan of the
//! hint prefix.
//!
//! Hints are advisory scheduling pointers, never topology authority: workers
//! always re-read the partition's Header before acting, and delete a stale
//! hint only after protecting the exact partition view so a concurrent change
//! back into an actionable state aborts the cleanup instead of losing the new
//! hint.

use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, Result};
use crate::observe::labels::FixupKind;
use crate::storage::backend::{ReadOps, ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    GRAPH_MIN_NODES, IndexManifest, PartitionHeader, PartitionState, PersistentValue,
    graph_drift_soft,
};
use crate::storage::{
    LogicalRange, LogicalScanCursor, MutationBuilder, ReadLogicalTxn, WriteLogicalTxn, topology,
};

/// Returns whether an internal `Ready` partition on a Local Graph Index needs
/// asynchronous graph build, rebuild, or stale-graph drop.
#[must_use]
pub(crate) fn needs_graph_maintenance(config: &IndexConfig, header: PartitionHeader) -> bool {
    if config.local_graph().is_none()
        || header.level() <= 1
        || header.state() != PartitionState::Ready
    {
        return false;
    }
    if header.entry_count() >= GRAPH_MIN_NODES {
        header.graph_epoch() == 0
            || header.child_edits().saturating_sub(header.graph_edits())
                >= graph_drift_soft(header.entry_count())
    } else {
        header.graph_epoch() > 0
    }
}

/// Classifies one committed Header into its actionable Structure Maintenance
/// state machine without reading any additional persistent state.
///
/// Roots (`header.is_root()`) never merge. Intermediate split/merge source
/// states remain actionable regardless of count, while `ReceivingSplit` targets
/// cannot advance independently (their `DrainingSplit` source owns the hint
/// until completion promotes both targets to `Ready`). On Local Graph Indexes,
/// `Ready` internal partitions are also actionable when they need a decoupled
/// asynchronous graph build, drift rebuild, or below-threshold graph drop.
#[must_use]
pub(crate) fn classify(config: &IndexConfig, header: PartitionHeader) -> Option<FixupKind> {
    match header.state() {
        PartitionState::Ready
            if header.entry_count() > config.max_partition_entries(header.level()) =>
        {
            Some(FixupKind::Split)
        }
        PartitionState::Ready
            if !header.is_root()
                && header.entry_count() < config.min_partition_entries(header.level()) =>
        {
            Some(FixupKind::Merge)
        }
        PartitionState::Ready if needs_graph_maintenance(config, header) => Some(FixupKind::Graph),
        PartitionState::DrainingSplit => Some(FixupKind::Split),
        PartitionState::Merging => Some(FixupKind::Merge),
        PartitionState::Ready | PartitionState::ReceivingSplit => None,
    }
}

/// Returns whether one committed Header identifies actionable Structure Maintenance.
#[must_use]
pub(crate) fn is_actionable(config: &IndexConfig, header: PartitionHeader) -> bool {
    classify(config, header).is_some()
}

/// Builds the typed maintenance-hint key for one partition.
#[must_use]
pub(crate) fn hint_key(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> LogicalKey {
    LogicalKey::MaintenanceHint {
        index,
        tree_key: tree_key.clone(),
        partition,
    }
}

/// Stages an idempotent persistent hint put into `mutations`.
pub(crate) fn stage_put(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<()> {
    mutations.put(
        hint_key(index, tree_key, partition),
        PersistentValue::MaintenanceHint,
    )
}

/// Stages an idempotent persistent hint delete into `mutations`.
pub(crate) fn stage_delete(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<()> {
    mutations.delete(hint_key(index, tree_key, partition))
}

/// Stages a persistent hint put for a newly created partition when its initial
/// committed Header is already actionable.
pub(crate) fn stage_new_partition(
    mutations: &mut MutationBuilder<'_>,
    config: &IndexConfig,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<bool> {
    if is_actionable(config, header) {
        stage_put(mutations, index, tree_key, partition)?;
        return Ok(true);
    }
    Ok(false)
}

/// Stages the hint update for a topology transition that rewrites one existing
/// partition's `Header` from `before` to `after` with that `Header` protected.
///
/// An internal partition's protected `Header` is its exact view, so the hint
/// changes only when the partition crosses the actionable boundary.
///
/// A leaf transition protects only the leaf's structure, never its
/// `LeafCounter`: the count in `before` and `after` may be stale, and a
/// concurrent stale-hint cleanup that saw the exact pre-transition view may
/// have just deleted the hint. The transition therefore marks the leaf like an
/// unprotected counter change and never deletes its hint; a hint scan confirms
/// the mark against the exact view.
pub(crate) fn stage_transition(
    mutations: &mut MutationBuilder<'_>,
    config: &IndexConfig,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    before: PartitionHeader,
    after: PartitionHeader,
) -> Result<()> {
    if after.level() == 1 {
        return stage_put(mutations, index, tree_key, partition);
    }
    match (is_actionable(config, before), is_actionable(config, after)) {
        (false, true) => stage_put(mutations, index, tree_key, partition),
        (true, false) => stage_delete(mutations, index, tree_key, partition),
        _ => Ok(()),
    }
}

/// Decodes and validates optional raw `MaintenanceHint` bytes read from one
/// snapshot, returning whether the hint is present and failing closed on
/// noncanonical value bytes.
pub(crate) fn decode_raw_present(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    raw: Option<bytes::Bytes>,
) -> Result<bool> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    let key = hint_key(manifest.logical_index_id(), tree_key, partition);
    match crate::storage::values::ValueCodec::for_index(manifest).decode(&key, raw)? {
        PersistentValue::MaintenanceHint => Ok(true),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Scans one bounded page of persistent maintenance hints within `range`.
///
/// Used both by full-prefix scans and by the randomized 2-phase wraparound ring
/// scan over `u16` hash buckets. Any unexpected key or noncanonical value
/// fails closed with [`ErrorKind::Corruption`].
pub(crate) async fn scan_range_page<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    range: &LogicalRange,
    cursor: Option<&LogicalScanCursor>,
    limits: ScanLimits,
) -> Result<(Vec<(TreeKey, PartitionKey)>, Option<LogicalScanCursor>)> {
    let page = txn.scan(range, cursor, limits).await?;
    let (items, next_cursor) = page.into_parts();
    let mut hints = Vec::with_capacity(items.len());
    for item in items {
        match (item.key(), item.value()) {
            (
                LogicalKey::MaintenanceHint {
                    index,
                    tree_key,
                    partition,
                },
                PersistentValue::MaintenanceHint,
            ) if *index == manifest.logical_index_id() => {
                hints.push((tree_key.clone(), *partition));
            }
            _ => return Err(Error::new(ErrorKind::Corruption)),
        }
    }
    Ok((hints, next_cursor))
}

/// Splits one scanned page of hinted partitions by their views in `txn`'s
/// snapshot into `(actionable, stale)`: partitions to offer to maintenance,
/// and absent or non-actionable partitions whose hints only
/// [`delete_stale_batch`] may clear.
pub(crate) async fn partition_hinted<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    hinted: Vec<(TreeKey, PartitionKey)>,
) -> Result<HintedPartitions> {
    let mut partitioned = HintedPartitions::default();
    if hinted.is_empty() {
        return Ok(partitioned);
    }
    let views = topology::read_views(
        txn,
        manifest.logical_index_id(),
        hinted
            .iter()
            .map(|(tree_key, partition)| (tree_key, *partition)),
    )
    .await?;
    for (hint, view) in hinted.into_iter().zip(views) {
        if let Some(view) = view
            && is_actionable(manifest.config(), view)
        {
            partitioned.actionable.push((hint.0, hint.1, view));
        } else {
            partitioned.stale.push(hint);
        }
    }
    Ok(partitioned)
}

/// One scanned hint page split by snapshot actionability.
#[derive(Debug, Default)]
pub(crate) struct HintedPartitions {
    /// Partitions whose snapshot view is actionable, paired with that view.
    pub(crate) actionable: Vec<(TreeKey, PartitionKey, PartitionHeader)>,
    /// Absent or non-actionable partitions, candidates for hint cleanup.
    pub(crate) stale: Vec<(TreeKey, PartitionKey)>,
}

/// Deletes the hints of every candidate whose exact view in `txn` is absent
/// or non-actionable, after protecting all candidate views.
///
/// Protection makes the cleanup abort when any concurrent membership change
/// or transition touches a candidate, because that commit may have made it
/// actionable (and re-marked its hint). Returns whether a delete was staged.
pub(crate) async fn delete_stale_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    candidates: &[(TreeKey, PartitionKey)],
) -> Result<bool> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let keys: Vec<LogicalKey> = candidates
        .iter()
        .flat_map(|(tree_key, partition)| topology::header_keys(index, tree_key, *partition))
        .collect();
    txn.protect(&keys)?;
    let views = topology::read_views(
        txn,
        index,
        candidates
            .iter()
            .map(|(tree_key, partition)| (tree_key, *partition)),
    )
    .await?;
    let mut mutations = txn.mutations();
    let mut staged = false;
    for ((tree_key, partition), view) in candidates.iter().zip(views) {
        if !view.is_some_and(|view| is_actionable(manifest.config(), view)) {
            stage_delete(&mut mutations, index, tree_key, *partition)?;
            staged = true;
        }
    }
    if staged {
        txn.apply_final(mutations).await?;
    }
    Ok(staged)
}
