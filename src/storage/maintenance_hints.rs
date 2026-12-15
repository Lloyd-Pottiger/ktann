//! Persistent lightweight Structure Maintenance hints.
//!
//! An actionable partition — an oversized `Ready` partition, an undersized
//! non-root `Ready` partition, a single-child internal root, or a
//! `DrainingSplit` source — carries a zero-value [`LogicalKey::MaintenanceHint`]
//! under the owning Logical Index's hash-sharded hint prefix (`0x08`). Topology
//! transactions update hints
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

use crate::api::{Error, ErrorKind, IndexConfig, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::observe::labels::FixupKind;
use crate::storage::backend::{ReadOps, ScanLimits, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{IndexManifest, PartitionHeader, PartitionState, PersistentValue};
use crate::storage::{
    LogicalRange, LogicalScanCursor, MutationBuilder, ReadLogicalTxn, WriteLogicalTxn, topology,
};

/// Classifies one committed Header into its actionable Structure Maintenance
/// state machine without reading any additional persistent state.
///
/// Level-1 roots never merge; internal roots (`level > 1`) with a single
/// remaining child collapse atomically onto that child via the merge driver.
/// `DrainingSplit` sources remain actionable regardless of count, while
/// `ReceivingSplit` targets cannot advance independently (their `DrainingSplit`
/// source owns the hint until completion promotes both targets to `Ready`).
#[must_use]
pub(crate) fn classify(config: &IndexConfig, header: PartitionHeader) -> Option<FixupKind> {
    match header.state() {
        PartitionState::Ready
            if header.entry_count() > config.max_partition_entries(header.level()) =>
        {
            Some(FixupKind::Split)
        }
        PartitionState::Ready
            if header.is_root() && header.level() > 1 && header.entry_count() == 1 =>
        {
            Some(FixupKind::Merge)
        }
        PartitionState::Ready
            if !header.is_root()
                && header.entry_count() < config.min_partition_entries(header.level()) =>
        {
            Some(FixupKind::Merge)
        }
        PartitionState::DrainingSplit => Some(FixupKind::Split),
        PartitionState::Ready | PartitionState::ReceivingSplit => None,
    }
}

/// Returns whether one committed Header identifies actionable Structure Maintenance.
#[must_use]
pub(crate) fn is_actionable(config: &IndexConfig, header: PartitionHeader) -> bool {
    classify(config, header).is_some()
}

/// Returns whether a Header change from `before` to `after` made the partition
/// newly actionable (`false -> true`): the boundary crossing that offers it to
/// demand-driven maintenance. An already-actionable partition is not
/// re-offered, so concurrent writers do not stampede one oversized partition.
#[must_use]
pub(crate) fn crossed_actionable(
    config: &IndexConfig,
    before: PartitionHeader,
    after: PartitionHeader,
) -> bool {
    !is_actionable(config, before) && is_actionable(config, after)
}

/// Builds the typed maintenance-hint key for one partition.
#[must_use]
pub(crate) fn hint_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> LogicalKey {
    LogicalKey::MaintenanceHint {
        index,
        tree_id,
        partition,
    }
}

/// Stages an idempotent persistent hint put into `mutations`.
pub(crate) fn stage_put(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<()> {
    mutations.put(
        hint_key(index, tree_id, partition),
        PersistentValue::MaintenanceHint,
    )
}

/// Stages an idempotent persistent hint delete into `mutations`.
pub(crate) fn stage_delete(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<()> {
    mutations.delete(hint_key(index, tree_id, partition))
}

/// Stages a persistent hint put for a newly created partition when its initial
/// committed Header is already actionable.
pub(crate) fn stage_new_partition(
    mutations: &mut MutationBuilder<'_>,
    config: &IndexConfig,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<bool> {
    if is_actionable(config, header) {
        stage_put(mutations, index, tree_id, partition)?;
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
    tree_id: TreeId,
    partition: PartitionKey,
    before: PartitionHeader,
    after: PartitionHeader,
) -> Result<()> {
    if after.level() == 1 {
        return stage_put(mutations, index, tree_id, partition);
    }
    match (is_actionable(config, before), is_actionable(config, after)) {
        (false, true) => stage_put(mutations, index, tree_id, partition),
        (true, false) => stage_delete(mutations, index, tree_id, partition),
        _ => Ok(()),
    }
}

/// Decodes and validates optional raw `MaintenanceHint` bytes read from one
/// snapshot, returning whether the hint is present and failing closed on
/// noncanonical value bytes.
pub(crate) fn decode_raw_present(
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    raw: Option<bytes::Bytes>,
) -> Result<bool> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    let key = hint_key(manifest.logical_index_id(), tree_id, partition);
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
) -> Result<(Vec<(TreeId, PartitionKey)>, Option<LogicalScanCursor>)> {
    let page = txn.scan(range, cursor, limits).await?;
    let (items, next_cursor) = page.into_parts();
    let mut hints = Vec::with_capacity(items.len());
    for item in items {
        match (item.key(), item.value()) {
            (
                LogicalKey::MaintenanceHint {
                    index,
                    tree_id,
                    partition,
                },
                PersistentValue::MaintenanceHint,
            ) if *index == manifest.logical_index_id() => {
                hints.push((*tree_id, *partition));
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
    hinted: Vec<(TreeId, PartitionKey)>,
) -> Result<HintedPartitions> {
    let mut partitioned = HintedPartitions::default();
    if hinted.is_empty() {
        return Ok(partitioned);
    }
    let views =
        topology::read_views(txn, manifest.logical_index_id(), hinted.iter().copied()).await?;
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
    pub(crate) actionable: Vec<(TreeId, PartitionKey, PartitionHeader)>,
    /// Absent or non-actionable partitions, candidates for hint cleanup.
    pub(crate) stale: Vec<(TreeId, PartitionKey)>,
}

/// Deletes the hints of every candidate whose exact view in `txn` is absent
/// or non-actionable, after protecting all candidate views.
///
/// Protection makes the cleanup abort when any concurrent membership change
/// or transition touches a candidate, because that commit may have made it
/// actionable (and re-marked its hint). Returns whether a delete was staged.
pub(crate) async fn delete_stale_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    candidates: &[(TreeId, PartitionKey)],
) -> Result<bool> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let keys: Vec<LogicalKey> = candidates
        .iter()
        .flat_map(|&(tree_id, partition)| topology::header_keys(index, tree_id, partition))
        .collect();
    txn.protect(&keys)?;
    let views = topology::read_views(txn, index, candidates.iter().copied()).await?;
    let mut mutations = txn.mutations();
    let mut staged = false;
    for (&(tree_id, partition), view) in candidates.iter().zip(views) {
        if !view.is_some_and(|view| is_actionable(manifest.config(), view)) {
            stage_delete(&mut mutations, index, tree_id, partition)?;
            staged = true;
        }
    }
    if staged {
        txn.apply_final(mutations).await?;
    }
    Ok(staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Metric;
    use crate::storage::values::PartitionTransition;

    fn config() -> IndexConfig {
        IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_leaf_partition_entries(2, 8)
            .and_then(|config| config.with_internal_partition_entries(2, 8))
            .expect("partition entries")
    }

    fn header(
        partition: PartitionKey,
        count: u32,
        transition: PartitionTransition,
    ) -> PartitionHeader {
        let parent_hint =
            (partition != PartitionKey::INITIAL_ROOT).then_some(PartitionKey::INITIAL_ROOT);
        PartitionHeader::new(1, count, 0, parent_hint, transition).expect("header")
    }

    #[test]
    fn eligibility_excludes_stable_non_actionable_partitions() {
        let config = config();
        let root = PartitionKey::INITIAL_ROOT;
        let child = PartitionKey::new(2).expect("child");

        assert!(!is_actionable(
            &config,
            header(root, 0, PartitionTransition::Ready)
        ));
        assert!(!is_actionable(
            &config,
            header(root, 8, PartitionTransition::Ready)
        ));
        let target = header(
            child,
            9,
            PartitionTransition::ReceivingSplit { source: root },
        );
        assert!(!is_actionable(&config, target));
    }

    #[test]
    fn ready_thresholds_select_level_and_preserve_root_minimum_exception() {
        let config = config()
            .with_leaf_partition_entries(2, 4)
            .unwrap()
            .with_internal_partition_entries(8, 16)
            .unwrap();
        let root = PartitionKey::INITIAL_ROOT;
        for (level, minimum, maximum) in [(1, 2, 4), (2, 8, 16), (4, 8, 16)] {
            for (count, expected) in [
                (minimum - 1, Some(FixupKind::Merge)),
                (minimum, None),
                (maximum, None),
                (maximum + 1, Some(FixupKind::Split)),
            ] {
                let child_header =
                    PartitionHeader::new(level, count, 0, Some(root), PartitionTransition::Ready)
                        .unwrap();
                let root_header =
                    PartitionHeader::new(level, count, 0, None, PartitionTransition::Ready)
                        .unwrap();
                assert_eq!(classify(&config, child_header), expected);
                assert_eq!(
                    classify(&config, root_header),
                    if expected == Some(FixupKind::Merge) {
                        None
                    } else {
                        expected
                    }
                );
            }
        }
        // Level-1 roots never merge; internal roots with 1 child collapse.
        for level in [2, 4] {
            let single_child_root =
                PartitionHeader::new(level, 1, 0, None, PartitionTransition::Ready).unwrap();
            assert_eq!(classify(&config, single_child_root), Some(FixupKind::Merge));
            let two_child_root =
                PartitionHeader::new(level, 2, 0, None, PartitionTransition::Ready).unwrap();
            assert_eq!(classify(&config, two_child_root), None);
        }
        let leaf_root = PartitionHeader::new(1, 1, 0, None, PartitionTransition::Ready).unwrap();
        assert_eq!(classify(&config, leaf_root), None);
    }

    #[test]
    fn eligibility_keeps_source_states() {
        let config = config();
        let child = PartitionKey::new(2).expect("child");
        let draining = PartitionTransition::DrainingSplit {
            left: PartitionKey::new(3).unwrap(),
            right: PartitionKey::new(4).unwrap(),
        };
        assert!(is_actionable(&config, header(child, 4, draining)));
    }

    #[test]
    fn only_an_actionable_boundary_crossing_counts() {
        let config = config();
        let root = PartitionKey::INITIAL_ROOT;
        let internal = |count: u32| {
            PartitionHeader::new(2, count, 1, Some(root), PartitionTransition::Ready).unwrap()
        };
        // Crossing <= max -> > max offers the partition once.
        assert!(crossed_actionable(&config, internal(8), internal(10)));
        // Already oversized (> max -> > max) does NOT re-offer it (no stampede).
        assert!(!crossed_actionable(&config, internal(9), internal(11)));
        assert!(!crossed_actionable(&config, internal(10), internal(9)));
        // Crossing >= min -> < min offers a non-root partition to merge.
        assert!(crossed_actionable(&config, internal(2), internal(1)));
        // Already undersized does not re-offer.
        assert!(!crossed_actionable(&config, internal(1), internal(0)));
    }
}
