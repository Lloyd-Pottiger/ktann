//! Persistent lightweight Structure Maintenance hints.
//!
//! An actionable partition — an oversized `Ready` partition, an undersized
//! non-root `Ready` partition, a single-child internal root, or a
//! `DrainingSplit` source — carries a zero-value `MaintenanceHint` key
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

use bytes::Bytes;

use crate::api::{Error, IndexConfig, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::observe::labels::FixupKind;
use crate::storage::backend::{ReadOps, ScanPage, WriteTxn};
use crate::storage::keys::{self, KeyRange};
use crate::storage::values::{
    IndexManifest, MAINTENANCE_HINT_VALUE, PartitionHeader, PartitionState,
    validate_maintenance_hint,
};
use crate::storage::{
    MutationBuilder, ReadLogicalTxn, WriteLogicalTxn, topology, validate_raw_scan_page,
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

/// Stages an idempotent persistent hint put into `mutations`.
pub(crate) fn stage_put(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<()> {
    mutations.put_bytes(
        keys::maintenance_hint_key(index, tree_id, partition),
        MAINTENANCE_HINT_VALUE,
    )
}

/// Stages an idempotent persistent hint delete into `mutations`.
pub(crate) fn stage_delete(
    mutations: &mut MutationBuilder<'_>,
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<()> {
    mutations.delete_bytes(keys::maintenance_hint_key(index, tree_id, partition))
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
pub(crate) fn decode_raw_present(raw: Option<Bytes>) -> Result<bool> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    validate_maintenance_hint(&raw)?;
    Ok(true)
}

/// One scanned `MaintenanceHint`: the partition its key names and its raw value.
pub(crate) type ScannedHint = (TreeId, PartitionKey, Bytes);

/// One page of scanned hints and its optional `next_start` continuation.
pub(crate) type HintScanPage = (Vec<ScannedHint>, Option<Bytes>);

/// Decodes the keys of one validated raw `MaintenanceHint` scan page within
/// `raw_range`, failing the page on a malformed key, which names no partition
/// of the index.
/// [`partition_hinted`] validates each value with its partition.
pub(crate) fn decode_raw_hint_page(
    manifest: &IndexManifest,
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<HintScanPage> {
    let (raw_items, next_cursor) = validate_raw_scan_page(raw_range, raw_page)?;
    let index = manifest.logical_index_id();
    let mut hints = Vec::with_capacity(raw_items.len());
    for (key_bytes, value_bytes) in raw_items {
        let (tree_id, partition) = keys::parse_maintenance_hint_key(index, &key_bytes)?;
        if !manifest.allows_tree_id(tree_id) {
            return Err(Error::corruption());
        }
        hints.push((tree_id, partition, value_bytes));
    }
    Ok((hints, next_cursor))
}

/// One non-actionable or absent partition paired with the snapshot view that
/// classified its `MaintenanceHint` as stale.
pub(crate) type StaleHint = (TreeId, PartitionKey, Option<PartitionHeader>);

/// Returns whether deleting a stale hint for `view` must protect the
/// partition's `LeafCounter` in addition to its structural `Header`.
///
/// Only a non-actionable `Ready` leaf can cross an actionable threshold via
/// unprotected commutative `LeafCounter` adds (ADR 0032). Absent partitions
/// (never-reused Partition Keys, ADR 0013), internal partitions (whose exact
/// count lives inside `Header`), and `ReceivingSplit` targets (non-actionable
/// until `finalize_split` rewrites `Header` and marks their hint) need only
/// their structural `Header` protected.
#[must_use]
pub(crate) fn needs_counter_fence(view: Option<PartitionHeader>) -> bool {
    view.is_some_and(|header| header.level() == 1 && header.state() == PartitionState::Ready)
}

/// Splits one scanned page of hinted partitions by their views in `txn`'s
/// snapshot, read in one batch.
pub(crate) async fn partition_hinted<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    hinted: Vec<ScannedHint>,
) -> Result<HintedPartitions> {
    let mut partitioned = HintedPartitions::default();
    if hinted.is_empty() {
        return Ok(partitioned);
    }
    let partitions = hinted
        .iter()
        .map(|&(tree_id, partition, _)| (tree_id, partition));
    let views = topology::read_each_view(txn, manifest.logical_index_id(), partitions).await?;
    for ((tree_id, partition, raw_hint), view) in hinted.into_iter().zip(views) {
        partitioned.push(manifest.config(), tree_id, partition, view, Some(raw_hint));
    }
    Ok(partitioned)
}

/// One scanned or confirmed hint batch split by snapshot actionability.
///
/// Partitions are independent: one that does not decode never affects the
/// classification of the others.
#[derive(Debug, Default)]
pub(crate) struct HintedPartitions {
    /// Partitions whose snapshot view is actionable, paired with that view.
    pub(crate) actionable: Vec<(TreeId, PartitionKey, PartitionHeader)>,
    /// Absent or non-actionable partitions with their observed views, whose
    /// hints only [`delete_stale_batch`] may clear.
    pub(crate) stale: Vec<StaleHint>,
    /// Partitions whose view or hint does not decode. They are reported and
    /// otherwise left alone, keeping their hints.
    pub(crate) corrupt: Vec<(TreeId, PartitionKey)>,
}

impl HintedPartitions {
    /// Files one partition by its view and raw hint value from one snapshot. A
    /// non-actionable partition without a hint needs nothing and is dropped.
    pub(crate) fn push(
        &mut self,
        config: &IndexConfig,
        tree_id: TreeId,
        partition: PartitionKey,
        view: Result<Option<PartitionHeader>>,
        raw_hint: Option<Bytes>,
    ) {
        match (view, decode_raw_present(raw_hint)) {
            (Err(_), _) | (_, Err(_)) => self.corrupt.push((tree_id, partition)),
            (Ok(Some(view)), Ok(_)) if is_actionable(config, view) => {
                self.actionable.push((tree_id, partition, view));
            }
            (Ok(view), Ok(true)) => self.stale.push((tree_id, partition, view)),
            (Ok(_), Ok(false)) => {}
        }
    }
}

/// Outcome of staging stale-hint deletions inside one write transaction.
#[derive(Debug)]
pub(crate) struct StaleDeleteBatch {
    /// Candidates whose hints were staged for deletion, paired with the exact
    /// snapshot views read in this transaction (empty when nothing was staged).
    pub(crate) staged: Vec<StaleHint>,
    /// Remaining candidates split off by bisection when a retry after
    /// `RetryableAbort` saw no candidate view change.
    pub(crate) split_off: Vec<(TreeId, PartitionKey)>,
}

/// Deletes the hints of non-actionable candidates in `txn`, reading views
/// first and protecting only the exact keys required for the hints deleted.
///
/// Each non-actionable `Ready` leaf protects `[Header, LeafCounter]` so a
/// concurrent membership change or transition that makes it actionable aborts
/// the cleanup instead of losing the new hint (ADR 0032). Absent, internal,
/// and `ReceivingSplit` candidates protect only `Header`, avoiding spurious
/// `LeafCounter` aborts. Now-actionable candidates are neither deleted nor
/// protected.
///
/// When `previous` is provided (a retry after `RetryableAbort`), candidates
/// whose snapshot view changed since the aborted transaction are dropped as
/// actively contended so one hot leaf does not starve cold neighbors; if no
/// candidate changed and multiple candidates remain, the batch bisects in
/// place and returns the second half in [`StaleDeleteBatch::split_off`].
pub(crate) async fn delete_stale_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    candidates: &[(TreeId, PartitionKey)],
    previous: Option<&[StaleHint]>,
) -> Result<StaleDeleteBatch> {
    if candidates.is_empty() {
        return Ok(StaleDeleteBatch {
            staged: Vec::new(),
            split_off: Vec::new(),
        });
    }
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let views = topology::read_views(txn, index, candidates.iter().copied()).await?;

    let mut eligible: Vec<StaleHint> = Vec::with_capacity(candidates.len());
    let mut dropped_any = false;
    for (idx, (&(tree_id, partition), view)) in candidates.iter().zip(views).enumerate() {
        if view.is_some_and(|header| is_actionable(manifest.config(), header)) {
            dropped_any = true;
            continue;
        }
        if let Some(prev) = previous
            && prev
                .get(idx)
                .is_some_and(|&(pt, pp, pv)| pt == tree_id && pp == partition && pv != view)
        {
            dropped_any = true;
            continue;
        }
        eligible.push((tree_id, partition, view));
    }

    let split_off = if previous.is_some() && !dropped_any && eligible.len() > 1 {
        let mid = eligible.len() / 2;
        eligible
            .split_off(mid)
            .into_iter()
            .map(|(tree_id, partition, _)| (tree_id, partition))
            .collect()
    } else {
        Vec::new()
    };

    if eligible.is_empty() {
        return Ok(StaleDeleteBatch {
            staged: Vec::new(),
            split_off,
        });
    }

    let mut protect_keys = Vec::with_capacity(eligible.len() * 2);
    let mut mutations = txn.mutations();
    for &(tree_id, partition, view) in &eligible {
        let [header_key, counter_key] = topology::header_keys(index, tree_id, partition);
        protect_keys.push(header_key);
        if needs_counter_fence(view) {
            protect_keys.push(counter_key);
        }
        stage_delete(&mut mutations, index, tree_id, partition)?;
    }
    txn.protect(protect_keys)?;
    txn.apply_final(mutations).await?;
    Ok(StaleDeleteBatch {
        staged: eligible,
        split_off,
    })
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
    fn eligibility_excludes_stable_states_and_keeps_source_states() {
        let config = config();
        let root = PartitionKey::INITIAL_ROOT;
        let child = PartitionKey::new(2).expect("child");
        let draining = PartitionTransition::DrainingSplit {
            left: PartitionKey::new(3).unwrap(),
            right: PartitionKey::new(4).unwrap(),
        };
        let receiving = PartitionTransition::ReceivingSplit { source: root };
        for (partition, count, transition, actionable) in [
            // An empty or full Ready root and an oversized split target are stable.
            (root, 0, PartitionTransition::Ready, false),
            (root, 8, PartitionTransition::Ready, false),
            (child, 9, receiving, false),
            // A draining split source stays actionable until it finishes.
            (child, 4, draining, true),
        ] {
            assert_eq!(
                is_actionable(&config, header(partition, count, transition)),
                actionable,
                "{transition:?} with {count} entries"
            );
        }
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

    #[tokio::test]
    async fn delete_stale_batch_protects_only_required_keys_and_drops_or_bisects_on_retry() {
        use std::collections::BTreeSet;

        use bytes::Bytes;

        use crate::storage::test_support::{TopologyFixture, id, pk, test_manifest, tid};

        let manifest = test_manifest(1, config(), [0; 32]);
        let tree = tid(1);

        let ready_leaf =
            PartitionHeader::new(1, 4, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();
        let receiving_leaf = PartitionHeader::new(
            1,
            4,
            1,
            Some(pk(1)),
            PartitionTransition::ReceivingSplit { source: pk(10) },
        )
        .unwrap();
        let internal_ok = PartitionHeader::new(2, 4, 1, None, PartitionTransition::Ready).unwrap();
        let oversized_leaf =
            PartitionHeader::new(1, 9, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();

        let mut topo = TopologyFixture::new(&manifest, tree);
        topo.hint(pk(2))
            .header(pk(2), ready_leaf)
            .hint(pk(3))
            .header(pk(3), receiving_leaf)
            .hint(pk(4))
            .header(pk(4), internal_ok)
            .hint(pk(5)) // absent/retired
            .hint(pk(6))
            .header(pk(6), oversized_leaf); // actionable -> skip & do not protect

        let candidates = [
            (tree, pk(2)),
            (tree, pk(3)),
            (tree, pk(4)),
            (tree, pk(5)),
            (tree, pk(6)),
        ];
        let mut txn = topo.write_txn();
        let res = delete_stale_batch(&mut txn, &candidates, None)
            .await
            .expect("delete stale");
        assert!(res.split_off.is_empty());
        assert_eq!(
            res.staged.iter().map(|&(_, p, _)| p).collect::<Vec<_>>(),
            vec![pk(2), pk(3), pk(4), pk(5)]
        );
        let after = txn.into_raw();
        let actual_protected: BTreeSet<Bytes> = after.protected.iter().cloned().collect();
        let expected_protected: BTreeSet<Bytes> = [
            // Ready leaf: Header + LeafCounter
            Bytes::from(keys::header_key(id(1), tree, pk(2))),
            Bytes::from(keys::leaf_counter_key(id(1), tree, pk(2))),
            // ReceivingSplit leaf: Header only (no LeafCounter)
            Bytes::from(keys::header_key(id(1), tree, pk(3))),
            // Internal partition: Header only
            Bytes::from(keys::header_key(id(1), tree, pk(4))),
            // Absent partition: Header only
            Bytes::from(keys::header_key(id(1), tree, pk(5))),
            // Actionable pk(6): neither key protected!
        ]
        .into_iter()
        .collect();
        assert_eq!(actual_protected, expected_protected);
        assert!(after.contains(&keys::maintenance_hint_key(id(1), tree, pk(6))));
        for p in [pk(2), pk(3), pk(4), pk(5)] {
            assert!(!after.contains(&keys::maintenance_hint_key(id(1), tree, p)));
        }

        // Retry with epoch change on pk(2): pk(2) is dropped, unchanged pk(3) proceeds.
        let hot_leaf =
            PartitionHeader::new(1, 5, 2, Some(pk(1)), PartitionTransition::Ready).unwrap();
        let mut topo2 = TopologyFixture::new(&manifest, tree);
        topo2
            .hint(pk(2))
            .header(pk(2), hot_leaf)
            .hint(pk(3))
            .header(pk(3), ready_leaf);
        let prev = vec![
            (tree, pk(2), Some(ready_leaf)),
            (tree, pk(3), Some(ready_leaf)),
        ];
        let mut txn2 = topo2.write_txn();
        let res2 = delete_stale_batch(&mut txn2, &[(tree, pk(2)), (tree, pk(3))], Some(&prev))
            .await
            .expect("epoch-diff retry");
        assert!(res2.split_off.is_empty());
        assert_eq!(res2.staged, vec![(tree, pk(3), Some(ready_leaf))]);
        let after2 = txn2.into_raw();
        assert!(after2.contains(&keys::maintenance_hint_key(id(1), tree, pk(2))));
        assert!(!after2.contains(&keys::maintenance_hint_key(id(1), tree, pk(3))));

        // Retry with NO view change on 4 candidates: bisects into 2 + 2.
        let mut topo3 = TopologyFixture::new(&manifest, tree);
        let mut four = Vec::new();
        let mut prev4 = Vec::new();
        for p in [pk(2), pk(3), pk(4), pk(5)] {
            topo3.hint(p).header(p, ready_leaf);
            four.push((tree, p));
            prev4.push((tree, p, Some(ready_leaf)));
        }
        let mut txn3 = topo3.write_txn();
        let res3 = delete_stale_batch(&mut txn3, &four, Some(&prev4))
            .await
            .expect("bisect retry");
        assert_eq!(
            res3.staged.iter().map(|&(_, p, _)| p).collect::<Vec<_>>(),
            vec![pk(2), pk(3)]
        );
        assert_eq!(res3.split_off, vec![(tree, pk(4)), (tree, pk(5))]);
    }
}
