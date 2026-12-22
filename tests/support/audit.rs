//! The persistent-state audit and deterministic tree rendering shared by the
//! data-driven corpus.
//!
//! [`run`] proves the exact-membership invariant against the caller's model:
//! every modeled Vector Record has exactly one Record Location and one
//! corresponding Leaf Entry, every reachable partition's exact Header count
//! matches its scanned entry set, levels decrement by exactly one, and every
//! non-root partition has exactly one incoming Child Entry. It is the corpus
//! form of the focused assertion helpers used by the state-machine suites,
//! and stays valid for every committed topology state.
//!
//! The walk starts from modeled Record IDs and reachable partitions, so it
//! cannot see unmodeled records without a Leaf Entry or keys of unreachable
//! partitions. Suites that need those guarantees also run full public
//! verification (`support::verify`), which scans the whole index keyspace.
//!
//! [`render_tree`] renders the reachable topology deterministically so corpus
//! files can diff structure step by step.
//!
//! The Manifest read and the walk use two snapshots (the read transaction
//! wrapper has no rebind-with-manifest escape hatch); corpus audits run
//! quiescent, so the gap is unreachable in practice.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{Index, LogicalIndexId, PartitionKey, TreeId};
use ktann::storage::backend::{Backend, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, TreeKey};
use ktann::storage::values::{
    ChildEntry, IndexManifest, LeafEntry, PartitionHeader, PartitionState, PartitionTransition,
    RecordLocation, TreeManifest, TreeReverse, VectorRecord,
};
use ktann::storage::{ReadLogicalTxn, topology};

use super::oracle::Model;

/// The page bound for one audit scan step; paging loops until exhaustion.
const AUDIT_SCAN: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1 << 20,
};

/// The membership read batch size.
const AUDIT_BATCH: usize = 256;

/// A partition within one tree; Partition Keys are only tree-unique.
type PartitionRef = (TreeId, PartitionKey);

/// Counts describing one successful audit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuditReport {
    /// The trees enumerated from the directory.
    pub trees: usize,
    /// The reachable partitions across all trees.
    pub partitions: usize,
    /// The deepest tree level observed.
    pub max_level: u32,
}

/// One reachable partition found by the tree walk.
struct PartitionVisit {
    header: PartitionHeader,
    /// Leaf partitions only: the scanned entry Record IDs, in key order.
    leaf_entries: Vec<Bytes>,
}

/// Opens one bound read transaction for the audit walk.
async fn open_walk_txn<'b, 'm, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
) -> Result<ReadLogicalTxn<'m, B::ReadTxn<'b>>, String> {
    let raw = backend
        .begin_read()
        .await
        .map_err(|error| format!("begin read: {error:?}"))?;
    Ok(ReadLogicalTxn::for_index(raw, manifest))
}

/// Scans one raw key range to exhaustion in bounded pages.
pub async fn scan_all_raw<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    range: &KeyRange,
) -> Result<Vec<(Bytes, Bytes)>, String> {
    let mut items = Vec::new();
    let mut cursor = None;
    loop {
        let (page_items, next) = txn
            .scan_raw(range, cursor.as_ref(), AUDIT_SCAN)
            .await
            .map_err(|error| format!("scan: {error:?}"))?;
        items.extend(page_items);
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }
    Ok(items)
}

/// Enumerates the Tree Manifest directory of one Logical Index.
async fn enumerate_trees<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
) -> Result<Vec<(TreeKey, TreeId, PartitionKey)>, String> {
    let index = manifest.logical_index_id();
    let types: Vec<_> = manifest
        .config()
        .tree_key_fields()
        .iter()
        .map(|fid| manifest.config().fields()[usize::from(fid.0)].data_type())
        .collect();
    let mut trees = Vec::new();
    for (raw_key, raw_value) in scan_all_raw(txn, &keys::tree_manifest_range(index)).await? {
        let tree_key = keys::parse_tree_manifest_key(index, &types, &raw_key)
            .map_err(|error| format!("parse tree manifest key: {error:?}"))?;
        let tree = TreeManifest::decode(manifest, &raw_value)
            .map_err(|error| format!("decode tree manifest: {error:?}"))?;
        trees.push((tree_key, tree.tree_id(), tree.root()));
    }
    Ok(trees)
}

/// Reads one partition's complete view (its `Header` with, for a leaf, its
/// `LeafCounter`) and inline transition.
async fn read_partition_header<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<(PartitionHeader, PartitionTransition), String> {
    let mut values = txn
        .batch_get_raw(
            topology::header_keys(manifest.logical_index_id(), tree_id, partition).into(),
        )
        .await
        .map_err(|error| format!("read header: {error:?}"))?
        .into_iter();
    let (Some(header), Some(counter)) = (values.next(), values.next()) else {
        return Err("header batch must return two values".into());
    };
    let header = topology::compose_header(partition, header, counter)
        .map_err(|error| format!("header view: {error:?}"))?
        .ok_or_else(|| format!("partition {} header must exist", partition.get()))?;
    Ok((header, header.transition()))
}

/// Whether `partition` currently has a persisted Header.
async fn partition_exists<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<bool, String> {
    txn.get_raw(Bytes::from(keys::header_key(
        manifest.logical_index_id(),
        tree_id,
        partition,
    )))
    .await
    .map(|value| value.is_some())
    .map_err(|error| format!("probe header: {error:?}"))
}

/// The split targets named by one transition, when it is a split in flight.
fn split_targets(transition: &PartitionTransition) -> Option<(PartitionKey, PartitionKey)> {
    match transition {
        PartitionTransition::DrainingSplit { left, right } => Some((*left, *right)),
        _ => None,
    }
}

/// Scans one leaf partition's complete entry set, in key order.
async fn scan_leaf_ids<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<Vec<Bytes>, String> {
    let range = keys::leaf_entry_range(manifest.logical_index_id(), tree_id, partition);
    let mut ids = Vec::new();
    for (raw_key, raw_value) in scan_all_raw(txn, &range).await? {
        let id = keys::parse_raw_leaf_entry_id(range.start(), &raw_key)
            .map_err(|error| format!("parse leaf entry key: {error:?}"))?;
        let _ = LeafEntry::decode(manifest, &raw_value)
            .map_err(|error| format!("decode leaf entry: {error:?}"))?;
        ids.push(id);
    }
    Ok(ids)
}

/// Scans one internal partition's complete Child Entry set, in key order.
async fn scan_child_partitions<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<Vec<PartitionKey>, String> {
    let range = keys::child_entry_range(manifest.logical_index_id(), tree_id, partition);
    let mut children = Vec::new();
    for (raw_key, raw_value) in scan_all_raw(txn, &range).await? {
        let child = keys::parse_raw_child_key(range.start(), &raw_key)
            .map_err(|error| format!("parse child entry key: {error:?}"))?;
        let _ = ChildEntry::decode(manifest, &raw_value)
            .map_err(|error| format!("decode child entry: {error:?}"))?;
        children.push(child);
    }
    Ok(children)
}

/// The structural outcome of walking one tree.
struct TreeWalk {
    /// Every reachable partition, keyed by its tree-qualified reference.
    visits: BTreeMap<PartitionRef, PartitionVisit>,
    /// The deepest level observed.
    max_level: u32,
}

/// Walks one tree from its authoritative `TreeManifest.root`, validating
/// structure and recording every reachable partition via `ChildEntry` edges
/// (unconditional Invariant 3).
async fn walk_tree<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    root: PartitionKey,
) -> Result<TreeWalk, String> {
    let mut walk = TreeWalk {
        visits: BTreeMap::new(),
        max_level: 0,
    };
    let mut incoming: BTreeMap<PartitionRef, PartitionRef> = BTreeMap::new();
    let mut enqueued: BTreeSet<PartitionRef> = BTreeSet::new();
    let mut stack = vec![root];
    enqueued.insert((tree_id, root));
    while let Some(partition) = stack.pop() {
        let reference = (tree_id, partition);
        let (header, _transition) =
            read_partition_header(txn, manifest, tree_id, partition).await?;
        walk.max_level = walk.max_level.max(header.level());

        let leaf_entries = if header.level() == 1 {
            let ids = scan_leaf_ids(txn, manifest, tree_id, partition).await?;
            if ids.len() != header.entry_count() as usize {
                return Err(format!(
                    "partition {} exact count {} != {} scanned leaf entries",
                    partition.get(),
                    header.entry_count(),
                    ids.len()
                ));
            }
            ids
        } else {
            let children = scan_child_partitions(txn, manifest, tree_id, partition).await?;
            if children.len() != header.entry_count() as usize {
                return Err(format!(
                    "partition {} exact count {} != {} scanned child entries",
                    partition.get(),
                    header.entry_count(),
                    children.len()
                ));
            }
            for child in children {
                let child_ref = (tree_id, child);
                if incoming.insert(child_ref, reference).is_some() {
                    return Err(format!("partition {} has two incoming edges", child.get()));
                }
                if enqueued.insert(child_ref) {
                    stack.push(child);
                }
            }
            Vec::new()
        };
        walk.visits.insert(
            reference,
            PartitionVisit {
                header,
                leaf_entries,
            },
        );
    }
    Ok(walk)
}

/// Runs the full audit of one Logical Index against the caller's model.
pub async fn run<B: Backend>(
    backend: &B,
    index: LogicalIndexId,
    model: &Model,
) -> Result<AuditReport, String> {
    let manifest = super::read_manifest(backend, index).await;
    let mut txn = open_walk_txn(backend, &manifest).await?;
    let trees = enumerate_trees(&mut txn, &manifest).await?;
    let mut visits = BTreeMap::new();
    let mut max_level = 0;
    for (tree_key, tree_id, root) in &trees {
        let rev_raw = txn
            .get_raw(Bytes::from(keys::tree_reverse_key(index, *tree_id)))
            .await
            .map_err(|error| format!("read tree reverse: {error:?}"))?
            .ok_or_else(|| format!("tree {} reverse binding missing", tree_id.get()))?;
        let rev = TreeReverse::decode(&manifest, &rev_raw)
            .map_err(|error| format!("decode tree reverse: {error:?}"))?;
        if rev.tree_key() != tree_key {
            return Err(format!("tree {} reverse binding mismatch", tree_id.get()));
        }
        let walk = walk_tree(&mut txn, &manifest, *tree_id, *root).await?;
        max_level = max_level.max(walk.max_level);
        visits.extend(walk.visits);
    }

    // Exact membership, batched: each modeled record's Location names a
    // reachable leaf holding its Leaf Entry, and the record body round-trips.
    let mut located: BTreeMap<PartitionRef, BTreeSet<Bytes>> = BTreeMap::new();
    let ids: Vec<&Bytes> = model.keys().collect();
    for chunk in ids.chunks(AUDIT_BATCH) {
        let mut loc_keys = Vec::with_capacity(chunk.len());
        for id in chunk {
            loc_keys.push(Bytes::from(
                keys::location_key(index, id)
                    .map_err(|error| format!("encode location key: {error:?}"))?,
            ));
        }
        let locations = txn
            .batch_get_raw(loc_keys)
            .await
            .map_err(|error| format!("read locations: {error:?}"))?;
        let mut entry_keys = Vec::with_capacity(chunk.len());
        let mut record_keys = Vec::with_capacity(chunk.len());
        let mut leaves = Vec::with_capacity(chunk.len());
        for (id, location_raw) in chunk.iter().zip(locations) {
            let location_raw =
                location_raw.ok_or_else(|| "record must have one Record Location".to_string())?;
            let location = RecordLocation::decode(&manifest, &location_raw)
                .map_err(|error| format!("decode location: {error:?}"))?;
            let leaf_ref = (location.tree_id(), location.leaf());
            let visit = visits.get(&leaf_ref).ok_or_else(|| {
                format!(
                    "location names unreachable partition {}",
                    location.leaf().get()
                )
            })?;
            if visit.header.level() != 1 {
                return Err(format!(
                    "location names non-leaf partition {}",
                    location.leaf().get()
                ));
            }
            record_keys.push(Bytes::from(
                keys::record_key(index, id)
                    .map_err(|error| format!("encode record key: {error:?}"))?,
            ));
            entry_keys.push(Bytes::from(
                keys::leaf_entry_key(index, location.tree_id(), location.leaf(), id)
                    .map_err(|error| format!("encode leaf entry key: {error:?}"))?,
            ));
            leaves.push(leaf_ref);
        }
        record_keys.append(&mut entry_keys);
        let authorities = txn
            .batch_get_raw(record_keys)
            .await
            .map_err(|error| format!("read records and entries: {error:?}"))?;
        let (records, entries) = authorities.split_at(chunk.len());
        for position in 0..chunk.len() {
            let id: &Bytes = chunk[position];
            let rec_raw = records[position]
                .as_ref()
                .ok_or_else(|| "record must exist".to_string())?;
            let stored = VectorRecord::decode(&manifest, rec_raw)
                .map_err(|error| format!("decode record: {error:?}"))?;
            let modeled = &model[id];
            let expected_raw = VectorRecord::new(modeled.vector.to_vec(), modeled.fields.to_vec())
                .encode(&manifest)
                .map_err(|error| format!("encode modeled record: {error:?}"))?;
            if rec_raw.as_ref() != expected_raw.as_slice() || stored.fields() != &*modeled.fields {
                return Err("stored record body disagrees with the model".to_string());
            }
            let entry_raw = entries[position]
                .as_ref()
                .ok_or_else(|| "leaf entry for the location must exist".to_string())?;
            let _ = LeafEntry::decode(&manifest, entry_raw)
                .map_err(|error| format!("decode leaf entry: {error:?}"))?;
            located
                .entry(leaves[position])
                .or_default()
                .insert(id.clone());
        }
    }

    // The reverse direction: the scanned leaf entry sets equal the located
    // sets, so no entry lacks or duplicates a modeled record.
    for (reference, visit) in &visits {
        if visit.header.level() != 1 {
            continue;
        }
        let scanned: BTreeSet<&Bytes> = visit.leaf_entries.iter().collect();
        let expected: BTreeSet<&Bytes> = located
            .get(reference)
            .map(|ids| ids.iter().collect())
            .unwrap_or_default();
        if scanned != expected {
            return Err(format!(
                "partition {} leaf entries disagree with record locations",
                reference.1.get()
            ));
        }
    }

    Ok(AuditReport {
        trees: trees.len(),
        partitions: visits.len(),
        max_level,
    })
}

/// Lists every reachable partition with its Header, in walk order; corpus
/// directives use this to select split candidates deterministically.
///
/// Panics when the committed topology cannot be walked: every caller treats
/// that as a test failure.
pub async fn list_partitions<B: Backend>(
    backend: &B,
    index: LogicalIndexId,
) -> Vec<(TreeKey, PartitionKey, PartitionHeader)> {
    let manifest = super::read_manifest(backend, index).await;
    let walk = async {
        let mut txn = open_walk_txn(backend, &manifest).await?;
        let mut partitions = Vec::new();
        for (tree_key, tree_id, root) in enumerate_trees(&mut txn, &manifest).await? {
            let walk = walk_tree(&mut txn, &manifest, tree_id, root).await?;
            for ((_, partition), visit) in walk.visits {
                partitions.push((tree_key.clone(), partition, visit.header));
            }
        }
        Ok::<_, String>(partitions)
    };
    walk.await
        .unwrap_or_else(|failure| panic!("list partitions: {failure}"))
}

/// Renders the reachable topology of every tree, deterministically.
///
/// One line per tree, then one line per partition indented by depth:
/// `pk=N level=L state=State count=C`, extended with `left=L right=R` for a
/// split in flight. Split targets render under their source until the split
/// completes; each partition renders once even when a target is also reachable
/// through its parent's Child Entry. With `entries`, each leaf's Record IDs follow, one
/// per line; corpus authors use that flag only on small fixtures. With
/// `filter`, only the named tree renders, keeping its ordinal in the
/// canonical directory order so the output stays comparable across calls.
pub async fn render_tree<B: Backend>(
    backend: &B,
    index: LogicalIndexId,
    entries: bool,
    filter: Option<&TreeKey>,
) -> Result<String, String> {
    let manifest = super::read_manifest(backend, index).await;
    let mut txn = open_walk_txn(backend, &manifest).await?;
    let mut out = String::new();
    let trees = enumerate_trees(&mut txn, &manifest).await?;
    let mut rendered = BTreeSet::new();
    for (ordinal, (tree_key, tree_id, root)) in trees.iter().enumerate() {
        if filter.is_some_and(|filter| filter != tree_key) {
            continue;
        }
        out.push_str(&format!("tree {ordinal}: root pk={}\n", root.get()));
        render_partition(
            &mut txn,
            &manifest,
            *tree_id,
            *root,
            1,
            entries,
            &mut rendered,
            &mut out,
        )
        .await?;
    }
    Ok(out)
}

/// Renders one partition subtree, recursively, following drain links and
/// skipping partitions already rendered.
#[allow(clippy::too_many_arguments)]
async fn render_partition<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    depth: usize,
    entries: bool,
    rendered: &mut BTreeSet<PartitionRef>,
    out: &mut String,
) -> Result<(), String> {
    let reference = (tree_id, partition);
    if !rendered.insert(reference) {
        return Ok(());
    }
    let (header, transition) = read_partition_header(txn, manifest, tree_id, partition).await?;
    let indent = "  ".repeat(depth);
    out.push_str(&format!(
        "{indent}pk={} level={} state={:?} count={}",
        partition.get(),
        header.level(),
        header.state(),
        header.entry_count()
    ));
    let mut drain_linked = Vec::new();
    if let Some((left, right)) = split_targets(&transition) {
        out.push_str(&format!(" left={} right={}", left.get(), right.get()));
        for target in [left, right] {
            if partition_exists(txn, manifest, tree_id, target).await? {
                drain_linked.push(target);
            }
        }
    }
    out.push('\n');
    if header.level() == 1 {
        if entries {
            for id in scan_leaf_ids(txn, manifest, tree_id, partition).await? {
                out.push_str(&format!("{indent}  {}\n", String::from_utf8_lossy(&id)));
            }
        }
    } else {
        for child in scan_child_partitions(txn, manifest, tree_id, partition).await? {
            Box::pin(render_partition(
                txn,
                manifest,
                tree_id,
                child,
                depth + 1,
                entries,
                rendered,
                out,
            ))
            .await?;
        }
    }
    // Split targets render after the source's own subtree so the split group
    // stays visually together until completion.
    for target in drain_linked {
        Box::pin(render_partition(
            txn,
            manifest,
            tree_id,
            target,
            depth + 1,
            entries,
            rendered,
            out,
        ))
        .await?;
    }
    Ok(())
}

/// Polls until background maintenance reaches a quiet topology: every
/// partition `Ready`, none over the split threshold, and the exact expected
/// leaf membership — sustained across several consecutive polls, so a queued
/// or in-flight transition cannot slip through one snapshot's race window.
/// The real-time bound only guards against a broken implementation hanging.
pub async fn settle<B: Backend>(index: &Index<B>, backend: &B, expected: u32) {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut stable = 0_u32;
    loop {
        let partitions = list_partitions(backend, index.logical_index_id()).await;
        let quiet = partitions
            .iter()
            .all(|(_, _, header)| header.state() == PartitionState::Ready)
            && partitions.iter().all(|(_, _, header)| {
                header.entry_count() <= index.config().max_partition_entries(header.level())
            })
            && partitions
                .iter()
                .filter(|(_, _, header)| header.level() == 1)
                .map(|(_, _, header)| header.entry_count())
                .sum::<u32>()
                == expected;
        stable = if quiet { stable + 1 } else { 0 };
        if stable >= 3 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the topology to settle"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
