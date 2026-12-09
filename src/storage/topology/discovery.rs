//! Exact incoming-edge and same-level discovery with O(1) advisory `parent_hint`
//! fast path and root-down fallback (ADR 0007).
//! Snapshot proofs retain the parent-level authority needed for write validation.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionHeader, PartitionState, PartitionTransition, ValueCodec,
    expect_child_entry, expect_header,
};
use crate::storage::{LogicalRange, LogicalReader, WriteLogicalTxn};

use super::{corrupt, read_header};

/// Maximum concurrent discovery pages, independent of the tree's fanout.
/// Each leg retains the ordinary page bound; at most eight pages are live.
const DISCOVERY_BODY_BATCH: usize = 8;

/// The bound on one incoming-edge discovery or entry scan page.
///
/// Paging only shapes I/O: discovery walks whole tree levels and every page is
/// bounded, so work stays proportional to the scanned level's actual size.
const DISCOVERY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 128,
    byte_limit: 1_048_576,
};

/// Chunk size for `begin_merge` sibling-Header checks and raw Child Entry
/// scans so merge start short-circuits on the first `Ready` peer in O(1).
const MERGE_PEER_HEADER_CHUNK: usize = 32;

const MERGE_PEER_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: MERGE_PEER_HEADER_CHUNK,
    byte_limit: 1_048_576,
};

/// Parses a child Partition Key from one raw `ChildEntry` key/value pair under
/// `prefix` without decoding or allocating centroid floats, enforcing exact
/// `ChildEntry` payload byte length fail-closed.
fn parse_raw_child_key(
    prefix: &[u8],
    dimension: usize,
    raw_key: &[u8],
    raw_value: &[u8],
) -> Result<PartitionKey> {
    let suffix = raw_key.strip_prefix(prefix).ok_or_else(corrupt)?;
    let bytes: [u8; 8] = suffix.try_into().map_err(|_| corrupt())?;
    let child = PartitionKey::new(u64::from_be_bytes(bytes)).map_err(|_| corrupt())?;
    // O(1) framing and exact payload byte length check.
    let _ = ChildEntry::encoded_centroid_slice(raw_value, dimension)?;
    Ok(child)
}

/// Probes `parent_bodies` in bounded batches for `ChildEntry(parent, child)`,
/// returning the unique owning parent or `Corruption` on missing/duplicate edge.
async fn find_incoming_parent_in<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    child: PartitionKey,
    parent_bodies: &[PartitionKey],
) -> Result<PartitionKey> {
    let index = manifest.logical_index_id();
    let mut found: Option<PartitionKey> = None;
    for chunk in parent_bodies.chunks(DISCOVERY_BODY_BATCH) {
        let keys: Vec<LogicalKey> = chunk
            .iter()
            .copied()
            .map(|parent| LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
                child,
            })
            .collect();
        for (&parent, value) in chunk.iter().zip(reader.batch_get(keys).await?) {
            if expect_child_entry(value)?.is_some() {
                if found.is_some() {
                    return Err(corrupt());
                }
                found = Some(parent);
            }
        }
    }
    found.ok_or_else(corrupt)
}

/// Resolves `child`'s unique parent inside already-discovered `parent_bodies`,
/// skipping the point-read probe when only one parent exists at that level.
async fn resolve_parent_in_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    child: PartitionKey,
    parent_bodies: &[PartitionKey],
) -> Result<PartitionKey> {
    match parent_bodies {
        &[only_parent] => Ok(only_parent),
        _ => find_incoming_parent_in(reader, manifest, tree_key, child, parent_bodies).await,
    }
}

/// Attempts an O(1) update-protected probe of `(Header(parent), ChildEntry(parent, child))`.
///
/// Returns `Ok(Some(..))` when `parent` holds the live incoming edge at
/// `expected_parent_level`, `Ok(None)` when the advisory hint is stale (parent
/// retired or edge moved out during a parent split/merge), and `Corruption` on
/// dangling edges or wrong-level live edges.
async fn try_lock_parent_hint<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
    expected_parent_level: u32,
) -> Result<Option<(PartitionKey, PartitionHeader, ChildEntry)>> {
    let mut protected = txn
        .batch_get_for_update(vec![
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
            },
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
                child,
            },
        ])
        .await?
        .into_iter();
    let parent_header = expect_header(
        protected
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?,
    )?;
    let edge = expect_child_entry(
        protected
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?,
    )?;
    match (parent_header, edge) {
        (Some(header), Some(edge)) => {
            if header.level() != expected_parent_level {
                return Err(corrupt());
            }
            Ok(Some((parent, header, edge)))
        }
        (None, Some(_)) => Err(corrupt()),
        (None, None) | (Some(_), None) => Ok(None),
    }
}

/// Resolves one non-root partition's unique incoming `ChildEntry` and locks both
/// `Header(parent)` and `ChildEntry(parent, child)` in one batched read.
///
/// Tries `child_header.parent_hint()` in O(1) first; falls back to an exact
/// root-down level walk only on a stale hint (e.g., after the parent split or
/// merged without rewriting its children's advisory hints, preserving ADR 0007
/// zero child write amplification).
pub(super) async fn resolve_and_lock_parent<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    child: PartitionKey,
    child_header: PartitionHeader,
) -> Result<(PartitionKey, PartitionHeader, ChildEntry)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let parent_level = child_header.level().checked_add(1).ok_or_else(corrupt)?;
    if let Some(hint) = child_header.parent_hint()
        && let Some(found) =
            try_lock_parent_hint(txn, index, tree_key, hint, child, parent_level).await?
    {
        return Ok(found);
    }
    let bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
    let parent = resolve_parent_in_bodies(txn, manifest, tree_key, child, &bodies).await?;
    try_lock_parent_hint(txn, index, tree_key, parent, child, parent_level)
        .await?
        .ok_or_else(corrupt)
}

/// Locks `source`'s unique incoming Child Entry and returns whether at least
/// one legal same-level `Ready` merge target exists without decoding centroids.
///
/// Fast-paths via `source_header.parent_hint()` by update-protecting
/// `ChildEntry(hint, source)` directly (zero root walk, zero parent `Header`
/// lock) and short-circuiting on the first `Ready` sibling. Falls back to
/// root-down level discovery only when the advisory hint is stale or the owning
/// parent holds zero `Ready` siblings.
pub(super) async fn lock_incoming_edge_and_has_ready_peer<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<bool> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let level = source_header.level();
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;

    if let Some(hint) = source_header.parent_hint()
        && expect_child_entry(
            txn.get_for_update(LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: hint,
                child: source,
            })
            .await?,
        )?
        .is_some()
    {
        if find_first_ready_peer_in_body(txn, manifest, tree_key, hint, source, level, None)
            .await?
            .is_some()
        {
            return Ok(true);
        }
        let parent_bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
        for &other_parent in &parent_bodies {
            if other_parent == hint {
                continue;
            }
            if find_first_ready_peer_in_body(
                txn,
                manifest,
                tree_key,
                other_parent,
                source,
                level,
                None,
            )
            .await?
            .is_some()
            {
                return Ok(true);
            }
        }
        return Ok(false);
    }

    let parent_bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
    let parent = resolve_parent_in_bodies(txn, manifest, tree_key, source, &parent_bodies).await?;
    let _ = expect_child_entry(
        txn.get_for_update(LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: parent,
            child: source,
        })
        .await?,
    )?
    .ok_or_else(corrupt)?;

    if find_first_ready_peer_in_body(txn, manifest, tree_key, parent, source, level, None)
        .await?
        .is_some()
    {
        return Ok(true);
    }
    for &other_parent in &parent_bodies {
        if other_parent == parent {
            continue;
        }
        if find_first_ready_peer_in_body(txn, manifest, tree_key, other_parent, source, level, None)
            .await?
            .is_some()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Scans one parent body's `ChildEntry` keys raw-only in small pages and
/// batch-reads sibling `Header`s in chunks, short-circuiting on the first
/// `Ready` peer (`!= source`) at `level` satisfying `max_entries_exclusive`.
///
/// Returns `(child_key, raw_child_entry_bytes, header)` without decoding any
/// unselected `ChildEntry` centroid.
async fn find_first_ready_peer_in_body<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    parent: PartitionKey,
    source: PartitionKey,
    level: u32,
    max_entries_exclusive: Option<u32>,
) -> Result<Option<(PartitionKey, Bytes, PartitionHeader)>> {
    let dimension = manifest.config().dimension();
    let index = manifest.logical_index_id();
    let range = LogicalRange::child_entries(manifest, tree_key, parent)?;
    let prefix = range.prefix();
    let mut cursor = None;
    let mut siblings = Vec::with_capacity(MERGE_PEER_HEADER_CHUNK);
    loop {
        let mut pages = reader
            .batch_scan_raw_validated(&[(&range, cursor.as_ref())], MERGE_PEER_SCAN_LIMITS)
            .await?;
        let Some((items, next_cursor)) = pages.pop() else {
            return Err(Error::new(ErrorKind::Backend));
        };
        siblings.clear();
        for (raw_key, raw_value) in items {
            let child = parse_raw_child_key(prefix, dimension, &raw_key, &raw_value)?;
            if child != source {
                siblings.push((child, raw_value));
            }
        }
        for chunk in siblings.chunks(MERGE_PEER_HEADER_CHUNK) {
            let keys = chunk
                .iter()
                .map(|(partition, _)| LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: *partition,
                })
                .collect();
            for ((child, raw_value), value) in chunk.iter().zip(reader.batch_get(keys).await?) {
                let header = expect_header(value)?.ok_or_else(corrupt)?;
                if header.level() != level {
                    return Err(corrupt());
                }
                if header.state() == PartitionState::Ready
                    && max_entries_exclusive.is_none_or(|ceiling| header.entry_count() < ceiling)
                {
                    return Ok(Some((*child, raw_value.clone(), header)));
                }
            }
        }
        if next_cursor.is_none() {
            return Ok(None);
        }
        cursor = next_cursor;
    }
}

/// Scans child Partition Keys across `bodies` in bounded raw waves without
/// decoding `ChildEntry` centroid vectors.
async fn scan_child_keys_raw<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    bodies: &[PartitionKey],
    out: &mut Vec<PartitionKey>,
) -> Result<()> {
    let dimension = manifest.config().dimension();
    for chunk in bodies.chunks(DISCOVERY_BODY_BATCH) {
        let mut pending = chunk
            .iter()
            .map(|&body| Ok((LogicalRange::child_entries(manifest, tree_key, body)?, None)))
            .collect::<Result<Vec<_>>>()?;
        while !pending.is_empty() {
            let legs = pending
                .iter()
                .map(|(range, cursor)| (range, cursor.as_ref()))
                .collect::<Vec<_>>();
            let pages = reader
                .batch_scan_raw_validated(&legs, DISCOVERY_SCAN_LIMITS)
                .await?;
            for ((range, cursor), (items, next_cursor)) in pending.iter_mut().zip(pages) {
                let prefix = range.prefix();
                for (raw_key, raw_value) in items {
                    out.push(parse_raw_child_key(
                        prefix, dimension, &raw_key, &raw_value,
                    )?);
                }
                *cursor = next_cursor;
            }
            pending.retain(|(_, cursor)| cursor.is_some());
        }
    }
    Ok(())
}

/// Walks from the root down to `level`, returning every partition body at
/// that level, by the exact bounded root-down walk of ADR 0007.
///
/// Used as the fallback path on stale `parent_hint`s and for full-level merge
/// target discovery. While the root is `DrainingSplit` its targets have no
/// incoming edge of their own, so the exclusive target slots named by the
/// root Header's inline transition are added to the root's level. A level that
/// fails to decrement and an unreachable level are Corruption.
async fn level_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    level: u32,
) -> Result<Vec<PartitionKey>> {
    let index = manifest.logical_index_id();
    let root = PartitionKey::ROOT;
    let root_header = read_header(reader, index, tree_key, root).await?;
    if root_header.level() < level {
        return Err(corrupt());
    }

    let mut current_level = root_header.level();
    let mut bodies = vec![root];
    match root_header.transition() {
        PartitionTransition::Ready => {}
        PartitionTransition::DrainingSplit { left, right } => {
            if left == right || left == root || right == root {
                return Err(corrupt());
            }
            let values = reader
                .batch_get(vec![
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition: left,
                    },
                    LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition: right,
                    },
                ])
                .await?;
            if values.len() != 2 {
                return Err(Error::new(ErrorKind::Backend));
            }
            for (target, value) in [left, right].into_iter().zip(values) {
                let header = expect_header(value)?.ok_or_else(corrupt)?;
                if header.level() != root_header.level() {
                    return Err(corrupt());
                }
                bodies.push(target);
            }
        }
        PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging => {
            return Err(corrupt());
        }
    }

    loop {
        if current_level == level {
            return Ok(bodies);
        }

        // Descend: intermediate levels contribute only child Partition Keys,
        // parsed directly from raw ChildEntry keys without decoding centroids.
        // Every body at `root_header.level()` was already verified above.
        let mut next = Vec::new();
        for chunk in bodies.chunks(DISCOVERY_BODY_BATCH) {
            if current_level != root_header.level() {
                let header_keys: Vec<LogicalKey> = chunk
                    .iter()
                    .copied()
                    .map(|partition| LogicalKey::Header {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                    })
                    .collect();
                for value in reader.batch_get(header_keys).await? {
                    let header = expect_header(value)?.ok_or_else(corrupt)?;
                    if header.level() != current_level {
                        return Err(corrupt());
                    }
                }
            }
            scan_child_keys_raw(reader, manifest, tree_key, chunk, &mut next).await?;
        }
        if next.is_empty() {
            // A level above one that cannot be reached contradicts the
            // level-decrement invariant.
            return Err(corrupt());
        }
        bodies = next;
        current_level -= 1;
    }
}

/// One legal same-level `Ready` merge peer discovered by the bounded
/// fallback scan when all top-`K` descent candidates are non-`Ready` or above
/// an optional entry-count ceiling (ADR 0008).
pub(crate) struct LevelCandidate {
    parent: PartitionKey,
    partition: PartitionKey,
    entry: ChildEntry,
    header: PartitionHeader,
}

impl LevelCandidate {
    /// Returns the candidate's Partition Key.
    pub(crate) const fn partition(&self) -> PartitionKey {
        self.partition
    }

    /// Returns the partition holding the candidate's incoming Child Entry.
    pub(crate) const fn parent(&self) -> PartitionKey {
        self.parent
    }

    /// Returns the candidate's immutable full-f32 centroid projection.
    pub(crate) fn centroid(&self) -> &[f32] {
        self.entry.centroid()
    }

    /// Returns the candidate's decoded Header.
    pub(crate) const fn header(&self) -> &PartitionHeader {
        &self.header
    }
}

/// Finds the first legal same-level `Ready` merge peer (`!= exclude_source`,
/// optionally with `entry_count < max_entries_exclusive`), scanning raw
/// `ChildEntry` keys in small chunks and decoding only the winning `ChildEntry`
/// centroid.
///
/// Used strictly as the fallback path when bounded top-`K` merge target
/// descent finds zero legal `Ready` targets among its top-`K` candidates.
/// Short-circuits immediately on the first matching peer; returns `None` only
/// when zero legal `Ready` peers exist anywhere at `level` (preserving exact
/// `NoReadyTarget` semantics, ADR 0008).
pub(crate) async fn find_first_ready_peer<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    level: u32,
    exclude_source: PartitionKey,
    max_entries_exclusive: Option<u32>,
) -> Result<Option<LevelCandidate>> {
    let index = manifest.logical_index_id();
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;
    let bodies = level_bodies(reader, manifest, tree_key, parent_level).await?;
    let codec = ValueCodec::for_index(manifest);
    for &parent in &bodies {
        if let Some((child, raw_value, header)) = find_first_ready_peer_in_body(
            reader,
            manifest,
            tree_key,
            parent,
            exclude_source,
            level,
            max_entries_exclusive,
        )
        .await?
        {
            let key = LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
                child,
            };
            let entry =
                expect_child_entry(Some(codec.decode(&key, raw_value)?))?.ok_or_else(corrupt)?;
            return Ok(Some(LevelCandidate {
                parent,
                partition: child,
                entry,
                header,
            }));
        }
    }
    Ok(None)
}

/// Finds one legal same-level `Ready` merge peer (`!= source`) starting with
/// `source_header.parent_hint()` in O(1) and falling back to root-down level
/// discovery only on a stale hint or when the hinted parent holds no `Ready`
/// sibling.
pub(crate) async fn find_first_ready_peer_with_hint<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<Option<PartitionKey>> {
    let index = manifest.logical_index_id();
    let level = source_header.level();
    if let Some(hint) = source_header.parent_hint()
        && expect_child_entry(
            reader
                .get(LogicalKey::ChildEntry {
                    index,
                    tree_key: tree_key.clone(),
                    partition: hint,
                    child: source,
                })
                .await?,
        )?
        .is_some()
        && let Some((peer, _, _)) =
            find_first_ready_peer_in_body(reader, manifest, tree_key, hint, source, level, None)
                .await?
    {
        return Ok(Some(peer));
    }
    Ok(
        find_first_ready_peer(reader, manifest, tree_key, level, source, None)
            .await?
            .map(|candidate| candidate.partition()),
    )
}

#[cfg(test)]
#[path = "proof_tests.rs"]
mod proof_tests;
