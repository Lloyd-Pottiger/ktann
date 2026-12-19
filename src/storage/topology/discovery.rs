//! Exact incoming-edge and same-level discovery (ADR 0007).
//!
//! A non-root partition's incoming edge is resolved by probing its advisory
//! `parent_hint` together with any caller-supplied candidate parents in one
//! batched read. Maintenance supplies candidates from cached centroid descent
//! when it has observed a stale hint, so the exact root-down level walk is a
//! rare fallback; that walk probes parents in large batches and stops at the
//! first live edge (unique ownership is audited offline, ADR 0019).
//! Snapshot proofs retain the parent-level authority needed for write validation.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::search::rabitq::CentroidFormat;
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionCentroid, PartitionHeader, PartitionState,
    PartitionTransition, ValueCodec, expect_child_entry, expect_stored_header,
};
use crate::storage::{LogicalRange, LogicalReader, WriteLogicalTxn, tree_manifest};

use super::{read_header, read_headers};

/// Maximum concurrent discovery pages, independent of the tree's fanout.
/// Each leg retains the ordinary page bound; at most eight pages are live.
const DISCOVERY_BODY_BATCH: usize = 8;

/// The bound on one incoming-edge discovery or entry scan page.
///
/// Paging only shapes I/O: discovery walks whole tree levels and every page is
/// bounded, so work stays proportional to the scanned level's actual size.
/// A full internal body at the default 768-dimension index fits in a handful
/// of pages; wider rows stop at the byte limit.
const DISCOVERY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 1_024,
    byte_limit: 1_048_576,
};

/// Parents probed per batched incoming-edge read. Each parent costs two keys
/// (`Header` and `ChildEntry`), so one batch is one 1,024-read wave of the
/// FoundationDB adapter's concurrency bound.
const PARENT_PROBE_BATCH: usize = 512;

/// Chunk size for empty-merge witness sibling-Header checks and raw Child Entry
/// scans so witness lookup short-circuits on the first `Ready` peer in O(1).
const MERGE_PEER_HEADER_CHUNK: usize = 32;

const MERGE_PEER_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: MERGE_PEER_HEADER_CHUNK,
    byte_limit: 1_048_576,
};

/// Parses a child Partition Key from one raw `ChildEntry` key/value pair under
/// `prefix` without decoding or allocating centroid floats, enforcing exact
/// `ChildEntry` payload byte length for `parent_level` fail-closed.
pub(super) fn parse_raw_child_key(
    prefix: &[u8],
    dimension: usize,
    parent_level: u32,
    raw_key: &[u8],
    raw_value: &[u8],
) -> Result<PartitionKey> {
    let child = crate::storage::keys::parse_raw_child_key(prefix, raw_key)?;
    // O(1) framing and exact level-specific payload byte length check.
    let _ = ChildEntry::encoded_centroid_slice_for_level(raw_value, dimension, parent_level)?;
    Ok(child)
}

/// One resolved incoming edge: `(parent, parent_header, ChildEntry(parent, child))`.
pub(super) type IncomingEdge = (PartitionKey, PartitionHeader, ChildEntry);

/// Probes `(Header(p), ChildEntry(p, child))` for every candidate `p` in one
/// batched read, returning the first live edge in input order.
///
/// A candidate without the edge is skipped: an advisory hint or a descent
/// candidate may name a retired parent or one the edge moved out of. A live
/// edge under a missing or wrong-level parent is Corruption.
async fn probe_parents<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_id: TreeId,
    child: PartitionKey,
    parent_level: u32,
    parents: &[PartitionKey],
) -> Result<Option<IncomingEdge>> {
    if parents.is_empty() {
        return Ok(None);
    }
    let keys = parents
        .iter()
        .flat_map(|&parent| incoming_edge_keys(index, tree_id, parent, child))
        .collect();
    let values = reader.batch_get(keys).await?;
    if values.len() != 2 * parents.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    for &parent in parents {
        let (Some(header), Some(edge)) = (values.next(), values.next()) else {
            return Err(Error::new(ErrorKind::Backend));
        };
        let Some(edge) = expect_child_entry(edge)? else {
            continue;
        };
        // A parent is internal, so its `Header` alone is its complete view.
        let header = expect_stored_header(header)?
            .ok_or_else(Error::corruption)?
            .with_counter(None)?;
        if header.level() != parent_level
            || edge.model().format()
                != CentroidFormat::for_child_level(edge.model().dimension(), parent_level)
        {
            return Err(Error::corruption());
        }
        return Ok(Some((parent, header, edge)));
    }
    Ok(None)
}

/// Finds `child`'s incoming edge among every partition in `parent_bodies`,
/// probing [`PARENT_PROBE_BATCH`] parents per round trip and stopping at the
/// first live edge. No edge at all is Corruption.
async fn find_parent_in_bodies<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_id: TreeId,
    child: PartitionKey,
    parent_level: u32,
    parent_bodies: &[PartitionKey],
) -> Result<IncomingEdge> {
    for chunk in parent_bodies.chunks(PARENT_PROBE_BATCH) {
        if let Some(found) =
            probe_parents(reader, index, tree_id, child, parent_level, chunk).await?
        {
            return Ok(found);
        }
    }
    Err(Error::corruption())
}

/// Reads the immutable `PartitionCentroid`s of an internal `DrainingSplit`
/// source's two targets (`left`, `right`) from their incoming `ChildEntry`
/// edges.
///
/// Fast path probes `[ChildEntry(parent_hint, left), ChildEntry(parent_hint, right)]`
/// in one O(1) batch. If either target migrated to a different parent during a
/// concurrent ancestor split or merge, falls back to root-down level discovery
/// for the missing target(s).
pub(crate) async fn read_split_target_centroids<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    source_header: PartitionHeader,
    left: PartitionKey,
    right: PartitionKey,
) -> Result<[PartitionCentroid; 2]> {
    let index = manifest.logical_index_id();
    let parent_hint = source_header.parent_hint().ok_or_else(Error::corruption)?;
    let mut values = reader
        .batch_get(vec![
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: parent_hint,
                child: left,
            },
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: parent_hint,
                child: right,
            },
        ])
        .await?
        .into_iter();
    let (Some(left_raw), Some(right_raw)) = (values.next(), values.next()) else {
        return Err(Error::new(ErrorKind::Backend));
    };
    let mut left_entry = expect_child_entry(left_raw)?;
    let mut right_entry = expect_child_entry(right_raw)?;
    let parent_level = source_header
        .level()
        .checked_add(1)
        .ok_or_else(Error::corruption)?;
    let expected_format =
        CentroidFormat::for_child_level(manifest.config().dimension(), parent_level);
    if left_entry.is_none() || right_entry.is_none() {
        let parent_bodies = level_bodies(reader, manifest, tree_id, parent_level).await?;
        for (target, entry) in [(left, &mut left_entry), (right, &mut right_entry)] {
            if entry.is_none() {
                let (_, _, edge) = find_parent_in_bodies(
                    reader,
                    index,
                    tree_id,
                    target,
                    parent_level,
                    &parent_bodies,
                )
                .await?;
                *entry = Some(edge);
            }
        }
    }
    let left_centroid = left_entry.ok_or_else(Error::corruption)?.into_model();
    let right_centroid = right_entry.ok_or_else(Error::corruption)?.into_model();
    if left_centroid.format() != expected_format || right_centroid.format() != expected_format {
        return Err(Error::corruption());
    }
    Ok([left_centroid, right_centroid])
}

/// The keys that fence one resolved incoming edge: `Header(parent)` and
/// `ChildEntry(parent, child)`.
pub(super) fn incoming_edge_keys(
    index: LogicalIndexId,
    tree_id: TreeId,
    parent: PartitionKey,
    child: PartitionKey,
) -> [LogicalKey; 2] {
    [
        LogicalKey::Header {
            index,
            tree_id,
            partition: parent,
        },
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: parent,
            child,
        },
    ]
}

/// Reports whether `header.parent_hint()` still names `source`'s parent,
/// reading `source`'s own `Header` and `LeafCounter` in the same round trip.
///
/// Maintenance calls this inside a transition's write transaction before the
/// transition itself: both reads are plain and land in the transaction's read
/// cache, so the transition's own source and hint reads cost no further round
/// trip. A root (no hint) reports `true`. A `false` result tells the caller to
/// supply candidate parents to the transition; anything malformed is left for
/// the transition's checked reads to reject.
pub(crate) async fn parent_hint_is_live<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    header: PartitionHeader,
) -> Result<bool> {
    let index = txn.require_manifest()?.logical_index_id();
    let Some(hint) = header.parent_hint() else {
        return Ok(true);
    };
    let mut keys = super::header_keys(index, tree_id, source).to_vec();
    keys.extend(incoming_edge_keys(index, tree_id, hint, source));
    let values = txn.batch_get_raw_plain(keys).await?;
    Ok(matches!(values.as_slice(), [_, _, Some(_), Some(_)]))
}

/// Resolves one non-root partition's incoming `ChildEntry` from the snapshot,
/// returning `(parent, parent_header, edge)` without protecting it.
///
/// Probes `child_header.parent_hint()` and every `candidates` parent in one
/// batched read. Only when none holds the edge (a stale hint after an ancestor
/// split or merge, ADR 0007, with no or missed candidates) does it fall back to
/// the exact root-down walk of the parent level. A caller that stages a change
/// before deciding to commit it protects [`incoming_edge_keys`] itself.
pub(super) async fn resolve_parent<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    child: PartitionKey,
    child_header: PartitionHeader,
    candidates: &[PartitionKey],
) -> Result<IncomingEdge> {
    let index = manifest.logical_index_id();
    let parent_level = child_header
        .level()
        .checked_add(1)
        .ok_or_else(Error::corruption)?;
    let mut first = Vec::with_capacity(1 + candidates.len());
    for parent in child_header
        .parent_hint()
        .into_iter()
        .chain(candidates.iter().copied())
    {
        if !first.contains(&parent) {
            first.push(parent);
        }
    }
    if let Some(found) = probe_parents(reader, index, tree_id, child, parent_level, &first).await? {
        return Ok(found);
    }
    let bodies = level_bodies(reader, manifest, tree_id, parent_level).await?;
    find_parent_in_bodies(reader, index, tree_id, child, parent_level, &bodies).await
}

/// [`resolve_parent`], then protects the resolved `Header(parent)` and
/// `ChildEntry(parent, child)` so a concurrent edge move or parent membership
/// change aborts the commit.
pub(super) async fn resolve_and_lock_parent<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    child: PartitionKey,
    child_header: PartitionHeader,
    candidates: &[PartitionKey],
) -> Result<IncomingEdge> {
    let manifest = txn.require_manifest()?;
    let resolved = resolve_parent(txn, manifest, tree_id, child, child_header, candidates).await?;
    txn.protect(&incoming_edge_keys(
        manifest.logical_index_id(),
        tree_id,
        resolved.0,
        child,
    ))?;
    Ok(resolved)
}

/// Locks `source`'s unique incoming Child Entry and one same-level `Ready`
/// witness peer, returning the resolved incoming edge and the witness if any
/// exists.
///
/// Used when an empty (`entry_count == 0`) non-root `Ready` partition retires
/// atomically without any move targets to protect. Protecting the witness
/// `Header` guarantees at least one `Ready` partition survives at that level
/// across concurrent empty-partition retirements, so a tree never retires its
/// last partition at a level.
pub(super) async fn lock_incoming_edge_and_ready_witness<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_id: TreeId,
    source: PartitionKey,
    source_header: PartitionHeader,
    candidates: &[PartitionKey],
) -> Result<(IncomingEdge, Option<PartitionKey>)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let level = source_header.level();
    let parent_level = level.checked_add(1).ok_or_else(Error::corruption)?;
    let incoming =
        resolve_parent(txn, manifest, tree_id, source, source_header, candidates).await?;
    let parent = incoming.0;
    txn.protect(&incoming_edge_keys(index, tree_id, parent, source))?;

    let mut witness = find_first_ready_peer_in_body(
        txn,
        manifest,
        tree_id,
        parent,
        source,
        level,
        TargetUse::Merge,
    )
    .await?
    .map(|(peer, _, _)| peer);
    if witness.is_none() {
        let bodies = level_bodies(txn, manifest, tree_id, parent_level).await?;
        for other_parent in bodies.into_iter().filter(|&body| body != parent) {
            witness = find_first_ready_peer_in_body(
                txn,
                manifest,
                tree_id,
                other_parent,
                source,
                level,
                TargetUse::Merge,
            )
            .await?
            .map(|(peer, _, _)| peer);
            if witness.is_some() {
                break;
            }
        }
    }
    if let Some(witness) = witness {
        txn.protect(&[LogicalKey::Header {
            index,
            tree_id,
            partition: witness,
        }])?;
    }
    Ok((incoming, witness))
}

/// What a selected same-level peer receives, which decides the peers that
/// qualify.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TargetUse {
    /// Merged entries or Child Entries: any `Ready` peer. Filling a childless
    /// internal peer is how its level recovers, so it qualifies.
    Merge,
    /// A foreground write rerouted away from a childless internal partition:
    /// a `Ready` internal partition holding a Child Entry to descend into.
    /// Admitting a childless peer would let two childless peers reroute to
    /// each other forever.
    Write,
}

impl TargetUse {
    /// Returns whether a same-level peer view qualifies for this use.
    #[must_use]
    pub(crate) fn admits(self, header: PartitionHeader) -> bool {
        header.state() == PartitionState::Ready
            && match self {
                Self::Merge => true,
                Self::Write => header.level() == 1 || header.entry_count() > 0,
            }
    }
}

/// Scans one parent body's `ChildEntry` keys raw-only in small pages and
/// batch-reads sibling `Header`s in chunks, short-circuiting on the first
/// peer (`!= source`) at `level` that `target_use` admits.
///
/// Returns `(child_key, raw_child_entry_bytes, header)` without decoding any
/// unselected `ChildEntry` centroid.
async fn find_first_ready_peer_in_body<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    parent: PartitionKey,
    source: PartitionKey,
    level: u32,
    target_use: TargetUse,
) -> Result<Option<(PartitionKey, Bytes, PartitionHeader)>> {
    let dimension = manifest.config().dimension();
    let index = manifest.logical_index_id();
    let range = LogicalRange::child_entries(manifest, tree_id, parent)?;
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
        let parent_level = level.checked_add(1).ok_or_else(Error::corruption)?;
        for (raw_key, raw_value) in items {
            let child = parse_raw_child_key(prefix, dimension, parent_level, &raw_key, &raw_value)?;
            if child != source {
                siblings.push((child, raw_value));
            }
        }
        for chunk in siblings.chunks(MERGE_PEER_HEADER_CHUNK) {
            let partitions: Vec<PartitionKey> =
                chunk.iter().map(|(partition, _)| *partition).collect();
            let headers = read_headers(reader, index, tree_id, &partitions).await?;
            for ((child, raw_value), header) in chunk.iter().zip(headers) {
                let header = header.ok_or_else(Error::corruption)?;
                if header.level() != level {
                    return Err(Error::corruption());
                }
                if target_use.admits(header) {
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
    tree_id: TreeId,
    parent_level: u32,
    bodies: &[PartitionKey],
    out: &mut Vec<PartitionKey>,
) -> Result<()> {
    let dimension = manifest.config().dimension();
    for chunk in bodies.chunks(DISCOVERY_BODY_BATCH) {
        let mut pending = chunk
            .iter()
            .map(|&body| Ok((LogicalRange::child_entries(manifest, tree_id, body)?, None)))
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
                        prefix,
                        dimension,
                        parent_level,
                        &raw_key,
                        &raw_value,
                    )?);
                }
                *cursor = next_cursor;
            }
            pending.retain(|(_, cursor)| cursor.is_some());
        }
    }
    Ok(())
}

/// Walks from the tree's authoritative root (`TreeManifest.root`) down to
/// `level`, returning every partition body at that level, by the exact bounded
/// root-down walk of ADR 0007.
///
/// Used as the fallback path on stale `parent_hint`s and for full-level merge
/// target discovery. A root is always `Ready`; a level that fails to decrement
/// and an unreachable level are Corruption.
async fn level_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    level: u32,
) -> Result<Vec<PartitionKey>> {
    let index = manifest.logical_index_id();
    let root = tree_manifest::read_root_by_id(reader, manifest, tree_id, None).await?;
    let root_header = read_header(reader, index, tree_id, root).await?;
    if !root_header.is_root()
        || root_header.transition() != PartitionTransition::Ready
        || root_header.level() < level
    {
        return Err(Error::corruption());
    }

    let mut current_level = root_header.level();
    let mut bodies = vec![root];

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
                        tree_id,
                        partition,
                    })
                    .collect();
                // Only the level is checked, so the structural `Header` suffices.
                for value in reader.batch_get(header_keys).await? {
                    let header = expect_stored_header(value)?.ok_or_else(Error::corruption)?;
                    if header.level() != current_level {
                        return Err(Error::corruption());
                    }
                }
            }
            scan_child_keys_raw(reader, manifest, tree_id, current_level, chunk, &mut next).await?;
        }
        if next.is_empty() {
            // A level above one that cannot be reached contradicts the
            // level-decrement invariant.
            return Err(Error::corruption());
        }
        bodies = next;
        current_level -= 1;
    }
}

/// One legal same-level `Ready` merge peer discovered by the bounded
/// fallback scan when all top-`K` descent candidates are non-`Ready` or above
/// an optional entry-count ceiling (ADR 0008).
pub(crate) struct LevelCandidate {
    partition: PartitionKey,
    entry: ChildEntry,
    header: PartitionHeader,
}

impl LevelCandidate {
    /// Returns the candidate's Partition Key.
    pub(crate) const fn partition(&self) -> PartitionKey {
        self.partition
    }

    /// Returns the candidate's immutable routing model.
    pub(crate) fn centroid(&self) -> &PartitionCentroid {
        self.entry.model()
    }

    /// Returns the candidate's decoded Header.
    pub(crate) const fn header(&self) -> &PartitionHeader {
        &self.header
    }
}

/// Finds the first same-level peer (`!= exclude_source`) that `target_use`
/// admits, scanning raw `ChildEntry` keys in small chunks and decoding only
/// the winning `ChildEntry` centroid.
///
/// Used strictly as the fallback path when bounded top-`K` merge target
/// descent finds zero legal `Ready` targets among its top-`K` candidates.
/// Short-circuits immediately on the first matching peer; returns `None` only
/// when zero legal `Ready` peers exist anywhere at `level` (preserving exact
/// `NoReadyTarget` semantics, ADR 0008).
pub(crate) async fn find_first_ready_peer<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    level: u32,
    exclude_source: PartitionKey,
    target_use: TargetUse,
) -> Result<Option<LevelCandidate>> {
    let index = manifest.logical_index_id();
    let parent_level = level.checked_add(1).ok_or_else(Error::corruption)?;
    let bodies = level_bodies(reader, manifest, tree_id, parent_level).await?;
    let codec = ValueCodec::for_index(manifest);
    for &parent in &bodies {
        if let Some((child, raw_value, header)) = find_first_ready_peer_in_body(
            reader,
            manifest,
            tree_id,
            parent,
            exclude_source,
            level,
            target_use,
        )
        .await?
        {
            let key = LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: parent,
                child,
            };
            let entry = expect_child_entry(Some(codec.decode(&key, raw_value)?))?
                .ok_or_else(Error::corruption)?;
            if entry.model().format()
                != CentroidFormat::for_child_level(manifest.config().dimension(), parent_level)
            {
                return Err(Error::corruption());
            }
            return Ok(Some(LevelCandidate {
                partition: child,
                entry,
                header,
            }));
        }
    }
    Ok(None)
}

#[cfg(test)]
#[path = "proof_tests.rs"]
mod proof_tests;
