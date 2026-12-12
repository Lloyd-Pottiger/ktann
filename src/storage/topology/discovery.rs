//! Exact incoming-edge and same-level discovery with O(1) advisory `parent_hint`
//! fast path and root-down fallback (ADR 0007).
//! Snapshot proofs retain the parent-level authority needed for write validation.

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionCentroid, PartitionHeader, PartitionState,
    PartitionTransition, ValueCodec, expect_child_entry, expect_stored_header,
};
use crate::storage::{LogicalRange, LogicalReader, WriteLogicalTxn, tree_manifest};

use super::{corrupt, read_header, read_headers};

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
/// returning the unique owning `(parent, ChildEntry)` or `Corruption` on
/// missing/duplicate edge.
async fn find_incoming_edge_in<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    child: PartitionKey,
    parent_bodies: &[PartitionKey],
) -> Result<(PartitionKey, ChildEntry)> {
    let index = manifest.logical_index_id();
    let mut found: Option<(PartitionKey, ChildEntry)> = None;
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
            if let Some(entry) = expect_child_entry(value)? {
                if found.is_some() {
                    return Err(corrupt());
                }
                found = Some((parent, entry));
            }
        }
    }
    found.ok_or_else(corrupt)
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
    find_incoming_edge_in(reader, manifest, tree_key, child, parent_bodies)
        .await
        .map(|(parent, _)| parent)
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
    tree_key: &TreeKey,
    source_header: PartitionHeader,
    left: PartitionKey,
    right: PartitionKey,
) -> Result<[PartitionCentroid; 2]> {
    let index = manifest.logical_index_id();
    let parent_hint = source_header.parent_hint().ok_or_else(corrupt)?;
    let mut values = reader
        .batch_get(vec![
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent_hint,
                child: left,
            },
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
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
    if left_entry.is_none() || right_entry.is_none() {
        let parent_level = source_header.level().checked_add(1).ok_or_else(corrupt)?;
        let parent_bodies = level_bodies(reader, manifest, tree_key, parent_level).await?;
        if left_entry.is_none() {
            left_entry = Some(
                find_incoming_edge_in(reader, manifest, tree_key, left, &parent_bodies)
                    .await?
                    .1,
            );
        }
        if right_entry.is_none() {
            right_entry = Some(
                find_incoming_edge_in(reader, manifest, tree_key, right, &parent_bodies)
                    .await?
                    .1,
            );
        }
    }
    let left_centroid = left_entry.ok_or_else(corrupt)?.model().clone();
    let right_centroid = right_entry.ok_or_else(corrupt)?.model().clone();
    Ok([left_centroid, right_centroid])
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

/// The keys that fence one resolved incoming edge: `Header(parent)` and
/// `ChildEntry(parent, child)`.
pub(super) fn incoming_edge_keys(
    index: LogicalIndexId,
    tree_key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
) -> [LogicalKey; 2] {
    [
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
    ]
}

/// Probes `(Header(parent), ChildEntry(parent, child))` in one batched read.
///
/// Returns `Ok(Some(..))` when `parent` holds the live incoming edge at
/// `expected_parent_level`, `Ok(None)` when the advisory hint is stale (parent
/// retired or edge moved out during a parent split/merge), and `Corruption` on
/// dangling edges or wrong-level live edges.
async fn try_parent<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    parent: PartitionKey,
    child: PartitionKey,
    expected_parent_level: u32,
) -> Result<Option<(PartitionKey, PartitionHeader, ChildEntry)>> {
    let mut values = reader
        .batch_get(incoming_edge_keys(index, tree_key, parent, child).into())
        .await?
        .into_iter();
    // A parent is internal, so its `Header` alone is its complete view.
    let parent_header = expect_stored_header(
        values
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?,
    )?
    .map(|header| header.with_counter(None))
    .transpose()?;
    let edge = expect_child_entry(
        values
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

/// Resolves one non-root partition's unique incoming `ChildEntry` from the
/// snapshot, returning `(parent, parent_header, edge)` without protecting it.
///
/// Tries `child_header.parent_hint()` in O(1) first; falls back to an exact
/// root-down level walk only on a stale hint (e.g., after the parent split or
/// merged without rewriting its children's advisory hints, preserving ADR 0007
/// zero child write amplification). A caller that stages a change before
/// deciding to commit it protects [`incoming_edge_keys`] itself.
pub(super) async fn resolve_parent<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    child: PartitionKey,
    child_header: PartitionHeader,
) -> Result<(PartitionKey, PartitionHeader, ChildEntry)> {
    let index = manifest.logical_index_id();
    let parent_level = child_header.level().checked_add(1).ok_or_else(corrupt)?;
    if let Some(hint) = child_header.parent_hint()
        && let Some(found) = try_parent(reader, index, tree_key, hint, child, parent_level).await?
    {
        return Ok(found);
    }
    let bodies = level_bodies(reader, manifest, tree_key, parent_level).await?;
    let parent = resolve_parent_in_bodies(reader, manifest, tree_key, child, &bodies).await?;
    try_parent(reader, index, tree_key, parent, child, parent_level)
        .await?
        .ok_or_else(corrupt)
}

/// [`resolve_parent`], then protects the resolved `Header(parent)` and
/// `ChildEntry(parent, child)` so a concurrent edge move or parent membership
/// change aborts the commit.
pub(super) async fn resolve_and_lock_parent<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    child: PartitionKey,
    child_header: PartitionHeader,
) -> Result<(PartitionKey, PartitionHeader, ChildEntry)> {
    let manifest = txn.require_manifest()?;
    let resolved = resolve_parent(txn, manifest, tree_key, child, child_header).await?;
    txn.protect(&incoming_edge_keys(
        manifest.logical_index_id(),
        tree_key,
        resolved.0,
        child,
    ))?;
    Ok(resolved)
}

/// Locks `source`'s unique incoming Child Entry and one same-level `Ready`
/// witness peer, returning the witness if any exists.
///
/// The incoming edge is resolved via `source_header.parent_hint()` in O(1)
/// (update-protecting `ChildEntry(hint, source)` without a root walk or parent
/// `Header` lock), falling back to root-down level discovery on a stale hint.
/// The witness search short-circuits on the first `Ready` sibling under the
/// owning parent before scanning the rest of the level, decoding no centroid.
///
/// Protecting the witness `Header` keeps one `Ready` partition at the level
/// across concurrent merge starts: two partitions that each observe the other
/// as their only peer cannot both commit, so no level is left with only
/// `Merging` partitions and a tree never retires its last partition at a level.
pub(super) async fn lock_incoming_edge_and_ready_witness<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
) -> Result<Option<PartitionKey>> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let level = source_header.level();
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;
    let edge_key = |parent| LogicalKey::ChildEntry {
        index,
        tree_key: tree_key.clone(),
        partition: parent,
        child: source,
    };

    let hinted_parent = match source_header.parent_hint() {
        Some(hint) => expect_child_entry(txn.get_for_update(edge_key(hint)).await?)?.map(|_| hint),
        None => None,
    };
    let (parent, mut parent_bodies) = match hinted_parent {
        Some(parent) => (parent, None),
        None => {
            let bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
            let parent = resolve_parent_in_bodies(txn, manifest, tree_key, source, &bodies).await?;
            expect_child_entry(txn.get_for_update(edge_key(parent)).await?)?.ok_or_else(corrupt)?;
            (parent, Some(bodies))
        }
    };

    let mut witness = find_first_ready_peer_in_body(
        txn,
        manifest,
        tree_key,
        parent,
        source,
        level,
        TargetUse::Merge,
    )
    .await?
    .map(|(peer, _, _)| peer);
    if witness.is_none() {
        let bodies = match parent_bodies.take() {
            Some(bodies) => bodies,
            None => level_bodies(txn, manifest, tree_key, parent_level).await?,
        };
        for other_parent in bodies.into_iter().filter(|&body| body != parent) {
            witness = find_first_ready_peer_in_body(
                txn,
                manifest,
                tree_key,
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
            tree_key: tree_key.clone(),
            partition: witness,
        }])?;
    }
    Ok(witness)
}

/// What a selected same-level peer receives, which decides the peers that
/// qualify.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TargetUse {
    /// Merged entries or Child Entries: any `Ready` peer. Filling a childless
    /// internal peer is how its level recovers, so it qualifies.
    Merge,
    /// A foreground write rerouted away from a `Merging` or childless
    /// partition: a `Ready` leaf, or a `Ready` internal partition holding a
    /// Child Entry to descend into. Admitting a childless peer would let two
    /// childless peers reroute to each other forever.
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
    tree_key: &TreeKey,
    parent: PartitionKey,
    source: PartitionKey,
    level: u32,
    target_use: TargetUse,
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
            let partitions: Vec<PartitionKey> =
                chunk.iter().map(|(partition, _)| *partition).collect();
            let headers = read_headers(reader, index, tree_key, &partitions).await?;
            for ((child, raw_value), header) in chunk.iter().zip(headers) {
                let header = header.ok_or_else(corrupt)?;
                if header.level() != level {
                    return Err(corrupt());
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
    tree_key: &TreeKey,
    level: u32,
) -> Result<Vec<PartitionKey>> {
    let index = manifest.logical_index_id();
    let root = tree_manifest::read_root(reader, index, tree_key).await?;
    let root_header = read_header(reader, index, tree_key, root).await?;
    if !root_header.is_root()
        || root_header.transition() != PartitionTransition::Ready
        || root_header.level() < level
    {
        return Err(corrupt());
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
                        tree_key: tree_key.clone(),
                        partition,
                    })
                    .collect();
                // Only the level is checked, so the structural `Header` suffices.
                for value in reader.batch_get(header_keys).await? {
                    let header = expect_stored_header(value)?.ok_or_else(corrupt)?;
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
    tree_key: &TreeKey,
    level: u32,
    exclude_source: PartitionKey,
    target_use: TargetUse,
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
            target_use,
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
