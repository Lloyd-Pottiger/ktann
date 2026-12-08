//! Exact incoming-edge and same-level discovery without reverse parent pointers.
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

use super::authority::{read_header, read_state};
use super::{corrupt, root_partition};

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
/// `ChildEntry` payload byte length and embedded child-ID agreement fail-closed.
fn parse_raw_child_key(
    prefix: &[u8],
    dimension: usize,
    raw_key: &[u8],
    raw_value: &[u8],
) -> Result<PartitionKey> {
    let suffix = raw_key.strip_prefix(prefix).ok_or_else(corrupt)?;
    let bytes: [u8; 8] = suffix.try_into().map_err(|_| corrupt())?;
    let child = PartitionKey::new(u64::from_be_bytes(bytes)).map_err(|_| corrupt())?;
    // O(1) framing, exact payload byte length, and embedded child-ID check.
    let _ = ChildEntry::encoded_centroid_slice(raw_value, dimension)?;
    if raw_value[1..9] != bytes {
        return Err(corrupt());
    }
    Ok(child)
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
        _ => Ok(
            find_incoming_edge_in(reader, manifest, tree_key, child, parent_bodies)
                .await?
                .ok_or_else(corrupt)?
                .0,
        ),
    }
}

/// Rediscovers one partition's unique incoming Child Entry by walking from the
/// root down to the required parent level and point-reading `(parent, child)`
/// across that level's bodies (ADR 0007).
///
/// A duplicate match is Corruption; no match returns `None`.
async fn find_incoming_edge<T: LogicalReader>(
    txn: &mut T,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    level: u32,
) -> Result<Option<(PartitionKey, ChildEntry)>> {
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;
    let bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
    find_incoming_edge_in(txn, manifest, tree_key, partition, &bodies).await
}

/// Resolves a unique incoming edge within an already discovered parent level
/// by exact `(parent, child)` point reads rather than scanning sibling entries.
async fn find_incoming_edge_in<T: LogicalReader>(
    txn: &mut T,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
    bodies: &[PartitionKey],
) -> Result<Option<(PartitionKey, ChildEntry)>> {
    let index = manifest.logical_index_id();
    let mut found: Option<(PartitionKey, ChildEntry)> = None;
    for chunk in bodies.chunks(DISCOVERY_SCAN_LIMITS.item_limit) {
        let keys = chunk
            .iter()
            .map(|&body| LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: body,
                child: partition,
            })
            .collect();
        for (&body, value) in chunk.iter().zip(txn.batch_get(keys).await?) {
            if let Some(entry) = expect_child_entry(value)? {
                if entry.child() != partition || found.is_some() {
                    return Err(corrupt());
                }
                found = Some((body, entry));
            }
        }
    }
    Ok(found)
}

/// Ephemeral proof of one non-root partition's unique incoming parent in a read
/// snapshot.
///
/// Publication update-protects only the owning `parent` Header and `(parent,
/// child)` Child Entry so transitions under distinct parents neither serialize
/// on process-local body locks nor conflict on sibling parent Headers.
/// Tree-wide unique parent ownership and reachability are verified offline by
/// `Index::verify` (ADR 0019).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct IncomingEdgeProof {
    child: PartitionKey,
    level: u32,
    parent: PartitionKey,
}

impl IncomingEdgeProof {
    /// Resolves `child`'s unique incoming parent at `child_level + 1` in one
    /// consistent read snapshot. Because the caller already observed `child` in
    /// an active transition state in the same snapshot, an absent or duplicate
    /// incoming edge is Corruption.
    pub(crate) async fn read<R: LogicalReader>(
        reader: &mut R,
        manifest: &IndexManifest,
        tree: &TreeKey,
        child: PartitionKey,
        child_level: u32,
    ) -> Result<Self> {
        let level = child_level.checked_add(1).ok_or_else(corrupt)?;
        let (parent, _) = find_incoming_edge(reader, manifest, tree, child, child_level)
            .await?
            .ok_or_else(corrupt)?;
        Ok(Self {
            child,
            level,
            parent,
        })
    }

    /// Returns the discovered owning parent Partition Key.
    pub(crate) const fn parent(self) -> PartitionKey {
        self.parent
    }

    /// Appends this proof's update-protected validation keys into `out` so a
    /// caller can warm them alongside other transaction fences in one batch.
    pub(crate) fn push_validation_keys(
        self,
        index: LogicalIndexId,
        tree: &TreeKey,
        out: &mut Vec<LogicalKey>,
    ) {
        out.push(LogicalKey::Header {
            index,
            tree_key: tree.clone(),
            partition: self.parent,
        });
        out.push(LogicalKey::ChildEntry {
            index,
            tree_key: tree.clone(),
            partition: self.parent,
            child: self.child,
        });
    }

    /// Validates that `self.parent` still owns `self.child`'s incoming edge at
    /// `self.level` in `txn`. False means the edge moved or the parent level
    /// changed so the caller must discard its private plan and rediscover;
    /// structural contradictions fail closed with Corruption.
    pub(crate) async fn validate<T: WriteTxn>(
        self,
        txn: &mut WriteLogicalTxn<'_, T>,
        tree: &TreeKey,
    ) -> Result<bool> {
        let index = txn.require_manifest()?.logical_index_id();
        let mut protected = txn
            .batch_get_for_update(vec![
                LogicalKey::Header {
                    index,
                    tree_key: tree.clone(),
                    partition: self.parent,
                },
                LogicalKey::ChildEntry {
                    index,
                    tree_key: tree.clone(),
                    partition: self.parent,
                    child: self.child,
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
        let (Some(parent_header), Some(edge)) = (parent_header, edge) else {
            return Ok(false);
        };
        if edge.child() != self.child {
            return Err(corrupt());
        }
        if parent_header.level() != self.level {
            return Ok(false);
        }
        Ok(true)
    }
}

/// Rediscovers one non-root partition's unique incoming Child Entry (unless
/// already resolved by a validated proof) and update-protects both
/// `ChildEntry(parent, partition)` and `Header(parent)` in one batched read.
///
/// A missing or duplicate edge or level mismatch is Corruption; a concurrent
/// edge move or parent Header edit aborts the commit through the protected
/// reads (ADR 0007).
pub(super) async fn lock_incoming_edge_and_parent_header<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    partition: PartitionKey,
    level: u32,
    parent: Option<PartitionKey>,
) -> Result<(PartitionKey, PartitionHeader)> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;
    let parent = if let Some(parent) = parent {
        parent
    } else {
        let bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
        resolve_parent_in_bodies(txn, manifest, tree_key, partition, &bodies).await?
    };
    let mut protected = txn
        .batch_get_for_update(vec![
            LogicalKey::ChildEntry {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
                child: partition,
            },
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: parent,
            },
        ])
        .await?
        .into_iter();
    let edge = expect_child_entry(
        protected
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?,
    )?
    .ok_or_else(corrupt)?;
    if edge.child() != partition {
        return Err(corrupt());
    }
    let parent_header = expect_header(
        protected
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?,
    )?
    .ok_or_else(corrupt)?;
    if parent_header.level() != parent_level {
        return Err(corrupt());
    }
    Ok((parent, parent_header))
}

/// Locks `source`'s unique incoming Child Entry and returns whether at least
/// one legal same-level `Ready` merge target exists without decoding centroids.
///
/// Fast-paths by scanning only `source`'s own parent's `ChildEntry` keys raw
/// and batch-reading sibling `Header`s in small chunks, short-circuiting on
/// the first `Ready` sibling. Falls back to other parents at `level + 1` only
/// when `source`'s own parent holds zero `Ready` siblings.
pub(super) async fn lock_incoming_edge_and_has_ready_peer<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    source: PartitionKey,
    level: u32,
) -> Result<bool> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    let parent_level = level.checked_add(1).ok_or_else(corrupt)?;
    let parent_bodies = level_bodies(txn, manifest, tree_key, parent_level).await?;
    let parent = resolve_parent_in_bodies(txn, manifest, tree_key, source, &parent_bodies).await?;
    let edge = expect_child_entry(
        txn.get_for_update(LogicalKey::ChildEntry {
            index,
            tree_key: tree_key.clone(),
            partition: parent,
            child: source,
        })
        .await?,
    )?
    .ok_or_else(corrupt)?;
    if edge.child() != source {
        return Err(corrupt());
    }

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
/// Partitions persist no reverse parent pointers, so the walk reads every
/// partition Header at each level to prove the level invariant and collects
/// the next level from scanned Child Entries. While the root is `Splitting`
/// or `DrainingSplit` its targets have no incoming edge of their own, so the
/// exclusive target slots named by the root State are added to the root's
/// level. A level that fails to decrement and an unreachable level are
/// Corruption. Paging only shapes I/O: every page is bounded, so work stays
/// proportional to the scanned levels' actual size.
async fn level_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    level: u32,
) -> Result<Vec<PartitionKey>> {
    let index = manifest.logical_index_id();
    let root = root_partition();
    let root_header = read_header(reader, index, tree_key, root).await?;
    if root_header.level() < level {
        return Err(corrupt());
    }

    let mut current_level = root_header.level();
    let mut bodies = vec![root];
    // Steady-state Ready roots have no exclusive split targets (ADR 0019), so
    // skip reading root State when `root_header.state() == Ready`. Any
    // non-`Ready` root must have a matching `Splitting` or `DrainingSplit`
    // State; a `DrainingSplit` root's targets must exist at `root_header.level()`.
    if root_header.state() != PartitionState::Ready {
        let root_state = read_state(reader, index, tree_key, root)
            .await?
            .ok_or_else(corrupt)?;
        if root_state.state() != root_header.state() {
            return Err(corrupt());
        }
        let (draining, [left, right]) = match root_state {
            PartitionTransition::Splitting { left, right, .. } => (false, [left, right]),
            PartitionTransition::DrainingSplit { left, right, .. } => (true, [left, right]),
            _ => return Err(corrupt()),
        };
        if left == right || left == root || right == root {
            return Err(corrupt());
        }
        if draining {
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
    entry: ChildEntry,
    header: PartitionHeader,
}

impl LevelCandidate {
    /// Returns the candidate's Partition Key.
    pub(crate) const fn partition(&self) -> PartitionKey {
        self.entry.child()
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
            if entry.child() != child {
                return Err(corrupt());
            }
            return Ok(Some(LevelCandidate {
                parent,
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
