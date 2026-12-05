//! Snapshot preparation and atomic graph publication for topology changes.
//!
//! The topology owner protects every source before editing headers or membership,
//! then includes graph records in the same commit. Graph CPU work runs only in
//! `prepare`, outside the transaction and under the caller's retained admission.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

use super::backend::{ReadOps, ScanLimits, WriteTxn};
use super::keys::{LogicalKey, TreeKey};
use super::values::{
    ChildEntry, GRAPH_CHUNK_BYTES, GraphChunk, GraphDescriptor, IndexLifecycle, IndexManifest,
    PartitionHeader, PersistentValue, ValueCodec, requires_persisted_graph,
};
use super::{LogicalRange, LogicalReader, MutationBuilder, ReadLogicalTxn, WriteLogicalTxn};
use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::cache::{
    BodyEntries, CacheKeyRef, CachedBody, InternalBody, InternalBodyBuilder, PartitionCache,
    PartitionKind,
};
use crate::search::local_hnsw::{
    persistence::{
        GraphRecords, GraphSource, admit_cached_validation, build_records, update_cached_records,
        update_records, validate_descriptor_envelope, validate_encoded,
    },
    validate_body,
};
use crate::search::numeric::MetricKernel;

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

fn stale() -> Error {
    Error::new(ErrorKind::RetryableAbort)
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

/// Canonical persistent wire tag for [`PersistentValue::GraphChunk`] (`0x13`).
const TAG_GRAPH_CHUNK: u8 = 0x13;

// Covers bounded Manifest/schema clones, vector headers, descriptors, and plans.
const METADATA_BYTES: usize = 16 * 1024;
const PAGE: ScanLimits = ScanLimits {
    item_limit: 64,
    byte_limit: 256 * 1024,
};

enum SourceBody {
    Loaded {
        body: Arc<InternalBody>,
        chunks: Vec<(u32, GraphChunk)>,
    },
    Cached {
        cached: Arc<CachedBody>,
        body: Arc<InternalBody>,
    },
}

impl SourceBody {
    fn internal_body(&self) -> &Arc<InternalBody> {
        match self {
            Self::Loaded { body, .. } | Self::Cached { body, .. } => body,
        }
    }

    fn chunk_count(&self, descriptor: Option<&GraphDescriptor>) -> usize {
        match self {
            Self::Loaded { chunks, .. } => chunks.len(),
            Self::Cached { .. } => descriptor.map_or(0, GraphDescriptor::chunks) as usize,
        }
    }
}

impl fmt::Debug for SourceBody {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loaded { body, chunks } => formatter
                .debug_struct("Loaded")
                .field("children", &body.len())
                .field("chunks", &chunks.len())
                .finish(),
            Self::Cached { cached, body } => formatter
                .debug_struct("Cached")
                .field("children", &body.len())
                .field("heap_bytes", &cached.heap_bytes())
                .finish(),
        }
    }
}

/// Parses raw `(key, value)` `GraphChunk` entries from a validated range scan
/// into zero-copy `(ordinal, GraphChunk)` pairs without `LogicalKey` or
/// `PersistentValue` decode allocations.
fn append_raw_graph_chunks(
    prefix: &[u8],
    items: Vec<(Bytes, Bytes)>,
    chunk_count: u32,
    chunks: &mut Vec<(u32, GraphChunk)>,
) -> Result<()> {
    for (raw_key, raw_value) in items {
        let suffix = raw_key.strip_prefix(prefix).ok_or_else(corrupt)?;
        let ord_bytes: [u8; 4] = suffix.try_into().map_err(|_| corrupt())?;
        let ordinal = u32::from_be_bytes(ord_bytes);
        if ordinal as usize != chunks.len() || ordinal >= chunk_count {
            return Err(corrupt());
        }
        if raw_value.len() < 5 || raw_value[0] != TAG_GRAPH_CHUNK {
            return Err(corrupt());
        }
        let len_bytes: [u8; 4] = raw_value[1..5].try_into().map_err(|_| corrupt())?;
        let payload_len = u32::from_be_bytes(len_bytes) as usize;
        if payload_len == 0 || payload_len > GRAPH_CHUNK_BYTES || raw_value.len() != 5 + payload_len
        {
            return Err(corrupt());
        }
        chunks.push((ordinal, GraphChunk(raw_value.slice(5..))));
    }
    Ok(())
}

async fn scan_graph_chunks<R: LogicalReader, C: Fn() -> Result<()> + ?Sized>(
    txn: &mut R,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    chunk_count: u32,
    check: &C,
) -> Result<Vec<(u32, GraphChunk)>> {
    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(chunk_count as usize)
        .map_err(|_| limit())?;
    let range = LogicalRange::graph_chunks(manifest, tree, partition)?;
    let mut cursor = None;
    loop {
        check()?;
        let (items, next) = txn.scan(&range, cursor.as_ref(), PAGE).await?.into_parts();
        for item in items {
            let LogicalKey::GraphChunk { chunk, .. } = item.key() else {
                return Err(corrupt());
            };
            let ordinal = *chunk;
            if ordinal as usize != chunks.len() || ordinal >= chunk_count {
                return Err(corrupt());
            }
            let PersistentValue::GraphChunk(chunk) = item.into_value() else {
                return Err(corrupt());
            };
            chunks.push((ordinal, chunk));
        }
        cursor = next;
        if cursor.is_none() {
            break;
        }
    }
    if chunks.len() != chunk_count as usize {
        return Err(corrupt());
    }
    Ok(chunks)
}

/// A complete existing partition body, including graph-free empty/leaf bodies.
#[derive(Debug)]
pub struct GraphTransitionSource {
    manifest: IndexManifest,
    tree: TreeKey,
    partition: PartitionKey,
    header: Option<PartitionHeader>,
    descriptor: Option<GraphDescriptor>,
    body: SourceBody,
}

impl GraphTransitionSource {
    /// Reads a bounded snapshot; an absent partition is a valid creation source.
    pub async fn read<T: ReadOps, C: Fn() -> Result<()> + ?Sized>(
        txn: &mut ReadLogicalTxn<'_, T>,
        tree: &TreeKey,
        partition: PartitionKey,
        working_bytes: usize,
        check: &C,
    ) -> Result<Self> {
        Self::read_cached(txn, None, tree, partition, working_bytes, check).await
    }

    /// Reads a bounded snapshot, reusing a snapshot-validated cached internal
    /// body when its epoch and descriptor binding match `txn` without changing
    /// working-memory admission.
    pub(crate) async fn read_cached<T: ReadOps, C: Fn() -> Result<()> + ?Sized>(
        txn: &mut ReadLogicalTxn<'_, T>,
        cache: Option<&PartitionCache>,
        tree: &TreeKey,
        partition: PartitionKey,
        working_bytes: usize,
        check: &C,
    ) -> Result<Self> {
        check()?;
        let manifest = txn.require_manifest()?.clone();
        if manifest.lifecycle() != IndexLifecycle::Active
            || manifest.config().local_graph().is_none()
        {
            return Err(stale());
        }
        let index = manifest.logical_index_id();
        let values = txn
            .batch_get(vec![
                LogicalKey::Manifest(index),
                LogicalKey::Header {
                    index,
                    tree_key: tree.clone(),
                    partition,
                },
                LogicalKey::GraphDescriptor {
                    index,
                    tree_key: tree.clone(),
                    partition,
                },
            ])
            .await?;
        let mut values = values.into_iter();
        if values.next().flatten()
            != Some(PersistentValue::IndexManifest(Box::new(manifest.clone())))
        {
            return Err(stale());
        }
        let header = match values.next().flatten() {
            Some(PersistentValue::PartitionHeader(h)) => Some(h),
            None => None,
            _ => return Err(corrupt()),
        };
        let descriptor = match values.next().flatten() {
            Some(PersistentValue::GraphDescriptor(d)) => Some(d),
            None => None,
            _ => return Err(corrupt()),
        };
        let count = header
            .filter(|h| h.level() > 1)
            .map_or(0, |h| h.entry_count());
        let expect_graph =
            header.is_some_and(|h| requires_persisted_graph(h.level(), h.entry_count()));
        if count > manifest.config().max_internal_partition_entries() + 2
            || expect_graph != descriptor.is_some()
        {
            return Err(corrupt());
        }
        let retained = InternalBody::checked_bytes(count as usize, manifest.config().dimension())
            .and_then(|n| {
                n.checked_add(usize::try_from(descriptor.as_ref().map_or(0, |d| d.bytes)).ok()?)
            })
            .and_then(|n| n.checked_add(PAGE.byte_limit + tree.as_bytes().len() + METADATA_BYTES))
            .ok_or_else(limit)?;
        if retained > working_bytes {
            return Err(limit());
        }
        if count > 0
            && let Some(cache) = cache
        {
            let header_val = header.ok_or_else(corrupt)?;
            let key = CacheKeyRef::new(index, tree, partition, PartitionKind::Internal);
            if let Some(cached) = cache.lookup_ref(key, header_val.cache_epoch()) {
                if expect_graph {
                    let descriptor_val = descriptor.as_ref().ok_or_else(corrupt)?;
                    let parameters = manifest
                        .config()
                        .local_graph()
                        .ok_or_else(corrupt)?
                        .parameters();
                    let source = GraphSource {
                        index,
                        tree,
                        parent: partition,
                        header: header_val,
                        parameters,
                    };
                    validate_descriptor_envelope(source, count as usize, descriptor_val)?;
                    match cached.entries() {
                        BodyEntries::InternalGraph(graph) => {
                            if graph.body().len() != count as usize
                                || !graph.matches_descriptor(source, descriptor_val)
                            {
                                return Err(corrupt());
                            }
                            let shared_body = Arc::clone(graph.body_arc());
                            return Ok(Self {
                                manifest,
                                tree: tree.clone(),
                                partition,
                                header,
                                descriptor,
                                body: SourceBody::Cached {
                                    cached,
                                    body: shared_body,
                                },
                            });
                        }
                        BodyEntries::Internal(cached_body) => {
                            if cached_body.len() != count as usize {
                                return Err(corrupt());
                            }
                            let shared_body = Arc::clone(cached_body);
                            let chunks = scan_graph_chunks(
                                txn,
                                &manifest,
                                tree,
                                partition,
                                descriptor_val.chunks(),
                                check,
                            )
                            .await?;
                            return Ok(Self {
                                manifest,
                                tree: tree.clone(),
                                partition,
                                header,
                                descriptor,
                                body: SourceBody::Loaded {
                                    body: shared_body,
                                    chunks,
                                },
                            });
                        }
                        BodyEntries::Leaf { .. } => return Err(corrupt()),
                    }
                } else {
                    match cached.entries() {
                        BodyEntries::Internal(cached_body) => {
                            if cached_body.len() != count as usize {
                                return Err(corrupt());
                            }
                            let shared_body = Arc::clone(cached_body);
                            // Fail closed on any stray GraphChunk keys below GRAPH_MIN_NODES.
                            let chunks =
                                scan_graph_chunks(txn, &manifest, tree, partition, 0, check)
                                    .await?;
                            return Ok(Self {
                                manifest,
                                tree: tree.clone(),
                                partition,
                                header,
                                descriptor,
                                body: SourceBody::Loaded {
                                    body: shared_body,
                                    chunks,
                                },
                            });
                        }
                        BodyEntries::InternalGraph(_) | BodyEntries::Leaf { .. } => {
                            return Err(corrupt());
                        }
                    }
                }
            }
        }
        let dim = manifest.config().dimension();
        let chunk_count = descriptor.as_ref().map_or(0, GraphDescriptor::chunks);
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(chunk_count as usize)
            .map_err(|_| limit())?;
        let child_range = LogicalRange::child_entries(&manifest, tree, partition)?;
        let chunk_range = LogicalRange::graph_chunks(&manifest, tree, partition)?;
        let mut builder = InternalBodyBuilder::new(dim, (count as usize).min(PAGE.item_limit));
        let codec = ValueCodec::for_index(&manifest);
        let mut child_cursor = None;
        let mut chunk_cursor = None;
        let mut child_done = false;
        let mut chunk_done = false;
        while !child_done || !chunk_done {
            check()?;
            let (child_page, chunk_page) = match (child_done, chunk_done) {
                (false, false) => {
                    let legs = [
                        (&child_range, child_cursor.as_ref()),
                        (&chunk_range, chunk_cursor.as_ref()),
                    ];
                    let mut pages = txn.batch_scan_raw_validated(&legs, PAGE).await?.into_iter();
                    let child_page = pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                    let chunk_page = pages.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
                    (Some(child_page), Some(chunk_page))
                }
                (false, true) => {
                    let page = txn
                        .scan_raw_validated(&child_range, child_cursor.as_ref(), PAGE)
                        .await?;
                    (Some(page), None)
                }
                (true, false) => {
                    let page = txn
                        .scan_raw_validated(&chunk_range, chunk_cursor.as_ref(), PAGE)
                        .await?;
                    (None, Some(page))
                }
                (true, true) => break,
            };
            if let Some((items, next)) = child_page {
                builder.push_raw_page(child_range.prefix(), codec, count as usize, items)?;
                child_cursor = next;
                child_done = child_cursor.is_none();
            }
            if let Some((items, next)) = chunk_page {
                append_raw_graph_chunks(chunk_range.prefix(), items, chunk_count, &mut chunks)?;
                chunk_cursor = next;
                chunk_done = chunk_cursor.is_none();
            }
        }
        if chunks.len() != chunk_count as usize {
            return Err(corrupt());
        }
        let body = Arc::new(builder.finish(count as usize)?);
        Ok(Self {
            manifest,
            tree: tree.clone(),
            partition,
            header,
            descriptor,
            body: SourceBody::Loaded { body, chunks },
        })
    }

    /// Retained source bytes charged while preparing another partition.
    pub fn retained_bytes(&self) -> Result<usize> {
        let chunk_count = self.body.chunk_count(self.descriptor.as_ref());
        self.projection_bytes(self.internal_body().len())?
            .checked_add(self.descriptor.as_ref().map_or(0, |d| d.bytes as usize))
            .and_then(|n| n.checked_add(chunk_count * std::mem::size_of::<(u32, GraphChunk)>()))
            .and_then(|n| n.checked_add(self.tree.as_bytes().len() + METADATA_BYTES))
            .ok_or_else(limit)
    }

    /// Admission charge for a retained proposal's SoA centroid projections.
    pub(crate) fn projection_bytes(&self, count: usize) -> Result<usize> {
        InternalBody::checked_bytes(count, self.manifest.config().dimension()).ok_or_else(limit)
    }

    /// Prepares all participant graphs directly from shared `Arc<InternalBody>`
    /// proposals under one retained-memory admission without materializing
    /// `Vec<ChildEntry>`.
    pub(crate) fn prepare_batch_bodies(
        mut targets: Vec<(Self, Option<PartitionHeader>, Arc<InternalBody>)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<PreparedGraphTransition>> {
        let mut pending = targets
            .iter()
            .try_fold(0usize, |total, (source, _, next)| {
                total
                    .checked_add(source.retained_bytes()?)
                    .and_then(|n| n.checked_add(source.projection_bytes(next.len()).ok()?))
                    .ok_or_else(limit)
            })?;
        if pending > working_bytes {
            return Err(limit());
        }
        let mut retained = 0usize;
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(targets.len())
            .map_err(|_| limit())?;
        while let Some((source, header, next)) = targets.pop() {
            check()?;
            let current = source
                .retained_bytes()?
                .checked_add(source.projection_bytes(next.len())?)
                .ok_or_else(limit)?;
            pending = pending.checked_sub(current).ok_or_else(limit)?;
            let available = working_bytes
                .checked_sub(pending)
                .and_then(|n| n.checked_sub(retained))
                .ok_or_else(limit)?;
            let output = source.prepare_body(header, next, available, check)?;
            retained = retained
                .checked_add(output.retained_bytes()?)
                .ok_or_else(limit)?;
            if pending.checked_add(retained).ok_or_else(limit)? > working_bytes {
                return Err(limit());
            }
            prepared.push(output);
        }
        prepared.reverse();
        Ok(prepared)
    }

    /// Prepares all participant graphs under one retained-memory admission.
    /// Pending sources/proposals and completed outputs reduce each native budget.
    pub fn prepare_batch(
        targets: Vec<(Self, Option<PartitionHeader>, Vec<ChildEntry>)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<PreparedGraphTransition>> {
        let body_targets = targets
            .into_iter()
            .map(|(source, header, next)| {
                let dim = source.manifest.config().dimension();
                let next_body = Arc::new(InternalBody::try_from_child_entries(&next, dim, check)?);
                Ok((source, header, next_body))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::prepare_batch_bodies(body_targets, working_bytes, check)
    }

    /// Partition whose body is replaced by this transition.
    pub(crate) fn partition(&self) -> PartitionKey {
        self.partition
    }

    /// Source header, absent for a newly allocated partition.
    pub fn header(&self) -> Option<PartitionHeader> {
        self.header
    }

    /// Shared authoritative SoA child projections in the source snapshot.
    pub(crate) fn internal_body(&self) -> &Arc<InternalBody> {
        self.body.internal_body()
    }

    /// Materializes ordered authoritative child projections in the source snapshot.
    pub fn children(&self) -> Vec<ChildEntry> {
        self.body.internal_body().to_child_entries()
    }

    /// Prepares the exact final internal body from a `Vec<ChildEntry>` proposal.
    pub fn prepare(
        self,
        next_header: Option<PartitionHeader>,
        next: Vec<ChildEntry>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedGraphTransition> {
        let dim = self.manifest.config().dimension();
        let next_body = Arc::new(InternalBody::try_from_child_entries(&next, dim, check)?);
        self.prepare_body(next_header, next_body, working_bytes, check)
    }

    /// Prepares the exact final internal body directly from a shared
    /// `Arc<InternalBody>`, or validates and removes an old graph when its
    /// owner becomes empty, leaf, or absent.
    ///
    /// At the same level, a topology step only inserts children or removes them;
    /// surviving children keep their centroids. A level change rebuilds the graph.
    pub(crate) fn prepare_body(
        self,
        next_header: Option<PartitionHeader>,
        next: Arc<InternalBody>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedGraphTransition> {
        check()?;
        let old_bytes = self.projection_bytes(self.internal_body().len())?;
        let target_bytes = self.projection_bytes(next.len())?;
        let chunk_count = self.body.chunk_count(self.descriptor.as_ref());
        let Self {
            manifest,
            tree,
            partition,
            header,
            descriptor,
            body,
        } = self;
        let (old_body, loaded_chunks, cached_body) = match body {
            SourceBody::Loaded { body, chunks } => (body, chunks, None),
            SourceBody::Cached { cached, body } => (body, Vec::new(), Some(cached)),
        };
        let cached_graph = match cached_body.as_ref().map(|body| body.entries()) {
            Some(BodyEntries::InternalGraph(graph)) => Some(graph),
            Some(_) => unreachable!("validated internal graph cache entry"),
            None => None,
        };
        let config = manifest.config();
        let capacity = config.max_internal_partition_entries() as usize + 2;
        let kernel = MetricKernel::new(config.dimension(), config.metric())?;
        let available = working_bytes
            .checked_sub(
                tree.as_bytes().len()
                    + chunk_count * std::mem::size_of::<(u32, GraphChunk)>()
                    + METADATA_BYTES,
            )
            .ok_or_else(limit)?;
        validate_body(kernel, &old_body, capacity, false, check).map_err(|e| {
            if e.kind() == ErrorKind::InvalidArgument {
                corrupt()
            } else {
                e
            }
        })?;
        let target_count = next_header
            .filter(|h| h.level() > 1)
            .map_or(0, |h| h.entry_count()) as usize;
        if target_count != next.len()
            || next
                .keys()
                .iter()
                .any(|&child| child == partition || child.get() == 1)
        {
            return Err(Error::invalid_argument());
        }
        validate_body(kernel, &next, capacity, true, check)?;
        let target_needs_graph =
            next_header.is_some_and(|h| requires_persisted_graph(h.level(), h.entry_count()));
        let parameters = config.local_graph().ok_or_else(corrupt)?.parameters();
        let unchanged = header
            .zip(next_header)
            .is_some_and(|(a, b)| a.level() == b.level() && a.cache_epoch() == b.cache_epoch())
            && (Arc::ptr_eq(&old_body, &next) || *old_body == *next);
        if let Some((old_header, new_header)) = header.zip(next_header)
            && !unchanged
            && (old_header.level() > 1 || new_header.level() > 1)
            && new_header.cache_epoch() <= old_header.cache_epoch()
        {
            return Err(Error::invalid_argument());
        }
        let prepared = if let Some(descriptor) = &descriptor {
            let source = GraphSource {
                index: manifest.logical_index_id(),
                tree: &tree,
                parent: partition,
                header: header.ok_or_else(corrupt)?,
                parameters,
            };
            if target_needs_graph
                && !unchanged
                && next_header.is_some_and(|header| header.level() == source.header.level())
            {
                let next_header = next_header.ok_or_else(corrupt)?;
                let updated = match cached_graph {
                    Some(graph) => update_cached_records(
                        &old_body,
                        &next,
                        kernel,
                        source,
                        descriptor,
                        graph,
                        next_header,
                        available,
                        check,
                    )?,
                    None => update_records(
                        &old_body,
                        &next,
                        kernel,
                        source,
                        descriptor,
                        loaded_chunks,
                        next_header,
                        available,
                        check,
                    )?,
                };
                Some(updated)
            } else {
                let verify_budget = available.checked_sub(target_bytes).ok_or_else(limit)?;
                match cached_graph {
                    Some(graph) => {
                        admit_cached_validation(
                            &old_body,
                            kernel,
                            source,
                            descriptor,
                            graph,
                            verify_budget,
                            check,
                        )?;
                    }
                    None => {
                        let _ = validate_encoded(
                            &old_body,
                            kernel,
                            source,
                            descriptor,
                            loaded_chunks,
                            verify_budget,
                            check,
                        )?;
                    }
                }
                if target_needs_graph && !unchanged {
                    Some(build_records(
                        &next,
                        kernel,
                        GraphSource {
                            header: next_header.ok_or_else(corrupt)?,
                            ..source
                        },
                        available.checked_sub(old_bytes).ok_or_else(limit)?,
                        check,
                    )?)
                } else {
                    None
                }
            }
        } else if target_needs_graph {
            Some(build_records(
                &next,
                kernel,
                GraphSource {
                    index: manifest.logical_index_id(),
                    tree: &tree,
                    parent: partition,
                    header: next_header.ok_or_else(corrupt)?,
                    parameters,
                },
                available.checked_sub(old_bytes).ok_or_else(limit)?,
                check,
            )?)
        } else {
            None
        };
        let publication = if let Some(prepared) = prepared {
            let next_header = next_header.ok_or_else(corrupt)?;
            let body = crate::search::local_hnsw::body::InternalGraphBody::prepared_from_body(
                next,
                kernel,
                prepared.graph,
                prepared.identity,
                prepared.records.descriptor.clone(),
                next_header.level(),
            );
            GraphPublication::Replace {
                header: next_header,
                records: prepared.records,
                body,
            }
        } else if unchanged {
            GraphPublication::Preserve {
                header: next_header.ok_or_else(corrupt)?,
            }
        } else {
            GraphPublication::Remove {
                header: next_header,
            }
        };
        Ok(PreparedGraphTransition {
            manifest,
            tree,
            partition,
            source_header: header,
            source_descriptor: descriptor,
            publication,
        })
    }
}

/// Complete graph action after source validation. A replacement owns both its
/// persistent records and the exact body that can enter the cache after commit.
#[derive(Debug)]
enum GraphPublication {
    Preserve {
        header: PartitionHeader,
    },
    Remove {
        header: Option<PartitionHeader>,
    },
    Replace {
        header: PartitionHeader,
        records: GraphRecords,
        body: crate::search::local_hnsw::body::InternalGraphBody,
    },
}

impl GraphPublication {
    fn header(&self) -> Option<PartitionHeader> {
        match self {
            Self::Remove { header } => *header,
            Self::Preserve { header } | Self::Replace { header, .. } => Some(*header),
        }
    }
}

/// Private graph publication; no persisted staging or recovery cursor exists.
#[derive(Debug)]
pub struct PreparedGraphTransition {
    manifest: IndexManifest,
    tree: TreeKey,
    partition: PartitionKey,
    source_header: Option<PartitionHeader>,
    source_descriptor: Option<GraphDescriptor>,
    publication: GraphPublication,
}

/// Protects every prepared source before the topology owner edits its bodies.
/// A changed source requires rediscovery instead of publishing the stale batch.
pub async fn protect_sources<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    graphs: &[PreparedGraphTransition],
) -> Result<bool> {
    for graph in graphs {
        if !graph.protect(txn).await? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Publishes graphs after source protection and the topology owner's edits.
/// Validates all final headers and admits the combined authority envelope before
/// appending payloads; the caller commits topology and graphs atomically.
pub async fn publish_batch<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    graphs: &[PreparedGraphTransition],
) -> Result<()> {
    let mut builder = txn.mutations();
    for graph in graphs {
        graph.validate_target(txn).await?;
        graph.append_authority(&mut builder)?;
    }
    if txn
        .affected_bytes()
        .checked_add(builder.affected_bytes()?)
        .ok_or_else(limit)?
        > 900_000
    {
        return Err(limit());
    }
    for graph in graphs {
        graph.append_payload(&mut builder)?;
    }
    txn.apply(builder).await
}

impl PreparedGraphTransition {
    /// Called only after the enclosing topology transaction is known committed.
    pub(crate) fn cache_committed(self, cache: &crate::search::cache::PartitionCache) {
        if let GraphPublication::Replace { body, header, .. } = self.publication {
            crate::search::cache::graph::install_prepared(
                cache,
                &self.manifest,
                self.tree,
                self.partition,
                header,
                body,
            );
        }
    }

    /// Retained encoded output and cache body charged while preparing another partition.
    pub fn retained_bytes(&self) -> Result<usize> {
        let replacement_bytes = match &self.publication {
            GraphPublication::Replace { records, body, .. } => (records.descriptor.bytes as usize)
                .checked_add(body.retained_bytes())
                .ok_or_else(limit)?,
            GraphPublication::Preserve { .. } | GraphPublication::Remove { .. } => 0,
        };
        replacement_bytes
            .checked_add(self.tree.as_bytes().len() + METADATA_BYTES)
            .ok_or_else(limit)
    }

    /// Establishes conflicts on the exact old body before topology edits.
    async fn protect<T: WriteTxn>(&self, txn: &mut WriteLogicalTxn<'_, T>) -> Result<bool> {
        let index = self.manifest.logical_index_id();
        let values = txn
            .batch_get_for_update(vec![
                LogicalKey::Manifest(index),
                LogicalKey::Header {
                    index,
                    tree_key: self.tree.clone(),
                    partition: self.partition,
                },
                LogicalKey::GraphDescriptor {
                    index,
                    tree_key: self.tree.clone(),
                    partition: self.partition,
                },
            ])
            .await?;
        let mut values = values.into_iter();
        if values.next().flatten()
            != Some(PersistentValue::IndexManifest(Box::new(
                self.manifest.clone(),
            )))
        {
            return Err(stale());
        }
        let header = match values.next().flatten() {
            Some(PersistentValue::PartitionHeader(h)) => Some(h),
            None => None,
            _ => return Err(corrupt()),
        };
        let descriptor = match values.next().flatten() {
            Some(PersistentValue::GraphDescriptor(d)) => Some(d),
            None => None,
            _ => return Err(corrupt()),
        };
        Ok(header == self.source_header && descriptor == self.source_descriptor)
    }

    /// Verifies the topology owner's final header before shared graph writes.
    /// Call after `protect` and topology edits, before appending any graph records.
    /// The protected Manifest and descriptor remain unchanged by topology edits.
    async fn validate_target<T: WriteTxn>(&self, txn: &mut WriteLogicalTxn<'_, T>) -> Result<()> {
        let header = match txn
            .get_for_update(LogicalKey::Header {
                index: self.manifest.logical_index_id(),
                tree_key: self.tree.clone(),
                partition: self.partition,
            })
            .await?
        {
            Some(PersistentValue::PartitionHeader(header)) => Some(header),
            None => None,
            _ => return Err(corrupt()),
        };
        if header != self.publication.header() {
            return Err(stale());
        }
        Ok(())
    }

    /// Adds descriptor and obsolete-tail edits to a shared authority envelope.
    /// Batch publication checks the combined authority envelope before payloads.
    fn append_authority(&self, builder: &mut MutationBuilder<'_>) -> Result<()> {
        let records = match &self.publication {
            GraphPublication::Preserve { .. } => return Ok(()),
            GraphPublication::Remove { .. } => None,
            GraphPublication::Replace { records, .. } => Some(records),
        };
        let index = self.manifest.logical_index_id();
        let key = LogicalKey::GraphDescriptor {
            index,
            tree_key: self.tree.clone(),
            partition: self.partition,
        };
        if let Some(records) = records {
            builder.put(
                key,
                PersistentValue::GraphDescriptor(records.descriptor.clone()),
            )?;
        } else if self.source_descriptor.is_some() {
            builder.delete(key)?;
        }
        for chunk in records.map_or(0, |r| r.descriptor.chunks())
            ..self
                .source_descriptor
                .as_ref()
                .map_or(0, GraphDescriptor::chunks)
        {
            builder.delete(LogicalKey::GraphChunk {
                index,
                tree_key: self.tree.clone(),
                partition: self.partition,
                chunk,
            })?;
        }
        Ok(())
    }

    /// Adds prepared chunk payloads after the shared envelope has been checked.
    fn append_payload(&self, builder: &mut MutationBuilder<'_>) -> Result<()> {
        let index = self.manifest.logical_index_id();
        if let GraphPublication::Replace { records, .. } = &self.publication {
            for (chunk, value) in records.chunks() {
                builder.put(
                    LogicalKey::GraphChunk {
                        index,
                        tree_key: self.tree.clone(),
                        partition: self.partition,
                        chunk,
                    },
                    PersistentValue::GraphChunk(value),
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{IndexConfig, LocalGraphConfig, LogicalIndexId, Metric};
    const MEMORY: usize = 16 * 1024 * 1024;

    fn source() -> GraphTransitionSource {
        GraphTransitionSource {
            manifest: IndexManifest::new(
                IndexLifecycle::Active,
                LogicalIndexId::new(1).unwrap(),
                IndexConfig::new(2, Metric::L2)
                    .unwrap()
                    .with_internal_partition_entries(2, 128)
                    .unwrap()
                    .with_local_graph(LocalGraphConfig::new(4, 16, [3; 32]).unwrap()),
                [0; 32],
            )
            .unwrap(),
            tree: TreeKey::encode(&[], &[]).unwrap(),
            partition: PartitionKey::new(1).unwrap(),
            header: None,
            descriptor: None,
            body: SourceBody::Loaded {
                body: Arc::new(InternalBody::from_parts(2, vec![], vec![], vec![])),
                chunks: vec![],
            },
        }
    }

    fn header(
        count: u32,
        epoch: u64,
        state: super::super::values::PartitionState,
    ) -> PartitionHeader {
        PartitionHeader::new(2, count, epoch, state).unwrap()
    }

    fn rows_n(count: usize) -> Vec<ChildEntry> {
        (0..count)
            .map(|i| {
                let n = i as u64 + 2;
                ChildEntry::new(
                    PartitionKey::new(n).unwrap(),
                    vec![n as f32, ((n * 7) % 13) as f32],
                )
            })
            .collect()
    }

    fn rows() -> Vec<ChildEntry> {
        rows_n(super::super::values::GRAPH_MIN_NODES as usize)
    }

    fn populated() -> GraphTransitionSource {
        let old = source();
        let next = rows();
        let count = next.len() as u32;
        let prepared = old
            .prepare(
                Some(header(
                    count,
                    5,
                    super::super::values::PartitionState::Ready,
                )),
                next.clone(),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        let GraphPublication::Replace {
            header, records, ..
        } = prepared.publication
        else {
            panic!("expected graph replacement");
        };
        let chunks = records.chunks().collect();
        GraphTransitionSource {
            header: Some(header),
            descriptor: Some(records.descriptor),
            body: SourceBody::Loaded {
                body: Arc::new(InternalBody::from_child_entries(&next, 2)),
                chunks,
            },
            ..source()
        }
    }

    #[test]
    fn committed_prepared_graph_matches_restore_and_respects_cache_epochs() {
        use super::super::values::PartitionState;
        use crate::search::cache::{BodyEntries, CacheKey, PartitionCache, PartitionKind};
        use crate::search::local_hnsw::body::InternalGraphBody;
        let manifest = source().manifest;
        let tree = source().tree;
        let parent = source().partition;
        let key = CacheKey::new(
            manifest.logical_index_id(),
            tree.clone(),
            parent,
            PartitionKind::Internal,
        );
        let count = rows().len() as u32;
        let prepare = |epoch| {
            source()
                .prepare(
                    Some(header(count, epoch, PartitionState::Ready)),
                    rows(),
                    MEMORY,
                    &|| Ok(()),
                )
                .unwrap()
        };
        let prepared = prepare(9);
        let GraphPublication::Replace { records, body, .. } = &prepared.publication else {
            panic!("expected graph replacement");
        };
        assert!(prepared.retained_bytes().unwrap() >= body.retained_bytes());
        let kernel = MetricKernel::new(2, manifest.config().metric()).unwrap();
        let restored = InternalGraphBody::restore(
            rows().into_boxed_slice(),
            kernel,
            GraphSource {
                index: manifest.logical_index_id(),
                tree: &tree,
                parent,
                header: header(count, 9, PartitionState::Ready),
                parameters: manifest.config().local_graph().unwrap().parameters(),
            },
            records.descriptor.clone(),
            records.chunks().collect(),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap();
        let cache = PartitionCache::new(MEMORY as u64);
        assert!(cache.lookup(&key, 9).is_none());
        // A discarded/failed transition has no publication side effect.
        drop(prepare(8));
        assert!(cache.lookup(&key, 8).is_none());
        prepared.cache_committed(&cache);
        let body = cache.lookup(&key, 9).unwrap();
        let BodyEntries::InternalGraph(graph) = body.entries() else {
            panic!("expected prepared CSR topology")
        };
        assert_eq!(graph.body(), restored.body());
        for query in [[2.0, 1.0], [7.0, 3.0]] {
            let mut a = crate::search::local_hnsw::Workspace::new(count as usize, 4).unwrap();
            let mut b = crate::search::local_hnsw::Workspace::new(count as usize, 4).unwrap();
            let mut hits_a = Vec::new();
            let mut hits_b = Vec::new();
            let sa = graph
                .write_search_into(&query, 2, 4, &mut a, &mut hits_a, &|| Ok(()))
                .unwrap();
            let sb = restored
                .write_search_into(&query, 2, 4, &mut b, &mut hits_b, &|| Ok(()))
                .unwrap();
            assert_eq!(hits_a, hits_b);
            assert_eq!(sa.distances, sb.distances);
        }
        prepare(8).cache_committed(&cache);
        assert!(cache.lookup(&key, 8).is_none());
        assert!(cache.lookup(&key, 9).is_some());
        let disabled = PartitionCache::new(0);
        prepare(9).cache_committed(&disabled);
        assert!(disabled.lookup(&key, 9).is_none());
    }

    #[test]
    fn creates_advances_many_epochs_and_removes_empty_graph() {
        let old = populated();
        let next = rows();
        let count = next.len() as u32;
        let update = old
            .prepare(
                Some(header(
                    count,
                    9,
                    super::super::values::PartitionState::Ready,
                )),
                next,
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        let GraphPublication::Replace { records, .. } = update.publication else {
            panic!("expected graph replacement");
        };
        assert_eq!(records.descriptor.epoch, 9);
        let empty = populated()
            .prepare(
                Some(header(0, 10, super::super::values::PartitionState::Ready)),
                vec![],
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        assert!(matches!(empty.publication, GraphPublication::Remove { .. }));
        assert!(empty.source_descriptor.is_some());
    }

    #[test]
    fn corrupt_graph_cannot_be_hidden_by_empty_or_deleted_target() {
        let mut old = populated();
        let SourceBody::Loaded { chunks, .. } = &mut old.body else {
            panic!("expected encoded fixture");
        };
        chunks[0].1 = GraphChunk(bytes::Bytes::from_static(b"corrupt"));
        assert_eq!(
            old.prepare(None, vec![], MEMORY, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn state_only_change_preserves_exact_graph_body() {
        let old = populated();
        let count = rows().len() as u32;
        let update = old
            .prepare(
                Some(header(
                    count,
                    5,
                    super::super::values::PartitionState::DrainingSplit,
                )),
                rows(),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        assert!(matches!(
            update.publication,
            GraphPublication::Preserve { .. }
        ));
    }

    #[test]
    fn source_and_output_memory_are_admitted() {
        assert_eq!(
            populated()
                .prepare(None, vec![], 1, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[tokio::test]
    async fn snapshot_read_accepts_absent_and_empty_internal_bodies() {
        use super::super::test_support::MockReadTxn;
        use super::super::values::ValueCodec;
        let source = source();
        let codec = ValueCodec::for_index(&source.manifest);
        let index = source.manifest.logical_index_id();
        let manifest_key = LogicalKey::Manifest(index);
        let manifest_row = (
            super::super::keys::encode_key(&manifest_key).unwrap(),
            codec
                .encode_for_key(
                    &manifest_key,
                    &PersistentValue::IndexManifest(Box::new(source.manifest.clone())),
                )
                .unwrap(),
        );
        let mut txn =
            ReadLogicalTxn::for_index(MockReadTxn::new([manifest_row.clone()]), &source.manifest);
        let absent =
            GraphTransitionSource::read(&mut txn, &source.tree, source.partition, MEMORY, &|| {
                Ok(())
            })
            .await
            .unwrap();
        assert!(absent.header().is_none());
        let empty_header = header(0, 3, super::super::values::PartitionState::ReceivingSplit);
        let header_key = LogicalKey::Header {
            index,
            tree_key: source.tree.clone(),
            partition: source.partition,
        };
        let header_row = (
            super::super::keys::encode_key(&header_key).unwrap(),
            codec
                .encode_for_key(&header_key, &PersistentValue::PartitionHeader(empty_header))
                .unwrap(),
        );
        let mut txn = ReadLogicalTxn::for_index(
            MockReadTxn::new([manifest_row, header_row]),
            &source.manifest,
        );
        let empty =
            GraphTransitionSource::read(&mut txn, &source.tree, source.partition, MEMORY, &|| {
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(empty.header(), Some(empty_header));
        assert!(empty.children().is_empty());
    }

    #[tokio::test]
    async fn warm_cache_hit_skips_body_scans_matches_cold_preparation_and_fails_closed() {
        use super::super::keys::encode_key;
        use super::super::test_support::MockReadTxn;
        use super::super::values::{PartitionState, ValueCodec};

        let base = source();
        let codec = ValueCodec::for_index(&base.manifest);
        let index = base.manifest.logical_index_id();
        let initial_rows = rows_n(super::super::values::GRAPH_MIN_NODES as usize + 1);
        let initial_count = initial_rows.len() as u32;
        let initial_header = header(initial_count, 5, PartitionState::Ready);
        let initial = source()
            .prepare(Some(initial_header), initial_rows.clone(), MEMORY, &|| {
                Ok(())
            })
            .unwrap();
        let GraphPublication::Replace { records, .. } = &initial.publication else {
            panic!("expected initial graph replacement");
        };
        let descriptor = records.descriptor.clone();
        let mut kv_rows = vec![
            (
                LogicalKey::Manifest(index),
                PersistentValue::IndexManifest(Box::new(base.manifest.clone())),
            ),
            (
                LogicalKey::Header {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                },
                PersistentValue::PartitionHeader(initial_header),
            ),
            (
                LogicalKey::GraphDescriptor {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                },
                PersistentValue::GraphDescriptor(descriptor.clone()),
            ),
        ];
        for child in &initial_rows {
            kv_rows.push((
                LogicalKey::ChildEntry {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                    child: child.child(),
                },
                PersistentValue::ChildEntry(child.clone()),
            ));
        }
        for (ordinal, chunk) in records.chunks() {
            kv_rows.push((
                LogicalKey::GraphChunk {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                    chunk: ordinal,
                },
                PersistentValue::GraphChunk(chunk),
            ));
        }
        let encode_rows = |items: &[(LogicalKey, PersistentValue)]| {
            items
                .iter()
                .map(|(k, v)| (encode_key(k).unwrap(), codec.encode_for_key(k, v).unwrap()))
                .collect::<Vec<_>>()
        };
        let encoded_rows = encode_rows(&kv_rows);

        let cache = PartitionCache::new(MEMORY as u64);
        initial.cache_committed(&cache);

        // Warm `InternalGraph` hit performs zero scans (`with_failing_scans` tripwire)
        // and produces identical insertion and deletion outputs as cold reads.
        let mut added = initial_rows.clone();
        added.push(ChildEntry::new(
            PartitionKey::new(200).unwrap(),
            vec![200.0, 1.0],
        ));
        added.push(ChildEntry::new(
            PartitionKey::new(201).unwrap(),
            vec![201.0, 1.0],
        ));
        let mut removed = initial_rows.clone();
        removed.remove(1);

        for (next_header, next_children) in [
            (header(added.len() as u32, 6, PartitionState::Ready), added),
            (
                header(removed.len() as u32, 6, PartitionState::Ready),
                removed,
            ),
        ] {
            let mut warm_txn = ReadLogicalTxn::for_index(
                MockReadTxn::new(encoded_rows.clone()).with_failing_scans(),
                &base.manifest,
            );
            let warm = GraphTransitionSource::read_cached(
                &mut warm_txn,
                Some(&cache),
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap();
            assert_eq!(warm_txn.into_raw().scans, 0);

            let mut cold_txn =
                ReadLogicalTxn::for_index(MockReadTxn::new(encoded_rows.clone()), &base.manifest);
            let cold = GraphTransitionSource::read(
                &mut cold_txn,
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap();
            assert!(cold_txn.into_raw().scans >= 2);
            assert_eq!(
                warm.retained_bytes().unwrap(),
                cold.retained_bytes().unwrap()
            );

            let warm_out = warm
                .prepare(Some(next_header), next_children.clone(), MEMORY, &|| Ok(()))
                .unwrap();
            let cold_out = cold
                .prepare(Some(next_header), next_children, MEMORY, &|| Ok(()))
                .unwrap();
            let (
                GraphPublication::Replace {
                    records: warm_rec, ..
                },
                GraphPublication::Replace {
                    records: cold_rec, ..
                },
            ) = (&warm_out.publication, &cold_out.publication)
            else {
                panic!("expected replacement");
            };
            assert_eq!(warm_rec.descriptor, cold_rec.descriptor);
            let warm_chunks: Vec<_> = warm_rec.chunks().collect();
            let cold_chunks: Vec<_> = cold_rec.chunks().collect();
            assert_eq!(warm_chunks, cold_chunks);
        }

        // Admission limit is identical warm vs cold.
        let mut warm_txn = ReadLogicalTxn::for_index(
            MockReadTxn::new(encoded_rows.clone()).with_failing_scans(),
            &base.manifest,
        );
        let retained = GraphTransitionSource::read_cached(
            &mut warm_txn,
            Some(&cache),
            &base.tree,
            base.partition,
            MEMORY,
            &|| Ok(()),
        )
        .await
        .unwrap()
        .retained_bytes()
        .unwrap();
        let tight = retained
            - descriptor.chunks() as usize * std::mem::size_of::<(u32, GraphChunk)>()
            + PAGE.byte_limit
            - 1;
        let mut warm_tight = ReadLogicalTxn::for_index(
            MockReadTxn::new(encoded_rows.clone()).with_failing_scans(),
            &base.manifest,
        );
        let mut cold_tight =
            ReadLogicalTxn::for_index(MockReadTxn::new(encoded_rows.clone()), &base.manifest);
        assert_eq!(
            GraphTransitionSource::read_cached(
                &mut warm_tight,
                Some(&cache),
                &base.tree,
                base.partition,
                tight,
                &|| Ok(()),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            GraphTransitionSource::read(
                &mut cold_tight,
                &base.tree,
                base.partition,
                tight,
                &|| Ok(())
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::LimitExceeded
        );

        // Projections-only `Internal` cache hit skips ChildEntry scan and scans only GraphChunks.
        let projections_cache = PartitionCache::new(MEMORY as u64);
        projections_cache.install(
            crate::search::cache::CacheKey::new(
                index,
                base.tree.clone(),
                base.partition,
                PartitionKind::Internal,
            ),
            Arc::new(CachedBody::internal(5, initial_rows.clone())),
        );
        let mut partial_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(encoded_rows.clone()), &base.manifest);
        let partial = GraphTransitionSource::read_cached(
            &mut partial_txn,
            Some(&projections_cache),
            &base.tree,
            base.partition,
            MEMORY,
            &|| Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(partial_txn.into_raw().scans, 1);
        assert_eq!(partial.children(), initial_rows.as_slice());

        // Mismatched snapshot GraphDescriptor binding fails closed even on matching epoch.
        let mut tampered = kv_rows;
        let mut bad_descriptor = descriptor;
        bad_descriptor.binding[0] ^= 0xff;
        tampered[2].1 = PersistentValue::GraphDescriptor(bad_descriptor);
        let mut bad_txn = ReadLogicalTxn::for_index(
            MockReadTxn::new(encode_rows(&tampered)).with_failing_scans(),
            &base.manifest,
        );
        assert_eq!(
            GraphTransitionSource::read_cached(
                &mut bad_txn,
                Some(&cache),
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn threshold_crossing_transitions_create_remove_and_preserve_absent_graphs() {
        use super::super::values::{GRAPH_MIN_NODES, PartitionState};

        let below = GRAPH_MIN_NODES - 1;
        let at = GRAPH_MIN_NODES;

        // 0 -> 63 (< GRAPH_MIN_NODES): no graph persisted.
        let small = source()
            .prepare(
                Some(header(below, 2, PartitionState::Ready)),
                rows_n(below as usize),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        assert!(matches!(small.publication, GraphPublication::Remove { .. }));
        assert!(small.source_descriptor.is_none());

        // 63 -> 63 state-only: preserved without creating a graph.
        let below_source = GraphTransitionSource {
            header: Some(header(below, 2, PartitionState::Ready)),
            descriptor: None,
            body: SourceBody::Loaded {
                body: Arc::new(InternalBody::from_child_entries(&rows_n(below as usize), 2)),
                chunks: vec![],
            },
            ..source()
        };
        let state_only = below_source
            .prepare(
                Some(header(below, 2, PartitionState::DrainingSplit)),
                rows_n(below as usize),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        assert!(matches!(
            state_only.publication,
            GraphPublication::Preserve { .. }
        ));

        // 63 -> 64 (crosses GRAPH_MIN_NODES upward): builds and publishes a graph.
        let below_source = GraphTransitionSource {
            header: Some(header(below, 2, PartitionState::Ready)),
            descriptor: None,
            body: SourceBody::Loaded {
                body: Arc::new(InternalBody::from_child_entries(&rows_n(below as usize), 2)),
                chunks: vec![],
            },
            ..source()
        };
        let crossed_up = below_source
            .prepare(
                Some(header(at, 3, PartitionState::Ready)),
                rows_n(at as usize),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        let GraphPublication::Replace { records, .. } = &crossed_up.publication else {
            panic!("crossing GRAPH_MIN_NODES upward must create a persisted graph");
        };
        assert_eq!(records.descriptor.nodes, at);

        // 64 -> 63 (crosses GRAPH_MIN_NODES downward): validates old graph and removes it.
        let crossed_down = populated()
            .prepare(
                Some(header(below, 6, PartitionState::Ready)),
                rows_n(below as usize),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
        assert!(matches!(
            crossed_down.publication,
            GraphPublication::Remove { .. }
        ));
        assert!(crossed_down.source_descriptor.is_some());

        // Corrupt source graph cannot be silently dropped when crossing downward.
        let mut corrupt_old = populated();
        let SourceBody::Loaded { chunks, .. } = &mut corrupt_old.body else {
            panic!("expected loaded chunks");
        };
        chunks[0].1 = GraphChunk(bytes::Bytes::from_static(b"corrupt"));
        assert_eq!(
            corrupt_old
                .prepare(
                    Some(header(below, 6, PartitionState::Ready)),
                    rows_n(below as usize),
                    MEMORY,
                    &|| Ok(()),
                )
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[tokio::test]
    async fn below_threshold_stray_descriptor_or_chunks_fail_closed() {
        use super::super::keys::encode_key;
        use super::super::test_support::MockReadTxn;
        use super::super::values::{GRAPH_MIN_NODES, PartitionState, ValueCodec};

        let base = source();
        let codec = ValueCodec::for_index(&base.manifest);
        let index = base.manifest.logical_index_id();
        let below = GRAPH_MIN_NODES - 1;
        let below_rows = rows_n(below as usize);
        let below_header = header(below, 4, PartitionState::Ready);

        let mut clean_rows = vec![
            (
                LogicalKey::Manifest(index),
                PersistentValue::IndexManifest(Box::new(base.manifest.clone())),
            ),
            (
                LogicalKey::Header {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                },
                PersistentValue::PartitionHeader(below_header),
            ),
        ];
        for child in &below_rows {
            clean_rows.push((
                LogicalKey::ChildEntry {
                    index,
                    tree_key: base.tree.clone(),
                    partition: base.partition,
                    child: child.child(),
                },
                PersistentValue::ChildEntry(child.clone()),
            ));
        }
        let encode = |items: &[(LogicalKey, PersistentValue)]| {
            items
                .iter()
                .map(|(k, v)| (encode_key(k).unwrap(), codec.encode_for_key(k, v).unwrap()))
                .collect::<Vec<_>>()
        };

        // Clean below-threshold partition reads cleanly without descriptor or chunks.
        let mut clean_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(encode(&clean_rows)), &base.manifest);
        let loaded = GraphTransitionSource::read_cached(
            &mut clean_txn,
            None,
            &base.tree,
            base.partition,
            MEMORY,
            &|| Ok(()),
        )
        .await
        .unwrap();
        assert_eq!(loaded.children(), below_rows.as_slice());
        assert!(loaded.descriptor.is_none());

        // Stray GraphChunk fails closed both uncached and with warm Internal projections cache.
        let mut with_stray_chunk = clean_rows.clone();
        with_stray_chunk.push((
            LogicalKey::GraphChunk {
                index,
                tree_key: base.tree.clone(),
                partition: base.partition,
                chunk: 0,
            },
            PersistentValue::GraphChunk(GraphChunk(bytes::Bytes::from_static(b"stray"))),
        ));
        let encoded_stray_chunk = encode(&with_stray_chunk);
        let mut uncached_txn = ReadLogicalTxn::for_index(
            MockReadTxn::new(encoded_stray_chunk.clone()),
            &base.manifest,
        );
        assert_eq!(
            GraphTransitionSource::read_cached(
                &mut uncached_txn,
                None,
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );

        let proj_cache = PartitionCache::new(MEMORY as u64);
        proj_cache.install(
            crate::search::cache::CacheKey::new(
                index,
                base.tree.clone(),
                base.partition,
                PartitionKind::Internal,
            ),
            Arc::new(CachedBody::internal(4, below_rows.clone())),
        );
        let mut cached_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(encoded_stray_chunk), &base.manifest);
        assert_eq!(
            GraphTransitionSource::read_cached(
                &mut cached_txn,
                Some(&proj_cache),
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );

        // Stray GraphDescriptor below GRAPH_MIN_NODES also fails closed.
        let valid_descriptor = populated().descriptor.unwrap();
        let mut with_stray_desc = clean_rows;
        with_stray_desc.push((
            LogicalKey::GraphDescriptor {
                index,
                tree_key: base.tree.clone(),
                partition: base.partition,
            },
            PersistentValue::GraphDescriptor(valid_descriptor),
        ));
        let mut desc_txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(encode(&with_stray_desc)), &base.manifest);
        assert_eq!(
            GraphTransitionSource::read_cached(
                &mut desc_txn,
                Some(&proj_cache),
                &base.tree,
                base.partition,
                MEMORY,
                &|| Ok(()),
            )
            .await
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn prepare_and_prepare_batch_reject_unsorted_or_duplicate_child_keys() {
        use super::super::values::PartitionState;

        let unsorted = vec![
            ChildEntry::new(PartitionKey::new(5).unwrap(), vec![1.0, 2.0]),
            ChildEntry::new(PartitionKey::new(3).unwrap(), vec![3.0, 4.0]),
        ];
        let duplicate = vec![
            ChildEntry::new(PartitionKey::new(4).unwrap(), vec![1.0, 2.0]),
            ChildEntry::new(PartitionKey::new(4).unwrap(), vec![3.0, 4.0]),
        ];
        for bad in [unsorted, duplicate] {
            let hdr = Some(header(bad.len() as u32, 2, PartitionState::Ready));
            assert_eq!(
                source()
                    .prepare(hdr, bad.clone(), MEMORY, &|| Ok(()))
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                GraphTransitionSource::prepare_batch(vec![(source(), hdr, bad)], MEMORY, &|| {
                    Ok(())
                })
                .unwrap_err()
                .kind(),
                ErrorKind::InvalidArgument
            );
        }
    }
}
