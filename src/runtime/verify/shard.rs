//! Distributed range-sharded verification execution, planning, canonical wire
//! framing, and pure cross-shard conservation reduction.
//!
//! Each worker calls [`verify_shard`] on one [`VerifyShardRange`] (`Metadata`,
//! `Records`, or `Partitions`) in `O(1)` resident RAM and returns a compact
//! [`VerifyShardSummary`] carrying its observed counts, topology totals,
//! bounded issues, and commutative [`MultisetDigest`] accumulators. The driver
//! calls [`merge_verify_shards`] to verify disjoint, gapless full-keyspace
//! coverage and evaluate all six global conservation equations in `O(shards)`
//! RAM.

use std::collections::BTreeMap;

use bytes::Bytes;
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{
    Error, ErrorKind, LogicalIndexId, MAX_RECORD_ID_BYTES, MAX_VERIFY_ISSUES, PartitionKey, Result,
    TreeId, VerifyIssue, VerifyIssueKind, VerifyObjectCounts, VerifyOptions,
    VerifyPartitionStateCounts, VerifyReport, VerifyShardRange, VerifyShardSummary, VerifyTopology,
};
use crate::observe::metrics;
use crate::storage::FORMAT_VERSION;
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{IndexManifest, PersistentValue, ValueCodec};

use super::super::OperationContext;
use super::super::reads::open_validated_read;
use super::records::{RecordConservation, RecordLedger};
use super::topology::{ConservationScope, TopologyConservation, TopologyLedger};
use super::{
    Context, Ledgers, ReverseCursor, SnapshotReader, check_index_id_allocator, scan_segments,
};

const MAGIC: &[u8; 7] = b"KTANNVF";
const PREFIX_BYTES: usize = 7 + 2 + 1;
const CHECKSUM_BYTES: usize = 8;
const KIND_SHARD_RANGE: u8 = 1;
const KIND_SHARD_SUMMARY: u8 = 2;

const RANGE_TAG_METADATA: u8 = 0;
const RANGE_TAG_RECORDS: u8 = 1;
const RANGE_TAG_PARTITIONS: u8 = 2;

const MAX_PLANNED_SHARDS: usize = 65_536;
const PLAN_TREE_SCAN_LIMIT: usize = 1_024;
const PLAN_TREE_SCAN_BYTES: usize = 1 << 20;

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

/// Computes the canonical 32-byte digest binding a shard summary to one exact
/// Active `IndexManifest`.
fn manifest_digest(manifest: &IndexManifest) -> [u8; 32] {
    Sha256::digest(manifest.expected_active_manifest_bytes()).into()
}

/// Runs one stateless, `O(1)`-RAM read-only audit of `range` for distributed
/// multi-worker verification.
pub(crate) async fn verify_shard<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    range: VerifyShardRange,
    options: VerifyOptions,
) -> Result<VerifyShardSummary> {
    range.validate()?;
    context.checkpoint()?;
    let mut reader = SnapshotReader::open(context.backend_ref(), manifest, options.mode()).await?;
    let mut cx = Context::new(manifest, &options);
    let digest = manifest_digest(manifest);

    let (records_conservation, topology_conservation, key_allocator_high_water) = match &range {
        VerifyShardRange::Metadata => {
            check_index_id_allocator(&mut cx, &mut reader).await?;
            let mut topology = TopologyLedger::new();
            let segments = keys::verify_metadata_segments(cx.index());
            let mut ledgers = Ledgers {
                records: None,
                topology: Some(&mut topology),
            };
            scan_segments(
                &mut cx,
                context,
                &mut reader,
                &mut ledgers,
                None,
                None,
                &segments,
            )
            .await?;
            let (topo, high_water) = if cx.truncated() {
                (TopologyConservation::default(), None)
            } else {
                topology.finish_metadata_shard(&mut cx)
            };
            (RecordConservation::default(), topo, high_water)
        }
        VerifyShardRange::Records { start, end } => {
            let mut records = RecordLedger::default();
            let slice = keys::record_group_slice(cx.index(), start.as_ref(), end.as_ref())?;
            let segments = [slice];
            let mut ledgers = Ledgers {
                records: Some(&mut records),
                topology: None,
            };
            scan_segments(
                &mut cx,
                context,
                &mut reader,
                &mut ledgers,
                None,
                None,
                &segments,
            )
            .await?;
            if !cx.truncated() {
                records.finalize_groups(&mut cx);
            }
            (
                records.into_conservation(),
                TopologyConservation::default(),
                None,
            )
        }
        VerifyShardRange::Partitions { start, end } => {
            let mut records = RecordLedger::default();
            let mut topology = TopologyLedger::new();
            let (part_range, counter_range, reverse_lookup_range) =
                keys::partition_slice_ranges(cx.index(), *start, *end);
            let segments = [part_range];
            let mut ledgers = Ledgers {
                records: Some(&mut records),
                topology: Some(&mut topology),
            };
            scan_segments(
                &mut cx,
                context,
                &mut reader,
                &mut ledgers,
                Some(&counter_range),
                Some(ReverseCursor::LookupOnly(&reverse_lookup_range)),
                &segments,
            )
            .await?;
            let topo = if cx.truncated() {
                TopologyConservation::default()
            } else {
                topology.finish_shard(&mut cx)
            };
            (records.into_conservation(), topo, None)
        }
    };

    let (complete, issues, objects, topology) = cx.into_parts();
    Ok(VerifyShardSummary::from_parts(
        manifest.logical_index_id(),
        digest,
        range,
        complete,
        issues,
        objects,
        topology,
        records_conservation,
        topology_conservation,
        key_allocator_high_water,
    ))
}

/// Plans a complete, disjoint, gapless shard schedule covering `Metadata`,
/// `RecordGroup` (split at caller-supplied `record_splits`), and `Partitions`
/// (up to `partition_shards` balanced ranges derived from `KeyAllocator` and a
/// bounded `TreeReverse` probe).
pub(crate) async fn plan_verify_shards<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    record_splits: &[Bytes],
    partition_shards: usize,
) -> Result<Vec<VerifyShardRange>> {
    validate_plan_inputs(record_splits, partition_shards)?;
    context.checkpoint()?;

    let txn = open_validated_read(context.backend_ref(), manifest).await?;
    let mut raw = txn.into_raw();

    let mut plan = Vec::with_capacity(1 + record_splits.len() + 2);
    plan.push(VerifyShardRange::Metadata);
    push_ranges(&mut plan, record_splits, |start, end| {
        VerifyShardRange::Records { start, end }
    });

    let boundaries = if partition_shards > 1 {
        let index = manifest.logical_index_id();
        let alloc_bytes = raw.get(Bytes::from(keys::key_allocator_key(index))).await?;
        let high_water = alloc_bytes.and_then(|bytes| {
            match ValueCodec::bootstrap().decode(&LogicalKey::KeyAllocator(index), bytes) {
                Ok(PersistentValue::KeyAllocator(alloc)) => Some(alloc.high_water()),
                _ => None,
            }
        });
        match high_water {
            // Fall back to one unsplit Partition shard when `KeyAllocator` is
            // missing, corrupt, or has <= 1 allocated ID so callers can still
            // run verification to diagnose the index.
            Some(hw) if hw > 1 => {
                if manifest.is_zero_tree_key() {
                    split_single_tree(TreeId::INITIAL, hw, partition_shards)
                } else {
                    plan_keyed_partition_boundaries(manifest, &mut raw, hw, partition_shards)
                        .await?
                }
            }
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };
    push_ranges(&mut plan, &boundaries, |start, end| {
        VerifyShardRange::Partitions { start, end }
    });
    Ok(plan)
}

pub(crate) fn validate_plan_inputs(record_splits: &[Bytes], partition_shards: usize) -> Result<()> {
    if partition_shards == 0
        || partition_shards > MAX_PLANNED_SHARDS
        || record_splits.len() >= MAX_PLANNED_SHARDS
    {
        return Err(Error::invalid_argument());
    }
    for id in record_splits {
        if id.is_empty() || id.len() > MAX_RECORD_ID_BYTES {
            return Err(Error::invalid_argument());
        }
    }
    if !record_splits.windows(2).all(|w| w[0] < w[1]) {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Appends half-open `[None, b_0), [b_0, b_1), ..., [b_{n-1}, None)` shards
/// covering one key family (an empty `boundaries` slice emits `[None, None)`).
fn push_ranges<B: Clone>(
    plan: &mut Vec<VerifyShardRange>,
    boundaries: &[B],
    mut make: impl FnMut(Option<B>, Option<B>) -> VerifyShardRange,
) {
    plan.reserve(boundaries.len() + 1);
    let mut prev: Option<B> = None;
    for bound in boundaries {
        plan.push(make(prev, Some(bound.clone())));
        prev = Some(bound.clone());
    }
    plan.push(make(prev, None));
}

/// Computes strictly ascending `(tree_id, pk)` boundaries inside `2..=high_water`
/// for up to `shards` evenly spaced slices of one tree.
fn split_single_tree(
    tree_id: TreeId,
    high_water: u64,
    shards: usize,
) -> Vec<(TreeId, PartitionKey)> {
    let mut boundaries = Vec::new();
    for cut in even_cuts(high_water, shards) {
        if let Ok(pk) = PartitionKey::new(cut) {
            boundaries.push((tree_id, pk));
        }
    }
    boundaries
}

/// Computes strictly ascending integer cutpoints in `2..=high_water` dividing
/// `1..=high_water` into up to `shards` equal-width numeric intervals.
fn even_cuts(high_water: u64, shards: usize) -> Vec<u64> {
    if shards <= 1 || high_water <= 1 {
        return Vec::new();
    }
    let mut cuts = Vec::with_capacity(shards - 1);
    let denom = u128::from(shards as u64);
    let span = u128::from(high_water);
    for i in 1..shards {
        let cut = 1 + ((u128::from(i as u64) * span) / denom) as u64;
        if cut > 1 && cut <= high_water && cuts.last().is_none_or(|&prev| cut > prev) {
            cuts.push(cut);
        }
    }
    cuts
}

/// Plans up to `partition_shards` balanced `(TreeId, PartitionKey)` boundaries
/// for a keyed Sharded Forest using one bounded `TreeReverse` (`0x04`) probe.
async fn plan_keyed_partition_boundaries<T: ReadOps>(
    manifest: &IndexManifest,
    raw: &mut T,
    high_water: u64,
    partition_shards: usize,
) -> Result<Vec<(TreeId, PartitionKey)>> {
    let index = manifest.logical_index_id();
    let (types, count) = manifest.tree_key_types();
    let tree_key_types = &types[..count];
    let page = raw
        .scan(
            &keys::tree_reverse_range(index),
            ScanLimits {
                item_limit: PLAN_TREE_SCAN_LIMIT + 1,
                byte_limit: PLAN_TREE_SCAN_BYTES,
            },
        )
        .await?;

    if page.is_terminal() {
        let mut tree_ids: Vec<TreeId> = Vec::with_capacity(page.items().len());
        for item in page.items() {
            if let Ok(LogicalKey::TreeReverse { tree_id, .. }) =
                keys::decode_key(tree_key_types, item.key())
            {
                tree_ids.push(tree_id);
            }
        }
        if tree_ids.is_empty() {
            return Ok(Vec::new());
        }
        let tree_count = tree_ids.len();
        if tree_count <= partition_shards {
            let mut boundaries = Vec::with_capacity(partition_shards - 1);
            let base = partition_shards / tree_count;
            let rem = partition_shards % tree_count;
            for (idx, &tree_id) in tree_ids.iter().enumerate() {
                if idx > 0 {
                    boundaries.push((tree_id, PartitionKey::INITIAL_ROOT));
                }
                let shares = base + usize::from(idx < rem);
                if shares > 1 {
                    boundaries.extend(split_single_tree(tree_id, high_water, shares));
                }
            }
            return Ok(boundaries);
        }
        // All trees fit in the bounded probe (`tree_count > partition_shards`):
        // pick evenly spaced real `TreeId` boundaries instead of numeric
        // `high_water` cuts so `KeyPool` chunk overshoot never skews shards.
        let mut boundaries = Vec::with_capacity(partition_shards - 1);
        for i in 1..partition_shards {
            let idx = (i * tree_count) / partition_shards;
            let tid = tree_ids[idx];
            if boundaries.last().is_none_or(|&(prev, _)| tid > prev) {
                boundaries.push((tid, PartitionKey::INITIAL_ROOT));
            }
        }
        return Ok(boundaries);
    }

    // Many trees (> probe limit): split `TreeId` evenly across `1..=high_water`
    // at `(TreeId(cut), PartitionKey(1))`.
    let mut boundaries = Vec::new();
    for cut in even_cuts(high_water, partition_shards) {
        if let Ok(tree_id) = TreeId::new(cut) {
            boundaries.push((tree_id, PartitionKey::INITIAL_ROOT));
        }
    }
    Ok(boundaries)
}

/// Reduces a complete, disjoint, gapless set of [`VerifyShardSummary`] values
/// into one authoritative [`VerifyReport`] in `O(shards)` memory.
///
/// Validates binding (same Logical Index ID and Active Manifest digest), exact
/// coverage of `Metadata`, `Records`, and `Partitions`, and evaluates all six
/// global conservation equations plus the global `KeyAllocator` high-water
/// bound when every shard completed without truncation.
struct BoundedShard<B> {
    start: Option<B>,
    end: Option<B>,
    summary: VerifyShardSummary,
}

pub(crate) fn merge_verify_shards(
    shards: impl IntoIterator<Item = VerifyShardSummary>,
) -> Result<VerifyReport> {
    let mut binding: Option<(LogicalIndexId, [u8; 32])> = None;
    let mut metadata: Option<VerifyShardSummary> = None;
    let mut records: Vec<BoundedShard<Bytes>> = Vec::new();
    let mut partitions: Vec<BoundedShard<(TreeId, PartitionKey)>> = Vec::new();

    for shard in shards {
        shard.range().validate()?;
        let (index_id, expected_digest) =
            *binding.get_or_insert_with(|| (shard.logical_index_id(), shard.manifest_digest()));
        if shard.logical_index_id() != index_id || shard.manifest_digest() != expected_digest {
            return Err(Error::invalid_argument());
        }
        match shard.range() {
            VerifyShardRange::Metadata => {
                if metadata.is_some() {
                    return Err(Error::invalid_argument());
                }
                metadata = Some(shard);
            }
            VerifyShardRange::Records { start, end } => {
                let (start, end) = (start.clone(), end.clone());
                records.push(BoundedShard {
                    start,
                    end,
                    summary: shard,
                });
            }
            VerifyShardRange::Partitions { start, end } => {
                let (start, end) = (*start, *end);
                partitions.push(BoundedShard {
                    start,
                    end,
                    summary: shard,
                });
            }
        }
    }

    let (Some((index_id, _)), Some(metadata)) = (binding, metadata) else {
        return Err(Error::invalid_argument());
    };
    validate_and_sort_range_shards(&mut records)?;
    validate_and_sort_range_shards(&mut partitions)?;

    let mut complete = true;
    let mut issues: Vec<VerifyIssue> = Vec::new();
    let mut objects = VerifyObjectCounts::default();
    let mut topology = VerifyTopology::default();
    let mut record_cons = RecordConservation::default();
    let mut topo_cons = TopologyConservation::default();
    let key_allocator_high_water = metadata.key_allocator_high_water();

    let ordered = std::iter::once(metadata)
        .chain(records.into_iter().map(|entry| entry.summary))
        .chain(partitions.into_iter().map(|entry| entry.summary));
    for shard in ordered {
        complete &= shard.complete();
        merge_counts(&mut objects, shard.objects());
        merge_topology(&mut topology, shard.topology());
        record_cons.merge(&shard.records_conservation());
        topo_cons.merge(&shard.topology_conservation());
        for issue in shard.into_issues() {
            if issues.len() >= MAX_VERIFY_ISSUES {
                complete = false;
                break;
            }
            issues.push(issue);
        }
    }

    if complete {
        let mut emit = |kind: VerifyIssueKind| {
            if !complete {
                return;
            }
            if issues.len() >= MAX_VERIFY_ISSUES {
                complete = false;
                return;
            }
            issues.push(VerifyIssue {
                kind,
                logical_index_id: index_id,
                tree_key_hash: [0; 32],
                partition_key: None,
                record_id: None,
            });
        };

        if let Some(hw) = key_allocator_high_water
            && topo_cons.max_observed_id > hw
        {
            emit(VerifyIssueKind::CountMismatch);
        }
        topo_cons.check(ConservationScope::FullForest, &mut emit);
        record_cons.check(&mut emit);
    }

    let report = VerifyReport {
        complete,
        issues,
        objects,
        topology,
    };
    metrics::verify_report(&report);
    Ok(report)
}

/// Sorts one family's half-open `[start, end)` shards by `start` and proves
/// exact disjoint, contiguous coverage from `None` to `None`.
fn validate_and_sort_range_shards<B: Ord>(shards: &mut [BoundedShard<B>]) -> Result<()> {
    if shards.is_empty() {
        return Err(Error::invalid_argument());
    }
    shards.sort_by(|a, b| a.start.cmp(&b.start));
    let last_idx = shards.len() - 1;
    let mut expected_start: Option<&B> = None;
    for (idx, entry) in shards.iter().enumerate() {
        if entry.start.as_ref() != expected_start {
            return Err(Error::invalid_argument());
        }
        match &entry.end {
            Some(next) => expected_start = Some(next),
            None => {
                // Only the final shard may reach the unbounded family end.
                return if idx == last_idx {
                    Ok(())
                } else {
                    Err(Error::invalid_argument())
                };
            }
        }
    }
    // The final shard ended with `Some(_)`, leaving a trailing gap.
    Err(Error::invalid_argument())
}

fn merge_counts(dst: &mut VerifyObjectCounts, src: VerifyObjectCounts) {
    dst.total = dst.total.saturating_add(src.total);
    dst.vector_records = dst.vector_records.saturating_add(src.vector_records);
    dst.record_locations = dst.record_locations.saturating_add(src.record_locations);
    dst.entries = dst.entries.saturating_add(src.entries);
}

fn merge_topology(dst: &mut VerifyTopology, src: &VerifyTopology) {
    dst.trees = dst.trees.saturating_add(src.trees);
    dst.partitions = dst.partitions.saturating_add(src.partitions);
    dst.max_level = match (dst.max_level, src.max_level) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    for (&level, &count) in &src.partitions_by_level {
        let entry = dst.partitions_by_level.entry(level).or_default();
        *entry = entry.saturating_add(count);
    }
    for (&level, &entries) in &src.entries_by_level {
        let entry = dst.entries_by_level.entry(level).or_default();
        *entry = entry.saturating_add(entries);
    }
    for (&level, &max_entries) in &src.max_entries_by_level {
        let entry = dst.max_entries_by_level.entry(level).or_default();
        *entry = (*entry).max(max_entries);
    }
    dst.partition_states.ready = dst
        .partition_states
        .ready
        .saturating_add(src.partition_states.ready);
    dst.partition_states.receiving_split = dst
        .partition_states
        .receiving_split
        .saturating_add(src.partition_states.receiving_split);
    dst.partition_states.draining_split = dst
        .partition_states
        .draining_split
        .saturating_add(src.partition_states.draining_split);
    dst.actionable_partitions = dst
        .actionable_partitions
        .saturating_add(src.actionable_partitions);
}

// ---------------------------------------------------------------------------
// Canonical versioned, checksummed wire framing (`KTANNVF`)
// ---------------------------------------------------------------------------

fn frame_writer(kind: u8) -> Encoder {
    let mut w = Encoder::raw();
    w.bytes(MAGIC);
    w.u16(FORMAT_VERSION);
    w.u8(kind);
    w
}

fn finish_frame(mut w: Encoder) -> Bytes {
    let checksum = xxh3_64(w.as_bytes());
    w.u64(checksum);
    Bytes::from(w.into_bytes())
}

fn decode_frame(bytes: &[u8], expected_kind: u8) -> Result<&[u8]> {
    if bytes.len() < PREFIX_BYTES + CHECKSUM_BYTES {
        return Err(corrupt());
    }
    let payload_len = bytes.len() - CHECKSUM_BYTES;
    if &bytes[..MAGIC.len()] != MAGIC {
        return Err(corrupt());
    }
    let version = u16::from_be_bytes([bytes[7], bytes[8]]);
    if version != FORMAT_VERSION {
        return Err(Error::new(ErrorKind::UnsupportedFormat));
    }
    if bytes[9] != expected_kind {
        return Err(corrupt());
    }
    let expected = u64::from_be_bytes(bytes[payload_len..].try_into().map_err(|_| corrupt())?);
    if xxh3_64(&bytes[..payload_len]) != expected {
        return Err(corrupt());
    }
    Ok(&bytes[PREFIX_BYTES..payload_len])
}

fn encode_range_body(w: &mut Encoder, range: &VerifyShardRange) -> Result<()> {
    range.validate()?;
    match range {
        VerifyShardRange::Metadata => w.u8(RANGE_TAG_METADATA),
        VerifyShardRange::Records { start, end } => {
            w.u8(RANGE_TAG_RECORDS);
            encode_opt_bytes(w, start.as_ref())?;
            encode_opt_bytes(w, end.as_ref())?;
        }
        VerifyShardRange::Partitions { start, end } => {
            w.u8(RANGE_TAG_PARTITIONS);
            encode_opt_partition_bound(w, *start);
            encode_opt_partition_bound(w, *end);
        }
    }
    Ok(())
}

fn decode_range_body(r: &mut Decoder<&[u8]>) -> Result<VerifyShardRange> {
    let range = match r.u8()? {
        RANGE_TAG_METADATA => VerifyShardRange::Metadata,
        RANGE_TAG_RECORDS => VerifyShardRange::Records {
            start: decode_opt_bytes(r)?,
            end: decode_opt_bytes(r)?,
        },
        RANGE_TAG_PARTITIONS => VerifyShardRange::Partitions {
            start: decode_opt_partition_bound(r)?,
            end: decode_opt_partition_bound(r)?,
        },
        _ => return Err(corrupt()),
    };
    range.validate().map_err(|_| corrupt())?;
    Ok(range)
}

fn encode_opt_bytes(w: &mut Encoder, value: Option<&Bytes>) -> Result<()> {
    match value {
        None => {
            w.u8(0);
            Ok(())
        }
        Some(bytes) => {
            w.u8(1);
            w.sized_u32_bytes(bytes)
        }
    }
}

fn decode_opt_bytes(r: &mut Decoder<&[u8]>) -> Result<Option<Bytes>> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES)?)),
        _ => Err(corrupt()),
    }
}

fn encode_opt_partition_bound(w: &mut Encoder, bound: Option<(TreeId, PartitionKey)>) {
    match bound {
        None => w.u8(0),
        Some((tid, pk)) => {
            w.u8(1);
            w.u64(tid.get());
            w.u64(pk.get());
        }
    }
}

fn decode_opt_partition_bound(r: &mut Decoder<&[u8]>) -> Result<Option<(TreeId, PartitionKey)>> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some((r.tree_id()?, r.partition_key()?))),
        _ => Err(corrupt()),
    }
}

/// Encodes one [`VerifyShardRange`] into its canonical versioned, checksummed
/// binary representation.
pub(crate) fn encode_shard_range(range: &VerifyShardRange) -> Result<Bytes> {
    let mut w = frame_writer(KIND_SHARD_RANGE);
    encode_range_body(&mut w, range)?;
    Ok(finish_frame(w))
}

/// Decodes one [`VerifyShardRange`] produced by [`encode_shard_range`].
pub(crate) fn decode_shard_range(bytes: &[u8]) -> Result<VerifyShardRange> {
    let body = decode_frame(bytes, KIND_SHARD_RANGE)?;
    let mut r = Decoder::unbounded(body);
    let range = decode_range_body(&mut r)?;
    r.finish()?;
    Ok(range)
}

fn issue_kind_to_u8(kind: VerifyIssueKind) -> u8 {
    match kind {
        VerifyIssueKind::InvalidEncoding => 0,
        VerifyIssueKind::Reachability => 1,
        VerifyIssueKind::Membership => 2,
        VerifyIssueKind::CountMismatch => 3,
        VerifyIssueKind::RecordProjectionMismatch => 4,
    }
}

fn issue_kind_from_u8(byte: u8) -> Result<VerifyIssueKind> {
    match byte {
        0 => Ok(VerifyIssueKind::InvalidEncoding),
        1 => Ok(VerifyIssueKind::Reachability),
        2 => Ok(VerifyIssueKind::Membership),
        3 => Ok(VerifyIssueKind::CountMismatch),
        4 => Ok(VerifyIssueKind::RecordProjectionMismatch),
        _ => Err(corrupt()),
    }
}

fn encode_level_map<V: Copy>(
    w: &mut Encoder,
    map: &BTreeMap<u32, V>,
    mut write_value: impl FnMut(&mut Encoder, V),
) -> Result<()> {
    w.len_u32(map.len())?;
    for (&level, &value) in map {
        w.u32(level);
        write_value(w, value);
    }
    Ok(())
}

fn decode_level_map<'a, V>(
    r: &mut Decoder<&'a [u8]>,
    value_bytes: usize,
    mut read_value: impl FnMut(&mut Decoder<&'a [u8]>) -> Result<V>,
) -> Result<BTreeMap<u32, V>> {
    let count = r.count(4 + value_bytes)?;
    let mut map = BTreeMap::new();
    let mut prev: Option<u32> = None;
    for _ in 0..count {
        let level = r.u32()?;
        let value = read_value(r)?;
        if level == 0 || prev.is_some_and(|p| level <= p) {
            return Err(corrupt());
        }
        prev = Some(level);
        map.insert(level, value);
    }
    Ok(map)
}

/// Encodes one [`VerifyShardSummary`] into its canonical versioned, checksummed
/// binary representation.
pub(crate) fn encode_shard_summary(summary: &VerifyShardSummary) -> Result<Bytes> {
    let mut w = frame_writer(KIND_SHARD_SUMMARY);
    w.u64(summary.logical_index_id().get());
    w.bytes(&summary.manifest_digest());
    encode_range_body(&mut w, summary.range())?;
    w.bool(summary.complete());
    match summary.key_allocator_high_water() {
        None => w.u8(0),
        Some(hw) => {
            w.u8(1);
            w.u64(hw);
        }
    }

    let issues = summary.issues();
    w.len_u32(issues.len())?;
    for issue in issues {
        w.u8(issue_kind_to_u8(issue.kind));
        w.u64(issue.logical_index_id.get());
        w.bytes(&issue.tree_key_hash);
        match issue.partition_key {
            None => w.u8(0),
            Some(pk) => {
                w.u8(1);
                w.u64(pk.get());
            }
        }
        encode_opt_bytes(&mut w, issue.record_id.as_ref())?;
    }

    let objects = summary.objects();
    w.u64(objects.total);
    w.u64(objects.vector_records);
    w.u64(objects.record_locations);
    w.u64(objects.entries);

    let topo = summary.topology();
    w.u64(topo.trees);
    w.u64(topo.partitions);
    match topo.max_level {
        None => w.u8(0),
        Some(level) => {
            w.u8(1);
            w.u32(level);
        }
    }
    encode_level_map(&mut w, &topo.partitions_by_level, Encoder::u64)?;
    encode_level_map(&mut w, &topo.entries_by_level, Encoder::u64)?;
    encode_level_map(&mut w, &topo.max_entries_by_level, Encoder::u32)?;
    w.u64(topo.partition_states.ready);
    w.u64(topo.partition_states.receiving_split);
    w.u64(topo.partition_states.draining_split);
    w.u64(topo.actionable_partitions);

    summary.records_conservation().encode(&mut w);
    summary.topology_conservation().encode(&mut w);

    Ok(finish_frame(w))
}

/// Decodes one [`VerifyShardSummary`] produced by [`encode_shard_summary`].
pub(crate) fn decode_shard_summary(bytes: &[u8]) -> Result<VerifyShardSummary> {
    let body = decode_frame(bytes, KIND_SHARD_SUMMARY)?;
    let mut r = Decoder::unbounded(body);

    let logical_index_id = LogicalIndexId::new(r.u64()?).map_err(|_| corrupt())?;
    let manifest_digest = r.array()?;
    let range = decode_range_body(&mut r)?;
    let complete = r.bool()?;
    let key_allocator_high_water = match r.u8()? {
        0 => None,
        1 => {
            let hw = r.u64()?;
            if hw == 0 || !matches!(range, VerifyShardRange::Metadata) {
                return Err(corrupt());
            }
            Some(hw)
        }
        _ => return Err(corrupt()),
    };

    // Each issue is at least 1 + 8 + 32 + 1 + 1 = 43 bytes on the wire.
    let issue_count = r.count(43)?;
    if issue_count > MAX_VERIFY_ISSUES {
        return Err(corrupt());
    }
    let mut issues = Vec::with_capacity(issue_count);
    for _ in 0..issue_count {
        let kind = issue_kind_from_u8(r.u8()?)?;
        let issue_index = LogicalIndexId::new(r.u64()?).map_err(|_| corrupt())?;
        if issue_index != logical_index_id {
            return Err(corrupt());
        }
        let tree_key_hash = r.array()?;
        let partition_key = match r.u8()? {
            0 => None,
            1 => Some(r.partition_key()?),
            _ => return Err(corrupt()),
        };
        let record_id = decode_opt_bytes(&mut r)?;
        issues.push(VerifyIssue {
            kind,
            logical_index_id: issue_index,
            tree_key_hash,
            partition_key,
            record_id,
        });
    }

    let objects = VerifyObjectCounts {
        total: r.u64()?,
        vector_records: r.u64()?,
        record_locations: r.u64()?,
        entries: r.u64()?,
    };

    let trees = r.u64()?;
    let partitions = r.u64()?;
    let max_level = match r.u8()? {
        0 => None,
        1 => {
            let level = r.u32()?;
            if level == 0 {
                return Err(corrupt());
            }
            Some(level)
        }
        _ => return Err(corrupt()),
    };
    let partitions_by_level = decode_level_map(&mut r, 8, Decoder::u64)?;
    let entries_by_level = decode_level_map(&mut r, 8, Decoder::u64)?;
    let max_entries_by_level = decode_level_map(&mut r, 4, Decoder::u32)?;
    let partition_states = VerifyPartitionStateCounts {
        ready: r.u64()?,
        receiving_split: r.u64()?,
        draining_split: r.u64()?,
    };
    let actionable_partitions = r.u64()?;
    let topology = VerifyTopology {
        trees,
        partitions,
        max_level,
        partitions_by_level,
        entries_by_level,
        max_entries_by_level,
        partition_states,
        actionable_partitions,
    };

    let records_conservation = RecordConservation::decode(&mut r)?;
    let topology_conservation = TopologyConservation::decode(&mut r)?;

    r.finish()?;
    Ok(VerifyShardSummary::from_parts(
        logical_index_id,
        manifest_digest,
        range,
        complete,
        issues,
        objects,
        topology,
        records_conservation,
        topology_conservation,
        key_allocator_high_water,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(v: u64) -> LogicalIndexId {
        LogicalIndexId::new(v).expect("index id")
    }

    fn tid(v: u64) -> TreeId {
        TreeId::new(v).expect("tree id")
    }

    fn pk(v: u64) -> PartitionKey {
        PartitionKey::new(v).expect("pk")
    }

    fn empty_summary(
        index: LogicalIndexId,
        digest: [u8; 32],
        range: VerifyShardRange,
        high_water: Option<u64>,
    ) -> VerifyShardSummary {
        VerifyShardSummary::from_parts(
            index,
            digest,
            range,
            true,
            Vec::new(),
            VerifyObjectCounts::default(),
            VerifyTopology::default(),
            RecordConservation::default(),
            TopologyConservation::default(),
            high_water,
        )
    }

    /// Recomputes the trailing `xxh3_64` checksum on a mutated `KTANNVF` frame
    /// so tests can isolate payload-level validation failures.
    fn resign_frame(mut frame: Vec<u8>) -> Vec<u8> {
        let payload_len = frame.len() - CHECKSUM_BYTES;
        let checksum = xxh3_64(&frame[..payload_len]);
        frame[payload_len..].copy_from_slice(&checksum.to_be_bytes());
        frame
    }

    #[test]
    fn even_cuts_handles_small_spans_and_u64_max_without_overflow() {
        assert!(even_cuts(0, 4).is_empty());
        assert!(even_cuts(1, 4).is_empty());
        assert!(even_cuts(10, 1).is_empty());
        assert_eq!(even_cuts(2, 4), vec![2]);
        assert_eq!(even_cuts(3, 8), vec![2, 3]);
        assert_eq!(even_cuts(100, 4), vec![26, 51, 76]);

        let large = even_cuts(u64::MAX, 4);
        assert_eq!(large.len(), 3);
        assert!(large.windows(2).all(|w| w[0] < w[1]));
        assert!(large.iter().all(|&c| c > 1));
    }

    #[test]
    fn shard_summary_decoder_rejects_malformed_wire_invariants() {
        let index = idx(7);
        let digest = [0xAB; 32];

        // 1. KeyAllocator high_water == Some(0) on Metadata shard -> Corruption.
        let valid_meta = encode_shard_summary(&empty_summary(
            index,
            digest,
            VerifyShardRange::Metadata,
            Some(5),
        ))
        .unwrap();
        let hw_offset = PREFIX_BYTES + 8 + 32 + 1 + 1 + 1;
        let mut zero_hw = valid_meta.to_vec();
        zero_hw[hw_offset..hw_offset + 8].copy_from_slice(&0_u64.to_be_bytes());
        assert_eq!(
            decode_shard_summary(&resign_frame(zero_hw))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // 2. Non-None key_allocator_high_water on non-Metadata shard -> Corruption.
        let valid_rec = encode_shard_summary(&empty_summary(
            index,
            digest,
            VerifyShardRange::Records {
                start: None,
                end: None,
            },
            Some(5),
        ))
        .unwrap();
        assert_eq!(
            decode_shard_summary(&valid_rec).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // 3. Issue with mismatched logical_index_id -> Corruption.
        let bad_issue_summary = VerifyShardSummary::from_parts(
            index,
            digest,
            VerifyShardRange::Metadata,
            true,
            vec![VerifyIssue {
                kind: VerifyIssueKind::Reachability,
                logical_index_id: idx(99),
                tree_key_hash: [0; 32],
                partition_key: None,
                record_id: None,
            }],
            VerifyObjectCounts::default(),
            VerifyTopology::default(),
            RecordConservation::default(),
            TopologyConservation::default(),
            Some(5),
        );
        let bad_issue_bytes = encode_shard_summary(&bad_issue_summary).unwrap();
        assert_eq!(
            decode_shard_summary(&bad_issue_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // 4. issue_count > MAX_VERIFY_ISSUES -> Corruption.
        let too_many_issues: Vec<VerifyIssue> = (0..=MAX_VERIFY_ISSUES)
            .map(|_| VerifyIssue {
                kind: VerifyIssueKind::Membership,
                logical_index_id: index,
                tree_key_hash: [0; 32],
                partition_key: None,
                record_id: None,
            })
            .collect();
        let over_cap = VerifyShardSummary::from_parts(
            index,
            digest,
            VerifyShardRange::Metadata,
            true,
            too_many_issues,
            VerifyObjectCounts::default(),
            VerifyTopology::default(),
            RecordConservation::default(),
            TopologyConservation::default(),
            Some(5),
        );
        let over_cap_bytes = encode_shard_summary(&over_cap).unwrap();
        assert_eq!(
            decode_shard_summary(&over_cap_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // 5. max_level == Some(0) -> Corruption.
        let zero_max_level = VerifyShardSummary::from_parts(
            index,
            digest,
            VerifyShardRange::Metadata,
            true,
            Vec::new(),
            VerifyObjectCounts::default(),
            VerifyTopology {
                max_level: Some(0),
                ..VerifyTopology::default()
            },
            RecordConservation::default(),
            TopologyConservation::default(),
            Some(5),
        );
        let zero_level_bytes = encode_shard_summary(&zero_max_level).unwrap();
        assert_eq!(
            decode_shard_summary(&zero_level_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // 6. Level map key == 0 or non-ascending level keys -> Corruption.
        let mut level_zero_topo = VerifyTopology::default();
        level_zero_topo.partitions_by_level.insert(0, 1);
        let lz_summary = VerifyShardSummary::from_parts(
            index,
            digest,
            VerifyShardRange::Metadata,
            true,
            Vec::new(),
            VerifyObjectCounts::default(),
            level_zero_topo,
            RecordConservation::default(),
            TopologyConservation::default(),
            Some(5),
        );
        let lz_bytes = encode_shard_summary(&lz_summary).unwrap();
        assert_eq!(
            decode_shard_summary(&lz_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Non-ascending level map keys (levels [2, 1]) crafted directly on wire.
        let mut enc_non_asc = Encoder::raw();
        enc_non_asc.u32(2);
        enc_non_asc.u32(2);
        enc_non_asc.u64(10);
        enc_non_asc.u32(1);
        enc_non_asc.u64(20);
        let raw_non_asc = enc_non_asc.into_bytes();
        let mut dec = Decoder::unbounded(raw_non_asc.as_slice());
        assert_eq!(
            decode_level_map(&mut dec, 8, Decoder::u64)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Wrong frame kind (range decoded as summary and vice versa) -> Corruption.
        let range_bytes = encode_shard_range(&VerifyShardRange::Metadata).unwrap();
        assert_eq!(
            decode_shard_summary(&range_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            decode_shard_range(&valid_meta).unwrap_err().kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn merge_verify_shards_enforces_coverage_binding_and_allocator_bound() {
        let index = idx(3);
        let digest = [0x11; 32];

        // Healthy minimal set with regressed high-water (max_observed_id = 9 > hw = 4).
        let meta = empty_summary(index, digest, VerifyShardRange::Metadata, Some(4));
        let rec = empty_summary(
            index,
            digest,
            VerifyShardRange::Records {
                start: None,
                end: None,
            },
            None,
        );
        let part_tc = TopologyConservation {
            max_observed_id: 9,
            ..TopologyConservation::default()
        };
        let part = VerifyShardSummary::from_parts(
            index,
            digest,
            VerifyShardRange::Partitions {
                start: None,
                end: None,
            },
            true,
            Vec::new(),
            VerifyObjectCounts::default(),
            VerifyTopology::default(),
            RecordConservation::default(),
            part_tc,
            None,
        );
        let report = merge_verify_shards([meta.clone(), rec.clone(), part.clone()]).unwrap();
        assert!(report.complete);
        assert_eq!(report.issues.len(), 1);
        assert_eq!(report.issues[0].kind, VerifyIssueKind::CountMismatch);

        // Gap in partition shards -> InvalidArgument.
        let p_first = empty_summary(
            index,
            digest,
            VerifyShardRange::Partitions {
                start: None,
                end: Some((tid(1), pk(5))),
            },
            None,
        );
        let p_gap = empty_summary(
            index,
            digest,
            VerifyShardRange::Partitions {
                start: Some((tid(1), pk(6))),
                end: None,
            },
            None,
        );
        assert_eq!(
            merge_verify_shards([meta.clone(), rec.clone(), p_first, p_gap])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        // Trailing gap (no `end: None`) -> InvalidArgument.
        let p_open = empty_summary(
            index,
            digest,
            VerifyShardRange::Partitions {
                start: None,
                end: Some((tid(1), pk(5))),
            },
            None,
        );
        assert_eq!(
            merge_verify_shards([meta.clone(), rec.clone(), p_open])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        // Mismatched manifest digest -> InvalidArgument.
        let bad_digest = empty_summary(
            index,
            [0x22; 32],
            VerifyShardRange::Partitions {
                start: None,
                end: None,
            },
            None,
        );
        assert_eq!(
            merge_verify_shards([meta, rec, bad_digest])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
