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
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::wire::{Decoder, Encoder};
use crate::storage::values::{IndexManifest, PersistentValue, ValueCodec};

use super::super::OperationContext;
use super::super::reads::open_validated_read;
use super::records::{RecordConservation, RecordLedger};
use super::topology::{TopologyConservation, TopologyLedger};
use super::{Context, Ledgers, SnapshotReader, check_allocators, scan_segments};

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
            let high_water = check_allocators(&mut cx, &mut reader).await?;
            let mut topology = TopologyLedger::new(None);
            let segments = keys::verify_metadata_segments(cx.index());
            let mut ledgers = Ledgers {
                records: None,
                topology: &mut topology,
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
            let topo = if cx.truncated() {
                TopologyConservation::default()
            } else {
                topology.finish_shard(&mut cx)
            };
            (RecordConservation::default(), topo, high_water)
        }
        VerifyShardRange::Records { start, end } => {
            let mut records = RecordLedger::new(cx.manifest)?;
            let mut topology = TopologyLedger::new(None);
            let slice = keys::record_group_slice(cx.index(), start.as_ref(), end.as_ref())?;
            let segments = [slice];
            let mut ledgers = Ledgers {
                records: Some(&mut records),
                topology: &mut topology,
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
            let mut records = RecordLedger::new(cx.manifest)?;
            let mut topology = TopologyLedger::new(None);
            let (part_range, counter_range, reverse_lookup_range) =
                keys::partition_slice_ranges(cx.index(), *start, *end);
            let segments = [part_range];
            let mut ledgers = Ledgers {
                records: Some(&mut records),
                topology: &mut topology,
            };
            scan_segments(
                &mut cx,
                context,
                &mut reader,
                &mut ledgers,
                Some(&counter_range),
                Some((&reverse_lookup_range, true)),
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

    let mut plan = Vec::with_capacity(1 + record_splits.len() + 1 + partition_shards);
    plan.push(VerifyShardRange::Metadata);
    push_record_ranges(&mut plan, record_splits);

    if partition_shards == 1 {
        plan.push(VerifyShardRange::Partitions {
            start: None,
            end: None,
        });
        return Ok(plan);
    }

    let index = manifest.logical_index_id();
    let alloc_bytes = raw.get(Bytes::from(keys::key_allocator_key(index))).await?;
    let Some(high_water) = alloc_bytes.and_then(|bytes| {
        match ValueCodec::bootstrap().decode(&LogicalKey::KeyAllocator(index), bytes) {
            Ok(PersistentValue::KeyAllocator(alloc)) => Some(alloc.high_water()),
            _ => None,
        }
    }) else {
        // Fall back to one unsplit Partition shard so callers can still run
        // verification to diagnose a missing or corrupt `KeyAllocator`.
        plan.push(VerifyShardRange::Partitions {
            start: None,
            end: None,
        });
        return Ok(plan);
    };

    if high_water <= 1 {
        plan.push(VerifyShardRange::Partitions {
            start: None,
            end: None,
        });
        return Ok(plan);
    }

    let boundaries = if manifest.is_zero_tree_key() {
        split_single_tree(TreeId::INITIAL, high_water, partition_shards)
    } else {
        plan_keyed_partition_boundaries(manifest, &mut raw, high_water, partition_shards).await?
    };
    push_partition_ranges(&mut plan, &boundaries);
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

fn push_record_ranges(plan: &mut Vec<VerifyShardRange>, splits: &[Bytes]) {
    let mut prev: Option<Bytes> = None;
    for split in splits {
        plan.push(VerifyShardRange::Records {
            start: prev,
            end: Some(split.clone()),
        });
        prev = Some(split.clone());
    }
    plan.push(VerifyShardRange::Records {
        start: prev,
        end: None,
    });
}

fn push_partition_ranges(plan: &mut Vec<VerifyShardRange>, boundaries: &[(TreeId, PartitionKey)]) {
    let mut prev: Option<(TreeId, PartitionKey)> = None;
    for &bound in boundaries {
        plan.push(VerifyShardRange::Partitions {
            start: prev,
            end: Some(bound),
        });
        prev = Some(bound);
    }
    plan.push(VerifyShardRange::Partitions {
        start: prev,
        end: None,
    });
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
pub(crate) fn merge_verify_shards(
    shards: impl IntoIterator<Item = VerifyShardSummary>,
) -> Result<VerifyReport> {
    let shards: Vec<VerifyShardSummary> = shards.into_iter().collect();
    let Some(first) = shards.first() else {
        return Err(Error::invalid_argument());
    };
    let index_id = first.logical_index_id();
    let expected_digest = first.manifest_digest();

    let mut metadata: Option<VerifyShardSummary> = None;
    let mut records: Vec<VerifyShardSummary> = Vec::new();
    let mut partitions: Vec<VerifyShardSummary> = Vec::new();

    for shard in shards {
        shard.range().validate()?;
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
            VerifyShardRange::Records { .. } => records.push(shard),
            VerifyShardRange::Partitions { .. } => partitions.push(shard),
        }
    }

    let Some(metadata) = metadata else {
        return Err(Error::invalid_argument());
    };
    validate_and_sort_records(&mut records)?;
    validate_and_sort_partitions(&mut partitions)?;

    let mut complete = true;
    let mut issues: Vec<VerifyIssue> = Vec::new();
    let mut objects = VerifyObjectCounts::default();
    let mut topology = VerifyTopology::default();
    let mut record_cons = RecordConservation::default();
    let mut topo_cons = TopologyConservation::default();
    let key_allocator_high_water = metadata.key_allocator_high_water();

    let ordered = std::iter::once(metadata).chain(records).chain(partitions);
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
        topo_cons.check(true, false, &mut emit);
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

fn validate_and_sort_records(shards: &mut [VerifyShardSummary]) -> Result<()> {
    if shards.is_empty() {
        return Err(Error::invalid_argument());
    }
    shards.sort_by(|a, b| {
        let VerifyShardRange::Records { start: sa, .. } = a.range() else {
            unreachable!("records vec contains only Records shards");
        };
        let VerifyShardRange::Records { start: sb, .. } = b.range() else {
            unreachable!("records vec contains only Records shards");
        };
        sa.cmp(sb)
    });
    let mut expected_start: Option<&Bytes> = None;
    for shard in shards.iter() {
        let VerifyShardRange::Records { start, end } = shard.range() else {
            unreachable!("records vec contains only Records shards");
        };
        if start.as_ref() != expected_start {
            return Err(Error::invalid_argument());
        }
        match end {
            Some(next) => expected_start = Some(next),
            None => {
                // Only the final shard may have an unbounded end.
                if !std::ptr::eq(shard, shards.last().expect("non-empty")) {
                    return Err(Error::invalid_argument());
                }
                return Ok(());
            }
        }
    }
    // The last shard ended with `Some(_)`, leaving a trailing gap.
    Err(Error::invalid_argument())
}

fn validate_and_sort_partitions(shards: &mut [VerifyShardSummary]) -> Result<()> {
    if shards.is_empty() {
        return Err(Error::invalid_argument());
    }
    shards.sort_by(|a, b| {
        let VerifyShardRange::Partitions { start: sa, .. } = a.range() else {
            unreachable!("partitions vec contains only Partitions shards");
        };
        let VerifyShardRange::Partitions { start: sb, .. } = b.range() else {
            unreachable!("partitions vec contains only Partitions shards");
        };
        sa.cmp(sb)
    });
    let mut expected_start: Option<(TreeId, PartitionKey)> = None;
    for shard in shards.iter() {
        let VerifyShardRange::Partitions { start, end } = shard.range() else {
            unreachable!("partitions vec contains only Partitions shards");
        };
        if *start != expected_start {
            return Err(Error::invalid_argument());
        }
        match *end {
            Some(next) => expected_start = Some(next),
            None => {
                if !std::ptr::eq(shard, shards.last().expect("non-empty")) {
                    return Err(Error::invalid_argument());
                }
                return Ok(());
            }
        }
    }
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

fn encode_level_u64_map(w: &mut Encoder, map: &BTreeMap<u32, u64>) -> Result<()> {
    w.len_u32(map.len())?;
    for (&level, &value) in map {
        w.u32(level);
        w.u64(value);
    }
    Ok(())
}

fn decode_level_u64_map(r: &mut Decoder<&[u8]>) -> Result<BTreeMap<u32, u64>> {
    let count = r.count(12)?;
    let mut map = BTreeMap::new();
    let mut prev: Option<u32> = None;
    for _ in 0..count {
        let level = r.u32()?;
        let value = r.u64()?;
        if level == 0 || prev.is_some_and(|p| level <= p) {
            return Err(corrupt());
        }
        prev = Some(level);
        map.insert(level, value);
    }
    Ok(map)
}

fn encode_level_u32_map(w: &mut Encoder, map: &BTreeMap<u32, u32>) -> Result<()> {
    w.len_u32(map.len())?;
    for (&level, &value) in map {
        w.u32(level);
        w.u32(value);
    }
    Ok(())
}

fn decode_level_u32_map(r: &mut Decoder<&[u8]>) -> Result<BTreeMap<u32, u32>> {
    let count = r.count(8)?;
    let mut map = BTreeMap::new();
    let mut prev: Option<u32> = None;
    for _ in 0..count {
        let level = r.u32()?;
        let value = r.u32()?;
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
    encode_level_u64_map(&mut w, &topo.partitions_by_level)?;
    encode_level_u64_map(&mut w, &topo.entries_by_level)?;
    encode_level_u32_map(&mut w, &topo.max_entries_by_level)?;
    w.u64(topo.partition_states.ready);
    w.u64(topo.partition_states.receiving_split);
    w.u64(topo.partition_states.draining_split);
    w.u64(topo.actionable_partitions);

    let rec = summary.records_conservation();
    w.u64(rec.record_count);
    w.u64(rec.leaf_count);
    w.bytes(&rec.record_membership_sum.to_be_bytes());
    w.bytes(&rec.leaf_membership_sum.to_be_bytes());
    w.bytes(&rec.record_projection_sum.to_be_bytes());
    w.bytes(&rec.leaf_projection_sum.to_be_bytes());
    w.bool(rec.projection_check_valid);

    let tc = summary.topology_conservation();
    for (count, digest) in [
        (tc.manifest_count, tc.manifest_binding_sum),
        (tc.reverse_count, tc.reverse_binding_sum),
        (tc.manifest_root_count, tc.manifest_root_sum),
        (tc.header_root_count, tc.header_root_sum),
        (tc.non_root_header_count, tc.non_root_header_sum),
        (tc.incoming_edge_count, tc.incoming_edge_sum),
        (tc.draining_pair_count, tc.draining_pair_sum),
        (tc.receiving_pair_count, tc.receiving_pair_sum),
    ] {
        w.u64(count);
        w.bytes(&digest.to_be_bytes());
    }
    w.u64(tc.max_observed_id);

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
    let partitions_by_level = decode_level_u64_map(&mut r)?;
    let entries_by_level = decode_level_u64_map(&mut r)?;
    let max_entries_by_level = decode_level_u32_map(&mut r)?;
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

    let records_conservation = RecordConservation {
        record_count: r.u64()?,
        leaf_count: r.u64()?,
        record_membership_sum: MultisetDigest::from_be_bytes(r.array()?),
        leaf_membership_sum: MultisetDigest::from_be_bytes(r.array()?),
        record_projection_sum: MultisetDigest::from_be_bytes(r.array()?),
        leaf_projection_sum: MultisetDigest::from_be_bytes(r.array()?),
        projection_check_valid: r.bool()?,
    };

    let read_pair = |r: &mut Decoder<&[u8]>| -> Result<(u64, MultisetDigest)> {
        Ok((r.u64()?, MultisetDigest::from_be_bytes(r.array()?)))
    };
    let (manifest_count, manifest_binding_sum) = read_pair(&mut r)?;
    let (reverse_count, reverse_binding_sum) = read_pair(&mut r)?;
    let (manifest_root_count, manifest_root_sum) = read_pair(&mut r)?;
    let (header_root_count, header_root_sum) = read_pair(&mut r)?;
    let (non_root_header_count, non_root_header_sum) = read_pair(&mut r)?;
    let (incoming_edge_count, incoming_edge_sum) = read_pair(&mut r)?;
    let (draining_pair_count, draining_pair_sum) = read_pair(&mut r)?;
    let (receiving_pair_count, receiving_pair_sum) = read_pair(&mut r)?;
    let max_observed_id = r.u64()?;
    let topology_conservation = TopologyConservation {
        manifest_count,
        manifest_binding_sum,
        reverse_count,
        reverse_binding_sum,
        manifest_root_count,
        manifest_root_sum,
        header_root_count,
        header_root_sum,
        non_root_header_count,
        non_root_header_sum,
        incoming_edge_count,
        incoming_edge_sum,
        draining_pair_count,
        draining_pair_sum,
        receiving_pair_count,
        receiving_pair_sum,
        max_observed_id,
    };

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
