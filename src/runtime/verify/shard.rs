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

use crate::api::{
    Error, LogicalIndexId, MAX_RECORD_ID_BYTES, MAX_VERIFY_ISSUES, PartitionKey, Result, TreeId,
    VerifyIssue, VerifyIssueKind, VerifyMode, VerifyObjectCounts, VerifyOptions,
    VerifyPartitionStateCounts, VerifyReport, VerifyShardRange, VerifyShardSummary, VerifyTopology,
};
use crate::observe::metrics;
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::{self, KeyRange, VerifyKey};
use crate::storage::values::wire::{ChecksummedFrame, Decoder, Encoder};
use crate::storage::values::{IndexManifest, LeafCounter};

use super::super::OperationContext;
use super::super::lifecycle::RetryPolicy;
use super::super::reads::{open_validated_read, retry_read};
use super::records::{RecordConservation, RecordLedger};
use super::topology::{ConservationScope, TopologyConservation, TopologyLedger};
use super::{Context, Ledgers, SnapshotReader, check_index_id_allocator, scan_segments};

const FRAME: ChecksummedFrame = ChecksummedFrame::new(b"KTANNVF");
const KIND_SHARD_RANGE: u8 = 1;
const KIND_SHARD_SUMMARY: u8 = 2;

const RANGE_TAG_METADATA: u8 = 0;
const RANGE_TAG_RECORDS: u8 = 1;
const RANGE_TAG_PARTITIONS: u8 = 2;

const MAX_PLANNED_SHARDS: usize = 65_536;

/// The planner's page bound: about 24,000 Leaf Counters, so planning takes few
/// round trips and one snapshot's renewal interval spans many pages.
const PLAN_SCAN: ScanLimits = ScanLimits {
    item_limit: 32_768,
    byte_limit: 1 << 20,
};

/// Marks retained per planned shard; see [`LeafMarks`] for the balance it buys.
const MARKS_PER_SHARD: usize = 32;

/// Objects a leaf costs its audit besides its entries: Header, Leaf Center,
/// Leaf Counter, and the Child Entry or Tree Manifest naming it.
const LEAF_OVERHEAD: u64 = 4;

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
    retry: RetryPolicy,
) -> Result<VerifyShardSummary> {
    range.validate()?;
    let digest = manifest_digest(manifest);
    retry_read(&context.options, retry, || async {
        let mut reader = SnapshotReader::new(context, manifest, options.mode(), retry);
        let mut cx = Context::new(manifest, &options);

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
                let segments = [keys::record_group_slice(
                    cx.index(),
                    start.as_ref(),
                    end.as_ref(),
                )?];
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
                    Some((&reverse_lookup_range, false)),
                    &[part_range],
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
        Ok(VerifyShardSummary {
            logical_index_id: manifest.logical_index_id(),
            manifest_digest: digest,
            range: range.clone(),
            complete,
            issues,
            objects,
            topology,
            records: records_conservation,
            topology_conservation,
            key_allocator_high_water,
        })
    })
    .await
}

/// Plans a complete, disjoint, gapless shard schedule covering `Metadata`,
/// `RecordGroup` (split at caller-supplied `record_splits`), and `Partitions`
/// (up to `partition_shards` ranges balanced by leaf entries).
pub(crate) async fn plan_verify_shards<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    record_splits: &[Bytes],
    partition_shards: usize,
    retry: RetryPolicy,
) -> Result<Vec<VerifyShardRange>> {
    validate_plan_inputs(record_splits, partition_shards)?;
    let boundaries = plan_partition_boundaries(context, manifest, partition_shards, retry).await?;

    let mut plan = Vec::with_capacity(1 + record_splits.len() + 2);
    plan.push(VerifyShardRange::Metadata);
    push_ranges(&mut plan, record_splits, |start, end| {
        VerifyShardRange::Records { start, end }
    });

    push_ranges(&mut plan, &boundaries, |start, end| {
        VerifyShardRange::Partitions { start, end }
    });
    Ok(plan)
}

/// Derives the ascending `Partitions` boundaries by streaming the dense
/// `LeafCounter` family, which orders leaves exactly as `Partitions` ranges do
/// and holds their entry counts.
///
/// Any ascending boundaries cover the family, so counters only steer balance:
/// the scan may span snapshots, a malformed key is skipped, and a malformed
/// count weighs as an empty leaf. Partitions without counters stay in the shard
/// of their neighbours. The shards themselves report all of that damage.
async fn plan_partition_boundaries<B: Backend>(
    context: &OperationContext<B>,
    manifest: &IndexManifest,
    partition_shards: usize,
    retry: RetryPolicy,
) -> Result<Vec<(TreeId, PartitionKey)>> {
    if partition_shards == 1 {
        // Nothing to balance, but a dropped index still fails here.
        retry_read(&context.options, retry, || async {
            open_validated_read(context.backend_ref(), manifest)
                .await
                .map(drop)
        })
        .await?;
        return Ok(Vec::new());
    }
    let mut reader = SnapshotReader::new(context, manifest, VerifyMode::Quiescent, retry);
    let range = keys::leaf_counter_range(manifest.logical_index_id());
    let mut marks = LeafMarks::new(partition_shards);
    let mut next_start = Some(range.start().to_vec());
    while let Some(start) = next_start {
        let page = reader
            .scan(&KeyRange::new(start, range.end().to_vec()), PLAN_SCAN)
            .await?;
        for item in page.items() {
            let Ok(VerifyKey::LeafCounter {
                tree_id, partition, ..
            }) = keys::decode_for_verify(&[], item.key())
            else {
                continue;
            };
            // Every valid count fits `u32`; a drifted one that wrapped below
            // zero would otherwise outweigh the rest of the index.
            let entries = LeafCounter::decode(item.value())
                .ok()
                .and_then(|counter| u32::try_from(counter.entry_count()).ok())
                .unwrap_or(0);
            marks.push((tree_id, partition), LEAF_OVERHEAD + u64::from(entries));
        }
        next_start = page.next_start().map(|next| next.to_vec());
    }
    Ok(marks.into_boundaries())
}

/// Candidate shard boundaries of a leaf stream whose total weight is unknown
/// until it ends, in `O(shards)` memory.
///
/// A mark is a leaf and the total weight before it. Marks lie at least
/// `spacing` apart; when more than [`MARKS_PER_SHARD`] per shard accumulate,
/// `spacing` doubles and the marks thin to match. Neighbouring marks therefore
/// lie less than `2 * spacing` plus one leaf apart, and `spacing` is at most
/// `2 / MARKS_PER_SHARD` of the mean shard, so no shard exceeds the mean by more
/// than an eighth plus one leaf.
struct LeafMarks {
    shards: usize,
    spacing: u64,
    total: u64,
    marks: Vec<(u64, (TreeId, PartitionKey))>,
}

impl LeafMarks {
    fn new(shards: usize) -> Self {
        Self {
            shards,
            spacing: 1,
            total: 0,
            marks: Vec::new(),
        }
    }

    /// Appends the next leaf in ascending order.
    fn push(&mut self, leaf: (TreeId, PartitionKey), weight: u64) {
        let last = self.marks.last().map_or(0, |&(before, _)| before);
        if self.total - last >= self.spacing {
            self.marks.push((self.total, leaf));
            while self.marks.len() > self.shards * MARKS_PER_SHARD {
                self.spacing *= 2;
                let mut last = 0;
                self.marks.retain(|&(before, _)| {
                    let keep = before - last >= self.spacing;
                    if keep {
                        last = before;
                    }
                    keep
                });
            }
        }
        self.total = self.total.saturating_add(weight);
    }

    /// Cuts at the first mark reaching each successive multiple of the mean
    /// shard weight: at most `shards - 1` strictly ascending boundaries.
    fn into_boundaries(self) -> Vec<(TreeId, PartitionKey)> {
        let mut boundaries = Vec::new();
        for (before, leaf) in self.marks {
            let next_cut = u128::from(self.total) * (boundaries.len() as u128 + 1);
            if u128::from(before) * self.shards as u128 >= next_cut {
                boundaries.push(leaf);
            }
        }
        boundaries
    }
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
        shard.range.validate()?;
        let (index_id, expected_digest) =
            *binding.get_or_insert((shard.logical_index_id, shard.manifest_digest));
        if shard.logical_index_id != index_id || shard.manifest_digest != expected_digest {
            return Err(Error::invalid_argument());
        }
        match &shard.range {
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
    let key_allocator_high_water = metadata.key_allocator_high_water;

    let ordered = std::iter::once(metadata)
        .chain(records.into_iter().map(|entry| entry.summary))
        .chain(partitions.into_iter().map(|entry| entry.summary));
    for shard in ordered {
        complete &= shard.complete;
        merge_counts(&mut objects, shard.objects);
        merge_topology(&mut topology, &shard.topology);
        record_cons.merge(&shard.records);
        topo_cons.merge(&shard.topology_conservation);
        for issue in shard.issues {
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

fn encode_range_body(w: &mut Encoder, range: &VerifyShardRange) -> Result<()> {
    range.validate()?;
    match range {
        VerifyShardRange::Metadata => w.u8(RANGE_TAG_METADATA),
        VerifyShardRange::Records { start, end } => {
            w.u8(RANGE_TAG_RECORDS);
            w.opt(start.as_ref(), |w, b| w.sized_u32_bytes(b))?;
            w.opt(end.as_ref(), |w, b| w.sized_u32_bytes(b))?;
        }
        VerifyShardRange::Partitions { start, end } => {
            w.u8(RANGE_TAG_PARTITIONS);
            for bound in [start, end] {
                w.opt(bound.as_ref(), |w, &(tid, pk)| {
                    w.u64(tid.get());
                    w.u64(pk.get());
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

fn decode_range_body(r: &mut Decoder<&[u8]>) -> Result<VerifyShardRange> {
    let range = match r.u8()? {
        RANGE_TAG_METADATA => VerifyShardRange::Metadata,
        RANGE_TAG_RECORDS => VerifyShardRange::Records {
            start: r.opt(|r| r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES))?,
            end: r.opt(|r| r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES))?,
        },
        RANGE_TAG_PARTITIONS => VerifyShardRange::Partitions {
            start: r.opt(|r| Ok((r.tree_id()?, r.partition_key()?)))?,
            end: r.opt(|r| Ok((r.tree_id()?, r.partition_key()?)))?,
        },
        _ => return Err(Error::corruption()),
    };
    range.validate().map_err(|_| Error::corruption())?;
    Ok(range)
}

/// Encodes one [`VerifyShardRange`] into its canonical versioned, checksummed
/// binary representation.
pub(crate) fn encode_shard_range(range: &VerifyShardRange) -> Result<Bytes> {
    FRAME.build(KIND_SHARD_RANGE, |w| encode_range_body(w, range))
}

/// Decodes one [`VerifyShardRange`] produced by [`encode_shard_range`].
pub(crate) fn decode_shard_range(bytes: &[u8]) -> Result<VerifyShardRange> {
    let body = FRAME.decode_kind(bytes, KIND_SHARD_RANGE)?;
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
        _ => Err(Error::corruption()),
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
            return Err(Error::corruption());
        }
        prev = Some(level);
        map.insert(level, value);
    }
    Ok(map)
}

/// Encodes one [`VerifyShardSummary`] into its canonical versioned, checksummed
/// binary representation.
pub(crate) fn encode_shard_summary(summary: &VerifyShardSummary) -> Result<Bytes> {
    let mut w = FRAME.writer(KIND_SHARD_SUMMARY);
    w.u64(summary.logical_index_id.get());
    w.bytes(&summary.manifest_digest);
    encode_range_body(&mut w, &summary.range)?;
    w.bool(summary.complete);
    w.opt(summary.key_allocator_high_water.as_ref(), |w, &hw| {
        w.u64(hw);
        Ok(())
    })?;

    w.len_u32(summary.issues.len())?;
    for issue in &summary.issues {
        w.u8(issue_kind_to_u8(issue.kind));
        w.bytes(&issue.tree_key_hash);
        w.opt(issue.partition_key.as_ref(), |w, &pk| {
            w.u64(pk.get());
            Ok(())
        })?;
        w.opt(issue.record_id.as_ref(), |w, id| w.sized_u32_bytes(id))?;
    }

    w.u64(summary.objects.total);
    w.u64(summary.objects.vector_records);
    w.u64(summary.objects.record_locations);
    w.u64(summary.objects.entries);

    let topo = &summary.topology;
    w.u64(topo.trees);
    w.u64(topo.partitions);
    w.opt(topo.max_level.as_ref(), |w, &level| {
        w.u32(level);
        Ok(())
    })?;
    encode_level_map(&mut w, &topo.partitions_by_level, Encoder::u64)?;
    encode_level_map(&mut w, &topo.entries_by_level, Encoder::u64)?;
    encode_level_map(&mut w, &topo.max_entries_by_level, Encoder::u32)?;
    w.u64(topo.partition_states.ready);
    w.u64(topo.partition_states.receiving_split);
    w.u64(topo.partition_states.draining_split);
    w.u64(topo.actionable_partitions);

    summary.records.encode(&mut w);
    summary.topology_conservation.encode(&mut w);

    Ok(ChecksummedFrame::finish(w))
}

/// Decodes one [`VerifyShardSummary`] produced by [`encode_shard_summary`].
pub(crate) fn decode_shard_summary(bytes: &[u8]) -> Result<VerifyShardSummary> {
    let body = FRAME.decode_kind(bytes, KIND_SHARD_SUMMARY)?;
    let mut r = Decoder::unbounded(body);

    let logical_index_id = LogicalIndexId::new(r.u64()?).map_err(|_| Error::corruption())?;
    let manifest_digest = r.array()?;
    let range = decode_range_body(&mut r)?;
    let complete = r.bool()?;
    let key_allocator_high_water = r.opt(|r| {
        let hw = r.u64()?;
        if hw == 0 || !matches!(range, VerifyShardRange::Metadata) {
            return Err(Error::corruption());
        }
        Ok(hw)
    })?;

    // Each issue is at least 1 + 32 + 1 + 1 = 35 bytes on the wire.
    let issue_count = r.count(35)?;
    if issue_count > MAX_VERIFY_ISSUES {
        return Err(Error::corruption());
    }
    let mut issues = Vec::with_capacity(issue_count);
    for _ in 0..issue_count {
        let kind = issue_kind_from_u8(r.u8()?)?;
        let tree_key_hash = r.array()?;
        let partition_key = r.opt(Decoder::partition_key)?;
        let record_id = r.opt(|r| r.copy_sized_bytes(1, MAX_RECORD_ID_BYTES))?;
        issues.push(VerifyIssue {
            kind,
            logical_index_id,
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
    let max_level = r.opt(|r| {
        let level = r.u32()?;
        (level != 0).then_some(level).ok_or_else(Error::corruption)
    })?;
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

    let records = RecordConservation::decode(&mut r)?;
    let topology_conservation = TopologyConservation::decode(&mut r)?;

    r.finish()?;
    Ok(VerifyShardSummary {
        logical_index_id,
        manifest_digest,
        range,
        complete,
        issues,
        objects,
        topology,
        records,
        topology_conservation,
        key_allocator_high_water,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ErrorKind;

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
        logical_index_id: LogicalIndexId,
        manifest_digest: [u8; 32],
        range: VerifyShardRange,
        key_allocator_high_water: Option<u64>,
    ) -> VerifyShardSummary {
        VerifyShardSummary {
            logical_index_id,
            manifest_digest,
            range,
            complete: true,
            issues: Vec::new(),
            objects: VerifyObjectCounts::default(),
            topology: VerifyTopology::default(),
            records: RecordConservation::default(),
            topology_conservation: TopologyConservation::default(),
            key_allocator_high_water,
        }
    }

    /// Recomputes the trailing `xxh3_64` checksum on a mutated `KTANNVF` frame
    /// so tests can isolate payload-level validation failures.
    fn resign_frame(mut frame: Vec<u8>) -> Vec<u8> {
        let payload_len = frame.len() - ChecksummedFrame::CHECKSUM_BYTES;
        let checksum = xxhash_rust::xxh3::xxh3_64(&frame[..payload_len]);
        frame[payload_len..].copy_from_slice(&checksum.to_be_bytes());
        frame
    }

    #[test]
    fn leaf_marks_stay_bounded_and_balance_a_long_skewed_stream() {
        // Weights span empty to over-full leaves, with one run of heavy ones.
        let weight = |leaf: u64| match leaf {
            40_000..41_000 => 5_000,
            _ => leaf * 7_919 % 300 + 1,
        };
        for shards in [2, 7, 64, 1_000] {
            let mut marks = LeafMarks::new(shards);
            for leaf in 1..=100_000 {
                marks.push((tid(leaf / 1_000 + 1), pk(leaf)), weight(leaf));
                assert!(marks.marks.len() <= shards * MARKS_PER_SHARD);
            }
            let mean = marks.total / shards as u64;
            let boundaries = marks.into_boundaries();
            assert_eq!(boundaries.len(), shards - 1);
            assert!(boundaries.is_sorted_by(|a, b| a < b));

            let mut loads = vec![0; shards];
            for leaf in 1..=100_000 {
                let shard = boundaries.partition_point(|&(_, cut)| cut <= pk(leaf));
                loads[shard] += weight(leaf);
            }
            let largest = loads.into_iter().max().unwrap();
            assert!(
                largest <= mean + mean / 8 + 5_000,
                "{shards} shards: {largest} over mean {mean}"
            );
        }
    }

    #[test]
    fn leaf_marks_isolate_leaves_when_shards_outnumber_them() {
        let mut marks = LeafMarks::new(8);
        for leaf in 1..=3 {
            marks.push((tid(1), pk(leaf)), 10);
        }
        assert_eq!(marks.into_boundaries(), [(tid(1), pk(2)), (tid(1), pk(3))]);
        assert!(LeafMarks::new(8).into_boundaries().is_empty());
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
        let hw_offset = ChecksummedFrame::PREFIX_BYTES + 8 + 32 + 1 + 1 + 1;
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

        // 3. issue_count > MAX_VERIFY_ISSUES -> Corruption.
        let mut over_cap = empty_summary(index, digest, VerifyShardRange::Metadata, Some(5));
        over_cap.issues = (0..=MAX_VERIFY_ISSUES)
            .map(|_| VerifyIssue {
                kind: VerifyIssueKind::Membership,
                logical_index_id: index,
                tree_key_hash: [0; 32],
                partition_key: None,
                record_id: None,
            })
            .collect();
        let over_cap_bytes = encode_shard_summary(&over_cap).unwrap();
        assert_eq!(
            decode_shard_summary(&over_cap_bytes).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // 4. max_level == Some(0) and level map key == 0 -> Corruption.
        let mut zero_max_level = empty_summary(index, digest, VerifyShardRange::Metadata, Some(5));
        zero_max_level.topology.max_level = Some(0);
        let mut lz_summary = empty_summary(index, digest, VerifyShardRange::Metadata, Some(5));
        lz_summary.topology.partitions_by_level.insert(0, 1);
        for bad in [&zero_max_level, &lz_summary] {
            let raw = encode_shard_summary(bad).unwrap();
            assert_eq!(
                decode_shard_summary(&raw).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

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
        let mut part = empty_summary(
            index,
            digest,
            VerifyShardRange::Partitions {
                start: None,
                end: None,
            },
            None,
        );
        part.topology_conservation.max_observed_id = 9;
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
