//! Lockstep KV body scanning and `ChildDelta` catch-up for cache misses and
//! maintenance internal-body reads.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::search::rabitq::CodeRef;
use crate::storage::backend::ScanLimits;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, LogicalKey, MAX_RECORD_ID_BYTES};
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildDelta, IndexManifest, PartitionHeader, ValueCodec, child_code_digest,
    expect_child_entry,
};
use crate::storage::{LogicalRange, LogicalReader, LogicalScanCursor, RawScanPage};

use super::internal::{BodyEntries, CachedBody, InternalBody, InternalBodyBuilder, SoaBuffers};
use super::leaf::{LeafBodyBuilder, column_slot_bytes};
use super::store::{CacheKey, CacheKeyRef, PartitionCache, PartitionKind};

/// One bounded page of a complete body scan.
///
/// A body is decoded page by page so one huge partition cannot force one
/// unbounded backend read; the decoded body itself is exactly what the cache
/// accounts and bounds. Both limits admit a full default-capacity 4,096-child
/// 768D internal partition (~3.2 MiB wire), even one awaiting its split, in one
/// page so cold upper levels do not stall on 1 MiB lockstep continuations.
pub(crate) const BODY_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 8_192,
    byte_limit: 4 * 1_024 * 1_024,
};

/// Maximum cache misses batched together in one lockstep `batch_scan` wave or
/// pipelined as speculative cold-leaf scans alongside metadata reads (matching
/// `512` `LeafCounter` point gets + `512` leaf scans = `1,024` concurrent reads).
pub(crate) const BODY_PREFETCH_BATCH: usize = 512;

/// Byte cap of one search body-prefetch wave, lowered to the search's routing
/// working bytes when those are smaller.
///
/// Admission ([`LeafSizeObserver`]) keeps a wave's estimated body bytes within
/// it, so decoded bodies held until the wave is visited fit it plus one
/// partition as far as the estimates cover them. The static per-entry floor
/// covers decoded codes, factors, Record IDs up to 64 bytes, and fixed-width
/// field columns (NULLs included). Raw first-page evidence also covers `String`
/// bytes and longer IDs, but falls short of the decoded form by up to its NULL
/// numeric fields' widths when it exceeds the floor. A leaf without size
/// evidence that is heavier than every leaf seen so far is underestimated. A
/// single larger partition always makes progress on its own. Each lockstep
/// round's raw page bytes, and the speculative first pages, are separately
/// capped at twice it by [`leg_scan_limits`], so a search's transient
/// body-loading bytes peak at about five times the cap plus one partition; they
/// are not charged to the routing working bytes.
pub(crate) const BODY_PREFETCH_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Page limits for each of `legs` scans issued together in one lockstep round
/// of a wave capped at `round_bytes`: an even share of `2 * round_bytes`, but
/// at least one FastScan block of the index's static Leaf Entry allowances
/// ([`leaf_entry_allowance`]), and at most `page.byte_limit`.
///
/// A round thus reads at most `2 * round_bytes` raw bytes whatever the bodies'
/// actual size, plus at most one oversized first item per leg, which every page
/// admits so a scan always advances; unfinished legs get a larger share in the
/// next round. The factor 2 is headroom over admission: a wave admits bodies
/// while their estimated bytes fit `round_bytes`, so a leg whose body is within
/// twice the wave's mean estimate completes in its first page. The floor only
/// applies when `round_bytes` is tiny: one block is the least admission charges
/// any non-empty leaf, so floored legs still read no more than the wave's
/// admitted estimates, and a full leaf pages in tens of rounds rather than one
/// entry per round.
pub(crate) fn leg_scan_limits(
    page: ScanLimits,
    round_bytes: usize,
    legs: usize,
    manifest: &IndexManifest,
) -> ScanLimits {
    let floor = leaf_entry_allowance(manifest).saturating_mul(crate::search::rabitq::BLOCK);
    ScanLimits {
        item_limit: page.item_limit,
        byte_limit: (round_bytes.saturating_mul(2) / legs.max(1))
            .max(floor)
            .clamp(1, page.byte_limit),
    }
}

/// Per-page byte bound for `ChildDelta` window scans; one window holds at most
/// `CHILD_DELTA_WINDOW` key-only deltas.
const CHILD_DELTA_SCAN_BYTES: usize = 1 << 20;

/// Bytes allowed per Leaf Entry beyond its sign-code row: the raw entry's
/// 27-byte key prefix, 1-byte value tag, and 20 factor bytes plus a 64-byte
/// Record ID allowance, which also covers the decoded entry's 24 factor bytes
/// (six `f32`/`u32` block columns) and 4-byte ID offset (`48 >= 28`).
/// Non-Tree-Key fields are allowed for separately; `String` bytes and longer
/// Record IDs are left to observation.
const LEAF_ENTRY_BASE_BYTES: usize = 48 + 64;

/// Static per-entry floor of every leaf estimate of `manifest`'s index: the
/// sign-code row plus [`LEAF_ENTRY_BASE_BYTES`] plus the decoded fixed widths
/// of its non-Tree-Key leaf fields ([`column_slot_bytes`]), which also cover
/// those fields' raw tags and fixed-width values.
fn leaf_entry_allowance(manifest: &IndexManifest) -> usize {
    let dimension = manifest.config().dimension();
    let bits = usize::from(crate::search::rabitq::bits_for_dimension(dimension));
    dimension
        .div_ceil(64)
        .saturating_mul(8)
        .saturating_mul(bits)
        .saturating_add(LEAF_ENTRY_BASE_BYTES)
        .saturating_add(column_slot_bytes(manifest.leaf_field_schemas()))
}

/// Estimated bytes of one leaf body of `entry_count` entries at `entry_bytes`
/// per entry, floored by the static [`leaf_entry_allowance`]: the entry count
/// padded to whole FastScan blocks times the per-entry figure, plus the
/// leaf's center.
pub(crate) fn leaf_body_estimate(
    manifest: &IndexManifest,
    entry_count: usize,
    entry_bytes: u64,
) -> usize {
    let dimension = manifest.config().dimension();
    let per_entry = usize::try_from(entry_bytes)
        .unwrap_or(usize::MAX)
        .max(leaf_entry_allowance(manifest));
    entry_count
        .next_multiple_of(crate::search::rabitq::BLOCK)
        .saturating_mul(per_entry)
        .saturating_add(dimension.saturating_mul(2).saturating_add(64))
}

/// Raw bytes per Leaf Entry of a speculative first leaf-body page, whose first
/// item is the leaf's `LeafCenter`; `None` when the page holds no entry.
pub(crate) fn first_page_entry_bytes(page: &RawScanPage) -> Option<u64> {
    let entries = page.0.get(1..).filter(|entries| !entries.is_empty())?;
    let bytes = entries.iter().fold(0_u64, |sum, (k, v)| {
        sum.saturating_add((k.len() + v.len()) as u64)
    });
    Some(bytes.div_ceil(entries.len() as u64))
}

/// Per-search sizing of body-prefetch admission for leaf bodies.
///
/// A leaf body is estimated by [`leaf_body_estimate`] from a per-entry figure:
/// the leaf's own evidence when it has any, the raw per-entry bytes of its
/// speculative first page or else the decoded [`LeafBody::entry_slot_bytes`]
/// of the stale cached body its exact-epoch lookup missed.
/// A leaf without evidence uses the largest per-entry figure this search has
/// seen for a miss (own evidence or a loaded body), so one heavy tree is never
/// averaged down by light ones. Every figure is floored by the static
/// [`leaf_entry_allowance`], the only figure before anything is observed.
/// Current-epoch cache hits consume no wave budget and are not observed.
/// Internal bodies are estimated exactly from their child count.
///
/// Estimates shape only wave boundaries and page sizes, never visitation
/// order, budgets, or results. Speculative legs are counted at the static
/// estimate alone.
///
/// [`LeafBody::entry_slot_bytes`]: super::leaf::LeafBody::entry_slot_bytes
#[derive(Default)]
pub(crate) struct LeafSizeObserver {
    /// Largest per-entry bytes seen for a missed or loaded leaf body.
    max_entry_bytes: u64,
}

impl LeafSizeObserver {
    /// Records a miss's own per-entry evidence.
    pub(crate) fn observe(&mut self, entry_bytes: u64) {
        self.max_entry_bytes = self.max_entry_bytes.max(entry_bytes);
    }

    /// Records the decoded per-entry bytes of a loaded leaf body.
    pub(crate) fn observe_body(&mut self, body: &CachedBody) {
        if let BodyEntries::Leaf { body } = body.entries()
            && let Some(entry_bytes) = body.entry_slot_bytes()
        {
            self.observe(entry_bytes);
        }
    }

    /// Estimated bytes of the body `header` describes; `own` is a leaf's own
    /// per-entry evidence.
    pub(crate) fn body_bytes(
        &self,
        header: &PartitionHeader,
        manifest: &IndexManifest,
        own: Option<u64>,
    ) -> usize {
        let entry_count = header.entry_count() as usize;
        if header.level() > 1 {
            InternalBody::checked_bytes(entry_count, manifest.config().dimension())
                .map_or(usize::MAX, |bytes| {
                    bytes.saturating_add(size_of::<CachedBody>())
                })
        } else {
            leaf_body_estimate(manifest, entry_count, own.unwrap_or(self.max_entry_bytes))
        }
    }
}

/// The snapshot authority for a body read.
pub(crate) struct BodyRequest<'a> {
    pub(crate) tree_id: TreeId,
    pub(crate) partition: PartitionKey,
    pub(crate) header: &'a PartitionHeader,
}

/// Load descriptor for one exact-epoch cache miss: the cache key, snapshot
/// Header, raw body range, and any older cached internal body to catch up.
///
/// The body kind follows the Header level: level one reads a leaf body, higher
/// levels read Child Entries.
pub(crate) struct BodyScan {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    stale: Option<Arc<CachedBody>>,
    prefetched_page: Option<RawScanPage>,
}

impl BodyScan {
    /// Builds a load descriptor without re-probing `PartitionCache`.
    ///
    /// `stale` is the caller's probed older cached body, if any; it is used only
    /// when it can catch up to `request.header` through `ChildDelta`.
    pub(crate) fn new(
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
        stale: Option<Arc<CachedBody>>,
    ) -> Result<Self> {
        let header = *request.header;
        let kind = PartitionKind::from_level(header.level());
        let range = if kind == PartitionKind::Leaf {
            LogicalRange::leaf_body(manifest, request.tree_id, request.partition)?
        } else {
            LogicalRange::child_entries(manifest, request.tree_id, request.partition)?
        };
        Ok(Self {
            key: CacheKey::new(
                manifest.logical_index_id(),
                request.tree_id,
                request.partition,
                kind,
            ),
            header,
            range,
            stale,
            prefetched_page: None,
        })
    }

    /// Attaches a speculatively prefetched first raw scan page read alongside
    /// metadata in RTT 1.
    pub(crate) fn with_prefetched_page(mut self, page: Option<RawScanPage>) -> Self {
        self.prefetched_page = page;
        self
    }
}

/// Validates one raw Leaf Entry key of a leaf-body range starting at the
/// leaf's `LeafCenter` key, returning the terminal Record ID bytes.
fn parse_raw_leaf_entry_key<'a>(center_key: &[u8], raw_key: &'a [u8]) -> Result<&'a [u8]> {
    let (subkind, partition_prefix) = center_key
        .split_last()
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let rest = raw_key
        .strip_prefix(partition_prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    match rest.split_first() {
        Some((&entry, id)) if entry == subkind + 1 => parse_raw_leaf_key(&[], id),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Validates one raw Leaf Entry key against its range prefix, returning the
/// terminal Record ID bytes without allocating a `LogicalKey`.
fn parse_raw_leaf_key<'a>(prefix: &[u8], raw_key: &'a [u8]) -> Result<&'a [u8]> {
    let suffix = raw_key
        .strip_prefix(prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if suffix.is_empty() || suffix.len() > MAX_RECORD_ID_BYTES {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(suffix)
}

/// Validates one raw Child Entry key against its range prefix, returning the
/// child `PartitionKey` without allocating a `LogicalKey`.
pub(super) fn parse_raw_child_key(prefix: &[u8], raw_key: &[u8]) -> Result<PartitionKey> {
    let suffix = raw_key
        .strip_prefix(prefix)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let bytes: [u8; 8] = suffix
        .try_into()
        .map_err(|_| Error::new(ErrorKind::Corruption))?;
    PartitionKey::new(u64::from_be_bytes(bytes)).map_err(|_| Error::new(ErrorKind::Corruption))
}

/// Typed incremental body accumulator owned by [`BodyDecoder`].
enum DecoderBody {
    Leaf(LeafBodyBuilder),
    Internal(InternalBodyBuilder),
}

/// Incremental raw-scan decoder shared by search miss batches and maintenance
/// internal-body scans.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    body: DecoderBody,
}

impl BodyDecoder {
    fn new(scan: BodyScan, manifest: &IndexManifest, limits: ScanLimits) -> Self {
        let dimension = manifest.config().dimension();
        // Do not trust an unchecked Header to request an unbounded allocation.
        // Multi-page bodies grow only as actual validated entries arrive.
        let initial_items = (scan.header.entry_count() as usize).min(limits.item_limit);
        let body = if scan.key.kind() == PartitionKind::Leaf {
            DecoderBody::Leaf(LeafBodyBuilder::new(manifest, initial_items))
        } else {
            DecoderBody::Internal(InternalBodyBuilder::new(dimension, initial_items))
        };
        Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            body,
        }
    }

    fn finish(self) -> Result<(CacheKey, Arc<CachedBody>)> {
        let expected = self.header.entry_count() as usize;
        let epoch = self.header.cache_epoch();
        let body = match self.body {
            DecoderBody::Leaf(builder) => {
                if builder.len() != expected {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                CachedBody::from_leaf_body(epoch, builder.finish()?)
            }
            DecoderBody::Internal(builder) => CachedBody::from_internal_body(
                epoch,
                self.header.level(),
                builder.finish(expected, self.header.child_digest())?,
            ),
        };
        Ok((self.key, Arc::new(body)))
    }
}

impl LockstepDecoder for BodyDecoder {
    fn next_leg(&self) -> Option<(&LogicalRange, Option<&LogicalScanCursor>)> {
        (!self.done).then_some((&self.range, self.cursor.as_ref()))
    }

    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.done = next_cursor.is_none();
        self.cursor = next_cursor;
        let codec = ValueCodec::for_index(manifest);
        let prefix = self.range.prefix();
        let expected_count = self.header.entry_count() as usize;
        match &mut self.body {
            DecoderBody::Leaf(builder) => {
                // The range starts at the exact `LeafCenter` key; Leaf Entry
                // keys replace its final subkind byte with `LeafEntry`.
                let center_key = prefix;
                for (raw_key, raw_value) in items {
                    if !builder.has_center() {
                        if raw_key.as_ref() != center_key {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        builder.set_center(codec.decode_leaf_center(raw_value)?)?;
                        continue;
                    }
                    if builder.len() >= expected_count {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let id = parse_raw_leaf_entry_key(center_key, &raw_key)?;
                    builder.push_raw(id, raw_value, codec)?;
                }
            }
            DecoderBody::Internal(builder) => {
                builder.push_raw_page(prefix, codec, expected_count, items)?;
            }
        }
        Ok(())
    }
}

/// Awaits `future` and reports whether it resolved synchronously on its first
/// poll (ready-only storage) without ever yielding to the async executor.
async fn await_observing_readiness<F: std::future::Future>(future: F) -> (F::Output, bool) {
    let mut future = std::pin::pin!(future);
    let mut polls = 0usize;
    std::future::poll_fn(|cx| {
        polls += 1;
        future.as_mut().poll(cx).map(|output| (output, polls == 1))
    })
    .await
}

/// One raw range leg decoded incrementally by [`scan_lockstep`].
trait LockstepDecoder {
    /// The range and resume cursor of the next page; `None` once complete.
    fn next_leg(&self) -> Option<(&LogicalRange, Option<&LogicalScanCursor>)>;

    /// Decodes one page of the current leg and records its continuation.
    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()>;
}

/// Shared lockstep raw-scan loop for every body kind: each round issues one
/// `batch_scan_raw_validated` over the next page of every unfinished decoder,
/// with per-leg [`leg_scan_limits`] sharing `round_bytes` across the round.
///
/// Real async I/O yields naturally on `Poll::Pending`, so cooperative yields
/// are inserted only when a multi-page scan resolves synchronously on
/// ready-only storage.
async fn scan_lockstep<R, D, C>(
    reader: &mut R,
    manifest: &IndexManifest,
    decoders: &mut [D],
    limits: ScanLimits,
    round_bytes: usize,
    check: &C,
) -> Result<()>
where
    R: LogicalReader,
    D: LockstepDecoder,
    C: Fn() -> Result<()> + ?Sized,
{
    let mut active = Vec::with_capacity(decoders.len());
    loop {
        active.clear();
        let legs: Vec<_> = decoders
            .iter()
            .enumerate()
            .filter_map(|(idx, decoder)| {
                let leg = decoder.next_leg()?;
                active.push(idx);
                Some(leg)
            })
            .collect();
        if legs.is_empty() {
            return Ok(());
        }
        check()?;
        let leg_limits = leg_scan_limits(limits, round_bytes, legs.len(), manifest);
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&legs, leg_limits)).await;
        let pages = pages?;
        drop(legs);
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut any_remaining = false;
        for (&idx, (items, next_cursor)) in active.iter().zip(pages) {
            any_remaining |= next_cursor.is_some();
            decoders[idx].push_page(items, next_cursor, manifest)?;
        }
        if resolved_immediately && any_remaining {
            tokio::task::yield_now().await;
            check()?;
        }
    }
}

/// Scans `scans` in lockstep, validating every body's exact entry count
/// against its snapshot Header before returning any completed body.
async fn scan_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    limits: ScanLimits,
    round_bytes: usize,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<(CacheKey, Arc<CachedBody>)>> {
    let mut decoders = Vec::with_capacity(scans.len());
    for mut scan in scans {
        let prefetched = scan.prefetched_page.take();
        let mut decoder = BodyDecoder::new(scan, manifest, limits);
        if let Some((items, next_cursor)) = prefetched {
            check()?;
            decoder.push_page(items, next_cursor, manifest)?;
        }
        decoders.push(decoder);
    }
    scan_lockstep(reader, manifest, &mut decoders, limits, round_bytes, check).await?;
    decoders.into_iter().map(BodyDecoder::finish).collect()
}

/// Net membership change folded from one contiguous `ChildDelta` epoch window.
///
/// Owns the replay rules for internal `ChildDelta` catch-up:
/// epochs are folded contiguously from the window start through its end,
/// Partition Keys are never reused (a key is added at most once, removed at
/// most once, and never re-added after removal), and a key added then removed
/// inside the window cancels out. Every violation is `Corruption`.
struct ChildDeltaFold {
    next_epoch: u64,
    end_epoch: u64,
    added: BTreeSet<PartitionKey>,
    removed: BTreeSet<PartitionKey>,
}

impl ChildDeltaFold {
    /// Starts a fold over `ChildDelta(from_epoch..=end_epoch)`.
    const fn new(from_epoch: u64, end_epoch: u64) -> Self {
        Self {
            next_epoch: from_epoch,
            end_epoch,
            added: BTreeSet::new(),
            removed: BTreeSet::new(),
        }
    }

    /// Folds the delta committed at `epoch`, which must be the next epoch of
    /// the window.
    fn push(&mut self, epoch: u64, delta: &ChildDelta) -> Result<()> {
        if epoch != self.next_epoch || epoch > self.end_epoch {
            return Err(Error::new(ErrorKind::Corruption));
        }
        self.next_epoch = epoch
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        for &child in delta.added() {
            if self.removed.contains(&child) || !self.added.insert(child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        for &child in delta.removed() {
            if !self.added.remove(&child) && !self.removed.insert(child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        Ok(())
    }

    /// Verifies every epoch through the window end was folded and returns the
    /// disjoint `(net_added, net_removed)` key sets.
    fn finish(self) -> Result<(BTreeSet<PartitionKey>, BTreeSet<PartitionKey>)> {
        if self.end_epoch.checked_add(1) != Some(self.next_epoch) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok((self.added, self.removed))
    }
}

/// One stale cached internal body to advance to `header` through its
/// `ChildDelta` window.
struct CatchUp {
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
    cached: Arc<CachedBody>,
}

/// Net strictly-ascending, pairwise-disjoint changes replayed from a contiguous
/// `ChildDelta` epoch window together with fetched added `ChildEntry` projections.
struct ReplayedDelta {
    net_removed: Vec<PartitionKey>,
    fetched_added: InternalBody,
}

/// Advances every stale cached body in `items` to its snapshot Header in one
/// batched `ChildDelta` wave, returning the advanced bodies in request order.
///
/// Callers own cache installation, which differs between search waves and
/// maintenance loads.
async fn catch_up_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp],
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> Result<Vec<Arc<CachedBody>>> {
    let deltas = fetch_child_deltas_batch(reader, manifest, items, check).await?;
    items
        .iter()
        .zip(deltas)
        .map(|(item, delta)| apply_cached_internal_delta(&item.cached, &delta, item.header))
        .collect()
}

/// Scans `ChildDelta(cached_epoch + 1 ..= snap_epoch)` across `items` in
/// lockstep raw scan waves, folds each window with [`ChildDeltaFold`], and
/// fetches all net-added `ChildEntry`s in bounded batched point reads.
async fn fetch_child_deltas_batch<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp],
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> Result<Vec<ReplayedDelta>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let limits = ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: CHILD_DELTA_SCAN_BYTES,
    };

    struct DeltaLeg {
        range: LogicalRange,
        prefix: Vec<u8>,
        cursor: Option<LogicalScanCursor>,
        fold: ChildDeltaFold,
    }

    let mut legs = Vec::with_capacity(items.len());
    for item in items {
        let cached_epoch = item.cached.epoch();
        let snap_epoch = item.header.cache_epoch();
        if cached_epoch >= snap_epoch || snap_epoch - cached_epoch > CHILD_DELTA_WINDOW {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let from_epoch = cached_epoch + 1;
        legs.push(DeltaLeg {
            range: LogicalRange::child_deltas_window(
                manifest,
                item.tree_id,
                item.partition,
                from_epoch,
                snap_epoch,
            )?,
            prefix: keys::child_delta_prefix(index, item.tree_id, item.partition),
            cursor: None,
            fold: ChildDeltaFold::new(from_epoch, snap_epoch),
        });
    }

    let mut active: Vec<usize> = (0..legs.len()).collect();
    let mut next_active = Vec::new();
    while !active.is_empty() {
        check()?;
        let scan_legs: Vec<_> = active
            .iter()
            .map(|&idx| (&legs[idx].range, legs[idx].cursor.as_ref()))
            .collect();
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&scan_legs, limits)).await;
        let pages = pages?;
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        next_active.clear();
        for (&idx, (page, next_cursor)) in active.iter().zip(pages) {
            let leg = &mut legs[idx];
            for (raw_key, raw_value) in page {
                let epoch = keys::parse_raw_child_delta_key(&leg.prefix, &raw_key)?;
                leg.fold.push(epoch, &ChildDelta::decode_raw(&raw_value)?)?;
            }
            leg.cursor = next_cursor;
            if leg.cursor.is_some() {
                next_active.push(idx);
            }
        }
        std::mem::swap(&mut active, &mut next_active);
        if resolved_immediately && !active.is_empty() {
            crate::search::cooperate(check).await?;
        }
    }

    // Collect every net-added ChildEntry key to fetch in one batched wave.
    let mut net_removed = Vec::with_capacity(legs.len());
    let mut flat_keys: Vec<(usize, PartitionKey, LogicalKey)> = Vec::new();
    let mut builders = Vec::with_capacity(legs.len());
    for (idx, leg) in legs.into_iter().enumerate() {
        let (added, removed) = leg.fold.finish()?;
        builders.push(AddedChildren::new(added.len(), dim)?);
        for child in added {
            flat_keys.push((
                idx,
                child,
                LogicalKey::ChildEntry {
                    index,
                    tree_id: items[idx].tree_id,
                    partition: items[idx].partition,
                    child,
                },
            ));
        }
        net_removed.push(removed.into_iter().collect::<Vec<_>>());
    }

    const FETCH_CHUNK: usize = 256;
    for chunk in flat_keys.chunks(FETCH_CHUNK) {
        check()?;
        let keys: Vec<LogicalKey> = chunk.iter().map(|(_, _, k)| k.clone()).collect();
        let values = reader.batch_get(keys).await?;
        for ((idx, child, _), value) in chunk.iter().zip(values) {
            let entry =
                expect_child_entry(value)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let model = entry.model();
            if model.dimension() != dim {
                return Err(Error::new(ErrorKind::Corruption));
            }
            builders[*idx].push(*child, model.code().code_ref(), model.dispersion());
        }
    }

    Ok(net_removed
        .into_iter()
        .zip(builders)
        .map(|(net_removed, added)| ReplayedDelta {
            net_removed,
            fetched_added: added.finish(dim),
        })
        .collect())
}

/// Ascending SoA accumulator for one window's fetched net-added children.
struct AddedChildren {
    buffers: SoaBuffers,
    digest: MultisetDigest,
}

impl AddedChildren {
    fn new(count: usize, dimension: usize) -> Result<Self> {
        Ok(Self {
            buffers: SoaBuffers::try_with_capacity(count, dimension)?,
            digest: MultisetDigest::ZERO,
        })
    }

    fn push(&mut self, child: PartitionKey, code: CodeRef<'_>, dispersion: f64) {
        self.buffers.push(child, code, dispersion);
        self.digest += child_code_digest(child, code, dispersion);
    }

    fn finish(self, dimension: usize) -> InternalBody {
        self.buffers.finish(dimension, self.digest.to_be_bytes())
    }
}

/// Applies one replayed delta to a cached internal body.
fn apply_cached_internal_delta(
    cached: &CachedBody,
    delta: &ReplayedDelta,
    header: PartitionHeader,
) -> Result<Arc<CachedBody>> {
    match cached.entries() {
        BodyEntries::Internal { level, body } if *level == header.level() => {
            let next = body.apply_delta(
                &delta.net_removed,
                &delta.fetched_added,
                header.entry_count() as usize,
                header.child_digest(),
            )?;
            Ok(Arc::new(CachedBody::from_internal_body(
                header.cache_epoch(),
                header.level(),
                next,
            )))
        }
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Loads the bodies of exact-epoch cache misses in request order.
///
/// A scan carrying an older cached internal body within `CHILD_DELTA_WINDOW`
/// at the same level catches up in one batched `ChildDelta` wave; every other
/// scan reads its complete body in lockstep `batch_scan_raw_validated` rounds
/// whose legs page under `limits` while sharing `round_bytes` raw bytes per
/// round ([`leg_scan_limits`]; `usize::MAX` keeps full `limits` pages). Every
/// body is validated against its snapshot Header before any is returned.
/// Loaded bodies are batch-installed into `cache` when given; callers whose
/// reads may observe uncommitted writes pass `None` (ADR 0023).
pub(crate) async fn load_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    round_bytes: usize,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    if scans.is_empty() {
        return Ok(Vec::new());
    }
    let total = scans.len();
    let mut results: Vec<Option<Arc<CachedBody>>> = vec![None; total];
    let mut to_install: Vec<(CacheKey, Arc<CachedBody>)> = Vec::with_capacity(total);
    let mut stale_scans: Vec<(usize, BodyScan)> = Vec::new();
    let mut stale_bodies: Vec<Arc<CachedBody>> = Vec::new();
    let mut cold_indices: Vec<usize> = Vec::new();
    let mut cold_scans: Vec<BodyScan> = Vec::new();

    for (idx, mut scan) in scans.into_iter().enumerate() {
        match scan.stale.take() {
            Some(cached) if cached.can_catch_up_internal(scan.header) => {
                stale_bodies.push(cached);
                stale_scans.push((idx, scan));
            }
            _ => {
                cold_indices.push(idx);
                cold_scans.push(scan);
            }
        }
    }

    if !stale_scans.is_empty() {
        let items: Vec<CatchUp> = stale_scans
            .iter()
            .zip(stale_bodies)
            .map(|((_, scan), cached)| CatchUp {
                tree_id: scan.key.tree_id(),
                partition: scan.key.partition(),
                header: scan.header,
                cached,
            })
            .collect();
        let updated = catch_up_bodies(reader, manifest, &items, check).await?;
        drop(items);
        for ((idx, scan), body) in stale_scans.into_iter().zip(updated) {
            results[idx] = Some(Arc::clone(&body));
            to_install.push((scan.key, body));
        }
    }

    if !cold_scans.is_empty() {
        let completed =
            scan_bodies_lockstep(reader, manifest, cold_scans, limits, round_bytes, check).await?;
        for (idx, (key, body)) in cold_indices.into_iter().zip(completed) {
            results[idx] = Some(Arc::clone(&body));
            to_install.push((key, body));
        }
    }

    if let Some(cache) = cache {
        cache.install_batch(to_install);
    }
    results
        .into_iter()
        .map(|slot| slot.ok_or_else(|| Error::new(ErrorKind::Backend)))
        .collect()
}

/// Resolves the current bodies of internal partitions `bodies` of one tree in
/// request order: exact cache hits are reused and the rest load through
/// [`load_bodies_lockstep`] under `limits`, installing into `cache` when given.
///
/// Every returned body matches its Header's level, `cache_epoch`, entry count,
/// and `child_digest`; a leaf Header is `Corruption`.
async fn resolve_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    if bodies.iter().any(|(_, header)| header.level() <= 1) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    let index = manifest.logical_index_id();
    let cached = match cache {
        Some(cache) => cache
            .lookup_batch(bodies.len(), |i| {
                let (partition, header) = bodies[i];
                (
                    CacheKeyRef::new(index, tree_id, partition, PartitionKind::Internal),
                    header.cache_epoch(),
                )
            })
            .into_iter()
            .map(|lookup| lookup.body)
            .collect(),
        None => vec![None; bodies.len()],
    };
    let mut resolved = Vec::with_capacity(bodies.len());
    let mut scans = Vec::new();
    for (&(partition, header), cached) in bodies.iter().zip(cached) {
        match cached {
            Some(body) if body.matches_internal_header(header) => resolved.push(Some(body)),
            stale => {
                let request = BodyRequest {
                    tree_id,
                    partition,
                    header: &header,
                };
                scans.push(BodyScan::new(manifest, &request, stale)?);
                resolved.push(None);
            }
        }
    }
    // Maintenance loads keep full pages per leg; only search waves share a cap.
    let mut loaded =
        load_bodies_lockstep(reader, manifest, scans, cache, limits, usize::MAX, check)
            .await?
            .into_iter();
    resolved
        .into_iter()
        .map(|hit| {
            hit.or_else(|| loaded.next())
                .ok_or_else(|| Error::new(ErrorKind::Backend))
        })
        .collect()
}

/// Loads one internal partition's contiguous `Arc<InternalBody>` for
/// maintenance training through [`resolve_internal_bodies`].
#[expect(
    clippy::too_many_arguments,
    reason = "shared single-partition internal body loader with cache catch-up and scan limits"
)]
pub(crate) async fn load_internal_body<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Arc<InternalBody>> {
    let bodies = [(partition, header)];
    resolve_internal_bodies(reader, manifest, tree_id, &bodies, cache, limits, check)
        .await?
        .pop()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?
        .compact_internal_body()
}

/// Visits every live child `(PartitionKey, centroid)` of a wave of internal
/// partition bodies resolved through [`resolve_internal_bodies`], passing each
/// body's index in `bodies`.
///
/// Bodies are visited in `bodies` order, each in ascending `PartitionKey`
/// order; `check` is polled before each body and every 64 children so cached
/// and scanned loops stay cooperatively cancellable.
#[expect(
    clippy::too_many_arguments,
    reason = "wave reader binds logical reader, manifest, tree id, body headers, optional cache, scan limits, control check, and visitor callback"
)]
pub(crate) async fn visit_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
    visit: &mut impl FnMut(usize, PartitionKey, CodeRef<'_>) -> Result<()>,
) -> Result<()> {
    let resolved =
        resolve_internal_bodies(reader, manifest, tree_id, bodies, cache, limits, check).await?;
    let dimension = manifest.config().dimension();
    for (index, (body, &(_, header))) in resolved.iter().zip(bodies).enumerate() {
        let flat = body.internal_body(header, dimension)?;
        check()?;
        for (ordinal, (child, centroid, _)) in flat.iter().enumerate() {
            if ordinal > 0 && ordinal % 64 == 0 {
                check()?;
            }
            visit(index, child, centroid)?;
        }
    }
    Ok(())
}
