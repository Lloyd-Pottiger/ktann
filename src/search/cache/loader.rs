//! Lockstep KV body scanning and `ChildDelta` catch-up for cache misses and
//! maintenance internal-body reads.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, PartitionKey, Result, TreeId};
use crate::search::footprint::Footprint;
use crate::search::rabitq::CodeRef;
use crate::storage::backend::ScanLimits;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, LogicalKey, MAX_RECORD_ID_BYTES};
use crate::storage::values::{
    CHILD_DELTA_INLINE_MAX_BYTES, CHILD_DELTA_WINDOW, ChildDelta, IndexManifest, PartitionCentroid,
    PartitionHeader, ValueCodec, child_code_digest, expect_child_entry,
};
use crate::storage::{LogicalRange, LogicalReader, LogicalScanCursor, RawScanPage};

use super::flight::{FlightFollower, FlightLeader, WaitOutcome};
use super::internal::{BodyEntries, CachedBody, InternalBody, InternalBodyBuilder, SoaBuffers};
use super::leaf::LeafBodyBuilder;
use super::store::{BodyKind, CacheKey, InternalFlightClaim, PartitionCache};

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
/// Waves and speculative cold-leaf scans admit misses by count alone
/// ([`BODY_PREFETCH_BATCH`], and at most [`max_round_legs`] legs per round or
/// speculative batch); the cap bounds the bytes they actually move:
///
/// - Every lockstep round, and the speculative first pages, read at most
///   `max(2 * cap, MIN_LEG_PAGE_BYTES)` raw bytes plus one oversized first item
///   per leg ([`leg_scan_limits`]).
/// - A wave holds at most `max(cap, one partition)` decoded bytes entering any
///   lockstep round, so at most that plus one round's decoded growth, through
///   [`BodyWave`]'s request-order groups.
///
/// These transient bytes are not charged to the routing working bytes;
/// `docs/design/search.md` §6.2 states a search's resulting peak.
pub(crate) const BODY_PREFETCH_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Least page byte limit of one lockstep leg, so that even a tiny wave cap
/// pages many Leaf Entries per round instead of one.
pub(crate) const MIN_LEG_PAGE_BYTES: usize = 64 * 1024;

/// Most legs one lockstep round or speculative batch of a wave capped at `cap`
/// starts, `max(1, 2 * cap / MIN_LEG_PAGE_BYTES)`, so their
/// [`MIN_LEG_PAGE_BYTES`] floors together stay within `2 * cap`; later legs
/// stay unstarted rather than being read and discarded. Under the default cap
/// this exceeds [`BODY_PREFETCH_BATCH`].
pub(crate) fn max_round_legs(cap: usize) -> usize {
    (cap.saturating_mul(2) / MIN_LEG_PAGE_BYTES).max(1)
}

/// Page limits for each of `legs` scans issued together in one lockstep round
/// of a wave capped at `cap`: an even share of `2 * cap`, at least
/// [`MIN_LEG_PAGE_BYTES`], and at most `page.byte_limit`, so an uncapped wave
/// (`usize::MAX`) keeps full `page` limits.
///
/// With at most [`max_round_legs`] legs, a round reads at most
/// `max(2 * cap, MIN_LEG_PAGE_BYTES)` raw bytes plus at most one oversized
/// first item per leg, which every page admits so a scan always advances;
/// unfinished legs get a larger share in the next round. The factor 2 lets a
/// wave whose bodies total up to about twice the cap complete in one round
/// without a re-check discarding any read, at the price of one round's decoded
/// growth above the cap.
pub(crate) fn leg_scan_limits(page: ScanLimits, cap: usize, legs: usize) -> ScanLimits {
    ScanLimits {
        item_limit: page.item_limit,
        byte_limit: (cap.saturating_mul(2) / legs.max(1))
            .max(MIN_LEG_PAGE_BYTES)
            .min(page.byte_limit),
    }
}

/// Per-page byte bound for `ChildDelta` window scans (`4 MiB`), matching
/// [`BODY_SCAN_LIMITS`] so a full window of inline `+2/-1` deltas completes in
/// one round trip.
const CHILD_DELTA_SCAN_BYTES: usize = BODY_SCAN_LIMITS.byte_limit;

/// Maximum `WaitOutcome::Abandoned` coalesced re-attempts per follower leg
/// before falling back directly to the caller's own reader, bounding retry
/// loops under repeated short-deadline leader cancellations.
const MAX_ABANDONED_COALESCED_RETRIES: u8 = 2;

const fn child_delta_page_limits() -> ScanLimits {
    ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: CHILD_DELTA_SCAN_BYTES,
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
    /// An older cached internal body that can catch up to `header` through
    /// its `ChildDelta` window instead of a full scan.
    stale: Option<Arc<CachedBody>>,
    prefetched_page: Option<RawScanPage>,
    /// Decoded bytes per entry measured by an earlier, discarded attempt in
    /// the same [`BodyWave`], sizing this scan's group without re-reading it.
    entry_bytes: Option<usize>,
}

impl BodyScan {
    /// Builds a load descriptor without re-probing `PartitionCache`.
    ///
    /// `stale` is the caller's probed older cached body, if any; it is kept
    /// only when it can catch up to `request.header` through `ChildDelta`.
    pub(crate) fn new(
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
        stale: Option<Arc<CachedBody>>,
    ) -> Result<Self> {
        let header = *request.header;
        let kind = BodyKind::from_level(header.level());
        let range = if kind == BodyKind::Leaf {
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
            stale: stale.filter(|cached| cached.can_catch_up_internal(header)),
            prefetched_page: None,
            entry_bytes: None,
        })
    }

    /// Attaches a speculatively prefetched first raw scan page read alongside
    /// metadata in RTT 1.
    pub(crate) fn with_prefetched_page(mut self, page: Option<RawScanPage>) -> Self {
        self.prefetched_page = page;
        self
    }

    /// Projected decoded bytes of this body before any of it is read: an
    /// internal body's bound from its Header count ([`internal_body_bytes`]),
    /// else the leaf's count times its carried per-entry figure, else `0`
    /// (unknown until its first page is decoded).
    fn projected_bytes(&self, dimension: usize) -> usize {
        if self.key.kind() == BodyKind::Internal {
            return internal_body_bytes(&self.header, dimension);
        }
        self.entry_bytes.map_or(0, |bytes| {
            bytes.saturating_mul(self.header.entry_count() as usize)
        })
    }
}

/// Upper bound on the decoded bytes of the internal body `header` describes,
/// from its child count (exact but for worst-case dispersion storage). A
/// corrupt huge count only makes its leg load alone.
fn internal_body_bytes(header: &PartitionHeader, dimension: usize) -> usize {
    InternalBody::checked_bytes(header.entry_count() as usize, dimension).unwrap_or(usize::MAX)
}

/// Validates one raw Leaf Entry key of a leaf-body range starting at the
/// leaf's `LeafCenter` key, returning the terminal Record ID bytes.
pub(super) fn parse_raw_leaf_entry_key<'a>(
    center_key: &[u8],
    raw_key: &'a [u8],
) -> Result<&'a [u8]> {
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

/// Incremental raw-scan decoder of one body scan, measuring the decoded bytes
/// it holds.
struct BodyDecoder {
    key: CacheKey,
    header: PartitionHeader,
    range: LogicalRange,
    cursor: Option<LogicalScanCursor>,
    done: bool,
    /// The scan's carried per-entry figure ([`BodyScan::entry_bytes`]).
    entry_bytes: Option<usize>,
    body: DecoderBody,
}

impl BodyDecoder {
    /// Starts decoding `scan`, first decoding its speculative page if any.
    ///
    /// Builders start empty and grow per page, so an unchecked Header never
    /// requests an allocation and a decoder holds only what it decoded.
    fn new(mut scan: BodyScan, manifest: &IndexManifest) -> Result<Self> {
        let prefetched = scan.prefetched_page.take();
        let body = if scan.key.kind() == BodyKind::Leaf {
            DecoderBody::Leaf(LeafBodyBuilder::new(manifest))
        } else {
            DecoderBody::Internal(InternalBodyBuilder::new(manifest.config().dimension(), 0))
        };
        let mut decoder = Self {
            key: scan.key,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            entry_bytes: scan.entry_bytes,
            body,
        };
        if let Some((items, next_cursor)) = prefetched {
            decoder.push_page(items, next_cursor, manifest)?;
        }
        Ok(decoder)
    }

    /// Entries decoded so far.
    fn decoded(&self) -> usize {
        match &self.body {
            DecoderBody::Leaf(builder) => builder.len(),
            DecoderBody::Internal(builder) => builder.len(),
        }
    }

    /// The decoded bytes held (by capacity) and filled (by length).
    fn footprint(&self) -> Footprint {
        match &self.body {
            DecoderBody::Leaf(builder) => builder.footprint(),
            DecoderBody::Internal(builder) => builder.footprint(),
        }
    }

    /// Filled bytes per decoded entry, rounded up, at least the carried
    /// figure; `None` before any figure exists. Filled rather than held bytes
    /// keep growth slack out of the figure.
    fn entry_figure(&self) -> Option<usize> {
        let decoded = self.decoded();
        let measured = (decoded > 0).then(|| self.footprint().used.div_ceil(decoded));
        measured.max(self.entry_bytes)
    }

    /// Projected decoded bytes of the completed body, never below the bytes
    /// held: an internal body's bound from its Header count, or a leaf's
    /// filled bytes plus its remaining Header entry count times its
    /// [`entry_figure`](Self::entry_figure) (just the bytes held without one).
    fn projected_bytes(&self, dimension: usize) -> usize {
        let footprint = self.footprint();
        let projected = match &self.body {
            DecoderBody::Internal(_) => internal_body_bytes(&self.header, dimension),
            DecoderBody::Leaf(builder) => {
                let remaining = (self.header.entry_count() as usize).saturating_sub(builder.len());
                self.entry_figure().map_or(0, |bytes| {
                    footprint
                        .used
                        .saturating_add(bytes.saturating_mul(remaining))
                })
            }
        };
        projected.max(footprint.held)
    }

    /// Discards the decoded state, freeing it, and returns the scan to re-read
    /// from its start, carrying the per-entry figure measured so far.
    fn into_scan(self) -> BodyScan {
        BodyScan {
            entry_bytes: self.entry_figure(),
            key: self.key,
            header: self.header,
            range: self.range,
            stale: None,
            prefetched_page: None,
        }
    }

    /// Decodes one page of the scan and records its continuation.
    fn push_page(
        &mut self,
        items: Vec<(Bytes, Bytes)>,
        next_cursor: Option<LogicalScanCursor>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.done = next_cursor.is_none();
        self.cursor = next_cursor;
        let codec = ValueCodec::for_index(manifest);
        let expected_count = self.header.entry_count() as usize;
        match &mut self.body {
            DecoderBody::Leaf(builder) => {
                builder.push_raw_page(self.range.prefix(), codec, expected_count, items)
            }
            DecoderBody::Internal(builder) => {
                builder.push_raw_page(self.range.prefix(), codec, expected_count, items)
            }
        }
    }

    /// Validates the exact entry count (and an internal body's `child_digest`)
    /// against the snapshot Header and freezes the body.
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

/// One leg of a [`BodyWave`] group.
#[expect(
    clippy::large_enum_variant,
    reason = "Scan is the dominant hot-path variant in BodyWave groups; boxing BodyDecoder would add a heap allocation per leaf scan"
)]
enum GroupLeg<'a> {
    /// A body scanned page by page, with an optional singleflight leader guard
    /// for committed `InternalBody` loads.
    Scan {
        decoder: BodyDecoder,
        leader: Option<FlightLeader<'a>>,
    },
    /// A stale internal body (`cached`, taken from the scan) advanced through
    /// `ChildDelta` once the group's scans complete; singleflight leadership is
    /// claimed only right before `catch_up_bodies` runs so sibling multi-page
    /// scans never head-of-line block catch-up followers.
    CatchUp {
        scan: BodyScan,
        cached: Arc<CachedBody>,
        coalesce: bool,
    },
    /// An internal miss coalesced behind another task's active flight.
    Follow {
        scan: BodyScan,
        follower: FlightFollower,
    },
    /// An internal miss already resolved (either by a post-claim cache hit or
    /// by completing its `Internal` scan before sibling `Leaf` rounds ended).
    Resolved {
        scan: BodyScan,
        body: Arc<CachedBody>,
    },
}

impl GroupLeg<'_> {
    fn is_unfinished(&self) -> bool {
        matches!(self, Self::Scan { decoder, .. } if !decoder.done)
    }

    fn is_done_internal_scan(&self) -> bool {
        matches!(
            self,
            Self::Scan { decoder, .. }
                if decoder.key.kind() == BodyKind::Internal && decoder.done
        )
    }

    fn is_pending_internal(&self) -> bool {
        matches!(self, Self::CatchUp { .. } | Self::Follow { .. })
    }

    fn into_scan(self) -> BodyScan {
        match self {
            // Dropping `leader` broadcasts `Abandoned` so waiting followers
            // take over cleanly instead of stalling.
            Self::Scan { decoder, leader: _ } => decoder.into_scan(),
            Self::CatchUp {
                mut scan, cached, ..
            } => {
                scan.stale = Some(cached);
                scan
            }
            Self::Follow { scan, follower: _ } | Self::Resolved { scan, body: _ } => scan,
        }
    }
}

/// Signals `WaitOutcome::Failed` only on a singleflight leader whose *own* leg
/// failed with `Corruption`. All caller-local or sibling errors simply drop the
/// guard, broadcasting `Abandoned` so one healthy follower takes over without
/// stampeding storage.
fn fail_leader_if_corrupt(leader: Option<FlightLeader<'_>>, err: &Error) {
    if err.kind() == ErrorKind::Corruption
        && let Some(leader) = leader
    {
        leader.fail();
    }
}

/// Returns whether a caller paging with `(limits, cap)` may claim singleflight
/// leadership for a cold internal scan without stalling concurrent full-speed
/// search readers.
///
/// Callers with smaller page limits (such as 256-item write routing or tight
/// `working_byte_limit` searches) still follow an active leader, and only lead
/// when the partition fits in one page of their own limits.
fn can_lead_internal_scan(
    header: &PartitionHeader,
    dimension: usize,
    limits: ScanLimits,
    cap: usize,
) -> bool {
    let effective = leg_scan_limits(limits, cap, 1);
    let full_speed = effective.item_limit >= BODY_SCAN_LIMITS.item_limit
        && effective.byte_limit >= BODY_SCAN_LIMITS.byte_limit;
    let fits_single_page = (header.entry_count() as usize) <= effective.item_limit
        && internal_body_bytes(header, dimension) <= effective.byte_limit;
    full_speed || fits_single_page
}

/// Returns whether a caller capped at `cap` may claim singleflight leadership
/// for a `ChildDelta` catch-up without stalling full-speed catch-up readers.
fn can_lead_internal_catch_up(
    header: &PartitionHeader,
    cached_epoch: u64,
    dimension: usize,
    cap: usize,
) -> bool {
    let effective_bytes = leg_scan_limits(child_delta_page_limits(), cap, 1).byte_limit;
    if effective_bytes >= CHILD_DELTA_SCAN_BYTES {
        return true;
    }
    let delta_epochs =
        usize::try_from(header.cache_epoch().saturating_sub(cached_epoch)).unwrap_or(usize::MAX);
    let est_bytes = delta_epochs
        .saturating_mul(2)
        .saturating_mul(dimension.saturating_add(32));
    est_bytes <= effective_bytes
}

/// Classifies one [`BodyScan`] into a [`GroupLeg`], applying per-`(index, tree,
/// partition, epoch)` singleflight only to committed `InternalBody` misses when
/// `sf_cache` is `Some` (never to `Leaf` scans, disabled caches, or `None`).
fn classify_leg<'a>(
    mut scan: BodyScan,
    manifest: &IndexManifest,
    sf_cache: Option<&'a PartitionCache>,
    limits: ScanLimits,
    pass_cap: usize,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<GroupLeg<'a>> {
    if let Some(cached) = scan.stale.take() {
        return Ok(GroupLeg::CatchUp {
            scan,
            cached,
            coalesce: sf_cache.is_some(),
        });
    }

    let leader = if scan.key.kind() == BodyKind::Internal
        && let Some(cache) = sf_cache
    {
        let allow_lead = can_lead_internal_scan(
            &scan.header,
            manifest.config().dimension(),
            limits,
            pass_cap,
        );
        match cache.claim_internal(scan.key, scan.header, allow_lead) {
            InternalFlightClaim::Resolved(body) => {
                scan.stale = None;
                return Ok(GroupLeg::Resolved { scan, body });
            }
            InternalFlightClaim::Follower(follower) => {
                return Ok(GroupLeg::Follow { scan, follower });
            }
            InternalFlightClaim::Leader(leader) => Some(leader),
            InternalFlightClaim::Private => None,
        }
    } else {
        None
    };

    if scan.prefetched_page.is_some() {
        check()?;
    }
    match BodyDecoder::new(scan, manifest) {
        Ok(decoder) => Ok(GroupLeg::Scan { decoder, leader }),
        Err(err) => {
            fail_leader_if_corrupt(leader, &err);
            Err(err)
        }
    }
}

/// Validates, installs, and publishes any `Internal` `Scan` legs in `group`
/// whose pages are already complete so waiting followers wake immediately
/// instead of stalling behind sibling multi-page `Leaf` scans.
fn publish_finished_internal_scans<'a>(
    group: &mut Vec<GroupLeg<'a>>,
    cache: Option<&PartitionCache>,
) -> Result<()> {
    if !group.iter().any(GroupLeg::is_done_internal_scan) {
        return Ok(());
    }
    let old = std::mem::take(group);
    let mut updated = Vec::with_capacity(old.len());
    let mut installs: Vec<(CacheKey, Arc<CachedBody>)> = Vec::new();
    let mut leaders_to_complete: Vec<(FlightLeader<'a>, Arc<CachedBody>)> = Vec::new();
    for leg in old {
        if leg.is_done_internal_scan()
            && let GroupLeg::Scan { decoder, leader } = leg
        {
            let scan = BodyScan {
                key: decoder.key,
                header: decoder.header,
                range: decoder.range.clone(),
                stale: None,
                prefetched_page: None,
                entry_bytes: None,
            };
            match decoder.finish() {
                Ok((key, body)) => {
                    if cache.is_some() {
                        installs.push((key, Arc::clone(&body)));
                    }
                    if let Some(leader) = leader {
                        leaders_to_complete.push((leader, Arc::clone(&body)));
                    }
                    updated.push(GroupLeg::Resolved { scan, body });
                }
                Err(err) => {
                    if let Some(cache) = cache
                        && !installs.is_empty()
                    {
                        cache.install_batch(installs);
                    }
                    for (done_leader, done_body) in leaders_to_complete {
                        done_leader.complete(done_body);
                    }
                    fail_leader_if_corrupt(leader, &err);
                    return Err(err);
                }
            }
        } else {
            updated.push(leg);
        }
    }
    if let Some(cache) = cache
        && !installs.is_empty()
    {
        cache.install_batch(installs);
    }
    for (leader, body) in leaders_to_complete {
        leader.complete(body);
    }
    *group = updated;
    Ok(())
}

/// Awaits `future`, returning `Cancelled` promptly when `cancel` is triggered.
async fn await_with_cancel<T>(
    future: impl Future<Output = T>,
    cancel: Option<&CancellationToken>,
) -> Result<T> {
    let Some(token) = cancel else {
        return Ok(future.await);
    };
    if token.is_cancelled() {
        return Err(Error::new(ErrorKind::Cancelled));
    }
    tokio::select! {
        biased;
        () = token.cancelled() => Err(Error::new(ErrorKind::Cancelled)),
        output = future => Ok(output),
    }
}

enum FollowerWait {
    Fresh(FlightFollower),
    Pinned(Pin<Box<dyn Future<Output = WaitOutcome> + Send>>),
}

struct PendingFollower {
    idx: usize,
    scan: BodyScan,
    abandoned_retries: u8,
    wait: FollowerWait,
}

impl PendingFollower {
    const fn new(
        idx: usize,
        scan: BodyScan,
        abandoned_retries: u8,
        follower: FlightFollower,
    ) -> Self {
        Self {
            idx,
            scan,
            abandoned_retries,
            wait: FollowerWait::Fresh(follower),
        }
    }

    fn ensure_pinned(&mut self) -> &mut Pin<Box<dyn Future<Output = WaitOutcome> + Send>> {
        if matches!(self.wait, FollowerWait::Fresh(_)) {
            let placeholder = FollowerWait::Pinned(Box::pin(std::future::pending()));
            if let FollowerWait::Fresh(follower) = std::mem::replace(&mut self.wait, placeholder) {
                self.wait = FollowerWait::Pinned(Box::pin(follower.wait()));
            }
        }
        match &mut self.wait {
            FollowerWait::Pinned(fut) => fut,
            FollowerWait::Fresh(_) => unreachable!("FollowerWait::Fresh converted above"),
        }
    }
}

/// Awaits `pending` concurrently and drains every follower that becomes ready
/// on the waking poll, avoiding head-of-line stalls between sibling followers
/// and waking immediately on `cancel`.
async fn poll_ready_followers(
    pending: &mut Vec<PendingFollower>,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<(usize, BodyScan, u8, WaitOutcome)>> {
    if pending.len() == 1 {
        let item = pending.remove(0);
        let outcome = match item.wait {
            FollowerWait::Fresh(follower) => await_with_cancel(follower.wait(), cancel).await?,
            FollowerWait::Pinned(fut) => await_with_cancel(fut, cancel).await?,
        };
        return Ok(vec![(item.idx, item.scan, item.abandoned_retries, outcome)]);
    }

    for item in pending.iter_mut() {
        item.ensure_pinned();
    }
    let ready_slots = await_with_cancel(
        std::future::poll_fn(|cx| {
            let mut ready = Vec::new();
            for (pos, item) in pending.iter_mut().enumerate() {
                if let Poll::Ready(outcome) = item.ensure_pinned().as_mut().poll(cx) {
                    ready.push((pos, outcome));
                }
            }
            if ready.is_empty() {
                Poll::Pending
            } else {
                Poll::Ready(ready)
            }
        }),
        cancel,
    )
    .await?;

    let mut drained = Vec::with_capacity(ready_slots.len());
    for (pos, outcome) in ready_slots.into_iter().rev() {
        let item = pending.remove(pos);
        drained.push((item.idx, item.scan, item.abandoned_retries, outcome));
    }
    drained.reverse();
    Ok(drained)
}

#[cfg(test)]
thread_local! {
    /// Test observation of [`BodyWave`] groups on this thread: the most
    /// decoded bytes (catch-ups at their projection) a group held after any
    /// round, and entering any lockstep round.
    static WAVE_PEAKS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Returns and resets this thread's [`BodyWave`] peaks: the most decoded bytes
/// a group held after any round, and entering any lockstep round.
#[cfg(test)]
pub(crate) fn take_wave_peaks() -> (usize, usize) {
    WAVE_PEAKS.with(std::cell::Cell::take)
}

/// The cache misses of one search body-prefetch wave, loaded in request-order
/// groups whose actual decoded bytes stay within `cap`.
///
/// A group is the longest request-order prefix of the queued scans whose
/// projected decoded bytes fit `cap`, always at least one scan and at most
/// [`max_round_legs`]. After its speculative first pages are decoded and after
/// every lockstep round, while any of its scans is unfinished, the group is
/// re-checked against actual bytes ([`BodyDecoder::projected_bytes`]; an
/// internal body or catch-up counts its bound from its Header count). Legs past
/// the longest fitting prefix are dropped, freeing their decoded state, and
/// re-queued ahead of the rest, without any speculative page but carrying
/// their per-entry figure, which sizes their next group without re-reading.
///
/// Only a group's first leg is never dropped, and every group completes it, so
/// a dropped leg moves strictly forward in the queue: it is read at most once
/// more than the legs ahead of it in its wave. With entry sizes uniform within
/// each leaf the carried figures are accurate and a leg is re-read at most
/// once; entries that grow along Record ID order can be dropped again.
///
/// Grouping decides only when bodies are read, never which bodies a caller
/// receives or their order, so visiting each group in order observes the same
/// sequence as one uncapped load.
pub(crate) struct BodyWave {
    queue: VecDeque<BodyScan>,
    limits: ScanLimits,
    cap: usize,
}

impl BodyWave {
    /// Queues `scans` in request order, paging under `limits` and holding at
    /// most `cap` decoded bytes per group as described above.
    pub(crate) fn new(scans: Vec<BodyScan>, limits: ScanLimits, cap: usize) -> Self {
        Self {
            queue: scans.into(),
            limits,
            cap,
        }
    }

    /// Whether every queued scan has been returned in a group.
    pub(crate) fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Length of the longest prefix of `projections` whose sum fits the cap,
    /// at least one when any exists.
    fn fitting_prefix(&self, projections: impl IntoIterator<Item = usize>) -> usize {
        let mut total = 0_usize;
        let mut len = 0;
        for bytes in projections {
            // Saturation only makes a sum exceed the cap, which is conservative.
            total = total.saturating_add(bytes);
            if len > 0 && total > self.cap {
                break;
            }
            len += 1;
        }
        len
    }

    fn leg_projection(leg: &GroupLeg<'_>, dimension: usize) -> usize {
        match leg {
            GroupLeg::Scan { decoder, .. } => decoder.projected_bytes(dimension),
            GroupLeg::CatchUp { scan, .. }
            | GroupLeg::Follow { scan, .. }
            | GroupLeg::Resolved { scan, .. } => internal_body_bytes(&scan.header, dimension),
        }
    }

    /// Loads the next group of queued scans and returns its bodies in request
    /// order; empty once every scan was returned.
    ///
    /// Every body is validated against its snapshot Header before any is
    /// returned, then batch-installed into `cache` when given; callers whose
    /// reads may observe uncommitted writes pass `None` (ADR 0023). Committed
    /// `InternalBody` misses coalesce via drop-safe singleflight when caching
    /// is enabled, completing all owned leader flights before awaiting any
    /// follower so wait-for depth stays at most one. When `cancel` is provided,
    /// follower waits wake promptly on cancellation.
    pub(crate) async fn next_group<R: LogicalReader>(
        &mut self,
        reader: &mut R,
        manifest: &IndexManifest,
        cache: Option<&PartitionCache>,
        cancel: Option<&CancellationToken>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<Vec<Arc<CachedBody>>> {
        let dimension = manifest.config().dimension();
        let sf_cache = cache.filter(|c| c.capacity_bytes() > 0);
        let take = self
            .fitting_prefix(
                self.queue
                    .iter()
                    .map(|scan| scan.projected_bytes(dimension)),
            )
            .min(max_round_legs(self.cap));
        let mut group = Vec::with_capacity(take);
        for scan in self.queue.drain(..take) {
            group.push(classify_leg(
                scan,
                manifest,
                sf_cache,
                self.limits,
                self.cap,
                check,
            )?);
        }

        let (mut results, initial_followers) = self
            .run_group_pass(
                reader, manifest, cache, sf_cache, group, self.cap, true, check,
            )
            .await?;
        let mut followers: Vec<PendingFollower> = initial_followers
            .into_iter()
            .map(|(idx, scan, follower)| PendingFollower::new(idx, scan, 0, follower))
            .collect();

        while !followers.is_empty() {
            check()?;
            let ready = poll_ready_followers(&mut followers, cancel).await?;
            check()?;

            let mut retry: Vec<(usize, BodyScan, u8, bool)> = Vec::new();
            for (idx, scan, abandoned_retries, outcome) in ready {
                match outcome {
                    WaitOutcome::Ready(body) if body.matches_internal_header(scan.header) => {
                        results[idx] = Some(body);
                    }
                    WaitOutcome::Ready(_) | WaitOutcome::Failed => {
                        retry.push((idx, scan, abandoned_retries, false));
                    }
                    WaitOutcome::Abandoned => {
                        let next_retries = abandoned_retries.saturating_add(1);
                        let use_sf = abandoned_retries < MAX_ABANDONED_COALESCED_RETRIES;
                        retry.push((idx, scan, next_retries, use_sf));
                    }
                }
            }

            if !retry.is_empty() {
                let retry_meta: Vec<(usize, u8)> = retry
                    .iter()
                    .map(|(idx, _, retries, _)| (*idx, *retries))
                    .collect();
                let pinned_bytes: usize = results
                    .iter()
                    .flatten()
                    .map(|b| usize::try_from(b.bytes()).unwrap_or(usize::MAX))
                    .fold(0, usize::saturating_add);
                let pass_cap = self.cap.saturating_sub(pinned_bytes);
                let mut retry_group = Vec::with_capacity(retry.len());
                for (_, scan, _, use_sf) in retry {
                    let leg_sf = if use_sf { sf_cache } else { None };
                    retry_group.push(classify_leg(
                        scan,
                        manifest,
                        leg_sf,
                        self.limits,
                        pass_cap,
                        check,
                    )?);
                }
                let (retry_bodies, next_followers) = self
                    .run_group_pass(
                        reader,
                        manifest,
                        cache,
                        sf_cache,
                        retry_group,
                        pass_cap,
                        false,
                        check,
                    )
                    .await?;
                for ((orig_idx, _), body) in retry_meta.iter().copied().zip(retry_bodies) {
                    if body.is_some() {
                        results[orig_idx] = body;
                    }
                }
                for (local_idx, scan, follower) in next_followers {
                    let (orig_idx, retry_count) = retry_meta[local_idx];
                    followers.push(PendingFollower::new(orig_idx, scan, retry_count, follower));
                }
            }
        }

        results
            .into_iter()
            .map(|body| body.ok_or_else(|| Error::new(ErrorKind::Backend)))
            .collect()
    }

    /// Executes all `Scan` and `CatchUp` legs in `group`, validates and
    /// installs them into `cache`, and completes every owned singleflight
    /// leader guard before returning `(resolved_slots, followers)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "single wave pass binds reader, manifest, optional cache/singleflight, legs, byte cap, requeue policy, and control check"
    )]
    async fn run_group_pass<'a, R: LogicalReader>(
        &mut self,
        reader: &mut R,
        manifest: &IndexManifest,
        cache: Option<&PartitionCache>,
        sf_cache: Option<&'a PartitionCache>,
        mut group: Vec<GroupLeg<'a>>,
        pass_cap: usize,
        allow_requeue: bool,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<(
        Vec<Option<Arc<CachedBody>>>,
        Vec<(usize, BodyScan, FlightFollower)>,
    )> {
        let dimension = manifest.config().dimension();
        publish_finished_internal_scans(&mut group, cache)?;
        loop {
            #[cfg(test)]
            self.record_peak(&group, dimension, |peaks, held| peaks.0 = peaks.0.max(held));
            if !group.iter().any(GroupLeg::is_unfinished) {
                break;
            }
            if allow_requeue {
                let keep = self
                    .fitting_prefix(group.iter().map(|leg| Self::leg_projection(leg, dimension)));
                for leg in group.drain(keep..).rev() {
                    self.queue.push_front(leg.into_scan());
                }
                if !group.iter().any(GroupLeg::is_unfinished) {
                    break;
                }
            }
            #[cfg(test)]
            self.record_peak(&group, dimension, |peaks, held| peaks.1 = peaks.1.max(held));
            self.scan_round(reader, manifest, &mut group, pass_cap, check)
                .await?;
            publish_finished_internal_scans(&mut group, cache)?;
        }

        // If speculative/1-page Scan legs finished alongside pending internal
        // CatchUp/Follow legs and actual decoded bytes now exceed `self.cap`,
        // requeue from the first pending internal leg past `cap` before
        // running CatchUp or awaiting Follow.
        if allow_requeue
            && let Some(first_pending) = group.iter().position(GroupLeg::is_pending_internal)
        {
            let keep =
                self.fitting_prefix(group.iter().map(|leg| Self::leg_projection(leg, dimension)));
            let drain_from = keep.max(first_pending);
            if drain_from < group.len() {
                for leg in group.drain(drain_from..).rev() {
                    self.queue.push_front(leg.into_scan());
                }
            }
        }

        // Claim singleflight for remaining `CatchUp` legs right before issuing
        // `catch_up_bodies` so sibling multi-page scans never block catch-up
        // followers.
        let mut catch_ups: Vec<CatchUp> = Vec::new();
        let mut catch_up_leaders: Vec<Option<FlightLeader<'a>>> = Vec::new();
        let mut catch_up_group_slots: Vec<usize> = Vec::new();
        let mut resolved_from_catch_up: Vec<(usize, Arc<CachedBody>)> = Vec::new();
        let mut followers: Vec<(usize, BodyScan, FlightFollower)> = Vec::new();

        for (idx, leg) in group.iter_mut().enumerate() {
            let GroupLeg::CatchUp {
                scan,
                cached,
                coalesce,
            } = leg
            else {
                continue;
            };
            let leader = if *coalesce && let Some(sf) = sf_cache {
                let allow_lead =
                    can_lead_internal_catch_up(&scan.header, cached.epoch(), dimension, pass_cap);
                match sf.claim_internal(scan.key, scan.header, allow_lead) {
                    InternalFlightClaim::Resolved(body) => {
                        resolved_from_catch_up.push((idx, body));
                        continue;
                    }
                    InternalFlightClaim::Follower(follower) => {
                        let follow_scan = BodyScan {
                            key: scan.key,
                            header: scan.header,
                            range: scan.range.clone(),
                            stale: Some(Arc::clone(cached)),
                            prefetched_page: None,
                            entry_bytes: None,
                        };
                        followers.push((idx, follow_scan, follower));
                        continue;
                    }
                    InternalFlightClaim::Leader(leader) => Some(leader),
                    InternalFlightClaim::Private => None,
                }
            } else {
                None
            };
            catch_ups.push(CatchUp {
                tree_id: scan.key.tree_id(),
                partition: scan.key.partition(),
                header: scan.header,
                cached: Arc::clone(cached),
            });
            catch_up_leaders.push(leader);
            catch_up_group_slots.push(idx);
        }

        let caught_up = if catch_ups.is_empty() {
            Vec::new()
        } else {
            match catch_up_bodies(reader, manifest, &catch_ups, pass_cap, check).await {
                Ok(bodies) => bodies,
                Err((culprit, err)) => {
                    if let Some(k) = culprit {
                        fail_leader_if_corrupt(catch_up_leaders[k].take(), &err);
                    }
                    return Err(err);
                }
            }
        };
        drop(catch_ups);

        let mut results: Vec<Option<Arc<CachedBody>>> = vec![None; group.len()];
        let mut installs: Vec<(CacheKey, Arc<CachedBody>)> = if cache.is_some() {
            Vec::with_capacity(group.len())
        } else {
            Vec::new()
        };
        let mut leaders_to_complete: Vec<(FlightLeader<'a>, Arc<CachedBody>)> = Vec::new();

        for (idx, body) in resolved_from_catch_up {
            results[idx] = Some(body);
        }
        for ((idx, body), leader) in catch_up_group_slots
            .into_iter()
            .zip(caught_up)
            .zip(catch_up_leaders)
        {
            if cache.is_some() {
                let GroupLeg::CatchUp { scan, .. } = &group[idx] else {
                    return Err(Error::new(ErrorKind::Backend));
                };
                installs.push((scan.key, Arc::clone(&body)));
            }
            if let Some(leader) = leader {
                leaders_to_complete.push((leader, Arc::clone(&body)));
            }
            results[idx] = Some(body);
        }

        for (idx, leg) in group.into_iter().enumerate() {
            match leg {
                GroupLeg::Scan { decoder, leader } => match decoder.finish() {
                    Ok((key, body)) => {
                        if cache.is_some() {
                            installs.push((key, Arc::clone(&body)));
                        }
                        if let Some(leader) = leader {
                            leaders_to_complete.push((leader, Arc::clone(&body)));
                        }
                        results[idx] = Some(body);
                    }
                    Err(err) => {
                        if let Some(cache) = cache
                            && !installs.is_empty()
                        {
                            cache.install_batch(installs);
                        }
                        for (done_leader, done_body) in leaders_to_complete {
                            done_leader.complete(done_body);
                        }
                        fail_leader_if_corrupt(leader, &err);
                        return Err(err);
                    }
                },
                GroupLeg::CatchUp { .. } => {}
                GroupLeg::Follow { scan, follower } => {
                    followers.push((idx, scan, follower));
                }
                GroupLeg::Resolved { body, .. } => {
                    results[idx] = Some(body);
                }
            }
        }

        // Publish into PartitionCache before removing active flights so any new
        // arrival that misses the flight map observes the cached entry.
        if let Some(cache) = cache
            && !installs.is_empty()
        {
            cache.install_batch(installs);
        }
        for (leader, body) in leaders_to_complete {
            leader.complete(body);
        }
        Ok((results, followers))
    }

    /// Issues one `batch_scan_raw_validated` round over the unfinished scans of
    /// `group`, each paging its [`leg_scan_limits`] share of `pass_cap`.
    ///
    /// Real async I/O yields naturally on `Poll::Pending`, so a cooperative
    /// yield is inserted only when a round resolves synchronously on ready-only
    /// storage and leaves pages to read.
    async fn scan_round<R: LogicalReader>(
        &self,
        reader: &mut R,
        manifest: &IndexManifest,
        group: &mut [GroupLeg<'_>],
        pass_cap: usize,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let active_indices: Vec<usize> = group
            .iter()
            .enumerate()
            .filter_map(|(idx, leg)| match leg {
                GroupLeg::Scan { decoder, .. } if !decoder.done => Some(idx),
                _ => None,
            })
            .collect();
        if active_indices.is_empty() {
            return Ok(());
        }
        check()?;
        let legs: Vec<_> = active_indices
            .iter()
            .filter_map(|&idx| match &group[idx] {
                GroupLeg::Scan { decoder, .. } => Some((&decoder.range, decoder.cursor.as_ref())),
                _ => None,
            })
            .collect();
        let limits = leg_scan_limits(self.limits, pass_cap, legs.len());
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&legs, limits)).await;
        drop(legs);
        let pages = match pages {
            Ok(pages) => pages,
            Err(err) => {
                // Only signal `Failed` when a single active leg is proven corrupt;
                // transport/snapshot/multi-leg errors drop leaders cleanly as `Abandoned`.
                if active_indices.len() == 1
                    && let GroupLeg::Scan { leader, .. } = &mut group[active_indices[0]]
                {
                    fail_leader_if_corrupt(leader.take(), &err);
                }
                return Err(err);
            }
        };
        if pages.len() != active_indices.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut any_remaining = false;
        for (idx, (items, next_cursor)) in active_indices.into_iter().zip(pages) {
            any_remaining |= next_cursor.is_some();
            if let GroupLeg::Scan { decoder, leader } = &mut group[idx]
                && let Err(err) = decoder.push_page(items, next_cursor, manifest)
            {
                fail_leader_if_corrupt(leader.take(), &err);
                return Err(err);
            }
        }
        if resolved_immediately && any_remaining {
            tokio::task::yield_now().await;
            check()?;
        }
        Ok(())
    }

    /// Folds the decoded bytes `group` holds (catch-ups at their projection)
    /// into this thread's [`WAVE_PEAKS`].
    #[cfg(test)]
    fn record_peak(
        &self,
        group: &[GroupLeg<'_>],
        dimension: usize,
        fold: impl FnOnce(&mut (usize, usize), usize),
    ) {
        let held = group
            .iter()
            .map(|leg| match leg {
                GroupLeg::Scan { decoder, .. } => decoder.footprint().held,
                GroupLeg::CatchUp { scan, .. }
                | GroupLeg::Follow { scan, .. }
                | GroupLeg::Resolved { scan, .. } => internal_body_bytes(&scan.header, dimension),
            })
            .sum();
        WAVE_PEAKS.with(|cell| {
            let mut peaks = cell.get();
            fold(&mut peaks, held);
            cell.set(peaks);
        });
    }
}

/// Net-added children folded from a contiguous `ChildDelta` window, carrying
/// inline routing projections when present or `None` for key-only entries.
type FoldedAdded = BTreeMap<PartitionKey, Option<PartitionCentroid>>;

/// Net membership change folded from one contiguous `ChildDelta` epoch window.
///
/// Owns the replay rules for internal `ChildDelta` catch-up:
/// epochs are folded contiguously from the window start through its end,
/// Partition Keys are never reused (a key is added at most once, removed at
/// most once, and never re-added or re-removed after cancelling inside the
/// window), and a key added then removed inside the window cancels out. Inline
/// added projections survive folding so net-added children carrying inline
/// centroids need no follow-up `ChildEntry` `batch_get`, while buffered inline
/// centroid bytes are bounded fail-closed against corrupt storage. Every
/// violation is `Corruption`.
struct ChildDeltaFold {
    next_epoch: u64,
    end_epoch: u64,
    added: FoldedAdded,
    removed: BTreeSet<PartitionKey>,
    cancelled: BTreeSet<PartitionKey>,
    per_centroid_bytes: usize,
    inline_bytes: usize,
    max_inline_bytes: usize,
}

impl ChildDeltaFold {
    /// Starts a fold over `ChildDelta(from_epoch..=end_epoch)` with a fail-closed
    /// ceiling `max_inline_bytes` on retained inline centroid memory.
    const fn new(
        from_epoch: u64,
        end_epoch: u64,
        dimension: usize,
        max_inline_bytes: usize,
    ) -> Self {
        Self {
            next_epoch: from_epoch,
            end_epoch,
            added: BTreeMap::new(),
            removed: BTreeSet::new(),
            cancelled: BTreeSet::new(),
            per_centroid_bytes: dimension.saturating_add(16),
            inline_bytes: 0,
            max_inline_bytes,
        }
    }

    /// Folds the delta committed at `epoch`, which must be the next epoch of
    /// the window.
    fn push(&mut self, epoch: u64, delta: ChildDelta) -> Result<()> {
        if epoch != self.next_epoch || epoch > self.end_epoch {
            return Err(Error::new(ErrorKind::Corruption));
        }
        self.next_epoch = epoch
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let crate::storage::values::ChildDeltaParts {
            added,
            added_centroids,
            removed,
        } = delta.into_parts();
        match added_centroids {
            Some(centroids) => {
                for (child, centroid) in added.into_iter().zip(centroids) {
                    if self.removed.contains(&child)
                        || self.cancelled.contains(&child)
                        || self.added.contains_key(&child)
                    {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    self.inline_bytes = self.inline_bytes.saturating_add(self.per_centroid_bytes);
                    if self.inline_bytes > self.max_inline_bytes {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    self.added.insert(child, Some(centroid));
                }
            }
            None => {
                for child in added {
                    if self.removed.contains(&child)
                        || self.cancelled.contains(&child)
                        || self.added.insert(child, None).is_some()
                    {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                }
            }
        }
        for child in removed {
            if self.cancelled.contains(&child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            if let Some(prev) = self.added.remove(&child) {
                if prev.is_some() {
                    self.inline_bytes = self.inline_bytes.saturating_sub(self.per_centroid_bytes);
                }
                self.cancelled.insert(child);
            } else if !self.removed.insert(child) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        Ok(())
    }

    /// Verifies every epoch through the window end was folded and returns the
    /// disjoint `(net_added, net_removed)` sets.
    fn finish(self) -> Result<(FoldedAdded, BTreeSet<PartitionKey>)> {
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
/// `ChildDelta` epoch window together with inline or point-fetched added
/// `ChildEntry` projections.
struct ReplayedDelta {
    net_removed: Vec<PartitionKey>,
    fetched_added: InternalBody,
}

/// Advances every stale cached body in `items` to its snapshot Header in one
/// batched `ChildDelta` wave, returning the advanced bodies in request order
/// or `(culprit_item_index, error)` when a specific item fails validation.
///
/// Callers own cache installation, which differs between search waves and
/// maintenance loads.
async fn catch_up_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp],
    cap: usize,
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> std::result::Result<Vec<Arc<CachedBody>>, (Option<usize>, Error)> {
    let deltas = fetch_child_deltas_batch(reader, manifest, items, cap, check).await?;
    items
        .iter()
        .zip(deltas)
        .enumerate()
        .map(|(idx, (item, delta))| {
            apply_cached_internal_delta(&item.cached, &delta, item.header)
                .map_err(|err| (Some(idx), err))
        })
        .collect()
}

/// Scans `ChildDelta(cached_epoch + 1 ..= snap_epoch)` across `items` in
/// lockstep raw scan waves bounded by `cap`, folds each window with
/// [`ChildDeltaFold`], reuses inline added projections directly, and fetches
/// only key-only net-added `ChildEntry`s in bounded batched point reads.
async fn fetch_child_deltas_batch<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp],
    cap: usize,
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> std::result::Result<Vec<ReplayedDelta>, (Option<usize>, Error)> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let page_limits = child_delta_page_limits();

    struct DeltaLeg {
        range: LogicalRange,
        prefix: Vec<u8>,
        cursor: Option<LogicalScanCursor>,
        fold: ChildDeltaFold,
    }

    let mut legs = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let cached_epoch = item.cached.epoch();
        let snap_epoch = item.header.cache_epoch();
        if cached_epoch >= snap_epoch || snap_epoch - cached_epoch > CHILD_DELTA_WINDOW {
            return Err((Some(idx), Error::new(ErrorKind::Corruption)));
        }
        let from_epoch = cached_epoch + 1;
        let max_inline_bytes = internal_body_bytes(&item.header, dim)
            .saturating_mul(2)
            .saturating_add(CHILD_DELTA_INLINE_MAX_BYTES.saturating_mul(2));
        let range = LogicalRange::child_deltas_window(
            manifest,
            item.tree_id,
            item.partition,
            from_epoch,
            snap_epoch,
        )
        .map_err(|err| (Some(idx), err))?;
        legs.push(DeltaLeg {
            range,
            prefix: keys::child_delta_prefix(index, item.tree_id, item.partition),
            cursor: None,
            fold: ChildDeltaFold::new(from_epoch, snap_epoch, dim, max_inline_bytes),
        });
    }

    let mut active: Vec<usize> = (0..legs.len()).collect();
    let mut next_active = Vec::new();
    while !active.is_empty() {
        check().map_err(|err| (None, err))?;
        let scan_legs: Vec<_> = active
            .iter()
            .map(|&idx| (&legs[idx].range, legs[idx].cursor.as_ref()))
            .collect();
        let limits = leg_scan_limits(page_limits, cap, active.len());
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw_validated(&scan_legs, limits)).await;
        let pages = pages.map_err(|err| {
            let culprit = (active.len() == 1).then_some(active[0]);
            (culprit, err)
        })?;
        if pages.len() != active.len() {
            return Err((None, Error::new(ErrorKind::Backend)));
        }
        next_active.clear();
        for (&idx, (page, next_cursor)) in active.iter().zip(pages) {
            let leg = &mut legs[idx];
            for (raw_key, raw_value) in page {
                let epoch = keys::parse_raw_child_delta_key(&leg.prefix, &raw_key)
                    .map_err(|err| (Some(idx), err))?;
                let delta =
                    ChildDelta::decode_raw(&raw_value, manifest).map_err(|err| (Some(idx), err))?;
                leg.fold
                    .push(epoch, delta)
                    .map_err(|err| (Some(idx), err))?;
            }
            leg.cursor = next_cursor;
            if leg.cursor.is_some() {
                next_active.push(idx);
            }
        }
        std::mem::swap(&mut active, &mut next_active);
        if resolved_immediately && !active.is_empty() {
            crate::search::cooperate(check)
                .await
                .map_err(|err| (None, err))?;
        }
    }

    // Collect only key-only net-added ChildEntry keys that still need point reads;
    // inline deltas skip `batch_get` completely (1 RTT catch-up).
    let mut net_added_maps = Vec::with_capacity(legs.len());
    let mut net_removed = Vec::with_capacity(legs.len());
    let mut flat_keys: Vec<(usize, PartitionKey, LogicalKey)> = Vec::new();
    for (idx, leg) in legs.into_iter().enumerate() {
        let (added, removed) = leg.fold.finish().map_err(|err| (Some(idx), err))?;
        for (&child, inline) in &added {
            if inline.is_none() {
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
        }
        net_added_maps.push(added);
        net_removed.push(removed.into_iter().collect::<Vec<_>>());
    }

    const FETCH_CHUNK: usize = 256;
    for chunk in flat_keys.chunks(FETCH_CHUNK) {
        check().map_err(|err| (None, err))?;
        let keys: Vec<LogicalKey> = chunk.iter().map(|(_, _, k)| k.clone()).collect();
        let values = reader.batch_get(keys).await.map_err(|err| (None, err))?;
        if values.len() != chunk.len() {
            return Err((None, Error::new(ErrorKind::Backend)));
        }
        for ((idx, child, _), value) in chunk.iter().zip(values) {
            let entry = expect_child_entry(value)
                .map_err(|err| (Some(*idx), err))?
                .ok_or_else(|| (Some(*idx), Error::new(ErrorKind::Corruption)))?;
            let model = entry.into_model();
            if model.dimension() != dim {
                return Err((Some(*idx), Error::new(ErrorKind::Corruption)));
            }
            net_added_maps[*idx].insert(*child, Some(model));
        }
    }

    let mut replayed = Vec::with_capacity(net_added_maps.len());
    for (idx, (added_map, net_removed)) in net_added_maps.into_iter().zip(net_removed).enumerate() {
        let mut builder =
            AddedChildren::new(added_map.len(), dim).map_err(|err| (Some(idx), err))?;
        for (child, model) in added_map {
            let model = model.ok_or_else(|| (Some(idx), Error::new(ErrorKind::Corruption)))?;
            if model.dimension() != dim {
                return Err((Some(idx), Error::new(ErrorKind::Corruption)));
            }
            builder.push(child, model.code().code_ref(), model.dispersion());
        }
        replayed.push(ReplayedDelta {
            net_removed,
            fetched_added: builder.finish(dim),
        });
    }
    Ok(replayed)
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

/// Loads the bodies of exact-epoch cache misses in request order as one
/// uncapped [`BodyWave`] group: every scan pages full `limits` pages, and every
/// body is validated against its snapshot Header before any is returned or
/// batch-installed into `cache` (when given; callers whose reads may observe
/// uncommitted writes pass `None`, ADR 0023).
pub(crate) async fn load_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    cancel: Option<&CancellationToken>,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    let mut wave = BodyWave::new(scans, limits, usize::MAX);
    let mut bodies = Vec::new();
    while !wave.is_empty() {
        bodies.extend(
            wave.next_group(reader, manifest, cache, cancel, check)
                .await?,
        );
    }
    Ok(bodies)
}

/// Resolves the current bodies of internal partitions `bodies` of one tree in
/// request order: exact cache hits are reused and the rest load through
/// [`load_bodies_lockstep`] under `limits`, installing into `cache` when given.
///
/// Every returned body matches its Header's level, `cache_epoch`, entry count,
/// and `child_digest`; a leaf Header is `Corruption`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal body resolver binds reader, manifest, tree id, headers, optional cache, scan limits, cancellation token, and cooperative check"
)]
async fn resolve_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    cancel: Option<&CancellationToken>,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<CachedBody>>> {
    if bodies.iter().any(|(_, header)| header.level() <= 1) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    let index = manifest.logical_index_id();
    let cached = match cache {
        Some(cache) => cache.lookup_batch(bodies.len(), |i| {
            let (partition, header) = bodies[i];
            (
                CacheKey::new(index, tree_id, partition, BodyKind::Internal),
                header.cache_epoch(),
            )
        }),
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
    let mut loaded = load_bodies_lockstep(reader, manifest, scans, cache, limits, cancel, check)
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
    reason = "shared single-partition internal body loader with cache catch-up, scan limits, and cancellation"
)]
pub(crate) async fn load_internal_body<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    cancel: Option<&CancellationToken>,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Arc<InternalBody>> {
    let bodies = [(partition, header)];
    resolve_internal_bodies(
        reader, manifest, tree_id, &bodies, cache, limits, cancel, check,
    )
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
    reason = "wave reader binds logical reader, manifest, tree id, body headers, optional cache, scan limits, cancellation token, control check, and visitor callback"
)]
pub(crate) async fn visit_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    cancel: Option<&CancellationToken>,
    check: &(impl Fn() -> Result<()> + Sync),
    visit: &mut impl FnMut(usize, PartitionKey, CodeRef<'_>) -> Result<()>,
) -> Result<()> {
    let resolved = resolve_internal_bodies(
        reader, manifest, tree_id, bodies, cache, limits, cancel, check,
    )
    .await?;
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
