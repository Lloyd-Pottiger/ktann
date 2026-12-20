//! Lockstep KV body scanning and `ChildDelta` catch-up for cache misses and
//! maintenance internal-body reads.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::search::rabitq::{CentroidFormat, CodeRef};
use crate::storage::backend::ScanLimits;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, KeyRange, MAX_RECORD_ID_BYTES};
use crate::storage::values::{
    CHILD_DELTA_INLINE_MAX_BYTES, CHILD_DELTA_WINDOW, ChildDelta, ChildEntry, IndexManifest,
    PartitionCentroid, PartitionHeader, child_code_digest,
};
use crate::storage::{LogicalReader, RawScanPage};

use super::flight::{FlightFollower, FlightLeader};
use super::internal::{
    CachedInternal, InternalBody, InternalBodyBuilder, SoaBuffers, internal_matches_header,
    validate_internal_body,
};
use super::leaf::{LeafBody, LeafBodyBuilder, estimated_leaf_body_bytes};
use super::store::{InternalFlightClaim, PartitionCache};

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
/// Wave groups size up front from each partition's snapshot Header count
/// (`InternalBody::checked_bytes` for internals; `estimated_leaf_body_bytes`
/// for leaves), keeping each round's raw pages within `2 * cap`
/// ([`leg_scan_limits`]) and retaining a lightweight raw-byte OOM safety valve
/// inside [`BodyDecoder`] for extreme variable-length string explosions.
pub(crate) const BODY_PREFETCH_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Least page byte limit of one lockstep leg, so that even a tiny wave cap
/// pages many Leaf Entries per round instead of one.
pub(crate) const MIN_LEG_PAGE_BYTES: usize = 64 * 1024;

/// Most legs one lockstep round or speculative batch of a wave capped at `cap`
/// starts, `max(1, 2 * cap / MIN_LEG_PAGE_BYTES)`, so their
/// [`MIN_LEG_PAGE_BYTES`] floors together stay within `2 * cap`.
pub(crate) fn max_round_legs(cap: usize) -> usize {
    (cap.saturating_mul(2) / MIN_LEG_PAGE_BYTES).max(1)
}

/// Page limits for each of `legs` scans issued together in one lockstep round
/// of a wave capped at `cap`: an even share of `2 * cap`, at least
/// [`MIN_LEG_PAGE_BYTES`], and at most `page.byte_limit`, so an uncapped wave
/// (`usize::MAX`) keeps full `page` limits.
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

/// Maximum coalesced singleflight passes (initial load + one takeover after a
/// dropped leader) before falling back directly to the caller's own reader.
const MAX_COALESCED_PASSES: u8 = 2;

const fn child_delta_page_limits() -> ScanLimits {
    ScanLimits {
        item_limit: CHILD_DELTA_WINDOW as usize + 1,
        byte_limit: CHILD_DELTA_SCAN_BYTES,
    }
}

/// One validated decoded partition body returned by [`BodyWave`] (no outer
/// `Arc` wrapper).
pub(crate) enum LoadedBody {
    /// Validated compact Structure-of-Arrays Leaf Partition body.
    Leaf(Arc<LeafBody>),
    /// Validated contiguous Structure-of-Arrays Internal Partition body and
    /// its tree level.
    Internal { level: u32, body: Arc<InternalBody> },
}

impl LoadedBody {
    /// Returns the validated [`InternalBody`] matching `header` and `dimension`.
    pub(crate) fn internal_body(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<&InternalBody> {
        match self {
            Self::Internal { level, body } => {
                validate_internal_body(*level, body, header, dimension)
            }
            Self::Leaf(_) => Err(Error::new(ErrorKind::Corruption)),
        }
    }

    /// Returns the validated `Arc<InternalBody>` matching `header` and `dimension`.
    pub(crate) fn internal_body_arc(
        &self,
        header: PartitionHeader,
        dimension: usize,
    ) -> Result<Arc<InternalBody>> {
        match self {
            Self::Internal { level, body } => {
                validate_internal_body(*level, body, header, dimension)?;
                Ok(Arc::clone(body))
            }
            Self::Leaf(_) => Err(Error::new(ErrorKind::Corruption)),
        }
    }

    /// Returns whether this loaded body is an internal body matching `header`'s
    /// live membership (`level`, `entry_count`, `child_digest`).
    #[cfg(test)]
    pub(crate) fn matches_internal_header(&self, header: PartitionHeader) -> bool {
        match self {
            Self::Internal { level, body } => internal_matches_header(*level, body, header),
            Self::Leaf(_) => false,
        }
    }
}

/// The snapshot authority for a body read.
pub(crate) struct BodyRequest<'a> {
    pub(crate) tree_id: TreeId,
    pub(crate) partition: PartitionKey,
    pub(crate) header: &'a PartitionHeader,
}

/// Load descriptor for one exact-epoch cache miss: partition identity, snapshot
/// Header, raw body range, and any older cached internal body to catch up.
///
/// The body kind follows the Header level: level one reads a leaf body, higher
/// levels read Child Entries.
pub(crate) struct BodyScan {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
    range: KeyRange,
    /// An older cached internal body that can catch up to `header` through
    /// its `ChildDelta` window instead of a full scan.
    stale: Option<CachedInternal>,
    prefetched_page: Option<RawScanPage>,
    /// Raw bytes per entry measured by an earlier OOM-safety-valve discard in
    /// the same [`BodyWave`], sizing this scan's next group without re-reading.
    carried_entry_bytes: Option<usize>,
}

impl BodyScan {
    /// Builds a load descriptor without re-probing `PartitionCache`.
    ///
    /// `stale` is the caller's probed older cached internal body, if any; it is
    /// kept only when it can catch up to `request.header` through `ChildDelta`.
    pub(crate) fn new(
        manifest: &IndexManifest,
        request: &BodyRequest<'_>,
        stale: Option<CachedInternal>,
    ) -> Result<Self> {
        let header = *request.header;
        let is_leaf = header.level() == 1;
        let index = manifest.logical_index_id();
        let range = if is_leaf {
            keys::leaf_body_range(index, request.tree_id, request.partition)
        } else {
            keys::child_entry_range(index, request.tree_id, request.partition)
        };
        Ok(Self {
            index,
            tree_id: request.tree_id,
            partition: request.partition,
            header,
            range,
            stale: stale.filter(|cached| !is_leaf && cached.can_catch_up(header)),
            prefetched_page: None,
            carried_entry_bytes: None,
        })
    }

    /// Attaches a speculatively prefetched first raw scan page read alongside
    /// metadata in RTT 1.
    pub(crate) fn with_prefetched_page(mut self, page: Option<RawScanPage>) -> Self {
        self.prefetched_page = page;
        self
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.header.level() == 1
    }

    /// Upfront byte estimate of this body before reading: an internal body's
    /// exact count bound ([`internal_body_bytes`]), or a leaf's upfront schema
    /// estimate ([`estimated_leaf_body_bytes`]) raised to any carried per-entry
    /// measurement from an earlier string-heavy discard.
    fn projected_bytes(&self, manifest: &IndexManifest) -> usize {
        if !self.is_leaf() {
            return internal_body_bytes(&self.header, manifest.config().dimension());
        }
        let count = self.header.entry_count() as usize;
        let base = estimated_leaf_body_bytes(manifest, count);
        self.carried_entry_bytes
            .map_or(base, |bytes| base.max(bytes.saturating_mul(count)))
    }
}

/// Upper bound on the decoded bytes of the internal body `header` describes,
/// from its child count (exact but for worst-case dispersion storage). A
/// corrupt huge count only makes its leg load alone.
fn internal_body_bytes(header: &PartitionHeader, dimension: usize) -> usize {
    InternalBody::checked_bytes(header.entry_count() as usize, dimension, header.level())
        .unwrap_or(usize::MAX)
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
        Some((&entry, id))
            if entry == subkind + 1 && !id.is_empty() && id.len() <= MAX_RECORD_ID_BYTES =>
        {
            Ok(id)
        }
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Typed incremental body accumulator owned by [`BodyDecoder`].
enum DecoderBody {
    Leaf(LeafBodyBuilder),
    Internal(InternalBodyBuilder),
}

/// Incremental raw-scan decoder of one body scan with a lightweight raw-byte
/// OOM safety valve (`raw_bytes_decoded`) for variable-length string explosions.
struct BodyDecoder {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    header: PartitionHeader,
    range: KeyRange,
    cursor: Option<Bytes>,
    done: bool,
    raw_bytes_decoded: usize,
    carried_entry_bytes: Option<usize>,
    body: DecoderBody,
}

impl BodyDecoder {
    /// Starts decoding `scan`, first decoding its speculative page if any.
    fn new(mut scan: BodyScan, manifest: &IndexManifest) -> Result<Self> {
        let prefetched = scan.prefetched_page.take();
        let body = if scan.is_leaf() {
            DecoderBody::Leaf(LeafBodyBuilder::new(manifest))
        } else {
            DecoderBody::Internal(InternalBodyBuilder::new(
                manifest.config().dimension(),
                scan.header.level(),
            ))
        };
        let mut decoder = Self {
            index: scan.index,
            tree_id: scan.tree_id,
            partition: scan.partition,
            header: scan.header,
            range: scan.range,
            cursor: None,
            done: false,
            raw_bytes_decoded: 0,
            carried_entry_bytes: scan.carried_entry_bytes,
            body,
        };
        if let Some((items, next_cursor)) = prefetched {
            decoder.push_page(items, next_cursor, manifest)?;
        }
        Ok(decoder)
    }

    fn decoded(&self) -> usize {
        match &self.body {
            DecoderBody::Leaf(builder) => builder.len(),
            DecoderBody::Internal(builder) => builder.len(),
        }
    }

    fn entry_figure(&self) -> Option<usize> {
        let decoded = self.decoded();
        let measured = (decoded > 0).then(|| self.raw_bytes_decoded.div_ceil(decoded));
        measured.max(self.carried_entry_bytes)
    }

    /// Projected total bytes for the OOM safety valve: upfront schema estimate
    /// raised to the raw-byte linear projection when variable-length strings
    /// exceed the 64 B/column default.
    fn estimated_bytes(&self, manifest: &IndexManifest) -> usize {
        let projected = match &self.body {
            DecoderBody::Internal(_) => {
                internal_body_bytes(&self.header, manifest.config().dimension())
            }
            DecoderBody::Leaf(builder) => {
                let expected = self.header.entry_count() as usize;
                let base = estimated_leaf_body_bytes(manifest, expected);
                let remaining = expected.saturating_sub(builder.len());
                let raw_proj = self.entry_figure().map_or(0, |per_entry| {
                    self.raw_bytes_decoded
                        .saturating_add(per_entry.saturating_mul(remaining))
                });
                base.max(raw_proj)
            }
        };
        projected.max(self.raw_bytes_decoded)
    }

    /// Discards decoded state and returns the scan to re-read from its start,
    /// carrying the measured raw bytes per entry.
    fn into_scan(self) -> BodyScan {
        BodyScan {
            carried_entry_bytes: self.entry_figure(),
            index: self.index,
            tree_id: self.tree_id,
            partition: self.partition,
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
        next_cursor: Option<Bytes>,
        manifest: &IndexManifest,
    ) -> Result<()> {
        self.done = next_cursor.is_none();
        self.cursor = next_cursor;
        let page_raw = items.iter().fold(0_usize, |acc, (k, v)| {
            acc.saturating_add(k.len()).saturating_add(v.len())
        });
        self.raw_bytes_decoded = self.raw_bytes_decoded.saturating_add(page_raw);
        let expected_count = self.header.entry_count() as usize;
        match &mut self.body {
            DecoderBody::Leaf(builder) => {
                builder.push_raw_page(self.range.start(), manifest, expected_count, items)
            }
            DecoderBody::Internal(builder) => {
                builder.push_raw_page(self.range.start(), manifest, expected_count, items)
            }
        }
    }

    /// Validates the exact entry count (and an internal body's `child_digest`)
    /// against the snapshot Header and freezes the body.
    fn finish(self) -> Result<(LogicalIndexId, TreeId, PartitionKey, u64, LoadedBody)> {
        let expected = self.header.entry_count() as usize;
        let epoch = self.header.cache_epoch();
        let loaded = match self.body {
            DecoderBody::Leaf(builder) => {
                if builder.len() != expected {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                LoadedBody::Leaf(Arc::new(builder.finish()?))
            }
            DecoderBody::Internal(builder) => LoadedBody::Internal {
                level: self.header.level(),
                body: Arc::new(builder.finish(expected, self.header.child_digest())?),
            },
        };
        Ok((self.index, self.tree_id, self.partition, epoch, loaded))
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

/// One leg of an active [`BodyWave`] group.
enum GroupLeg {
    /// Cold or delta-expired scan advancing in lockstep pages.
    Scan(BodyDecoder),
    /// Stale cached internal body advancing via one `ChildDelta` window scan.
    CatchUp {
        scan: BodyScan,
        cached: CachedInternal,
    },
    /// Internal miss following a concurrent singleflight leader.
    Follow {
        scan: BodyScan,
        follower: FlightFollower,
    },
    /// Internal miss resolved from cache while claiming singleflight.
    Resolved {
        scan: BodyScan,
        level: u32,
        body: Arc<InternalBody>,
    },
}

impl GroupLeg {
    fn is_unfinished(&self) -> bool {
        matches!(self, Self::Scan(decoder) if !decoder.done)
    }

    fn estimated_bytes(&self, manifest: &IndexManifest) -> usize {
        match self {
            Self::Scan(decoder) => decoder.estimated_bytes(manifest),
            Self::CatchUp { scan, .. }
            | Self::Follow { scan, .. }
            | Self::Resolved { scan, .. } => {
                internal_body_bytes(&scan.header, manifest.config().dimension())
            }
        }
    }

    #[cfg(test)]
    fn held_bytes(&self, manifest: &IndexManifest) -> usize {
        match self {
            Self::Scan(decoder) => decoder.raw_bytes_decoded,
            Self::CatchUp { scan, .. } | Self::Resolved { scan, .. } => {
                internal_body_bytes(&scan.header, manifest.config().dimension())
            }
            Self::Follow { .. } => 0,
        }
    }

    fn into_scan(self) -> BodyScan {
        match self {
            Self::Scan(decoder) => decoder.into_scan(),
            Self::CatchUp { mut scan, cached } => {
                scan.stale = Some(cached);
                scan
            }
            Self::Follow { scan, .. } | Self::Resolved { scan, .. } => scan,
        }
    }
}

/// One planned leg of a [`BodyWave`] group, pairing its output slot, execution
/// state, and optional singleflight leader guard so dropping a re-queued leg
/// automatically releases its flight.
struct PlannedLeg<'c> {
    slot: usize,
    leg: GroupLeg,
    leader: Option<FlightLeader<'c>>,
}

/// Returns whether a caller paging with `(limits, cap)` may lead a cold
/// internal scan without stalling concurrent full-speed search readers.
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

/// Plans one `BodyScan` into a [`PlannedLeg`] bound to output position `slot`.
fn plan_leg<'c>(
    slot: usize,
    mut scan: BodyScan,
    manifest: &IndexManifest,
    sf_cache: Option<&'c PartitionCache>,
    limits: ScanLimits,
    cap: usize,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<PlannedLeg<'c>> {
    let dimension = manifest.config().dimension();
    let leader = if !scan.is_leaf()
        && let Some(sf) = sf_cache
    {
        let allow_lead =
            scan.stale.is_some() || can_lead_internal_scan(&scan.header, dimension, limits, cap);
        match sf.claim_internal(
            scan.index,
            scan.tree_id,
            scan.partition,
            scan.header,
            allow_lead,
        ) {
            InternalFlightClaim::Resolved((level, body)) => {
                return Ok(PlannedLeg {
                    slot,
                    leg: GroupLeg::Resolved { scan, level, body },
                    leader: None,
                });
            }
            InternalFlightClaim::Follower(follower) => {
                return Ok(PlannedLeg {
                    slot,
                    leg: GroupLeg::Follow { scan, follower },
                    leader: None,
                });
            }
            InternalFlightClaim::Leader(leader) => Some(leader),
            InternalFlightClaim::Private => None,
        }
    } else {
        None
    };
    let leg = match scan.stale.take() {
        Some(cached) => GroupLeg::CatchUp { scan, cached },
        None => {
            if scan.prefetched_page.is_some() {
                check()?;
            }
            GroupLeg::Scan(BodyDecoder::new(scan, manifest)?)
        }
    };
    Ok(PlannedLeg { slot, leg, leader })
}

#[cfg(test)]
thread_local! {
    /// Test observation of [`BodyWave`] groups on this thread: the most
    /// accumulated raw/projected bytes a group held after any round, and
    /// entering any lockstep round.
    static WAVE_PEAKS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Returns and resets this thread's [`BodyWave`] peaks: the most bytes a group
/// held after any round, and entering any lockstep round.
#[cfg(test)]
pub(crate) fn take_wave_peaks() -> (usize, usize) {
    WAVE_PEAKS.with(std::cell::Cell::take)
}

/// The cache misses of one search body-prefetch wave, loaded in request-order
/// groups sized up front within `cap` (with a raw-byte OOM safety valve for
/// extreme variable-length string leaves).
///
/// Committed `InternalBody` misses coalesce per `(index, tree_id, partition,
/// epoch)` via drop-safe singleflight when caching is enabled, completing and
/// releasing every owned leader before awaiting any follower (wait-for depth
/// `<= 1`). `Leaf` scans never singleflight.
pub(crate) struct BodyWave {
    queue: VecDeque<BodyScan>,
    limits: ScanLimits,
    cap: usize,
}

impl BodyWave {
    /// Queues `scans` in request order, paging under `limits` and grouping
    /// upfront within `cap`.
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
            total = total.saturating_add(bytes);
            if len > 0 && total > self.cap {
                break;
            }
            len += 1;
        }
        len
    }

    /// Loads the next group of queued scans and returns its bodies in request
    /// order; empty once every scan was returned.
    pub(crate) async fn next_group<R: LogicalReader>(
        &mut self,
        reader: &mut R,
        manifest: &IndexManifest,
        cache: Option<&PartitionCache>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<Vec<LoadedBody>> {
        let take = self
            .fitting_prefix(self.queue.iter().map(|scan| scan.projected_bytes(manifest)))
            .min(max_round_legs(self.cap));
        if take == 0 {
            return Ok(Vec::new());
        }
        let sf_cache = cache.filter(|c| c.capacity_bytes() > 0);
        let mut legs = Vec::with_capacity(take);
        for (slot, scan) in self.queue.drain(..take).enumerate() {
            legs.push(plan_leg(
                slot,
                scan,
                manifest,
                sf_cache,
                self.limits,
                self.cap,
                check,
            )?);
        }

        self.run_scans(reader, manifest, &mut legs, true, check)
            .await?;

        let mut bodies = Vec::with_capacity(legs.len());
        bodies.resize_with(legs.len(), || None);
        let followers = self
            .finish_and_publish(reader, manifest, cache, legs, &mut bodies, check)
            .await?;
        if !followers.is_empty() {
            self.resolve_followers(reader, manifest, cache, &mut bodies, followers, check)
                .await?;
        }
        bodies
            .into_iter()
            .map(|body| body.ok_or_else(|| Error::new(ErrorKind::Backend)))
            .collect()
    }

    /// Advances every unfinished [`GroupLeg::Scan`] in lockstep rounds. When
    /// `requeue` is `true`, triggers the OOM safety valve if unfinished legs
    /// project past `self.cap` (e.g., extreme `MAX_STRING_BYTES` leaves).
    async fn run_scans<R: LogicalReader>(
        &mut self,
        reader: &mut R,
        manifest: &IndexManifest,
        legs: &mut Vec<PlannedLeg<'_>>,
        requeue: bool,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        loop {
            #[cfg(test)]
            self.record_peak(legs, manifest, |peaks, held| peaks.0 = peaks.0.max(held));
            if !legs.iter().any(|p| p.leg.is_unfinished()) {
                return Ok(());
            }
            if requeue {
                let keep =
                    self.fitting_prefix(legs.iter().map(|p| p.leg.estimated_bytes(manifest)));
                for planned in legs.drain(keep..).rev() {
                    self.queue.push_front(planned.leg.into_scan());
                }
                if !legs.iter().any(|p| p.leg.is_unfinished()) {
                    return Ok(());
                }
            }
            #[cfg(test)]
            self.record_peak(legs, manifest, |peaks, held| peaks.1 = peaks.1.max(held));
            self.scan_round(reader, manifest, legs, check).await?;
        }
    }

    /// Runs `ChildDelta` catch-ups for `legs`, finishes every owned `Scan` and
    /// `CatchUp`, installs validated bodies into typed `cache` tiers, completes
    /// every owned [`FlightLeader`], and returns any `Follow` legs.
    async fn finish_and_publish<R: LogicalReader>(
        &self,
        reader: &mut R,
        manifest: &IndexManifest,
        cache: Option<&PartitionCache>,
        legs: Vec<PlannedLeg<'_>>,
        bodies: &mut [Option<LoadedBody>],
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<Vec<(usize, BodyScan, FlightFollower)>> {
        let catch_ups: Vec<CatchUp> = legs
            .iter()
            .filter_map(|p| match &p.leg {
                GroupLeg::CatchUp { scan, cached } => Some(CatchUp {
                    tree_id: scan.tree_id,
                    partition: scan.partition,
                    header: scan.header,
                    cached: cached.clone(),
                }),
                GroupLeg::Scan(_) | GroupLeg::Follow { .. } | GroupLeg::Resolved { .. } => None,
            })
            .collect();
        let mut caught_up = if catch_ups.is_empty() {
            Vec::new()
        } else {
            catch_up_bodies(reader, manifest, &catch_ups, self.cap, check).await?
        }
        .into_iter();
        drop(catch_ups);

        let mut leaf_installs = Vec::new();
        let mut internal_installs = Vec::new();
        let mut completed_leaders = Vec::new();
        let mut followers = Vec::new();
        for PlannedLeg { slot, leg, leader } in legs {
            match leg {
                GroupLeg::Scan(_) | GroupLeg::CatchUp { .. } => {
                    let (index, tree_id, partition, epoch, loaded) = match leg {
                        GroupLeg::Scan(decoder) => decoder.finish()?,
                        GroupLeg::CatchUp { scan, .. } => {
                            let body = caught_up
                                .next()
                                .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                            (
                                scan.index,
                                scan.tree_id,
                                scan.partition,
                                scan.header.cache_epoch(),
                                LoadedBody::Internal {
                                    level: scan.header.level(),
                                    body,
                                },
                            )
                        }
                        _ => unreachable!(
                            "outer match only enters this arm for GroupLeg::Scan or GroupLeg::CatchUp"
                        ),
                    };
                    match &loaded {
                        LoadedBody::Leaf(leaf) => {
                            if cache.is_some() {
                                leaf_installs.push((
                                    index,
                                    tree_id,
                                    partition,
                                    epoch,
                                    Arc::clone(leaf),
                                ));
                            }
                        }
                        LoadedBody::Internal { level, body } => {
                            if cache.is_some() {
                                internal_installs.push((
                                    index,
                                    tree_id,
                                    partition,
                                    epoch,
                                    *level,
                                    Arc::clone(body),
                                ));
                            }
                            if let Some(leader) = leader {
                                completed_leaders.push((leader, (*level, Arc::clone(body))));
                            }
                        }
                    }
                    bodies[slot] = Some(loaded);
                }
                GroupLeg::Resolved { level, body, .. } => {
                    bodies[slot] = Some(LoadedBody::Internal { level, body });
                }
                GroupLeg::Follow { scan, follower } => {
                    followers.push((slot, scan, follower));
                }
            }
        }
        if let Some(cache) = cache {
            if !leaf_installs.is_empty() {
                cache.install_leaf_batch(leaf_installs);
            }
            if !internal_installs.is_empty() {
                cache.install_internal_batch(internal_installs);
            }
        }
        for (leader, value) in completed_leaders {
            leader.complete(value);
        }
        Ok(followers)
    }

    /// Awaits singleflight followers after all owned leaders are released,
    /// coalescing at most one takeover pass on dropped leaders before falling
    /// back directly to the caller's own reader.
    async fn resolve_followers<R: LogicalReader>(
        &mut self,
        reader: &mut R,
        manifest: &IndexManifest,
        cache: Option<&PartitionCache>,
        bodies: &mut [Option<LoadedBody>],
        mut followers: Vec<(usize, BodyScan, FlightFollower)>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let sf_cache = cache.filter(|c| c.capacity_bytes() > 0);
        let mut pass = 1_u8;
        while !followers.is_empty() {
            let mut retry = Vec::new();
            let mut any_mismatch = false;
            for (slot, scan, follower) in followers {
                check()?;
                match follower.wait().await {
                    Some((level, body)) if internal_matches_header(level, &body, scan.header) => {
                        bodies[slot] = Some(LoadedBody::Internal { level, body });
                    }
                    Some(_) => {
                        any_mismatch = true;
                        retry.push((slot, scan));
                    }
                    None => retry.push((slot, scan)),
                }
                check()?;
            }
            if retry.is_empty() {
                return Ok(());
            }
            if any_mismatch {
                pass = MAX_COALESCED_PASSES;
            }
            let use_sf = pass < MAX_COALESCED_PASSES;
            pass = pass.saturating_add(1);

            let mut legs = Vec::with_capacity(retry.len());
            for (slot, scan) in retry {
                legs.push(plan_leg(
                    slot,
                    scan,
                    manifest,
                    sf_cache.filter(|_| use_sf),
                    self.limits,
                    self.cap,
                    check,
                )?);
            }
            self.run_scans(reader, manifest, &mut legs, false, check)
                .await?;
            followers = self
                .finish_and_publish(reader, manifest, cache, legs, bodies, check)
                .await?;
        }
        Ok(())
    }

    /// Issues one `batch_scan_raw_validated` round over the unfinished scans of
    /// `legs`, each paging its [`leg_scan_limits`] share of the cap.
    async fn scan_round<R: LogicalReader>(
        &self,
        reader: &mut R,
        manifest: &IndexManifest,
        legs: &mut [PlannedLeg<'_>],
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        let mut active: Vec<&mut BodyDecoder> = legs
            .iter_mut()
            .filter_map(|p| match &mut p.leg {
                GroupLeg::Scan(decoder) if !decoder.done => Some(decoder),
                _ => None,
            })
            .collect();
        check()?;
        let ranges: Vec<_> = active
            .iter()
            .map(|decoder| (&decoder.range, decoder.cursor.as_ref()))
            .collect();
        let limits = leg_scan_limits(self.limits, self.cap, ranges.len());
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw(&ranges, limits)).await;
        drop(ranges);
        let pages = pages?;
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        let mut any_remaining = false;
        for (decoder, (items, next_cursor)) in active.iter_mut().zip(pages) {
            any_remaining |= next_cursor.is_some();
            decoder.push_page(items, next_cursor, manifest)?;
        }
        if resolved_immediately && any_remaining {
            crate::search::cooperate(check).await?;
        }
        Ok(())
    }

    /// Folds the bytes `legs` holds into this thread's [`WAVE_PEAKS`].
    #[cfg(test)]
    fn record_peak(
        &self,
        legs: &[PlannedLeg<'_>],
        manifest: &IndexManifest,
        fold: impl FnOnce(&mut (usize, usize), usize),
    ) {
        let held = legs.iter().map(|p| p.leg.held_bytes(manifest)).sum();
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
struct ChildDeltaFold {
    next_epoch: u64,
    end_epoch: u64,
    expected_format: CentroidFormat,
    added: FoldedAdded,
    removed: BTreeSet<PartitionKey>,
    cancelled: BTreeSet<PartitionKey>,
    per_centroid_bytes: usize,
    inline_bytes: usize,
    max_inline_bytes: usize,
}

impl ChildDeltaFold {
    const fn new(
        from_epoch: u64,
        end_epoch: u64,
        dimension: usize,
        level: u32,
        max_inline_bytes: usize,
    ) -> Self {
        let expected_format = CentroidFormat::for_child_level(dimension, level);
        Self {
            next_epoch: from_epoch,
            end_epoch,
            expected_format,
            added: BTreeMap::new(),
            removed: BTreeSet::new(),
            cancelled: BTreeSet::new(),
            per_centroid_bytes: expected_format.code_bytes(dimension).saturating_add(16),
            inline_bytes: 0,
            max_inline_bytes,
        }
    }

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
        let mut centroids = added_centroids.map(IntoIterator::into_iter);
        for child in added {
            let centroid = centroids.as_mut().and_then(Iterator::next);
            if centroid
                .as_ref()
                .is_some_and(|c| c.format() != self.expected_format)
                || self.removed.contains(&child)
                || self.cancelled.contains(&child)
                || self.added.contains_key(&child)
            {
                return Err(Error::new(ErrorKind::Corruption));
            }
            if centroid.is_some() {
                self.inline_bytes = self.inline_bytes.saturating_add(self.per_centroid_bytes);
                if self.inline_bytes > self.max_inline_bytes {
                    return Err(Error::new(ErrorKind::Corruption));
                }
            }
            self.added.insert(child, centroid);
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
    cached: CachedInternal,
}

/// Net strictly-ascending, pairwise-disjoint changes replayed from a contiguous
/// `ChildDelta` epoch window together with inline or point-fetched added
/// `ChildEntry` projections.
struct ReplayedDelta {
    net_removed: Vec<PartitionKey>,
    fetched_added: InternalBody,
}

/// Advances every stale cached internal body in `items` to its snapshot Header
/// in one batched `ChildDelta` wave, returning the advanced `Arc<InternalBody>`s
/// in request order.
async fn catch_up_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    items: &[CatchUp],
    cap: usize,
    check: &(impl Fn() -> Result<()> + Sync + ?Sized),
) -> Result<Vec<Arc<InternalBody>>> {
    let deltas = fetch_child_deltas_batch(reader, manifest, items, cap, check).await?;
    items
        .iter()
        .zip(deltas)
        .map(|(item, delta)| {
            if item.cached.level != item.header.level() {
                return Err(Error::new(ErrorKind::Corruption));
            }
            item.cached.body.apply_delta(
                &delta.net_removed,
                &delta.fetched_added,
                item.header.entry_count() as usize,
                item.header.child_digest(),
            )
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
) -> Result<Vec<ReplayedDelta>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let index = manifest.logical_index_id();
    let dim = manifest.config().dimension();
    let page_limits = child_delta_page_limits();

    struct DeltaLeg {
        range: KeyRange,
        prefix: Vec<u8>,
        cursor: Option<Bytes>,
        fold: ChildDeltaFold,
    }

    let mut legs = Vec::with_capacity(items.len());
    for item in items {
        let cached_epoch = item.cached.epoch;
        let snap_epoch = item.header.cache_epoch();
        if cached_epoch >= snap_epoch || snap_epoch - cached_epoch > CHILD_DELTA_WINDOW {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let from_epoch = cached_epoch + 1;
        let max_inline_bytes = internal_body_bytes(&item.header, dim)
            .saturating_mul(2)
            .saturating_add(CHILD_DELTA_INLINE_MAX_BYTES.saturating_mul(2));
        legs.push(DeltaLeg {
            range: keys::child_delta_epoch_range(
                index,
                item.tree_id,
                item.partition,
                from_epoch,
                snap_epoch,
            )
            .ok_or_else(Error::corruption)?,
            prefix: keys::child_delta_prefix(index, item.tree_id, item.partition),
            cursor: None,
            fold: ChildDeltaFold::new(
                from_epoch,
                snap_epoch,
                dim,
                item.header.level(),
                max_inline_bytes,
            ),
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
        let limits = leg_scan_limits(page_limits, cap, active.len());
        let (pages, resolved_immediately) =
            await_observing_readiness(reader.batch_scan_raw(&scan_legs, limits)).await;
        let pages = pages?;
        if pages.len() != active.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        next_active.clear();
        for (&idx, (page, next_cursor)) in active.iter().zip(pages) {
            let leg = &mut legs[idx];
            for (raw_key, raw_value) in page {
                let epoch = keys::parse_raw_child_delta_key(&leg.prefix, &raw_key)?;
                let delta = ChildDelta::decode(manifest, &raw_value)?;
                leg.fold.push(epoch, delta)?;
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

    let mut net_added_maps = Vec::with_capacity(legs.len());
    let mut net_removed = Vec::with_capacity(legs.len());
    let mut flat_keys: Vec<(usize, PartitionKey, Bytes)> = Vec::new();
    for (idx, leg) in legs.into_iter().enumerate() {
        let (added, removed) = leg.fold.finish()?;
        for (&child, inline) in &added {
            if inline.is_none() {
                flat_keys.push((
                    idx,
                    child,
                    Bytes::from(keys::child_entry_key(
                        index,
                        items[idx].tree_id,
                        items[idx].partition,
                        child,
                    )),
                ));
            }
        }
        net_added_maps.push(added);
        net_removed.push(removed.into_iter().collect::<Vec<_>>());
    }

    const FETCH_CHUNK: usize = 256;
    for chunk in flat_keys.chunks(FETCH_CHUNK) {
        check()?;
        let keys: Vec<Bytes> = chunk.iter().map(|(_, _, k)| k.clone()).collect();
        let values = reader.batch_get_raw(keys).await?;
        if values.len() != chunk.len() {
            return Err(Error::new(ErrorKind::Backend));
        }
        for ((idx, child, _), value) in chunk.iter().zip(values) {
            let raw = value.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let entry = ChildEntry::decode(manifest, &raw)?;
            net_added_maps[*idx].insert(*child, Some(entry.into_model()));
        }
    }

    let mut replayed = Vec::with_capacity(net_added_maps.len());
    for ((item, added_map), net_removed) in items.iter().zip(net_added_maps).zip(net_removed) {
        let expected_format = CentroidFormat::for_child_level(dim, item.header.level());
        let mut builder = AddedChildren::new(added_map.len(), dim, expected_format)?;
        for (child, model) in added_map {
            let model = model.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            if model.dimension() != dim || model.format() != expected_format {
                return Err(Error::new(ErrorKind::Corruption));
            }
            builder.push(child, model.code().code_ref(), model.dispersion())?;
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
    fn new(count: usize, dimension: usize, format: CentroidFormat) -> Result<Self> {
        Ok(Self {
            buffers: SoaBuffers::try_with_capacity(count, dimension, format)?,
            digest: MultisetDigest::ZERO,
        })
    }

    fn push(&mut self, child: PartitionKey, code: CodeRef<'_>, dispersion: f64) -> Result<()> {
        self.buffers.push(child, code, dispersion)?;
        self.digest += child_code_digest(child, code, dispersion);
        Ok(())
    }

    fn finish(self, dimension: usize) -> InternalBody {
        self.buffers.finish(dimension, self.digest.to_be_bytes())
    }
}

/// Loads the bodies of exact-epoch cache misses in request order as one
/// uncapped [`BodyWave`] group: every scan pages full `limits` pages, and every
/// body is validated against its snapshot Header before any is returned or
/// batch-installed into `cache`.
pub(crate) async fn load_bodies_lockstep<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    scans: Vec<BodyScan>,
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<LoadedBody>> {
    let mut wave = BodyWave::new(scans, limits, usize::MAX);
    let mut bodies = Vec::new();
    while !wave.is_empty() {
        bodies.extend(wave.next_group(reader, manifest, cache, check).await?);
    }
    Ok(bodies)
}

/// Resolves the validated contiguous `Arc<InternalBody>` of every internal
/// partition in `bodies` for `tree_id` in request order: exact cache hits are
/// reused and misses load through [`load_bodies_lockstep`] under `limits`,
/// installing into `cache` when given.
pub(crate) async fn load_internal_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
    bodies: &[(PartitionKey, PartitionHeader)],
    cache: Option<&PartitionCache>,
    limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<Vec<Arc<InternalBody>>> {
    if bodies.iter().any(|(_, header)| header.level() <= 1) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let cache = cache.filter(|cache| cache.capacity_bytes() > 0);
    let index = manifest.logical_index_id();
    let cached = match cache {
        Some(cache) => cache.lookup_internal_batch(bodies.len(), |i| {
            let (partition, header) = bodies[i];
            (index, tree_id, partition, header.cache_epoch())
        }),
        None => vec![None; bodies.len()],
    };
    let mut resolved = Vec::with_capacity(bodies.len());
    let mut scans = Vec::new();
    for (&(partition, header), cached) in bodies.iter().zip(cached) {
        match cached {
            Some(hit) if hit.matches_header(header) => resolved.push(Some(hit)),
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
    let mut loaded = load_bodies_lockstep(reader, manifest, scans, cache, limits, check)
        .await?
        .into_iter();
    let dimension = manifest.config().dimension();
    resolved
        .into_iter()
        .zip(bodies)
        .map(|(hit, &(_, header))| match hit {
            Some(cached) => cached.validated_arc(header, dimension),
            None => loaded
                .next()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?
                .internal_body_arc(header, dimension),
        })
        .collect()
}

/// Loads one internal partition's contiguous `Arc<InternalBody>` for
/// maintenance training through [`load_internal_bodies`].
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
    load_internal_bodies(reader, manifest, tree_id, &bodies, cache, limits, check)
        .await?
        .pop()
        .ok_or_else(|| Error::new(ErrorKind::Backend))
}
