//! Drop-safe per-`(index, tree_id, partition, epoch)` singleflight for
//! committed `InternalBody` loads.
//!
//! Coalesces concurrent cold, delta-expired, and `ChildDelta` catch-up misses
//! for the exact same internal partition and snapshot epoch so one leader scans
//! storage (or replays `ChildDelta`) while concurrent readers await the shared
//! `Arc<CachedBody>`.
//!
//! Safety and isolation invariants:
//! - Never applied to `Leaf` scans, disabled caches (`capacity_bytes == 0`),
//!   or uncommitted write-transaction reads (`cache == None`, ADR 0023).
//! - Drop-safe: [`FlightLeader`] removes its map entry and broadcasts
//!   [`WaitOutcome::Abandoned`] on drop, so cancelling or timing out a leader
//!   never stalls or poisons waiting followers; one waking follower claims
//!   leadership and the rest re-coalesce behind it.
//! - Fail-closed and error-isolated: corruption and storage errors are never
//!   cached or cross-propagated to other snapshots. [`FlightLeader::fail`]
//!   broadcasts [`WaitOutcome::Failed`] so followers fall back directly to
//!   their own readers, and every follower validates a shared body against its
//!   own snapshot Header (`matches_internal_header`) before using it.
//! - Deadlock-free: callers complete and release every owned [`FlightLeader`]
//!   before awaiting any [`FlightFollower`], bounding wait-for depth to one.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use crate::api::{LogicalIndexId, PartitionKey, TreeId};

use super::internal::CachedBody;
use super::store::CacheKey;

/// Identity of one in-flight committed `InternalBody` load.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct FlightKey {
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    epoch: u64,
}

impl FlightKey {
    /// Creates the singleflight key for one internal body load at `epoch`.
    #[inline]
    pub(super) const fn new(key: CacheKey, epoch: u64) -> Self {
        Self {
            index: key.index(),
            tree_id: key.tree_id(),
            partition: key.partition(),
            epoch,
        }
    }
}

/// Terminal state broadcast to followers awaiting one active flight.
#[derive(Clone)]
enum FlightState {
    /// Leader is still loading and validating the body.
    Pending,
    /// Leader completed and validated the committed body.
    Ready(Arc<CachedBody>),
    /// Leader was dropped, cancelled, or re-queued before completing.
    Abandoned,
    /// Leader hit a non-cancellation storage or corruption error.
    Failed,
}

struct ActiveFlight {
    tx: watch::Sender<FlightState>,
}

/// Outcome observed by a [`FlightFollower`] when its leader finishes.
pub(super) enum WaitOutcome {
    /// Leader published a validated `InternalBody`; the caller must still check
    /// `matches_internal_header` against its own snapshot Header.
    Ready(Arc<CachedBody>),
    /// Leader dropped or was cancelled before finishing; callers should
    /// re-claim so one follower takes over leadership.
    Abandoned,
    /// Leader hit a storage or corruption error; callers should fall back
    /// directly to their own reader without propagating the leader's error.
    Failed,
}

/// Result of claiming one [`FlightKey`] on [`InternalSingleflight`].
pub(super) enum Claim<'a> {
    /// This caller owns loading `key` and must complete, fail, or drop the guard.
    Leader(FlightLeader<'a>),
    /// Another caller is already loading `key`.
    Follower(FlightFollower),
}

/// Per-`PartitionCache` registry of active `InternalBody` loads.
///
/// The mutex is held only for O(1) map operations and never across `.await`.
pub(super) struct InternalSingleflight {
    active: Mutex<HashMap<FlightKey, Arc<ActiveFlight>>>,
}

impl InternalSingleflight {
    /// Creates an empty singleflight registry.
    pub(super) fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::new()),
        }
    }

    /// Claims leadership of `key` or subscribes as a follower if another task
    /// is already loading the exact same `(index, tree_id, partition, epoch)`.
    pub(super) fn claim(&self, key: FlightKey) -> Claim<'_> {
        let mut active = self.active.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(flight) = active.get(&key) {
            return Claim::Follower(FlightFollower {
                rx: flight.tx.subscribe(),
            });
        }
        let (tx, _rx) = watch::channel(FlightState::Pending);
        let flight = Arc::new(ActiveFlight { tx });
        active.insert(key, Arc::clone(&flight));
        Claim::Leader(FlightLeader {
            flights: self,
            key,
            flight,
            finished: false,
        })
    }

    fn remove_if_current(&self, key: FlightKey, flight: &Arc<ActiveFlight>) {
        let mut active = self.active.lock().unwrap_or_else(|p| p.into_inner());
        if active
            .get(&key)
            .is_some_and(|current| Arc::ptr_eq(current, flight))
        {
            active.remove(&key);
        }
    }

    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.active.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

/// Drop-safe RAII leadership guard for one active `InternalBody` load.
pub(super) struct FlightLeader<'a> {
    flights: &'a InternalSingleflight,
    key: FlightKey,
    flight: Arc<ActiveFlight>,
    finished: bool,
}

impl FlightLeader<'_> {
    /// Removes the active entry and publishes `body` to every waiting follower.
    ///
    /// Callers should install `body` into `PartitionCache` before calling this
    /// so any subsequent reader that misses the flight map observes the cached
    /// entry immediately.
    pub(super) fn complete(mut self, body: Arc<CachedBody>) {
        self.finished = true;
        self.flights.remove_if_current(self.key, &self.flight);
        self.flight.tx.send_replace(FlightState::Ready(body));
    }

    /// Removes the active entry and signals followers to fall back directly to
    /// their own readers.
    pub(super) fn fail(mut self) {
        self.finished = true;
        self.flights.remove_if_current(self.key, &self.flight);
        self.flight.tx.send_replace(FlightState::Failed);
    }
}

impl Drop for FlightLeader<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.flights.remove_if_current(self.key, &self.flight);
            self.flight.tx.send_replace(FlightState::Abandoned);
        }
    }
}

/// Follower handle subscribed to an in-flight `InternalBody` load.
pub(super) struct FlightFollower {
    rx: watch::Receiver<FlightState>,
}

impl FlightFollower {
    /// Awaits the leader's terminal outcome.
    ///
    /// Dropping this future cancels the wait immediately without affecting the
    /// leader or sibling followers.
    pub(super) async fn wait(mut self) -> WaitOutcome {
        match self
            .rx
            .wait_for(|state| !matches!(state, FlightState::Pending))
            .await
        {
            Ok(state) => match &*state {
                FlightState::Ready(body) => WaitOutcome::Ready(Arc::clone(body)),
                FlightState::Abandoned => WaitOutcome::Abandoned,
                FlightState::Failed => WaitOutcome::Failed,
                FlightState::Pending => unreachable!("wait_for excludes Pending"),
            },
            Err(_) => WaitOutcome::Abandoned,
        }
    }
}
