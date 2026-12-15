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
//! - Drop-safe: [`FlightLeader`] removes its map entry and closes its watch
//!   channel on drop without sending a value, broadcasting
//!   [`WaitOutcome::Abandoned`] so cancelling, timing out, or hitting a
//!   caller-local transient error transfers leadership cleanly to one waking
//!   follower instead of stalling or stampeding storage.
//! - Fail-closed and error-isolated: corruption and storage errors are never
//!   cached or cross-propagated to other snapshots. [`FlightLeader::fail`]
//!   signals [`WaitOutcome::Failed`] only for a leg proven corrupt so followers
//!   fall back directly to their own readers, and every follower validates a
//!   shared body against its own snapshot Header (`matches_internal_header`)
//!   before using it.
//! - Deadlock-free: callers complete and release every owned [`FlightLeader`]
//!   before awaiting any [`FlightFollower`], bounding wait-for depth to one.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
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

/// Terminal outcome explicitly published by a leader before closing the channel.
///
/// Dropping the sender while the channel still holds `None` closes the channel
/// and translates directly to [`WaitOutcome::Abandoned`] without an extra send.
#[derive(Clone)]
enum Published {
    Ready(Arc<CachedBody>),
    Failed,
}

struct ActiveFlight {
    id: u64,
    tx: watch::Sender<Option<Published>>,
}

struct FlightTable {
    next_id: u64,
    active: HashMap<FlightKey, ActiveFlight>,
}

/// Outcome observed by a [`FlightFollower`] when its leader finishes.
pub(super) enum WaitOutcome {
    /// Leader published a validated `InternalBody`; the caller must still check
    /// `matches_internal_header` against its own snapshot Header.
    Ready(Arc<CachedBody>),
    /// Leader dropped, was cancelled, or hit a caller-local error before
    /// finishing; callers should re-claim (up to a bounded cap) so one follower
    /// takes over leadership.
    Abandoned,
    /// Leader proved this specific leg corrupt; callers should fall back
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
    table: Mutex<FlightTable>,
}

impl InternalSingleflight {
    /// Creates an empty singleflight registry.
    pub(super) fn new() -> Self {
        Self {
            table: Mutex::new(FlightTable {
                next_id: 1,
                active: HashMap::new(),
            }),
        }
    }

    /// Subscribes to an already-active load of `key`, or returns `None` without
    /// registering leadership (used by callers with smaller scan page limits so
    /// they coalesce behind fast leaders without stalling full-speed searches).
    pub(super) fn follow(&self, key: FlightKey) -> Option<FlightFollower> {
        let table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table.active.get(&key).map(|flight| FlightFollower {
            rx: flight.tx.subscribe(),
        })
    }

    /// Claims leadership of `key` or subscribes as a follower if another task
    /// is already loading the exact same `(index, tree_id, partition, epoch)`.
    pub(super) fn claim(&self, key: FlightKey) -> Claim<'_> {
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        let id = table.next_id;
        match table.active.entry(key) {
            Entry::Occupied(entry) => Claim::Follower(FlightFollower {
                rx: entry.get().tx.subscribe(),
            }),
            Entry::Vacant(entry) => {
                let (tx, _rx) = watch::channel(None);
                entry.insert(ActiveFlight { id, tx });
                table.next_id = id.wrapping_add(1);
                Claim::Leader(FlightLeader {
                    flights: self,
                    key,
                    id,
                    finished: false,
                })
            }
        }
    }

    fn take_if_current(&self, key: FlightKey, id: u64) -> Option<watch::Sender<Option<Published>>> {
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        match table.active.entry(key) {
            Entry::Occupied(entry) if entry.get().id == id => Some(entry.remove().tx),
            Entry::Occupied(_) | Entry::Vacant(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .active
            .len()
    }
}

/// Drop-safe RAII leadership guard for one active `InternalBody` load.
pub(super) struct FlightLeader<'a> {
    flights: &'a InternalSingleflight,
    key: FlightKey,
    id: u64,
    finished: bool,
}

impl FlightLeader<'_> {
    /// Removes the active entry and publishes `body` to any waiting followers.
    ///
    /// Callers should install `body` into `PartitionCache` before calling this
    /// so any subsequent reader that misses the flight map observes the cached
    /// entry immediately.
    pub(super) fn complete(mut self, body: Arc<CachedBody>) {
        self.finished = true;
        if let Some(tx) = self.flights.take_if_current(self.key, self.id)
            && tx.receiver_count() > 0
        {
            tx.send_replace(Some(Published::Ready(body)));
        }
    }

    /// Removes the active entry and signals waiting followers to fall back
    /// directly to their own readers.
    pub(super) fn fail(mut self) {
        self.finished = true;
        if let Some(tx) = self.flights.take_if_current(self.key, self.id)
            && tx.receiver_count() > 0
        {
            tx.send_replace(Some(Published::Failed));
        }
    }
}

impl Drop for FlightLeader<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Taking and dropping `tx` while the watch value is still `None`
            // closes the channel, waking every follower with `Abandoned`.
            drop(self.flights.take_if_current(self.key, self.id));
        }
    }
}

/// Follower handle subscribed to an in-flight `InternalBody` load.
pub(super) struct FlightFollower {
    rx: watch::Receiver<Option<Published>>,
}

impl FlightFollower {
    /// Awaits the leader's terminal outcome.
    ///
    /// Dropping this future cancels the wait immediately without affecting the
    /// leader or sibling followers.
    pub(super) async fn wait(mut self) -> WaitOutcome {
        match self.rx.wait_for(Option::is_some).await {
            Ok(state) => match &*state {
                Some(Published::Ready(body)) => WaitOutcome::Ready(Arc::clone(body)),
                Some(Published::Failed) => WaitOutcome::Failed,
                None => WaitOutcome::Abandoned,
            },
            Err(_) => WaitOutcome::Abandoned,
        }
    }
}
