//! Drop-safe per-`(index, tree_id, partition, epoch)` singleflight for
//! committed `InternalBody` loads.
//!
//! Coalesces concurrent cold, delta-expired, and `ChildDelta` catch-up misses
//! for the exact same internal partition and snapshot epoch so one leader loads
//! from storage while concurrent readers await the shared `(u32, Arc<InternalBody>)`.
//!
//! Safety and isolation invariants:
//! - Never applied to `Leaf` scans, disabled caches (`capacity_bytes == 0`),
//!   or uncommitted write-transaction reads (`cache == None`, ADR 0010).
//! - Drop-safe and error-isolated: dropping [`FlightLeader`] removes its map
//!   entry and closes its watch channel without publishing a body, waking
//!   waiting followers with `None` so one healthy follower takes over (bounded
//!   by caller retry limit) and errors or corrupt bodies are never cached or
//!   cross-propagated.
//! - Deadlock-free: callers complete and release every owned [`FlightLeader`]
//!   before awaiting any [`FlightFollower`], bounding wait-for depth to one.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use crate::api::{LogicalIndexId, PartitionKey, TreeId};

use super::internal::InternalBody;

/// Shared `(level, Arc<InternalBody>)` published by one internal singleflight.
pub(super) type FlightValue = (u32, Arc<InternalBody>);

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
    pub(super) const fn new(
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        epoch: u64,
    ) -> Self {
        Self {
            index,
            tree_id,
            partition,
            epoch,
        }
    }
}

/// Result of claiming one [`FlightKey`] on [`InternalSingleflight`].
pub(super) enum Claim<'a> {
    /// This caller owns loading `key` and must complete or drop the guard.
    Leader(FlightLeader<'a>),
    /// Another caller is already loading `key`.
    Follower(FlightFollower),
}

/// Per-`PartitionCache` registry of active `InternalBody` loads.
///
/// The mutex is held only for O(1) map operations and never across `.await`.
pub(super) struct InternalSingleflight {
    active: Mutex<HashMap<FlightKey, watch::Sender<Option<FlightValue>>>>,
}

impl InternalSingleflight {
    /// Creates an empty singleflight registry.
    pub(super) fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::new()),
        }
    }

    /// Subscribes to an already-active load of `key`, or returns `None` without
    /// registering leadership.
    pub(super) fn follow(&self, key: FlightKey) -> Option<FlightFollower> {
        let active = self.active.lock().unwrap_or_else(|p| p.into_inner());
        active
            .get(&key)
            .map(|tx| FlightFollower { rx: tx.subscribe() })
    }

    /// Claims leadership of `key` or subscribes as a follower if another task
    /// is already loading the exact same `(index, tree_id, partition, epoch)`.
    pub(super) fn claim(&self, key: FlightKey) -> Claim<'_> {
        let mut active = self.active.lock().unwrap_or_else(|p| p.into_inner());
        match active.entry(key) {
            Entry::Occupied(entry) => Claim::Follower(FlightFollower {
                rx: entry.get().subscribe(),
            }),
            Entry::Vacant(entry) => {
                let (tx, _rx) = watch::channel(None);
                entry.insert(tx);
                Claim::Leader(FlightLeader {
                    flights: self,
                    key,
                    finished: false,
                })
            }
        }
    }

    fn remove(&self, key: &FlightKey) -> Option<watch::Sender<Option<FlightValue>>> {
        self.active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(key)
    }

    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.active.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    #[cfg(test)]
    pub(super) fn follower_count(&self, key: FlightKey) -> usize {
        self.active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .map_or(0, watch::Sender::receiver_count)
    }
}

/// Drop-safe RAII leadership guard for one active `InternalBody` load.
///
/// Holds exclusive ownership of `flights.active[key]` until [`Self::complete`]
/// or [`Drop`] removes it.
pub(super) struct FlightLeader<'a> {
    flights: &'a InternalSingleflight,
    key: FlightKey,
    finished: bool,
}

impl FlightLeader<'_> {
    /// Removes the active entry and publishes `body` to any waiting followers.
    ///
    /// Callers should install `body` into `PartitionCache` before calling this
    /// so any subsequent reader that misses the flight map observes the cached
    /// entry immediately.
    pub(super) fn complete(mut self, value: FlightValue) {
        self.finished = true;
        if let Some(tx) = self.flights.remove(&self.key)
            && tx.receiver_count() > 0
        {
            tx.send_replace(Some(value));
        }
    }
}

impl Drop for FlightLeader<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Dropping `tx` while the watch holds `None` closes the channel and
            // wakes every follower with `None`.
            drop(self.flights.remove(&self.key));
        }
    }
}

/// Follower handle subscribed to an in-flight `InternalBody` load.
pub(super) struct FlightFollower {
    rx: watch::Receiver<Option<FlightValue>>,
}

impl FlightFollower {
    /// Awaits the leader's validated `(level, Arc<InternalBody>)`, or returns
    /// `None` if the leader dropped, was cancelled, or failed before publishing.
    pub(super) async fn wait(mut self) -> Option<FlightValue> {
        self.rx
            .wait_for(Option::is_some)
            .await
            .ok()
            .and_then(|state| state.clone())
    }
}
