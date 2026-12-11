//! Runtime-owned admission for asynchronous partition-local graph builds.
//!
//! [`GraphMaintenance`] bounds concurrent off-transaction HNSW builds to the
//! configured maintenance worker count, enforces `routing_working_bytes`,
//! deduplicates concurrent local builds of the same partition via an O(1)
//! in-flight set (`RebuildGuard`), and retains semaphore permits until
//! detached blocking CPU work exits. Monotonic `header.graph_epoch` fencing
//! in storage remains the cross-runtime write authority.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use tokio::sync::Semaphore;

use super::{CancellationToken, check_control, compute::controlled_compute};
use crate::api::{
    Error, ErrorKind, LogicalIndexId, OperationOptions, PartitionKey, Result, RuntimeConfig,
};
use crate::storage::keys::TreeKey;

/// Bounds concurrent native graph builds and retains admission until CPU exit,
/// including when cancellation drops the awaiting maintenance future.
pub struct GraphMaintenance {
    /// Partition Cache for explicit test-support maintenance. Runtime
    /// maintenance steps use the Runtime's own cache, so the Runtime's owner
    /// holds an empty placeholder that nothing reads.
    #[cfg(any(test, feature = "test-support"))]
    cache: Arc<crate::search::cache::PartitionCache>,
    working_bytes: usize,
    slots: Arc<Semaphore>,
    cancellation: CancellationToken,
    in_flight: Arc<Mutex<HashSet<BodyKey>>>,
}

/// Process-local graph build identity; storage `graph_epoch` fencing remains authoritative.
#[derive(Clone, Hash, PartialEq, Eq)]
struct BodyKey(LogicalIndexId, TreeKey, PartitionKey);

/// RAII dedup guard held through off-transaction graph build and commit.
///
/// Callers move this guard through [`GraphMaintenance::prepare`] so that even
/// when the awaiting future is cancelled or aborted mid-build, the partition
/// remains marked in-flight until the detached blocking CPU task exits.
pub(crate) struct RebuildGuard {
    in_flight: Arc<Mutex<HashSet<BodyKey>>>,
    key: BodyKey,
}

impl Drop for RebuildGuard {
    fn drop(&mut self) {
        let mut in_flight = self
            .in_flight
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        in_flight.remove(&self.key);
    }
}

impl GraphMaintenance {
    /// Creates the admission owner for one Runtime's automatic maintenance.
    pub(crate) fn for_runtime(config: &RuntimeConfig, cancellation: CancellationToken) -> Self {
        Self {
            #[cfg(any(test, feature = "test-support"))]
            cache: Arc::new(crate::search::cache::PartitionCache::new(0)),
            working_bytes: config.routing_working_bytes(),
            slots: Arc::new(Semaphore::new(config.maintenance_workers().max(1))),
            cancellation,
            in_flight: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Creates one reusable admission owner with its own Partition Cache for
    /// explicit maintenance. With automatic workers disabled, explicit calls
    /// still have one preparation slot.
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(config: &RuntimeConfig, cancellation: CancellationToken) -> Self {
        Self {
            cache: Arc::new(crate::search::cache::PartitionCache::new(
                config.partition_cache_bytes(),
            )),
            ..Self::for_runtime(config, cancellation)
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn cache(&self) -> &crate::search::cache::PartitionCache {
        &self.cache
    }

    /// Returns the maintenance cancellation token bound to this executor.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) const fn cancellation(&self) -> &CancellationToken {
        &self.cancellation
    }

    /// Checks cancellation before starting a new phase of graph maintenance.
    pub(crate) fn check_cancelled(&self) -> Result<()> {
        if self.cancellation.is_cancelled() {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        Ok(())
    }

    /// Claims process-local single-partition build ownership if no other local
    /// task is currently building `(index, tree, partition)`.
    ///
    /// Returns `Ok(None)` when another local build for the same partition is
    /// already active so duplicate CPU work is skipped cleanly.
    pub(crate) fn try_begin_rebuild(
        &self,
        index: LogicalIndexId,
        tree: &TreeKey,
        partition: PartitionKey,
    ) -> Result<Option<RebuildGuard>> {
        self.check_cancelled()?;
        let key = BodyKey(index, tree.clone(), partition);
        let mut in_flight = self
            .in_flight
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !in_flight.insert(key.clone()) {
            return Ok(None);
        }
        Ok(Some(RebuildGuard {
            in_flight: Arc::clone(&self.in_flight),
            key,
        }))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn working_bytes(&self) -> usize {
        self.working_bytes
    }

    pub(crate) async fn prepare<T: Send + 'static>(
        &self,
        work: impl FnOnce(usize, &dyn Fn() -> Result<()>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let permit = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(Error::new(ErrorKind::Cancelled)),
            permit = Arc::clone(&self.slots).acquire_owned() => {
                permit.map_err(|_| Error::new(ErrorKind::Cancelled))?
            }
        };
        let working_bytes = self.working_bytes;
        let options = OperationOptions::default().with_cancellation(self.cancellation.clone());
        controlled_compute(options, permit, move |options| {
            work(working_bytes, &|| check_control(options))
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn local_rebuild_dedup_claims_single_partition_and_releases_on_drop() {
        let config = RuntimeConfig::default();
        let owner = GraphMaintenance::new(&config, CancellationToken::new());
        let index = LogicalIndexId::new(1).unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let one = PartitionKey::new(1).unwrap();
        let two = PartitionKey::new(2).unwrap();

        let first = owner
            .try_begin_rebuild(index, &tree, one)
            .unwrap()
            .expect("first claim succeeds");
        assert!(
            owner
                .try_begin_rebuild(index, &tree, one)
                .unwrap()
                .is_none(),
            "duplicate local claim on same partition dedups cleanly"
        );
        let _other = owner
            .try_begin_rebuild(index, &tree, two)
            .unwrap()
            .expect("independent partition succeeds");
        let _other_index = owner
            .try_begin_rebuild(LogicalIndexId::new(2).unwrap(), &tree, one)
            .unwrap()
            .expect("independent index succeeds");

        drop(first);
        let _reclaimed = owner
            .try_begin_rebuild(index, &tree, one)
            .unwrap()
            .expect("claim succeeds after drop");
    }

    #[test]
    fn cancelled_owner_rejects_new_claims_and_set_stays_bounded() {
        let config = RuntimeConfig::default();
        let cancellation = CancellationToken::new();
        let owner = GraphMaintenance::new(&config, cancellation.clone());
        let index = LogicalIndexId::new(1).unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();

        for ordinal in 1..100 {
            let guard = owner
                .try_begin_rebuild(index, &tree, PartitionKey::new(ordinal).unwrap())
                .unwrap()
                .expect("claim");
            assert_eq!(owner.in_flight.lock().unwrap().len(), 1);
            drop(guard);
            assert_eq!(owner.in_flight.lock().unwrap().len(), 0);
        }

        cancellation.cancel();
        assert!(matches!(
            owner.try_begin_rebuild(index, &tree, PartitionKey::new(1).unwrap()),
            Err(error) if error.kind() == ErrorKind::Cancelled
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_waiter_retains_native_admission_and_dedup_until_cpu_exit() {
        let config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
        let executor = Arc::new(GraphMaintenance::new(&config, CancellationToken::new()));
        let index = LogicalIndexId::new(1).unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let partition = PartitionKey::new(1).unwrap();
        let guard = executor
            .try_begin_rebuild(index, &tree, partition)
            .unwrap()
            .expect("claim");
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let first = tokio::spawn({
            let executor = Arc::clone(&executor);
            async move {
                executor
                    .prepare(move |_, check| {
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        check()?;
                        Ok(guard)
                    })
                    .await
            }
        });
        entered_rx.await.unwrap();
        first.abort();
        assert!(matches!(first.await, Err(error) if error.is_cancelled()));
        assert_eq!(executor.slots.available_permits(), 0);
        assert!(
            executor
                .try_begin_rebuild(index, &tree, partition)
                .unwrap()
                .is_none(),
            "dedup guard stays held until detached blocking CPU task exits"
        );
        release_tx.send(()).unwrap();
        // Acquiring the only permit proves the detached native task has exited.
        executor.prepare(|_, check| check()).await.unwrap();
        assert_eq!(executor.slots.available_permits(), 1);
        assert!(
            executor
                .try_begin_rebuild(index, &tree, partition)
                .unwrap()
                .is_some()
        );
    }
}
