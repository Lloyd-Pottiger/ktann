//! Bounded native blocking-permit pool for RocksDB.
//!
//! A shared Tokio semaphore bounds concurrent in-flight native RocksDB calls
//! that may block on storage IO (snapshot reads and group commits) to
//! `RocksDbConfig::blocking_resource_limit` without spawning private worker
//! threads or pinning permits across `.await` points. Memory-only reads run
//! inline through [`BlockingPool::run_resident`] without a permit.
//! [`BlockingPool::wait_for_idle`] drains every in-flight native call during
//! adapter shutdown.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ktann::api::{Error, ErrorKind, Result};
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::{Notify, Semaphore, SemaphorePermit, TryAcquireError};

use crate::observe;

/// A bounded pool of short-lived native blocking permits.
///
/// Operations acquire a borrowed [`BlockingPermit`] via [`BlockingPool::acquire`]
/// only for the duration of one synchronous native call, without spawning
/// worker threads or holding permits across `.await` points.
#[derive(Debug)]
pub(crate) struct BlockingPool {
    permits: Semaphore,
    active: AtomicUsize,
    idle: Notify,
}

impl BlockingPool {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            permits: Semaphore::new(limit),
            active: AtomicUsize::new(0),
            idle: Notify::new(),
        }
    }

    /// Waits asynchronously for one borrowed blocking permit.
    ///
    /// The returned [`BlockingPermit`] bounds one short native call executed via
    /// [`BlockingPermit::run`] and is never retained across `.await` points.
    pub(crate) async fn acquire(&self) -> Result<BlockingPermit<'_>> {
        let handle = Handle::try_current()
            .map_err(|source| Error::with_source(ErrorKind::InvalidArgument, source))?;
        let (permit, admitted_at) = match self.permits.try_acquire() {
            // Uncontended acquire skips `Instant::now()` syscalls and metrics
            // recording; wait and held durations are recorded under contention.
            Ok(permit) => (permit, None),
            Err(TryAcquireError::NoPermits) => {
                let wait_started = Instant::now();
                let permit = self
                    .permits
                    .acquire()
                    .await
                    .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
                let admitted_at = Instant::now();
                observe::blocking_wait(admitted_at.saturating_duration_since(wait_started));
                (permit, Some(admitted_at))
            }
            Err(error) => return Err(Error::with_source(ErrorKind::Backend, error)),
        };
        self.active.fetch_add(1, Ordering::AcqRel);
        Ok(BlockingPermit {
            _permit: permit,
            pool: self,
            admitted_at,
            flavor: handle.runtime_flavor(),
        })
    }

    /// Runs a native call that never performs storage IO (a memory-only
    /// `ReadTier::BlockCache` point read) inline on the current thread,
    /// without a permit or a worker hand-off, while still counting it as in
    /// flight for [`Self::wait_for_idle`].
    pub(crate) fn run_resident<T>(&self, operation: impl FnOnce() -> T) -> T {
        self.active.fetch_add(1, Ordering::AcqRel);
        let _in_flight = InFlight(self);
        operation()
    }

    /// Marks one in-flight native call finished, waking idle waiters when it
    /// was the last.
    fn finish_one(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.idle.notify_waiters();
        }
    }

    /// Asynchronously waits until every in-flight native call finishes.
    ///
    /// Any number of callers may wait at once: the last release wakes every
    /// registered waiter, and each waiter registers before checking the active
    /// count so a release between the check and the wait is never missed.
    pub(crate) async fn wait_for_idle(&self) {
        loop {
            let mut notified = std::pin::pin!(self.idle.notified());
            notified.as_mut().enable();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

/// A borrowed, short-lived blocking permit for executing one synchronous native call.
///
/// Dropping or finishing [`BlockingPermit::run`] records held duration,
/// decrements the active count (waking idle waiters), and releases the
/// underlying semaphore permit without any `Arc` reference-count traffic.
pub(crate) struct BlockingPermit<'a> {
    _permit: SemaphorePermit<'a>,
    pool: &'a BlockingPool,
    admitted_at: Option<Instant>,
    flavor: RuntimeFlavor,
}

impl Drop for BlockingPermit<'_> {
    fn drop(&mut self) {
        if let Some(admitted_at) = self.admitted_at {
            observe::blocking_held(admitted_at.elapsed());
        }
        self.pool.finish_one();
    }
}

/// Counts one permit-free inline native call as in flight until dropped.
struct InFlight<'a>(&'a BlockingPool);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.finish_one();
    }
}

impl BlockingPermit<'_> {
    /// Runs `operation` under this permit, releasing it when the call returns.
    ///
    /// Multi-threaded Tokio runtimes run through [`tokio::task::block_in_place`]
    /// so sibling async tasks can move to another worker thread. Single-threaded
    /// (`current_thread`) runtimes execute inline because `block_in_place` panics
    /// there.
    pub(crate) fn run<T>(self, operation: impl FnOnce() -> T) -> T {
        match self.flavor {
            RuntimeFlavor::MultiThread => tokio::task::block_in_place(operation),
            _ => operation(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::{Future, poll_fn};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};
    use std::task::Poll;
    use std::time::Duration;

    use tokio::sync::oneshot;

    use super::*;

    #[derive(Default)]
    struct Gate {
        open: Mutex<bool>,
        changed: Condvar,
    }

    impl Gate {
        fn wait(&self) {
            let mut open = self.lock();
            while !*open {
                open = match self.changed.wait(open) {
                    Ok(open) => open,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        }

        fn open(&self) {
            *self.lock() = true;
            self.changed.notify_all();
        }

        fn lock(&self) -> MutexGuard<'_, bool> {
            self.open
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_permit_releases_on_return_and_panic() {
        let pool = BlockingPool::new(1);
        let permit = pool.acquire().await.expect("acquire permit");
        assert_eq!(permit.run(|| 42_usize), 42);
        assert_eq!(pool.permits.available_permits(), 1);
        assert_eq!(pool.active.load(Ordering::Acquire), 0);

        let permit = pool.acquire().await.expect("acquire permit before panic");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            permit.run(|| panic!("probe panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(pool.permits.available_permits(), 1);
        assert_eq!(pool.active.load(Ordering::Acquire), 0);

        let next = tokio::time::timeout(Duration::from_secs(1), pool.acquire())
            .await
            .expect("permit released after panic")
            .expect("reacquire succeeds");
        assert_eq!(next.run(|| 7_usize), 7);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn current_thread_runtime_runs_blocking_permit_inline() {
        let pool = BlockingPool::new(1);
        let permit = pool.acquire().await.expect("acquire permit");
        assert_eq!(permit.run(|| 99_usize), 99);
        assert_eq!(pool.permits.available_permits(), 1);
        assert_eq!(pool.active.load(Ordering::Acquire), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn multi_thread_blocking_permit_allows_sibling_tasks_to_run_and_waits_for_idle() {
        let pool = Arc::new(BlockingPool::new(1));
        let gate = Arc::new(Gate::default());
        let (started_tx, started_rx) = oneshot::channel();
        let blocker_pool = Arc::clone(&pool);
        let blocker_gate = Arc::clone(&gate);
        let blocker = tokio::spawn(async move {
            let permit = blocker_pool.acquire().await.expect("acquire permit");
            permit.run(move || {
                let _ = started_tx.send(());
                blocker_gate.wait();
                11_usize
            })
        });

        started_rx.await.expect("blocking call started");

        // Contended acquire and wait_for_idle must wait while the only slot is held.
        let mut waiter = Box::pin(pool.acquire());
        poll_fn(|context| match waiter.as_mut().poll(context) {
            Poll::Pending => Poll::Ready(()),
            Poll::Ready(_) => panic!("contended call acquired a held permit"),
        })
        .await;
        let mut idle_wait = Box::pin(pool.wait_for_idle());
        poll_fn(|context| match idle_wait.as_mut().poll(context) {
            Poll::Pending => Poll::Ready(()),
            Poll::Ready(()) => panic!("shutdown completed before blocking call finished"),
        })
        .await;

        // Even with worker_threads = 1, block_in_place lets a sibling task run.
        let sibling = tokio::spawn(async { 22_usize });
        let sibling_value = tokio::time::timeout(Duration::from_secs(1), sibling)
            .await
            .expect("sibling task runs while blocking call waits")
            .expect("sibling task succeeds");
        assert_eq!(sibling_value, 22);

        drop(waiter);
        gate.open();
        assert_eq!(blocker.await.expect("blocker finishes"), 11);
        tokio::time::timeout(Duration::from_secs(1), idle_wait)
            .await
            .expect("idle wait completes after blocking call");
    }
}
