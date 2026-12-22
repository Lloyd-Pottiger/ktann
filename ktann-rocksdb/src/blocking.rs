//! Bounded native blocking-permit pool for RocksDB.
//!
//! A shared permit count bounds concurrent in-flight native RocksDB calls that
//! may block on storage IO on behalf of transaction reads to
//! `RocksDbConfig::blocking_resource_limit` without spawning private worker
//! threads or pinning permits across `.await` points. A permit is claimed only
//! inside a poll and never assigned to a queued waiter, as Tokio's semaphore
//! would: a caller may keep a waiting future alive without polling it, and its
//! idle permit would starve every other native call. Waiters are woken in
//! arrival order. Newcomers queue behind those still asleep and yield once to
//! those already woken, so a task that keeps reading does not overtake them.
//!
//! Two kinds of native call need no permit: memory-only reads, which run inline
//! through [`BlockingPool::run_resident`], and the publication of a commit group
//! through [`BlockingPool::run_leader`], because group leadership already admits
//! one at a time.
//! [`BlockingPool::wait_for_idle`] drains every in-flight native call during
//! adapter shutdown.

use std::collections::BTreeMap;
use std::future::poll_fn;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use ktann::api::{Error, ErrorKind, Result};
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::Notify;

use crate::observe;

/// Permit accounting of one [`BlockingPool`].
#[derive(Debug, Default)]
struct Permits {
    held: usize,
    next_ticket: u64,
    /// Waiters holding a ticket, asleep or woken.
    outstanding: usize,
    /// Waiters not yet woken, by arrival ticket. A woken waiter that finds no
    /// permit left returns to its old place. Wakers are woken and dropped
    /// outside the lock, since either may run arbitrary code.
    waiting: BTreeMap<u64, Waker>,
}

/// A bounded pool of short-lived native blocking permits.
///
/// Operations acquire a borrowed [`BlockingPermit`] via [`BlockingPool::acquire`]
/// only for the duration of one synchronous native call, without spawning
/// worker threads or holding permits across `.await` points.
#[derive(Debug)]
pub(crate) struct BlockingPool {
    limit: usize,
    permits: Mutex<Permits>,
    /// In-flight native calls, with or without a permit.
    active: AtomicUsize,
    idle: Notify,
}

impl BlockingPool {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit,
            permits: Mutex::new(Permits::default()),
            active: AtomicUsize::new(0),
            idle: Notify::new(),
        }
    }

    /// Waits asynchronously for one borrowed blocking permit.
    ///
    /// The returned [`BlockingPermit`] bounds one short native call executed via
    /// [`BlockingPermit::run`] and is never retained across `.await` points.
    pub(crate) async fn acquire(&self) -> Result<BlockingPermit<'_>> {
        let flavor = runtime_flavor()?;
        // Earlier waiters may be woken but not yet polled; let them claim first.
        if self.permits().outstanding > 0 {
            tokio::task::yield_now().await;
        }
        let mut waiter = PermitWaiter {
            pool: self,
            ticket: None,
        };
        // Uncontended acquire skips `Instant::now()` syscalls and metrics
        // recording; wait and held durations are recorded under contention.
        let mut wait_started = None;
        poll_fn(|context| {
            let claimed = waiter.poll_claim(context);
            if claimed.is_pending() {
                wait_started.get_or_insert_with(Instant::now);
            }
            claimed
        })
        .await;
        let admitted_at = wait_started.map(|wait_started| {
            let admitted_at = Instant::now();
            observe::blocking_wait(admitted_at.saturating_duration_since(wait_started));
            admitted_at
        });
        self.active.fetch_add(1, Ordering::AcqRel);
        Ok(BlockingPermit {
            pool: self,
            admitted_at,
            flavor,
        })
    }

    fn permits(&self) -> MutexGuard<'_, Permits> {
        self.permits.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns one claimed permit and wakes waiters to claim it.
    ///
    /// Waking one waiter suffices while other permits are held, because their
    /// native calls are synchronous and will release too. The last release has
    /// no successor to rely on, so it wakes every waiter in case some are never
    /// polled.
    fn release(&self) {
        let mut permits = self.permits();
        permits.held -= 1;
        if permits.held == 0 {
            let waiting = std::mem::take(&mut permits.waiting);
            drop(permits);
            waiting.into_values().for_each(Waker::wake);
        } else {
            let next = permits.waiting.pop_first();
            drop(permits);
            if let Some((_, waker)) = next {
                waker.wake();
            }
        }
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

    /// Runs the native publication of the one active commit group, off the async
    /// workers but beyond the permit limit, so commits never queue behind reads.
    pub(crate) fn run_leader<T>(&self, flavor: &RuntimeFlavor, operation: impl FnOnce() -> T) -> T {
        self.active.fetch_add(1, Ordering::AcqRel);
        let _in_flight = InFlight(self);
        run_blocking(flavor, operation)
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
/// releases the permit, and decrements the active count (waking idle waiters)
/// without any `Arc` reference-count traffic.
pub(crate) struct BlockingPermit<'a> {
    pool: &'a BlockingPool,
    admitted_at: Option<Instant>,
    flavor: RuntimeFlavor,
}

impl Drop for BlockingPermit<'_> {
    fn drop(&mut self) {
        if let Some(admitted_at) = self.admitted_at {
            observe::blocking_held(admitted_at.elapsed());
        }
        self.pool.release();
        self.pool.finish_one();
    }
}

/// One pending [`BlockingPool::acquire`].
struct PermitWaiter<'a> {
    pool: &'a BlockingPool,
    /// Place in the arrival order, taken when the first claim fails.
    ticket: Option<u64>,
}

impl PermitWaiter<'_> {
    /// Claims a permit if one is free and no earlier waiter is still asleep.
    ///
    /// Waiting behind sleepers is live only while a held permit guarantees
    /// another release, so with none held any poll may claim.
    fn poll_claim(&mut self, context: &mut Context<'_>) -> Poll<()> {
        let mut permits = self.pool.permits();
        let woken = self
            .ticket
            .is_some_and(|ticket| !permits.waiting.contains_key(&ticket));
        let may_claim = woken || permits.waiting.is_empty() || permits.held == 0;
        if may_claim && permits.held < self.pool.limit {
            permits.held += 1;
            let unused = self.ticket.take().and_then(|ticket| {
                permits.outstanding -= 1;
                permits.waiting.remove(&ticket)
            });
            drop(permits);
            drop(unused);
            return Poll::Ready(());
        }
        let ticket = *self.ticket.get_or_insert_with(|| {
            permits.next_ticket += 1;
            permits.outstanding += 1;
            permits.next_ticket
        });
        let replaced = permits.waiting.insert(ticket, context.waker().clone());
        drop(permits);
        drop(replaced);
        Poll::Pending
    }
}

impl Drop for PermitWaiter<'_> {
    /// Leaves the queue, passing on a wakeup this waiter received but never used.
    fn drop(&mut self) {
        let Some(ticket) = self.ticket else {
            return;
        };
        let mut permits = self.pool.permits();
        permits.outstanding -= 1;
        let unused = permits.waiting.remove(&ticket);
        let next = match unused {
            Some(_) => None,
            None => permits.waiting.pop_first(),
        };
        drop(permits);
        drop(unused);
        if let Some((_, waker)) = next {
            waker.wake();
        }
    }
}

/// Counts one permit-free native call as in flight until dropped.
struct InFlight<'a>(&'a BlockingPool);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.finish_one();
    }
}

impl BlockingPermit<'_> {
    /// Runs `operation` under this permit, releasing it when the call returns.
    pub(crate) fn run<T>(self, operation: impl FnOnce() -> T) -> T {
        run_blocking(&self.flavor, operation)
    }
}

/// Returns the flavor of the Tokio runtime this call runs in.
pub(crate) fn runtime_flavor() -> Result<RuntimeFlavor> {
    Handle::try_current()
        .map(|handle| handle.runtime_flavor())
        .map_err(|source| Error::with_source(ErrorKind::InvalidArgument, source))
}

/// Runs one native call that may block on storage IO.
///
/// Multi-threaded Tokio runtimes run through [`tokio::task::block_in_place`]
/// so sibling async tasks can move to another worker thread. Single-threaded
/// (`current_thread`) runtimes execute inline because `block_in_place` panics
/// there.
fn run_blocking<T>(flavor: &RuntimeFlavor, operation: impl FnOnce() -> T) -> T {
    match flavor {
        RuntimeFlavor::MultiThread => tokio::task::block_in_place(operation),
        _ => operation(),
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::{Arc, Condvar};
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
        assert_eq!(pool.permits().held, 0);
        assert_eq!(pool.active.load(Ordering::Acquire), 0);

        let permit = pool.acquire().await.expect("acquire permit before panic");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            permit.run(|| panic!("probe panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(pool.permits().held, 0);
        assert_eq!(pool.active.load(Ordering::Acquire), 0);

        let next = tokio::time::timeout(Duration::from_secs(1), pool.acquire())
            .await
            .expect("permit released after panic")
            .expect("reacquire succeeds");
        assert_eq!(next.run(|| 7_usize), 7);
    }

    /// Polls `acquire` past its yield to earlier waiters, leaving it queued.
    fn queue<F: Future>(mut acquire: Pin<&mut F>) {
        for _ in 0..2 {
            let mut context = Context::from_waker(Waker::noop());
            assert!(acquire.as_mut().poll(&mut context).is_pending());
        }
    }

    #[tokio::test]
    async fn unpolled_waiters_do_not_starve_other_acquires() {
        for limit in [1, 2] {
            let pool = BlockingPool::new(limit);
            let mut held = Vec::new();
            for _ in 0..limit {
                held.push(pool.acquire().await.expect("acquire permit"));
            }

            // Enough waiters to absorb every permit, all queued before `polled`.
            let mut parked: Vec<_> = (0..limit).map(|_| Box::pin(pool.acquire())).collect();
            for waiter in &mut parked {
                queue(waiter.as_mut());
            }
            let polled = pool.acquire();
            let release = async {
                tokio::task::yield_now().await;
                held.clear();
            };
            let (permit, ()) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(polled, release)
            })
            .await
            .expect("unpolled waiters starved a polled acquire");
            drop(permit.expect("acquire released permit"));

            for waiter in parked {
                drop(waiter.await.expect("parked waiter resumes"));
            }
            assert_eq!(pool.permits().held, 0);
        }
    }

    #[tokio::test]
    async fn newcomers_queue_behind_waiters_and_dropped_waiters_pass_on_their_wakeup() {
        let pool = BlockingPool::new(2);
        let mut context = Context::from_waker(Waker::noop());
        let released = pool.acquire().await.expect("acquire permit");
        let _held = pool.acquire().await.expect("acquire permit");
        let mut first = Box::pin(pool.acquire());
        let mut second = Box::pin(pool.acquire());
        queue(first.as_mut());
        queue(second.as_mut());

        // The free permit wakes `first` and stays out of reach of a newcomer.
        drop(released);
        let mut newcomer = Box::pin(pool.acquire());
        queue(newcomer.as_mut());
        assert!(second.as_mut().poll(&mut context).is_pending());

        drop(first);
        assert!(newcomer.as_mut().poll(&mut context).is_pending());
        assert!(second.as_mut().poll(&mut context).is_ready());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn current_thread_runtime_runs_blocking_permit_inline() {
        let pool = BlockingPool::new(1);
        let permit = pool.acquire().await.expect("acquire permit");
        assert_eq!(permit.run(|| 99_usize), 99);
        assert_eq!(pool.permits().held, 0);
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

        // The group-commit leader never queues behind permit holders.
        let flavor = runtime_flavor().expect("runtime");
        assert_eq!(pool.run_leader(&flavor, || 33_usize), 33);

        drop(waiter);
        gate.open();
        assert_eq!(blocker.await.expect("blocker finishes"), 11);
        tokio::time::timeout(Duration::from_secs(1), idle_wait)
            .await
            .expect("idle wait completes after blocking call");
    }
}
