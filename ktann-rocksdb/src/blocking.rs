//! Bounded native blocking-permit and reusable `write_actor` pool for RocksDB.
//!
//! A shared Tokio semaphore bounds concurrent native work (live write actors
//! plus in-flight blocking read calls) to `RocksDbConfig::blocking_resource_limit`.
//! Write transactions hold an owned permit on a lazily spawned worker thread
//! from admission through native destruction over a capacity-1 command channel,
//! keeping async `Drop` nonblocking while [`BlockingPool::wait_for_idle`] drains
//! active blocking reads and detached actors during adapter shutdown.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ktann::api::{Error, ErrorKind, Result};
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::{
    Notify, OwnedSemaphorePermit, Semaphore, SemaphorePermit, TryAcquireError, mpsc, oneshot,
};

use crate::observe;

const COMMAND_CAPACITY: usize = 1;

/// One transaction's whole native actor lifecycle, run by a pooled worker.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// The bounded MPMC job queue shared by the pool's native worker threads.
///
/// Queued jobs hold one semaphore permit each, so the queue length stays
/// within the configured limit. Dropping the pool closes the queue; workers
/// finish their current job, then exit.
#[derive(Default)]
struct JobQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
}

impl std::fmt::Debug for JobQueue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        formatter
            .debug_struct("JobQueue")
            .field("queued", &state.jobs.len())
            .field("closed", &state.closed)
            .finish()
    }
}

/// The worker queue and its shutdown flag, protected by the queue mutex.
#[derive(Default)]
struct QueueState {
    jobs: VecDeque<Job>,
    closed: bool,
}

impl JobQueue {
    /// Queues one job and wakes one worker.
    ///
    /// Called only from [`BlockingPool::start`], which borrows the pool, so
    /// the queue cannot be closed concurrently.
    fn push(&self, job: Job) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.jobs.push_back(job);
        drop(state);
        self.ready.notify_one();
    }

    /// Takes the next queued job, parking the worker until one arrives or the
    /// queue closes.
    fn pop_blocking(&self) -> Option<Job> {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            if let Some(job) = state.jobs.pop_front() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(|error| error.into_inner());
        }
    }

    /// Closes the queue and wakes every worker.
    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.closed = true;
        drop(state);
        self.ready.notify_all();
    }
}

/// A bounded pool of reusable native worker threads and blocking permits.
///
/// Write transactions reserve one permit from `start` through native cleanup
/// and run their serialized actor lifecycle on one lazily spawned pooled thread.
/// Read operations instead acquire a short-lived borrowed [`ReadPermit`] via
/// [`BlockingPool::acquire`] only for the duration of each native call, without
/// spawning a worker thread, cloning admission `Arc`s, or pinning a slot across
/// `.await` points.
#[derive(Debug)]
pub(crate) struct BlockingPool {
    state: Arc<AdmissionState>,
    queue: Arc<JobQueue>,
    spawned: AtomicUsize,
    spawn_lock: Mutex<()>,
    /// Pool-local fault injection; never affects other pools or production builds.
    #[cfg(test)]
    fail_spawn: std::sync::atomic::AtomicBool,
    limit: usize,
}

/// Shared admission permits and active-job tracking used to wait for native cleanup.
#[derive(Debug)]
struct AdmissionState {
    permits: Arc<Semaphore>,
    active: AtomicUsize,
    idle: Notify,
}

impl BlockingPool {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            state: Arc::new(AdmissionState {
                permits: Arc::new(Semaphore::new(limit)),
                active: AtomicUsize::new(0),
                idle: Notify::new(),
            }),
            queue: Arc::new(JobQueue::default()),
            spawned: AtomicUsize::new(0),
            spawn_lock: Mutex::new(()),
            #[cfg(test)]
            fail_spawn: std::sync::atomic::AtomicBool::new(false),
            limit,
        }
    }

    /// Grows the pool toward the configured limit as transactions arrive.
    ///
    /// Spawning is serialized and lazy: an idle adapter holds no native
    /// threads. A failed spawn rejects this admission before queuing its actor:
    /// existing workers may be occupied by transactions whose callers are
    /// waiting for this open. A later admission can retry growth.
    fn ensure_worker(&self) -> Result<()> {
        if self.spawned.load(Ordering::Acquire) >= self.limit {
            return Ok(());
        }
        let _guard = self
            .spawn_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let worker = self.spawned.load(Ordering::Acquire);
        if worker >= self.limit {
            return Ok(());
        }
        self.spawn_worker(worker)
            .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
        self.spawned.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Spawns one reusable worker, with a pool-local failure seam for tests.
    fn spawn_worker(&self, worker: usize) -> std::io::Result<std::thread::JoinHandle<()>> {
        #[cfg(test)]
        if self.fail_spawn.load(Ordering::Acquire) {
            return Err(std::io::Error::other("injected worker spawn failure"));
        }
        let queue = Arc::clone(&self.queue);
        std::thread::Builder::new()
            .name(format!("ktann-rocksdb-worker-{worker}"))
            .spawn(move || worker_loop(&queue))
    }

    /// Waits asynchronously, then queues one native transaction actor.
    ///
    /// The job owns its permit until its native state has been destroyed. Its
    /// one-command channel keeps cancelled callers from creating an unbounded
    /// queue while preserving serialized access to the native transaction.
    pub(crate) async fn start<C>(
        &self,
        actor: impl FnOnce(mpsc::Receiver<C>, oneshot::Sender<()>) + Send + 'static,
    ) -> Result<NativeWorker<C>>
    where
        C: Send + 'static,
    {
        Handle::try_current()
            .map_err(|source| Error::with_source(ErrorKind::InvalidArgument, source))?;
        let permit = match Arc::clone(&self.state.permits).try_acquire_owned() {
            Ok(permit) => {
                observe::blocking_wait(Duration::ZERO);
                permit
            }
            Err(TryAcquireError::NoPermits) => {
                let wait_started = Instant::now();
                let permit = Arc::clone(&self.state.permits)
                    .acquire_owned()
                    .await
                    .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
                observe::blocking_wait(wait_started.elapsed());
                permit
            }
            Err(error) => return Err(Error::with_source(ErrorKind::Backend, error)),
        };
        self.ensure_worker()?;
        self.state.active.fetch_add(1, Ordering::AcqRel);
        let permit = ActivePermit {
            _permit: permit,
            state: Arc::clone(&self.state),
            admitted_at: Instant::now(),
        };
        let (commands, receiver) = mpsc::channel(COMMAND_CAPACITY);
        let (ready, opened) = oneshot::channel();

        self.queue.push(Box::new(move || {
            let _permit = permit;
            actor(receiver, ready);
        }));

        opened
            .await
            .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
        Ok(NativeWorker { commands })
    }

    /// Waits asynchronously for one borrowed blocking permit without spawning a
    /// worker thread or cloning admission `Arc`s.
    ///
    /// The returned [`ReadPermit`] bounds one short native call executed via
    /// [`ReadPermit::run`] and is never retained across `.await` points.
    pub(crate) async fn acquire(&self) -> Result<ReadPermit<'_>> {
        let handle = Handle::try_current()
            .map_err(|source| Error::with_source(ErrorKind::InvalidArgument, source))?;
        let (permit, admitted_at) = match self.state.permits.try_acquire() {
            Ok(permit) => {
                observe::blocking_wait(Duration::ZERO);
                (permit, Instant::now())
            }
            Err(TryAcquireError::NoPermits) => {
                let wait_started = Instant::now();
                let permit = self
                    .state
                    .permits
                    .acquire()
                    .await
                    .map_err(|source| Error::with_source(ErrorKind::Backend, source))?;
                let admitted_at = Instant::now();
                observe::blocking_wait(admitted_at.saturating_duration_since(wait_started));
                (permit, admitted_at)
            }
            Err(error) => return Err(Error::with_source(ErrorKind::Backend, error)),
        };
        self.state.active.fetch_add(1, Ordering::AcqRel);
        Ok(ReadPermit {
            _permit: permit,
            state: &self.state,
            admitted_at,
            flavor: handle.runtime_flavor(),
        })
    }

    /// Asynchronously waits until every admitted actor or blocking call finishes.
    ///
    /// Any number of callers may wait at once: the last release wakes every
    /// registered waiter, and each waiter registers before checking the active
    /// count so a release between the check and the wait is never missed.
    pub(crate) async fn wait_for_idle(&self) {
        loop {
            let mut notified = std::pin::pin!(self.state.idle.notified());
            notified.as_mut().enable();
            if self.state.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

impl Drop for BlockingPool {
    fn drop(&mut self) {
        self.queue.close();
    }
}

/// Runs queued jobs until the pool closes, surviving a panicking job.
///
/// The job's permit releases as the panic unwinds; the worker stays alive for
/// the next transaction instead of dying with the job.
fn worker_loop(queue: &JobQueue) {
    while let Some(job) = queue.pop_blocking() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}

/// Keeps a job admitted through native cleanup; dropping it releases capacity and wakes idle waiters.
struct ActivePermit {
    _permit: OwnedSemaphorePermit,
    state: Arc<AdmissionState>,
    admitted_at: Instant,
}

impl Drop for ActivePermit {
    fn drop(&mut self) {
        observe::blocking_held(self.admitted_at.elapsed());
        if self.state.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.idle.notify_waiters();
        }
    }
}

/// A borrowed, short-lived blocking permit for executing one synchronous native read.
///
/// Dropping or finishing [`ReadPermit::run`] records held duration, decrements
/// the active count (waking idle waiters), and releases the underlying
/// semaphore permit without any `Arc` reference-count traffic.
pub(crate) struct ReadPermit<'a> {
    _permit: SemaphorePermit<'a>,
    state: &'a AdmissionState,
    admitted_at: Instant,
    flavor: RuntimeFlavor,
}

impl Drop for ReadPermit<'_> {
    fn drop(&mut self) {
        observe::blocking_held(self.admitted_at.elapsed());
        if self.state.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.idle.notify_waiters();
        }
    }
}

impl ReadPermit<'_> {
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

/// A nonblocking handle to one admitted native transaction actor.
///
/// Dropping the handle only closes its bounded command channel. The actor then
/// destroys its native state on its existing native thread before
/// releasing its permit.
pub(crate) struct NativeWorker<C> {
    commands: mpsc::Sender<C>,
}

impl<C> NativeWorker<C> {
    /// Sends one serialized command to the native actor.
    pub(crate) async fn send(&self, command: C) -> Result<()> {
        self.commands
            .send(command)
            .await
            .map_err(|_| Error::new(ErrorKind::Backend))
    }

    /// Sends one command and asynchronously awaits its response.
    pub(crate) async fn request<T>(
        &self,
        command: impl FnOnce(oneshot::Sender<Result<T>>) -> C,
    ) -> Result<T> {
        let (response, result) = oneshot::channel();
        self.send(command(response)).await?;
        result
            .await
            .map_err(|source| Error::with_source(ErrorKind::Backend, source))?
    }
}

#[cfg(test)]
mod tests {
    use std::future::{Future, pending, poll_fn};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc as std_mpsc};
    use std::task::Poll;
    use std::time::{Duration, Instant};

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

    struct SlowDrop {
        started: Option<oneshot::Sender<()>>,
        gate: Arc<Gate>,
    }

    impl Drop for SlowDrop {
        fn drop(&mut self) {
            if let Some(started) = self.started.take() {
                let _ = started.send(());
            }
            self.gate.wait();
        }
    }

    async fn idle_worker(pool: &BlockingPool) -> Result<NativeWorker<()>> {
        pool.start(|mut commands, ready| {
            if ready.send(()).is_err() {
                return;
            }
            while commands.blocking_recv().is_some() {}
        })
        .await
    }

    async fn value_worker(
        pool: &BlockingPool,
    ) -> Result<NativeWorker<oneshot::Sender<Result<usize>>>> {
        pool.start(
            |mut commands: mpsc::Receiver<oneshot::Sender<Result<usize>>>, ready| {
                if ready.send(()).is_err() {
                    return;
                }
                while let Some(response) = commands.blocking_recv() {
                    let _ = response.send(Ok(7));
                }
            },
        )
        .await
    }

    async fn slow_worker(
        pool: &BlockingPool,
        gate: Arc<Gate>,
    ) -> Result<(NativeWorker<()>, oneshot::Receiver<()>)> {
        let (cleanup_started, started) = oneshot::channel();
        let worker = pool
            .start(move |mut commands: mpsc::Receiver<()>, ready| {
                let _slow = SlowDrop {
                    started: Some(cleanup_started),
                    gate,
                };
                if ready.send(()).is_err() {
                    return;
                }
                while commands.blocking_recv().is_some() {}
            })
            .await?;
        Ok((worker, started))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spawn_failure_with_live_actor_releases_admission_and_can_retry() {
        let pool = BlockingPool::new(2);
        let holder = idle_worker(&pool).await.expect("first actor starts");
        pool.fail_spawn.store(true, Ordering::Release);
        let error = tokio::time::timeout(Duration::from_secs(1), idle_worker(&pool))
            .await
            .expect("spawn failure must return while the first actor remains open")
            .err()
            .expect("opening fails");
        assert_eq!(error.kind(), ErrorKind::Backend);
        assert_eq!(pool.state.permits.available_permits(), 1);
        assert_eq!(pool.state.active.load(Ordering::Acquire), 1);
        assert!(pool.queue.state.lock().unwrap().jobs.is_empty());

        pool.fail_spawn.store(false, Ordering::Release);
        let successor = tokio::time::timeout(Duration::from_secs(1), idle_worker(&pool))
            .await
            .expect("retry does not depend on the first actor closing")
            .expect("retry starts");
        drop(successor);
        drop(holder);
        tokio::time::timeout(Duration::from_secs(1), pool.wait_for_idle())
            .await
            .expect("actors finish cleanup");

        // At capacity, reuse existing workers without trying to spawn again.
        pool.fail_spawn.store(true, Ordering::Release);
        let mut reused = Vec::new();
        for _ in 0..2 {
            reused.push(
                tokio::time::timeout(Duration::from_secs(1), idle_worker(&pool))
                    .await
                    .expect("all admission capacity is recovered")
                    .expect("existing worker is reused"),
            );
        }
        drop(reused);
        tokio::time::timeout(Duration::from_secs(1), pool.wait_for_idle())
            .await
            .expect("reused actor finishes cleanup");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn live_actor_uses_native_calls_while_next_pool_waits() {
        let pool = BlockingPool::new(1);
        let holder = value_worker(&pool).await.expect("holder starts");
        let mut waiter = Box::pin(idle_worker(&pool));
        poll_fn(|context| match waiter.as_mut().poll(context) {
            Poll::Pending => Poll::Ready(()),
            Poll::Ready(_) => panic!("a live actor released its resource slot"),
        })
        .await;
        assert_eq!(
            holder
                .request(|response| response)
                .await
                .expect("admitted actor remains operable"),
            7,
        );

        drop(holder);
        let successor = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("cleanup releases capacity")
            .expect("successor starts");
        drop(successor);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelling_before_pool_removes_the_waiter() {
        let pool = BlockingPool::new(1);
        let holder = idle_worker(&pool).await.expect("holder starts");
        let mut waiter = Box::pin(idle_worker(&pool));
        poll_fn(|context| match waiter.as_mut().poll(context) {
            Poll::Pending => Poll::Ready(()),
            Poll::Ready(_) => panic!("waiter acquired a held permit"),
        })
        .await;
        drop(waiter);
        drop(holder);

        let successor = tokio::time::timeout(Duration::from_secs(1), idle_worker(&pool))
            .await
            .expect("cancelled pool does not leak capacity")
            .expect("successor starts");
        drop(successor);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn current_thread_runtime_can_use_native_actor() {
        let pool = BlockingPool::new(1);
        let worker = idle_worker(&pool)
            .await
            .expect("current-thread runtime starts blocking actor");
        drop(worker);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn local_set_drop_does_not_block_unrelated_tasks_during_slow_cleanup() {
        let pool = BlockingPool::new(1);
        let gate = Arc::new(Gate::default());
        let (worker, started) = slow_worker(&pool, Arc::clone(&gate))
            .await
            .expect("worker starts");

        let (scheduled, ran) = oneshot::channel();
        tokio::task::LocalSet::new()
            .run_until(async move {
                tokio::task::spawn_local(async move {
                    let _ = scheduled.send(());
                });
                drop(worker);
                started.await.expect("cleanup starts");
                tokio::time::timeout(Duration::from_secs(1), ran)
                    .await
                    .expect("unrelated LocalSet task remains schedulable")
                    .expect("unrelated LocalSet task runs");
            })
            .await;
        gate.open();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn orderly_shutdown_waits_for_native_cleanup_completion() {
        let pool = BlockingPool::new(1);
        let gate = Arc::new(Gate::default());
        let (worker, started) = slow_worker(&pool, Arc::clone(&gate))
            .await
            .expect("worker starts");
        drop(worker);
        started.await.expect("cleanup starts");

        // `Backend::shutdown(&self)` may run from several tasks at once.
        let mut shutdowns = [
            Box::pin(pool.wait_for_idle()),
            Box::pin(pool.wait_for_idle()),
        ];
        for shutdown in &mut shutdowns {
            poll_fn(|context| match shutdown.as_mut().poll(context) {
                Poll::Pending => Poll::Ready(()),
                Poll::Ready(()) => panic!("shutdown completed before native cleanup"),
            })
            .await;
        }
        gate.open();
        for shutdown in shutdowns {
            tokio::time::timeout(Duration::from_secs(1), shutdown)
                .await
                .expect("every shutdown completes after native cleanup");
        }
    }

    #[test]
    fn runtime_shutdown_does_not_wait_for_slow_native_cleanup() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("runtime builds");
        let pool = BlockingPool::new(1);
        let gate = Arc::new(Gate::default());
        let (worker, mut started) = runtime
            .block_on(slow_worker(&pool, Arc::clone(&gate)))
            .expect("worker starts");
        runtime.spawn(async move {
            let _worker = worker;
            pending::<()>().await;
        });

        let (shutdown_finished, finished) = std_mpsc::channel();
        std::thread::spawn(move || {
            drop(runtime);
            let _ = shutdown_finished.send(());
        });
        let cleanup_deadline = Instant::now() + Duration::from_secs(1);
        loop {
            match started.try_recv() {
                Ok(()) => break,
                Err(oneshot::error::TryRecvError::Empty) if Instant::now() < cleanup_deadline => {
                    std::thread::yield_now();
                }
                Err(error) => panic!("runtime shutdown did not start native cleanup: {error}"),
            }
        }
        finished
            .recv_timeout(Duration::from_secs(1))
            .expect("runtime shutdown does not wait for slow cleanup");
        gate.open();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cleanup_panic_releases_pool() {
        let pool = BlockingPool::new(1);
        let panics = Arc::new(AtomicUsize::new(0));
        let panic_count = Arc::clone(&panics);
        let worker = pool
            .start(move |mut commands: mpsc::Receiver<()>, ready| {
                struct PanicOnDrop(Arc<AtomicUsize>);

                impl Drop for PanicOnDrop {
                    fn drop(&mut self) {
                        self.0.fetch_add(1, Ordering::SeqCst);
                        panic!("cleanup probe panic");
                    }
                }

                let _panic = PanicOnDrop(panic_count);
                if ready.send(()).is_err() {
                    return;
                }
                while commands.blocking_recv().is_some() {}
            })
            .await
            .expect("worker starts");
        drop(worker);

        let successor = tokio::time::timeout(Duration::from_secs(1), idle_worker(&pool))
            .await
            .expect("panic releases capacity")
            .expect("successor starts");
        assert_eq!(panics.load(Ordering::SeqCst), 1);
        drop(successor);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_threads_are_reused_across_transactions() {
        let pool = BlockingPool::new(1);
        let mut thread_ids = Vec::new();
        for _ in 0..2 {
            let worker = pool
                .start(
                    |mut commands: mpsc::Receiver<
                        oneshot::Sender<Result<std::thread::ThreadId>>,
                    >,
                     ready| {
                        if ready.send(()).is_err() {
                            return;
                        }
                        while let Some(response) = commands.blocking_recv() {
                            let _ = response.send(Ok(std::thread::current().id()));
                        }
                    },
                )
                .await
                .expect("worker starts");
            thread_ids.push(
                worker
                    .request(|response| response)
                    .await
                    .expect("thread id"),
            );
            drop(worker);
        }
        assert_eq!(thread_ids[0], thread_ids[1], "the pool reuses its worker");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_permit_runs_without_spawning_workers_and_releases_on_panic() {
        let pool = BlockingPool::new(1);
        let permit = pool.acquire().await.expect("acquire permit");
        let value = permit.run(|| 42_usize);
        assert_eq!(value, 42);
        assert_eq!(pool.spawned.load(Ordering::Acquire), 0);
        assert_eq!(pool.state.permits.available_permits(), 1);
        assert_eq!(pool.state.active.load(Ordering::Acquire), 0);

        // Panicking inside `run` must still release the permit and active count.
        let permit = pool.acquire().await.expect("acquire permit before panic");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            permit.run(|| panic!("probe panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(pool.state.permits.available_permits(), 1);
        assert_eq!(pool.state.active.load(Ordering::Acquire), 0);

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
        assert_eq!(pool.state.permits.available_permits(), 1);
        assert_eq!(pool.state.active.load(Ordering::Acquire), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn multi_thread_blocking_permit_allows_sibling_tasks_to_run() {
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
        // Contended acquire must wait while the only slot is held.
        let mut waiter = Box::pin(pool.acquire());
        poll_fn(|context| match waiter.as_mut().poll(context) {
            Poll::Pending => Poll::Ready(()),
            Poll::Ready(_) => panic!("contended read acquired a held permit"),
        })
        .await;

        // Even with worker_threads = 1, block_in_place lets a sibling task run
        // on the runtime while the blocking call waits on `gate`.
        let sibling = tokio::spawn(async { 22_usize });
        let sibling_value = tokio::time::timeout(Duration::from_secs(1), sibling)
            .await
            .expect("sibling task runs while block_in_place is active")
            .expect("sibling task joins");
        assert_eq!(sibling_value, 22);

        gate.open();
        let blocker_value = tokio::time::timeout(Duration::from_secs(1), blocker)
            .await
            .expect("blocker finishes after gate opens")
            .expect("blocker joins");
        assert_eq!(blocker_value, 11);

        let waited_permit = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("contended waiter acquires after blocker finishes")
            .expect("waited permit");
        assert_eq!(waited_permit.run(|| 33_usize), 33);
        assert_eq!(pool.state.permits.available_permits(), 1);
        assert_eq!(pool.state.active.load(Ordering::Acquire), 0);
    }
}
